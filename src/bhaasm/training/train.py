from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path
import threading

import torch
import yaml

from bhaasm.data.dataloader import create_dataloader
from bhaasm.model.config import get_model_config
from bhaasm.model.transformer import CodaTransformer
from bhaasm.training.checkpoint import load_checkpoint, save_checkpoint
from bhaasm.training.loss import causal_lm_loss


_save_lock = threading.Lock()


@torch.no_grad()
def evaluate(model: CodaTransformer, loader, tokenizer, device: torch.device, label_smoothing: float, z_loss_coef: float) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    n_batches = 0
    for input_ids, targets in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(input_ids)
        loss = causal_lm_loss(
            logits, targets,
            ignore_index=tokenizer.pad_id,
            label_smoothing=label_smoothing,
            z_loss_coef=z_loss_coef,
        )
        mask = targets != tokenizer.pad_id
        total_tokens += mask.sum().item()
        total_loss += loss.item() * targets.size(0)
        n_batches += 1
        if n_batches >= 20:
            break
    model.train()
    avg_loss = total_loss / max(n_batches, 1)
    perplexity = math.exp(avg_loss) if avg_loss < 100 else float("inf")
    return {"val_loss": avg_loss, "perplexity": perplexity}


def create_validation_loader(cfg: dict, tokenizer, block_size: int):
    val_path = cfg["data"].get("val_dataset_path", "")
    if val_path and Path(val_path).exists():
        val_loader, _ = create_dataloader(
            val_path,
            cfg["data"]["tokenizer_path"],
            block_size=block_size,
            batch_size=cfg["training"]["batch_size"],
        )
        return val_loader
    return None


class _AsyncCheckpoint:
    def __init__(self):
        self._thread = None
        self._pending = None

    def save(self, checkpoint_path, **kwargs):
        self._pending = (checkpoint_path, kwargs)

    def flush(self):
        if self._pending is None:
            return
        cp_path, kwargs = self._pending
        self._pending = None
        save_checkpoint(cp_path, **kwargs)

    def save_async(self, checkpoint_path, **kwargs):
        self._pending = (checkpoint_path, kwargs)
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self.flush, daemon=True)
            self._thread.start()


class _Prefetcher:
    def __init__(self, loader, device):
        self._loader = iter(loader)
        self._device = device
        self._next = None
        self._prefetch()

    def _prefetch(self):
        try:
            batch = next(self._loader)
            self._next = tuple(t.to(self._device, non_blocking=True) for t in batch)
        except StopIteration:
            self._next = None

    def next(self):
        batch = self._next
        self._prefetch()
        return batch


def train(config_path: Path) -> Path:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if cfg["training"].get("disabled_by_default"):
        raise SystemExit("This config is disabled by default.")

    t_start = time.time()
    device = torch.device(cfg["training"].get("device", "cpu"))
    batch_size = int(cfg["training"]["batch_size"])
    grad_accum = int(cfg["training"].get("gradient_accumulation_steps", 1))
    learning_rate = float(cfg["training"]["learning_rate"])
    min_lr = float(cfg["training"].get("min_lr", 1e-5))
    epochs = int(cfg["training"]["epochs"])
    log_interval = int(cfg["training"].get("log_interval", 10))
    save_interval = int(cfg["training"].get("save_interval", 100))
    eval_interval = int(cfg["training"].get("eval_interval", 50))
    clip_grad = float(cfg["training"].get("clip_grad_norm", 1.0))
    warmup_steps = int(cfg["training"].get("warmup_steps", 100))
    weight_decay = float(cfg["training"].get("weight_decay", 0.01))
    beta1 = float(cfg["training"].get("beta1", 0.9))
    beta2 = float(cfg["training"].get("beta2", 0.95))
    label_smoothing = float(cfg["training"].get("label_smoothing", 0.0))
    z_loss_coef = float(cfg["training"].get("z_loss_coef", 0.0))
    max_steps = int(cfg["training"].get("max_steps", 0))

    if os.environ.get("TRAIN_OVERRIDE_DATASET"):
        cfg["data"]["dataset_path"] = os.environ["TRAIN_OVERRIDE_DATASET"]
    if os.environ.get("TRAIN_OVERRIDE_CHECKPOINT"):
        cfg["training"]["checkpoint_path"] = os.environ["TRAIN_OVERRIDE_CHECKPOINT"]
    if os.environ.get("TRAIN_RESUME") == "true":
        cfg["training"]["resume"] = True

    block_size = cfg["data"].get("block_size", get_model_config(cfg["model"]["name"]).block_size)

    loader, tokenizer = create_dataloader(
        cfg["data"]["dataset_path"],
        cfg["data"]["tokenizer_path"],
        block_size=block_size,
        batch_size=batch_size,
    )
    val_loader = create_validation_loader(cfg, tokenizer, block_size)

    model_config = get_model_config(cfg["model"]["name"], vocab_size=len(tokenizer.vocab))
    model = CodaTransformer(model_config).to(device)

    if cfg["training"].get("gradient_checkpointing", True):
        model.enable_gradient_checkpointing()
        print("  gradient checkpointing enabled")

    compiled = False
    if cfg["training"].get("compile", True):
        try:
            model = torch.compile(model)
            compiled = True
            print("  torch.compile enabled")
        except Exception:
            print("  torch.compile unavailable, using eager mode")

    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "bias" in name or "norm" in name or "layernorm" in name.lower() or "layer_norm" in name.lower():
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=(beta1, beta2))

    total_batches = len(loader)
    total_steps = epochs * total_batches // grad_accum
    if max_steps > 0:
        total_steps = min(total_steps, max_steps)

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return learning_rate * (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return min_lr + 0.5 * (learning_rate - min_lr) * (1 + math.cos(math.pi * progress))

    checkpoint_path = Path(cfg["training"]["checkpoint_path"])
    step = 0
    start_epoch = 0
    if cfg["training"].get("resume") and checkpoint_path.exists():
        ckpt = load_checkpoint(checkpoint_path, model=model, optimizer=optimizer, map_location=device)
        step = int(ckpt.get("step", 0))
        start_epoch = int(ckpt.get("epoch", 0))
        print(f"resumed checkpoint at step {step}, epoch {start_epoch}")

    model.train()
    best_val_loss = float("inf")
    eager_fallback = False
    async_cp = _AsyncCheckpoint()

    print(f"Training: {len(loader)} batches/epoch, {total_steps} total steps")
    print(f"  params={sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(start_epoch, epochs):
        prefetcher = _Prefetcher(loader, device)
        epoch_loss = 0.0
        batch_idx = 0
        while True:
            batch = prefetcher.next()
            if batch is None:
                break
            input_ids, targets = batch

            if max_steps > 0 and step >= max_steps:
                break

            try:
                if eager_fallback:
                    fwd_model = model._orig_mod if hasattr(model, "_orig_mod") else model
                else:
                    fwd_model = model
                logits = fwd_model(input_ids)
            except Exception as e:
                print(f"  compile error at step {step + 1}, falling back to eager: {e}")
                eager_fallback = True
                logits = model._orig_mod(input_ids) if hasattr(model, "_orig_mod") else model(input_ids)

            loss = causal_lm_loss(
                logits, targets,
                ignore_index=tokenizer.pad_id,
                label_smoothing=label_smoothing,
                z_loss_coef=z_loss_coef,
            )
            scaled_loss = loss / grad_accum
            scaled_loss.backward()

            if (batch_idx + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                lr = get_lr(step)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                if step % log_interval == 0:
                    current_loss = loss.item()
                    ppl = math.exp(current_loss) if current_loss < 100 else float("inf")
                    elapsed = time.time() - t_start
                    print(f"  epoch={epoch + 1} step={step}/{total_steps} loss={current_loss:.4f} ppl={ppl:.2f} lr={lr:.2e} {elapsed:.0f}s")

                if step % eval_interval == 0 and val_loader is not None:
                    metrics = evaluate(model, val_loader, tokenizer, device, label_smoothing, z_loss_coef)
                    val_ppl = math.exp(metrics["val_loss"]) if metrics["val_loss"] < 100 else float("inf")
                    print(f"  === EVAL step={step} val_loss={metrics['val_loss']:.4f} val_ppl={val_ppl:.2f} ===")
                    if metrics["val_loss"] < best_val_loss:
                        best_val_loss = metrics["val_loss"]
                        async_cp.save(
                            checkpoint_path,
                            model=model,
                            optimizer=optimizer,
                            step=step,
                            epoch=epoch,
                            loss=metrics["val_loss"],
                            best=True,
                            val_loss=metrics["val_loss"],
                            perplexity=val_ppl,
                            config={"model": model_config.__dict__, "tokenizer_path": cfg["data"]["tokenizer_path"]},
                        )
                        print(f"  best checkpoint saved (val_loss={metrics['val_loss']:.4f})")

                if step % save_interval == 0:
                    async_cp.save(
                        checkpoint_path,
                        model=model,
                        optimizer=optimizer,
                        step=step,
                        epoch=epoch,
                        loss=loss.item(),
                        config={"model": model_config.__dict__, "tokenizer_path": cfg["data"]["tokenizer_path"]},
                    )
                    print(f"  checkpoint saved at step {step}")

            epoch_loss += loss.item()
            batch_idx += 1

        if max_steps > 0 and step >= max_steps:
            print(f"Reached max_steps={max_steps}, stopping early")
            break

        avg_epoch_loss = epoch_loss / max(batch_idx + 1, 1)
        epoch_ppl = math.exp(avg_epoch_loss) if avg_epoch_loss < 100 else float("inf")
        elapsed = time.time() - t_start
        print(f"  epoch={epoch + 1} complete — avg_loss={avg_epoch_loss:.4f} ppl={epoch_ppl:.2f} {elapsed:.0f}s")

    async_cp.flush()
    save_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        step=step,
        epoch=epochs - 1,
        config={"model": model_config.__dict__, "tokenizer_path": cfg["data"]["tokenizer_path"]},
    )
    elapsed = time.time() - t_start
    print(f"training complete ({elapsed:.0f}s) — final checkpoint: {checkpoint_path}")
    return checkpoint_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BHAASM transformer model.")
    parser.add_argument("--config", default="configs/train_tiny.yaml")
    args = parser.parse_args()
    train(Path(args.config))


if __name__ == "__main__":
    main()
