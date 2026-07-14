from __future__ import annotations

from pathlib import Path

import torch

from bhaasm.data.dataloader import create_dataloader
from bhaasm.inference.inference_interface import load_model
from bhaasm.training.loss import causal_lm_loss


def eval_loss(checkpoint_path: str = "checkpoints/tiny_latest.pt") -> float:
    interface = load_model(checkpoint_path)
    loader, tokenizer = create_dataloader(
        "data/train_dataset.jsonl",
        "data/bpe_tokenizer.json",
        block_size=interface.model.config.block_size,
        batch_size=4,
        shuffle=False,
    )
    losses: list[float] = []
    with torch.no_grad():
        for input_ids, targets in loader:
            logits = interface.model(input_ids)
            losses.append(float(causal_lm_loss(logits, targets, ignore_index=tokenizer.pad_id).item()))
    return sum(losses) / max(1, len(losses))


if __name__ == "__main__":
    path = Path("checkpoints/tiny_latest.pt")
    if not path.exists():
        raise SystemExit("Train a tiny checkpoint first.")
    print(f"eval_loss={eval_loss(str(path)):.4f}")
