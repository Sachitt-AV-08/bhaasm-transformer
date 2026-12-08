from __future__ import annotations

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


def train(
    *,
    base_model: str = "Qwen/Qwen3-1.7B",
    dataset_path: str = "data/train_v2.jsonl",
    output_dir: str = "checkpoints/bhaasm-v2-lora",
    max_seq_len: int = 2048,
    epochs: float = 1.0,
    lr: float = 1.5e-4,
    batch_size: int = 1,
    grad_accum: int = 16,
    max_steps: int = -1,
    merge_out: str | None = None,
    resume_adapter: str | None = None,
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for RTX 5070 QLoRA training (.venv-cuda).")

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb,
        device_map="auto",
        dtype=torch.bfloat16,
        use_kernels=False,
    )
    model = prepare_model_for_kbit_training(model)
    if resume_adapter:
        model = PeftModel.from_pretrained(model, resume_adapter, is_trainable=True)
    else:
        lora = LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora)

    ds = load_dataset("json", data_files=dataset_path, split="train")

    def format_chat(example: dict) -> dict[str, str]:
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    ds = ds.map(format_chat, remove_columns=[c for c in ds.column_names if c != "text"])

    cfg = SFTConfig(
        output_dir=output_dir,
        max_length=max_seq_len,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        num_train_epochs=epochs,
        max_steps=max_steps,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,
        bf16=True,
        optim="paged_adamw_8bit",
        logging_steps=10,
        save_steps=200,
        dataset_text_field="text",
        report_to="none",
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tokenizer)
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    if merge_out:
        del model, trainer
        torch.cuda.empty_cache()
        Path(merge_out).mkdir(parents=True, exist_ok=True)
        fp16_base = AutoModelForCausalLM.from_pretrained(
            base_model,
            dtype=torch.bfloat16,
            device_map="cpu",
            use_kernels=False,
        )
        merged = PeftModel.from_pretrained(fp16_base, output_dir).merge_and_unload()
        merged.save_pretrained(merge_out, safe_serialization=True)
        tokenizer.save_pretrained(merge_out)


def main() -> None:
    ap = argparse.ArgumentParser(description="RTX 5070 8GB QLoRA trainer for BHAASM v2")
    ap.add_argument("--base-model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--dataset", default="data/train_v2.jsonl")
    ap.add_argument("--output-dir", default="checkpoints/bhaasm-v2-lora")
    ap.add_argument("--merge-out", default="checkpoints/bhaasm-v2-merged")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--resume-adapter", default=None)
    args = ap.parse_args()
    train(
        base_model=args.base_model,
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        max_seq_len=args.max_seq_len,
        epochs=args.epochs,
        lr=args.lr,
        grad_accum=args.grad_accum,
        max_steps=args.max_steps,
        merge_out=args.merge_out,
        resume_adapter=args.resume_adapter,
    )


if __name__ == "__main__":
    main()
