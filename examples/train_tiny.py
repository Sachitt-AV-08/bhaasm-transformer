from pathlib import Path

from bhaasm.data.build_dataset import generate_security_records
from bhaasm.model.transformer import build_model
from bhaasm.training.loss import causal_lm_loss
from bhaasm.training.checkpoint import save_checkpoint

import torch


def main():
    print("BHAASM Transformer — Tiny training demo (10 steps)")
    print("=" * 50)

    device = torch.device("cpu")

    # Build tiny model
    model = build_model("tiny_test", vocab_size=64)
    model = model.to(device)
    model.train()

    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    # Create dummy dataset
    records = generate_security_records(target=20)
    dataset_path = Path("data/train_dataset.jsonl")
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    import json
    with open(dataset_path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    # Simple training loop
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    for step in range(10):
        input_ids = torch.randint(0, 63, (2, 32), device=device)
        targets = torch.randint(0, 63, (2, 32), device=device)

        logits = model(input_ids)
        loss = causal_lm_loss(logits, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (step + 1) % 2 == 0 or step == 0:
            print(f"  step={step + 1}/10 loss={loss.item():.4f}")

    cp_path = Path("checkpoints/tiny_demo.pt")
    save_checkpoint(
        cp_path,
        model=model,
        optimizer=optimizer,
        step=10,
        config={"model": model.config.__dict__, "tokenizer_path": "data/bpe_tokenizer.json"},
    )
    print(f"Checkpoint saved: {cp_path}")
    print("Done! Model trained for 10 steps.")


if __name__ == "__main__":
    main()
