from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

random.seed(42)

SECURITY_RECORDS = [
    {"type": "encryption", "input": "Explain AES-GCM nonce reuse", "output": "Nonce reuse destroys confidentiality. The keystream is XOR-identical for both messages."},
    {"type": "encryption", "input": "Why is RSA-1024 deprecated?", "output": "RSA-1024 provides only 80-bit security, deprecated by NIST SP 800-131A since 2015."},
    {"type": "encryption", "input": "AES-ECB on structured data", "output": "AES-ECB encrypts each block independently, leaking structural patterns."},
    {"type": "pipeline", "input": "Run quality check on video input", "output": "quality_check_video() analyzes lighting, blur, motion, and audio quality."},
    {"type": "pipeline", "input": "Extract frames from video at adaptive rate", "output": "extract_frames() uses sharpness-based adaptive sampling."},
    {"type": "pipeline", "input": "Estimate depth for all frames", "output": "estimate_depth() runs Depth Anything V2 or MiDaS on each frame."},
    {"type": "chat", "input": "Hello, how are you?", "output": "I'm functioning optimally. Ready to process your request."},
    {"type": "chat", "input": "What can you do?", "output": "I can train language models, generate text, classify intents, and process datasets."},
    {"type": "system", "input": "List directory contents", "output": "Use os.listdir(path) or pathlib.Path(path).iterdir()."},
    {"type": "system", "input": "Create a new project structure", "output": "Standard: project/input/, project/output/meshes/, project/output/report/."},
]


def generate_security_records(target: int = 1000) -> list[dict]:
    records = list(SECURITY_RECORDS)
    while len(records) < target:
        template = random.choice(SECURITY_RECORDS)
        records.append({
            "type": template["type"],
            "input": f"{template['input']} (variant {len(records)})",
            "output": template["output"],
        })
    random.shuffle(records)
    return records[:target]


def validate_dataset(path: str) -> dict:
    types = {}
    total = 0
    errors = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            try:
                item = json.loads(line)
                total += 1
                t = item.get("type", "missing")
                types[t] = types.get(t, 0) + 1
                if not item.get("input"):
                    errors.append(f"Line {i}: missing input")
                if not item.get("output"):
                    errors.append(f"Line {i}: missing output")
            except json.JSONDecodeError as e:
                errors.append(f"Line {i}: JSON error: {e}")
    return {"total": total, "types": types, "errors": errors}


def main():
    parser = argparse.ArgumentParser(description="BHAASM dataset builder")
    parser.add_argument("--generate", action="store_true", help="Generate dataset")
    parser.add_argument("--validate", action="store_true", help="Validate existing dataset")
    parser.add_argument("--count", type=int, default=1000, help="Target record count")
    parser.add_argument("--output", default="data/train_dataset.jsonl")
    args = parser.parse_args()

    if args.validate:
        result = validate_dataset(args.output)
        print(f"Dataset: {result['total']} records, {len(result['errors'])} errors")
        for t, c in sorted(result['types'].items()):
            print(f"  {t}: {c}")
        return

    if args.generate:
        print(f"Generating {args.count} records...")
        records = generate_security_records(target=args.count)
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Wrote {len(records)} records to {out}")
        return

    print("Use --generate or --validate.")


if __name__ == "__main__":
    main()
