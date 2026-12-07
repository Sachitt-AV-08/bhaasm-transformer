from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

DEFAULT_SYSTEM = (
    "You are BHAASM, a fast, precise local AI engineering and automation assistant. "
    "Answer directly, concisely, and accurately using structured JSON or Forma-Pipe when asked."
)

SLOP_PHRASES = (
    "comprehensive coda-pipeline-aware response",
    "mitigation strategies and optimization recommendations",
)


def _is_low_signal(text: str, domain: str) -> bool:
    if domain == "templated":
        return True
    low = text.lower()
    if any(phrase in low for phrase in SLOP_PHRASES):
        return True
    if len(text.strip()) < 12:
        return True
    return False


def normalize_record(row: dict) -> dict | None:
    if "messages" in row and isinstance(row["messages"], list):
        msgs = row["messages"]
        if len(msgs) >= 2:
            return {"messages": msgs, "task": row.get("task", row.get("type", "chat"))}
        return None

    inp = str(row.get("instruction") or row.get("input") or row.get("prompt") or "").strip()
    out = str(row.get("output") or row.get("response") or row.get("completion") or "").strip()
    domain = str(row.get("domain") or "")
    if not inp or not out:
        return None
    if _is_low_signal(out, domain) or _is_low_signal(inp, domain):
        return None

    sys_msg = str(row.get("system") or DEFAULT_SYSTEM).strip()
    return {
        "task": row.get("task") or row.get("type") or domain or "general",
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": inp},
            {"role": "assistant", "content": out},
        ],
    }


def pack_corpora(
    sources: list[Path],
    out_path: Path,
    *,
    max_per_source: int = 25000,
) -> dict[str, int]:
    seen: set[str] = set()
    kept = 0
    dropped_slop = 0
    dropped_dup = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as fout:
        for src in sources:
            if not src.exists():
                continue
            src_kept = 0
            with src.open("r", encoding="utf-8", errors="ignore") as fin:
                for line in fin:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    norm = normalize_record(row)
                    if norm is None:
                        dropped_slop += 1
                        continue
                    user_txt = norm["messages"][-2]["content"]
                    asst_txt = norm["messages"][-1]["content"]
                    sig = hashlib.sha256(f"{user_txt}\n{asst_txt}".encode("utf-8")).hexdigest()
                    if sig in seen:
                        dropped_dup += 1
                        continue
                    seen.add(sig)
                    fout.write(json.dumps(norm, ensure_ascii=False) + "\n")
                    kept += 1
                    src_kept += 1
                    if src_kept >= max_per_source:
                        break
    return {"kept": kept, "dropped_slop": dropped_slop, "dropped_dup": dropped_dup}


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter, deduplicate, and pack Karna+Orvima+Forma into train_v2.jsonl")
    parser.add_argument("--karna-dir", default=r"C:\Users\sachi\karna\neural_core\data")
    parser.add_argument("--orvima-dataset", default="data/orvima_forma_dataset.jsonl")
    parser.add_argument("--out", default="data/train_v2.jsonl")
    parser.add_argument("--max-per-source", type=int, default=25000)
    args = parser.parse_args()

    karna_dir = Path(args.karna_dir)
    sources = [Path(args.orvima_dataset)]
    for name in (
        "karna_v2_dataset.jsonl",
        "curated_dataset.jsonl",
        "clean_training_data.jsonl",
        "prompt_engineer_dataset.jsonl",
        "coda_project_dataset.jsonl",
        "debate_logs.jsonl",
        "bhaasm_intent_dataset.jsonl",
        "karna_8hr_training.jsonl",
        "coda_large_dataset.jsonl",
    ):
        sources.append(karna_dir / name)

    stats = pack_corpora(sources, Path(args.out), max_per_source=args.max_per_source)
    print(json.dumps({"out": args.out, **stats}, indent=2))


if __name__ == "__main__":
    main()
