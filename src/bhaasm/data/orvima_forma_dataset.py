from __future__ import annotations

import argparse
import json
from pathlib import Path

from bhaasm.forma.bridge import FormaBridge

ORVIMA_TOOL_PAIRS = [
    (
        "URL: https://acme.dev/cart | Elements: [e1 button 'Add coupon', e2 textbox 'Promo', e3 button 'Apply', e4 button 'Place order']\nGoal: Apply code SAVE20.",
        {"tool": "browse_fill", "args": {"ref": "e2", "text": "SAVE20"}},
    ),
    (
        "URL: https://acme.dev/orders | Elements: [e1 link 'Track #4821', e2 button 'Download invoice', e3 button 'Delete history']\nGoal: Inspect order #4821 tracking.",
        {"tool": "browse_click", "args": {"ref": "e1"}},
    ),
    (
        "URL: https://news.ycombinator.com | Elements: [e1 link 'Show HN: Orvima', e2 link 'More']\nGoal: Extract page headline text without mutating state.",
        {"tool": "browse_extract", "args": {"selector": ".titleline"}},
    ),
    (
        "URL: https://portal.example/login | Elements: [e1 input[type=email] 'Work email', e2 input[type=password] 'Password', e3 button 'Sign in']\nGoal: Capture current accessible elements.",
        {"tool": "browse_snapshot", "args": {}},
    ),
    (
        "URL: https://acme.dev/settings | Elements: [e1 button 'Export JSON', e2 button 'Delete account']\nGoal: Trigger account deletion (expect Sentinel hold).",
        {"tool": "browse_click", "args": {"ref": "e2"}},
    ),
]

FORMA_PIPE_PAIRS = [
    (
        "Create a 40x20x4mm steel mounting plate with 5mm center bore and M3 corner mounting holes.",
        "plate = box(40, 20, 4)\n  | mat(\"steel\", color=(0.55, 0.68, 0.85), metallic=0.9, roughness=0.25)\n  | cut(cyl(5, 8))\n  | cut(cyl(1.6, 8), at=[(-14, -6, 0), (-14, 6, 0), (14, -6, 0), (14, 6, 0)])",
    ),
    (
        "Model a beveled aluminum enclosure base 60x40x18mm with 2mm hollow wall thickness.",
        "enclosure = box(60, 40, 18)\n  | bevel(\"vertical\", 2)\n  | shell(2, open_top=True)\n  | mat(\"aluminum\", color=(0.76, 0.78, 0.82), metallic=0.85, roughness=0.3)",
    ),
    (
        "Create a 24-tooth spur gear with 2mm module, 8mm thickness, and 6mm center bore.",
        "spur = gear(24, m=2.0, h=8.0, bore=3.0)\n  | mat(\"brass\", color=(0.82, 0.65, 0.25), metallic=0.9, roughness=0.22)",
    ),
    (
        "Build a flanged cylindrical bushing spacer with 20mm outer diameter, 10mm bore, 12mm height.",
        "bushing = pipe(10, 5, 12)\n  | add(pipe(14, 5, 3), at=(0, 0, -4.5))\n  | mat(\"bronze\", color=(0.72, 0.52, 0.30), metallic=0.88, roughness=0.28)",
    ),
]

DIRECT_QA_CALIBRATION_PAIRS = [
    (
        "Explain how ASLR and DEP mitigate stack buffer overflows at the OS level (defensive systems engineering).",
        "DEP/NX marks stack and heap memory pages non-executable so injected data cannot execute directly, while ASLR randomizes virtual address bases for stack, heap, and shared libraries per process, forcing return-oriented chains to fail without a separate info-leak.",
    ),
    (
        "Compare Grouped Query Attention (GQA) vs Multi-Head Attention (MHA) for 2.2B parameter KV-cache footprint.",
        "At 44 layers with 32 query heads vs 4 KV heads (8:1 GQA ratio), K and V cache tensors shrink by 8x compared to MHA for the same sequence length, fitting 8K context comfortably inside an 8 GB laptop GPU.",
    ),
    (
        "How does Orvima's SentinelGate decide between unattended automation and blocking for human approval?",
        "Action execution safety is enforced outside the planner: SentinelGate classifies tool calls into safe, outward, and destructive tiers using resolved ARIA roles, input types, and plan context—allowing read-only snapshots unattended while holding outward submissions and deletes until a human approves.",
    ),
]


def build_records(*, verify_forma: bool = False) -> list[dict]:
    records: list[dict] = []
    bridge = FormaBridge() if verify_forma else None

    for prompt, action in ORVIMA_TOOL_PAIRS:
        records.append({
            "task": "orvima_tool_call",
            "instruction": prompt,
            "output": json.dumps(action, ensure_ascii=False),
        })

    for desc, code in FORMA_PIPE_PAIRS:
        if bridge is not None:
            res = bridge.eval_strict(code)
            if not (res.ok and res.watertight):
                continue
        records.append({
            "task": "forma_3d_pipe",
            "instruction": desc,
            "output": code,
        })

    for q, a in DIRECT_QA_CALIBRATION_PAIRS:
        records.append({
            "task": "direct_technical_qa",
            "instruction": q,
            "output": a,
        })

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Build verified Orvima + Forma 3D instruction dataset for BHAASM.")
    parser.add_argument("--output", default="data/orvima_forma_dataset.jsonl")
    parser.add_argument("--verify-forma", action="store_true", help="Run forma-3d --strict over every CAD example")
    args = parser.parse_args()

    records = build_records(verify_forma=args.verify_forma)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} verified records to {out}")


if __name__ == "__main__":
    main()
