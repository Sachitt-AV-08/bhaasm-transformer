from __future__ import annotations

import argparse
import json
from pathlib import Path

from bhaasm.data.orvima_forma_dataset import DIRECT_QA_CALIBRATION_PAIRS, ORVIMA_TOOL_PAIRS
from bhaasm.forma.bridge import FormaBridge


def _parametric_forma_candidates() -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []

    # 1. Flanges & bushings (pipe + add/cut)
    for od, bore, h, flange_od, fh in [
        (20, 10, 12, 28, 3),
        (40, 12, 8, 40, 8),
        (32, 16, 15, 44, 4),
        (24, 8, 10, 36, 3),
        (50, 20, 14, 64, 5),
        (18, 6, 9, 26, 2.5),
        (30, 12, 20, 42, 4),
        (44, 22, 12, 58, 4),
    ]:
        r_out, r_in, fr = od / 2, bore / 2, flange_od / 2
        if od == flange_od and h == fh:
            code = f'flange = pipe({r_out:g}, {r_in:g}, {h:g}) | mat("steel", color=(0.55, 0.68, 0.85), metallic=0.9, roughness=0.25)'
        else:
            z_off = -(h - fh) / 2
            code = f'flange = pipe({r_out:g}, {r_in:g}, {h:g}) | add(pipe({fr:g}, {r_in:g}, {fh:g}), at=(0, 0, {z_off:g})) | mat("steel", color=(0.55, 0.68, 0.85), metallic=0.9, roughness=0.25)'
        items.append((f"Create a {od}mm diameter flanged bushing, {h}mm tall, with a {bore}mm center bore and {flange_od}mm flange.", code))
        items.append((f"Design a {od}mm diameter flange, {h}mm thick, with a {bore}mm center hole in Forma-Pipe.", code))

    # 2. Mounting plates with center bore & 4 corner holes
    for w, d, t, bore, hole_d in [
        (40, 20, 4, 5, 3.2),
        (60, 40, 5, 10, 4.2),
        (80, 50, 6, 12, 5.2),
        (50, 50, 4, 8, 3.4),
        (100, 60, 8, 20, 6.4),
        (35, 35, 3, 6, 3.2),
        (70, 30, 5, 10, 4.2),
        (90, 45, 6, 14, 5.2),
    ]:
        hx, hy = round(w * 0.35, 2), round(d * 0.35, 2)
        hr = round(hole_d / 2, 2)
        br = round(bore / 2, 2)
        code = (
            f'plate = box({w}, {d}, {t}) | cut(cyl({br:g}, {t + 4})) '
            f'| cut(cyl({hr:g}, {t + 4}), at=[({-hx}, {-hy}, 0), ({-hx}, {hy}, 0), ({hx}, {-hy}, 0), ({hx}, {hy}, 0)]) '
            f'| mat("aluminum", color=(0.76, 0.78, 0.82), metallic=0.85, roughness=0.3)'
        )
        items.append((f"Create a {w}x{d}x{t}mm mounting plate with a {bore}mm center bore and four {hole_d}mm corner holes.", code))

    # 3. Beveled hollowed enclosures
    for w, d, h, wall, bev in [
        (60, 40, 18, 2, 2),
        (80, 50, 24, 2.5, 2),
        (100, 70, 30, 3, 3),
        (45, 35, 15, 1.8, 1.5),
        (120, 80, 35, 3, 4),
        (55, 55, 20, 2, 2),
    ]:
        code = (
            f'enclosure = box({w}, {d}, {h}) | bevel("vertical", {bev}) '
            f'| shell({wall}, open_top=True) '
            f'| mat("aluminum", color=(0.76, 0.78, 0.82), metallic=0.85, roughness=0.3)'
        )
        items.append((f"Model a beveled enclosure base {w}x{d}x{h}mm with {wall}mm wall thickness and {bev}mm corner bevel.", code))

    # 4. Spur gears
    for teeth, mod, h, bore in [
        (16, 1.5, 6, 4),
        (20, 2.0, 8, 5),
        (24, 2.0, 8, 6),
        (32, 1.5, 10, 8),
        (12, 2.5, 10, 5),
        (28, 1.25, 6, 6),
    ]:
        br = round(bore / 2, 2)
        code = f'spur = gear({teeth}, m={mod}, h={h}, bore={br:g}) | mat("brass", color=(0.82, 0.65, 0.25), metallic=0.9, roughness=0.22)'
        items.append((f"Create a {teeth}-tooth spur gear with {mod}mm module, {h}mm thickness, and {bore}mm center bore.", code))

    # 5. Parametric spacers, cones, spheres, tori
    for r, h in [(10, 20), (15, 30), (20, 8), (25, 10), (12, 40)]:
        code = f'spacer = cyl({r}, {h}) | bevel("all", 1) | mat("steel", color=(0.55, 0.68, 0.85), metallic=0.9, roughness=0.25)'
        items.append((f"Build a chamfered solid cylinder spacer radius {r}mm and height {h}mm.", code))

    for r1, r2, h in [(12, 4, 20), (18, 6, 25), (20, 10, 15), (15, 0, 24)]:
        code = f'nozzle = cone({r1}, {r2}, {h}) | mat("copper", color=(0.85, 0.50, 0.30), metallic=0.9, roughness=0.22)'
        items.append((f"Create a tapered cone with bottom radius {r1}mm, top radius {r2}mm, and height {h}mm.", code))

    for major, minor in [(20, 5), (30, 6), (15, 4), (25, 7)]:
        code = f'ring = torus({major}, {minor}) | mat("rubber", color=(0.15, 0.16, 0.18), metallic=0.05, roughness=0.8)'
        items.append((f"Model an O-ring torus with major radius {major}mm and tube radius {minor}mm.", code))

    return items


def build_v2_1_corpus(out_path: str = "data/train_v2_1.jsonl") -> dict[str, int]:
    bridge = FormaBridge()
    sys_forma = (
        "You are Bhaasm with Forma-Pipe CAD skill. "
        "Output ONLY valid Forma-Pipe DSL (unit mm). No prose or markdown."
    )
    sys_orvima = (
        "You are Bhaasm, the Orvima browser planner. "
        "Reply with a single JSON object {\"tool\": ..., \"args\": ...}."
    )
    sys_qa = "You are Bhaasm, a direct, concise technical AI assistant."

    rows: list[dict] = []
    forma_ok = 0
    forma_fail = 0

    for desc, code in _parametric_forma_candidates():
        res = bridge.eval_strict(code)
        if res.ok and res.watertight and res.non_manifold == 0:
            forma_ok += 1
            rows.append({
                "messages": [
                    {"role": "system", "content": sys_forma},
                    {"role": "user", "content": desc},
                    {"role": "assistant", "content": code},
                ]
            })
        else:
            forma_fail += 1

    for prompt, action in ORVIMA_TOOL_PAIRS:
        rows.append({
            "messages": [
                {"role": "system", "content": sys_orvima},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": json.dumps(action, ensure_ascii=False)},
            ]
        })

    for q, a in DIRECT_QA_CALIBRATION_PAIRS:
        rows.append({
            "messages": [
                {"role": "system", "content": sys_qa},
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ]
        })

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {"forma_ok": forma_ok, "forma_fail": forma_fail, "total": len(rows)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/train_v2_1.jsonl")
    args = parser.parse_args()
    stats = build_v2_1_corpus(args.out)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
