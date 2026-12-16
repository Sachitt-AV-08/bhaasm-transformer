"""Structured HTML + SVG flow-diagram study guide builder for PDF and Stage export."""

from __future__ import annotations

import html
import json
import re
from typing import Any


def parse_doc_json(raw: str, fallback_topic: str = "Topic Overview") -> dict[str, Any]:
    """Parse LLM JSON output safely, with a clean fallback if malformed."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip(), flags=re.I).strip()
    idx = cleaned.find("{")
    if idx != -1:
        try:
            data, _ = json.JSONDecoder().raw_decode(cleaned, idx)
            if isinstance(data, dict) and data.get("title"):
                return data
        except Exception:
            pass
    return {
        "title": fallback_topic.strip() or "Study Guide",
        "subtitle": "Structured visual flow & key concepts",
        "summary": "Overview generated from your voice request.",
        "flow_steps": [
            {"label": "1. Input", "detail": "User query or source data"},
            {"label": "2. Process", "detail": "Core retrieval or transformation"},
            {"label": "3. Context", "detail": "Assemble relevant knowledge"},
            {"label": "4. Output", "detail": "Synthesize grounded response"},
        ],
        "sections": [
            {
                "heading": "Key Concepts",
                "bullets": [
                    "Break the workflow into clear sequential stages.",
                    "Verify inputs and outputs at each step.",
                ],
            }
        ],
        "takeaway": "Use the flow diagram above to trace end-to-end data movement.",
    }


def _wrap_text(text: str, max_chars: int = 18, max_lines: int = 3) -> list[str]:
    words: list[str] = []
    for raw_w in (text or "").split():
        while len(raw_w) > max_chars:
            words.append(raw_w[: max_chars - 1] + "-")
            raw_w = raw_w[max_chars - 1 :]
        words.append(raw_w)
    lines: list[str] = []
    cur = ""
    for w in words:
        if len(cur) + len(w) + (1 if cur else 0) <= max_chars:
            cur = f"{cur} {w}".strip()
        else:
            if cur:
                lines.append(cur)
            cur = w
            if len(lines) >= max_lines:
                break
    if cur and len(lines) < max_lines:
        lines.append(cur)
    return lines or [""]


def build_study_doc_html(spec: dict[str, Any]) -> str:
    """Render a crisp, non-overlapping HTML5 + inline SVG flow diagram document."""
    title = html.escape(str(spec.get("title") or "Study Guide"))
    subtitle = html.escape(str(spec.get("subtitle") or "Visual Flow Diagram & Study Material"))
    summary = html.escape(str(spec.get("summary") or ""))
    takeaway = html.escape(str(spec.get("takeaway") or ""))

    raw_steps = spec.get("flow_steps")
    if not isinstance(raw_steps, list):
        raw_steps = []
    steps: list[dict[str, str]] = []
    for i, st in enumerate(raw_steps[:5], start=1):
        if isinstance(st, dict):
            steps.append(
                {
                    "label": str(st.get("label") or f"Step {i}")[:28],
                    "detail": str(st.get("detail") or "")[:72],
                }
            )
    if not steps:
        steps = [{"label": "Step 1", "detail": "Core workflow stage"}]

    # Layout non-overlapping SVG cards across 860px wide viewBox
    n = len(steps)
    vb_w = 860
    vb_h = 210
    gap = 24
    pad_x = 18
    card_w = int((vb_w - 2 * pad_x - gap * (n - 1)) / max(1, n))
    card_h = 136
    card_y = 36

    palette = [
        ("#1d4ed8", "#eff6ff", "#bfdbfe"),
        ("#0f766e", "#f0fdfa", "#99f6e4"),
        ("#4338ca", "#eef2ff", "#c7d2fe"),
        ("#0369a1", "#f0f9ff", "#bae6fd"),
        ("#6d28d9", "#f5f3ff", "#ddd6fe"),
    ]

    svg_parts: list[str] = [
        f'<svg viewBox="0 0 {vb_w} {vb_h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Flow diagram">',
        '<defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/></marker></defs>',
    ]

    for idx, st in enumerate(steps):
        x = pad_x + idx * (card_w + gap)
        accent, bg, border = palette[idx % len(palette)]
        cx = x + card_w / 2
        svg_parts.append(
            f'<rect x="{x}" y="{card_y}" width="{card_w}" height="{card_h}" rx="12" '
            f'fill="{bg}" stroke="{border}" stroke-width="1.5"/>'
        )
        svg_parts.append(
            f'<rect x="{x}" y="{card_y}" width="{card_w}" height="6" rx="3" fill="{accent}"/>'
        )
        svg_parts.append(
            f'<circle cx="{x + 20}" cy="{card_y + 26}" r="11" fill="{accent}"/>'
            f'<text x="{x + 20}" y="{card_y + 30}" font-family="Segoe UI,Arial,sans-serif" font-size="11" '
            f'font-weight="700" fill="#ffffff" text-anchor="middle">{idx + 1}</text>'
        )
        label_lines = _wrap_text(st["label"], max_chars=max(12, card_w // 10), max_lines=2)
        for li, line in enumerate(label_lines):
            svg_parts.append(
                f'<text x="{cx}" y="{card_y + 54 + li * 16}" font-family="Segoe UI,Arial,sans-serif" '
                f'font-size="13" font-weight="700" fill="#0f172a" text-anchor="middle">{html.escape(line)}</text>'
            )
        detail_lines = _wrap_text(st["detail"], max_chars=max(14, card_w // 8), max_lines=3)
        for di, dline in enumerate(detail_lines):
            svg_parts.append(
                f'<text x="{cx}" y="{card_y + 90 + di * 14}" font-family="Segoe UI,Arial,sans-serif" '
                f'font-size="11" fill="#475569" text-anchor="middle">{html.escape(dline)}</text>'
            )

        if idx < n - 1:
            ax1 = x + card_w + 3
            ax2 = x + card_w + gap - 4
            ay = card_y + card_h / 2
            svg_parts.append(
                f'<line x1="{ax1}" y1="{ay}" x2="{ax2}" y2="{ay}" stroke="#64748b" '
                f'stroke-width="2" marker-end="url(#arrow)"/>'
            )

    svg_parts.append("</svg>")
    svg_html = "\n".join(svg_parts)

    sections_html_parts: list[str] = []
    raw_sections = spec.get("sections")
    if not isinstance(raw_sections, list):
        raw_sections = []
    for sec in raw_sections[:5]:
        if not isinstance(sec, dict):
            continue
        heading = html.escape(str(sec.get("heading") or "Details"))
        bullets = sec.get("bullets")
        if isinstance(bullets, str):
            bullets = [bullets]
        elif not isinstance(bullets, list):
            bullets = []
        li_html = "".join(f"<li>{html.escape(str(b))}</li>" for b in bullets[:6] if str(b).strip())
        sections_html_parts.append(
            f'<div class="card"><h3>{heading}</h3><ul>{li_html}</ul></div>'
        )
    sections_html = "\n".join(sections_html_parts)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title}</title>
  <style>
    @page {{ size: A4; margin: 14mm; }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 28px;
      font-family: "Segoe UI", Inter, system-ui, -apple-system, Arial, sans-serif;
      color: #0f172a;
      background: #ffffff;
      line-height: 1.55;
    }}
    .wrap {{ max-width: 860px; margin: 0 auto; }}
    .hero {{
      border: 1px solid #dbeafe;
      background: linear-gradient(135deg, #eff6ff 0%, #f8fafc 100%);
      border-radius: 16px;
      padding: 22px 26px;
      margin-bottom: 20px;
    }}
    .badge {{
      display: inline-block;
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: #1d4ed8;
      background: #dbeafe;
      padding: 4px 10px;
      border-radius: 999px;
      margin-bottom: 8px;
    }}
    h1 {{ margin: 0 0 6px; font-size: 26px; line-height: 1.2; color: #0f172a; }}
    .sub {{ margin: 0; font-size: 14px; color: #475569; }}
    .summary {{ margin: 12px 0 0; font-size: 14px; color: #1e293b; }}
    .diagram-box {{
      border: 1px solid #e2e8f0;
      border-radius: 14px;
      padding: 14px 14px 10px;
      background: #ffffff;
      margin-bottom: 20px;
    }}
    .diagram-title {{
      font-size: 12px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: #475569;
      margin: 0 0 6px 6px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 14px;
      margin-bottom: 18px;
    }}
    .card {{
      border: 1px solid #e2e8f0;
      border-radius: 12px;
      padding: 16px 18px;
      background: #f8fafc;
      break-inside: avoid;
    }}
    .card h3 {{ margin: 0 0 8px; font-size: 15px; color: #1e3a8a; }}
    .card ul {{ margin: 0; padding-left: 18px; font-size: 13.5px; color: #334155; }}
    .card li {{ margin-bottom: 5px; }}
    .takeaway {{
      border-left: 4px solid #2563eb;
      background: #eff6ff;
      padding: 12px 16px;
      border-radius: 0 10px 10px 0;
      font-size: 13.5px;
      color: #1e293b;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hero">
      <div class="badge">Orvima Study Guide &amp; Flow Diagram</div>
      <h1>{title}</h1>
      <p class="sub">{subtitle}</p>
      {f'<p class="summary">{summary}</p>' if summary else ''}
    </div>

    <div class="diagram-box">
      <div class="diagram-title">Architecture &amp; Process Flow</div>
      {svg_html}
    </div>

    <div class="grid">
      {sections_html}
    </div>

    {f'<div class="takeaway"><strong>Key Takeaway:</strong> {takeaway}</div>' if takeaway else ''}
  </div>
</body>
</html>"""
