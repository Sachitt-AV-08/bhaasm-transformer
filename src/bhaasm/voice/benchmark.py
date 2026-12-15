"""Fixed 15-category GOAT TTS benchmark corpus & objective measurement suite (Section 15)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bhaasm.voice.engine import GoatTtsEngine


@dataclass(frozen=True)
class BenchmarkItem:
    item_id: str
    category: str
    text: str
    prior_context: str = ""


FIXED_CORPUS: tuple[BenchmarkItem, ...] = (
    BenchmarkItem("stmt_01", "simple_statement", "Orvima is running locally on your computer."),
    BenchmarkItem("yn_q_01", "yes_no_question", "Did the local server start cleanly?"),
    BenchmarkItem("wh_q_01", "wh_question", "How fast did the model stream the first token?"),
    BenchmarkItem("rhet_01", "rhetorical_question", "Wait, are you serious?"),
    BenchmarkItem("excl_01", "exclamation", "Awesome, the build succeeded on the first try!"),
    BenchmarkItem("list_01", "list", "You can control Chrome, Windows desktop, Android phone, and 3D CAD."),
    BenchmarkItem("paren_01", "parenthetical", "Your API key, which stays strictly on disk, never leaves localhost."),
    BenchmarkItem("long_01", "long_compound", "Once Orvima learns a multi-step routine in your browser, it verifies every button target before replaying the workflow in under a second at zero token cost."),
    BenchmarkItem("short_01", "short_turn", "All good.", prior_context="Is it safe to proceed?"),
    BenchmarkItem("contrast_01", "contrastive_stress", "I never said he stole the money."),
    BenchmarkItem("trans_01", "emotion_transition", "Don't worry, the error was caught before dispatch. Awesome, we are back online."),
    BenchmarkItem("names_01", "proper_names", "AGNI, VEDA, VIJAY, SPECTRA, BHAASM, NEBULA-FS, TRISHUL, and KARNA are online."),
    BenchmarkItem("tech_01", "technical_terms", "Running Qwen3-TTS and Kokoro on an RTX 5070 over 24 kHz audio."),
    BenchmarkItem("num_01", "numbers_currency", "In 2026, the server saved $5,000 and ₹5,000 with 0.95% latency drift."),
    BenchmarkItem("chunk_01", "chunk_boundary", "Dr. Vijay checked 127.0.0.1 at 800 ms, then verified NEBULA-FS."),
)


def run_benchmark(
    engine: GoatTtsEngine,
    out_dir: Path,
    *,
    speaker_profile: str = "orvima_core",
    limit: int | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    items = FIXED_CORPUS[:limit] if limit else FIXED_CORPUS
    rows: list[dict[str, Any]] = []
    for item in items:
        out_mp3 = out_dir / f"bench_{item.item_id}.mp3"
        res, tel = engine.synthesize_to_file(
            item.text,
            out_mp3,
            speaker_profile=speaker_profile,
            prior_context=item.prior_context,
        )
        rows.append({
            "id": item.item_id,
            "category": item.category,
            "intent": res["intent"],
            "emotion": res["emotion"],
            "first_audio_ms": tel.first_audio_ms,
            "total_ms": tel.total_ms,
            "duration_s": tel.duration_s,
            "rtf": tel.rtf,
            "peak_dbfs": tel.audio_stats.peak_dbfs,
            "rms_dbfs": tel.audio_stats.rms_dbfs,
            "clipped": tel.audio_stats.clipped_samples,
            "clicks": tel.audio_stats.boundary_clicks,
        })

    avg_rtf = round(sum(r["rtf"] for r in rows) / max(len(rows), 1), 3)
    avg_first_ms = round(sum(r["first_audio_ms"] for r in rows) / max(len(rows), 1), 1)
    total_clicks = sum(r["clicks"] for r in rows)
    return {
        "count": len(rows),
        "speaker_profile": speaker_profile,
        "avg_first_audio_ms": avg_first_ms,
        "avg_rtf": avg_rtf,
        "total_boundary_clicks": total_clicks,
        "items": rows,
    }
