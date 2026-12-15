"""Prosody and safe phrase-boundary chunk planner (Phase 3 & Section 11.2)."""

from __future__ import annotations

import re

from bhaasm.voice.speech_plan import (
    BoundaryType,
    DeliverySpec,
    EmotionSpec,
    PauseIntent,
    PhraseUnit,
    RateIntent,
)

_RATE_MAP: dict[RateIntent, float] = {
    RateIntent.SLOW: 0.88,
    RateIntent.SLIGHTLY_SLOW: 0.95,
    RateIntent.NORMAL: 1.04,
    RateIntent.SLIGHTLY_FAST: 1.10,
    RateIntent.FAST: 1.18,
}

# Protect abbreviations, decimals, and acronyms from mid-token splitting
_SENTENCE_SPLIT_RE = re.compile(r"(?<!\bMr)(?<!\bMs)(?<!\bDr)(?<!\bSt)(?<!\d)(?<=[.!?])\s+")


def plan_phrases_and_pauses(
    normalized_text: str,
    delivery: DeliverySpec,
    emotion: EmotionSpec,
) -> tuple[list[PhraseUnit], list[PauseIntent]]:
    """Split normalized text at safe syntactic/prosodic boundaries without clipping terms."""
    base_rate = _RATE_MAP.get(delivery.rate_intent, 1.04)
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(normalized_text) if s.strip()]
    if not sentences:
        sentences = [normalized_text.strip() or "Orvima is ready."]

    phrases: list[PhraseUnit] = []
    pauses: list[PauseIntent] = []

    for s_idx, sent in enumerate(sentences):
        # Split long sentences on clause boundaries (comma / semicolon / em-dash) only when > 12 words
        if len(sent.split()) > 12 and ("," in sent or ";" in sent or "—" in sent):
            parts = [p.strip() for p in re.split(r"(?<=[,;—])\s+", sent) if p.strip()]
        else:
            parts = [sent]

        for p_idx, part in enumerate(parts):
            is_last_part = p_idx == len(parts) - 1
            is_last_sent = s_idx == len(sentences) - 1

            if is_last_part and is_last_sent:
                btype = BoundaryType.UTTERANCE_END
                pause_ms = 0
            elif is_last_part:
                btype = BoundaryType.SHORT
                pause_ms = 180
            else:
                btype = BoundaryType.CLAUSE
                pause_ms = 95

            phrases.append(
                PhraseUnit(
                    text=part,
                    boundary_after=btype,
                    pause_ms=pause_ms,
                    rate_multiplier=base_rate,
                    emotion=emotion.primary,
                )
            )
            if pause_ms > 0:
                pauses.append(
                    PauseIntent(
                        after_phrase_index=len(phrases) - 1,
                        kind=btype,
                        duration_ms=pause_ms,
                    )
                )

    return phrases, pauses
