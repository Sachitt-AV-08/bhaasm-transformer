"""GOAT TTS Orchestrator — streaming, cancellation, validation & telemetry (Phases 6 & 9)."""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bhaasm.voice.adapter import AudioChunk, ChatterboxBackendAdapter, KokoroBackendAdapter, TtsBackendAdapter, select_best_adapter
from bhaasm.voice.discourse import classify_utterance_intent, detect_emotion_and_delivery
from bhaasm.voice.normalizer import TextNormalizer
from bhaasm.voice.postprocess import AudioStats, concat_with_fade, finish_audio_to_mp3, measure_audio
from bhaasm.voice.profiles import VOICE_PROFILES, get_voice_profile
from bhaasm.voice.prosody import plan_phrases_and_pauses
from bhaasm.voice.speech_plan import (
    PronunciationOverride,
    SpeechPlan,
    StreamingMeta,
    ValidationReport,
    validate_speech_plan,
)


@dataclass
class SynthesisTelemetry:
    utterance_id: str
    model_version: str
    voice_profile: str
    plan_ms: float
    first_audio_ms: float
    total_ms: float
    duration_s: float
    rtf: float
    applied_controls: dict[str, Any]
    unsupported_controls: list[str]
    warnings: list[str]
    audio_stats: AudioStats
    cancelled: bool = False


class GoatTtsEngine:
    """Modular, measurable, expressive, streaming TTS engine."""

    def __init__(
        self,
        adapter: TtsBackendAdapter | None = None,
        normalizer: TextNormalizer | None = None,
        prefer_backend: str = "auto",
    ) -> None:
        self.adapter = adapter or select_best_adapter(prefer=prefer_backend)
        self.normalizer = normalizer or TextNormalizer()
        self._active_cancels: dict[str, threading.Event] = {}
        self._lock = threading.Lock()

    def build_plan(
        self,
        text: str,
        *,
        speaker_profile: str = "orvima_core",
        language: str = "en",
        prior_context: str = "",
        overrides: list[PronunciationOverride] | None = None,
        utterance_id: str | None = None,
    ) -> ValidationReport:
        uid = utterance_id or f"utt-{uuid.uuid4().hex[:8]}"
        norm = self.normalizer.normalize(text, overrides=overrides)
        intent = classify_utterance_intent(text)
        emotion, delivery, emphasis = detect_emotion_and_delivery(text, intent, prior_context=prior_context)
        phrases, pauses = plan_phrases_and_pauses(norm.normalized, delivery, emotion)

        plan = SpeechPlan(
            utterance_id=uid,
            text=text,
            normalized_text=norm.normalized,
            language=language,
            speaker_profile=speaker_profile,
            intent=intent,
            emotion=emotion,
            delivery=delivery,
            emphasis=emphasis,
            phrases=phrases,
            pronunciation_overrides=norm.overrides_applied,
            pause_intents=pauses,
            streaming=StreamingMeta(),
        )
        caps = self.adapter.get_capabilities()
        supported = frozenset(caps.get("supported_controls") or [])
        return validate_speech_plan(
            plan,
            supported_controls=supported,
            available_profiles=frozenset(VOICE_PROFILES.keys()),
        )

    def cancel(self, utterance_id: str) -> bool:
        with self._lock:
            ev = self._active_cancels.get(utterance_id)
        if ev is not None:
            self.adapter.cancel(ev)
            return True
        return False

    def synthesize_stream(
        self,
        text: str,
        *,
        speaker_profile: str = "orvima_core",
        language: str = "en",
        prior_context: str = "",
        utterance_id: str | None = None,
    ) -> tuple[ValidationReport, Iterator[AudioChunk]]:
        report = self.build_plan(
            text,
            speaker_profile=speaker_profile,
            language=language,
            prior_context=prior_context,
            utterance_id=utterance_id,
        )
        plan = report.plan
        self.adapter.set_voice(plan.speaker_profile)
        self.adapter.set_language(plan.language)

        cancel_ev = threading.Event()
        with self._lock:
            self._active_cancels[plan.utterance_id] = cancel_ev

        phrase_tuples = [(p.text, p.rate_multiplier, p.pause_ms) for p in plan.phrases]

        def _gen() -> Iterator[AudioChunk]:
            try:
                try:
                    yield from self.adapter.generate_stream(phrase_tuples, cancel_event=cancel_ev)
                except Exception as exc:
                    from bhaasm.voice.adapter import ChatterboxBackendAdapter

                    if isinstance(self.adapter, ChatterboxBackendAdapter):
                        self.adapter.unload_model()
                        fb = KokoroBackendAdapter()
                        fb.set_voice(plan.speaker_profile)
                        fb.set_language(plan.language)
                        self.adapter = fb
                        yield from fb.generate_stream(phrase_tuples, cancel_event=cancel_ev)
                    else:
                        raise exc
            finally:
                with self._lock:
                    self._active_cancels.pop(plan.utterance_id, None)

        return report, _gen()

    def synthesize_to_file(
        self,
        text: str,
        out_mp3: Path,
        *,
        speaker_profile: str = "orvima_core",
        language: str = "en",
        prior_context: str = "",
        bypass_dsp: bool = False,
    ) -> tuple[dict[str, Any], SynthesisTelemetry]:
        t0 = time.monotonic()
        report, chunk_iter = self.synthesize_stream(
            text,
            speaker_profile=speaker_profile,
            language=language,
            prior_context=prior_context,
        )
        plan_ms = (time.monotonic() - t0) * 1000.0

        chunks: list[np.ndarray] = []
        first_audio_ms = 0.0
        sample_rate = 24000
        for chunk in chunk_iter:
            if first_audio_ms == 0.0:
                first_audio_ms = (time.monotonic() - t0) * 1000.0
            sample_rate = chunk.sample_rate
            chunks.append(chunk.samples)

        combined = concat_with_fade(chunks, sample_rate)
        profile = get_voice_profile(report.plan.speaker_profile)
        stats = finish_audio_to_mp3(
            combined,
            sample_rate,
            out_mp3,
            warmth_db=profile.warmth_db,
            presence_db=profile.presence_db,
            bypass=bypass_dsp,
        )
        total_ms = (time.monotonic() - t0) * 1000.0
        rtf = round((total_ms / 1000.0) / max(stats.duration_s, 0.001), 3)
        caps = self.adapter.get_capabilities()

        telemetry = SynthesisTelemetry(
            utterance_id=report.plan.utterance_id,
            model_version=str(caps.get("repo_id") or caps.get("backend")),
            voice_profile=profile.profile_id,
            plan_ms=round(plan_ms, 2),
            first_audio_ms=round(first_audio_ms or total_ms, 2),
            total_ms=round(total_ms, 2),
            duration_s=stats.duration_s,
            rtf=rtf,
            applied_controls=report.applied_controls,
            unsupported_controls=report.unsupported_controls,
            warnings=report.warnings,
            audio_stats=stats,
        )
        result = {
            "ok": out_mp3.exists(),
            "kind": "voice",
            "mode": "goat_tts_kokoro",
            "executed_on": "local_host",
            "file": str(out_mp3),
            "voice": profile.profile_id,
            "intent": report.plan.intent.value,
            "emotion": report.plan.emotion.primary.value,
            "delivery_style": report.plan.delivery.style.value,
            "first_audio_ms": telemetry.first_audio_ms,
            "rtf": telemetry.rtf,
            "duration_s": telemetry.duration_s,
            "unsupported_controls": telemetry.unsupported_controls,
            "sample_rate": sample_rate,
        }
        return result, telemetry
