import threading
import unittest
from pathlib import Path

import numpy as np

from bhaasm.voice.adapter import AudioChunk, ChatterboxBackendAdapter, KokoroBackendAdapter, TtsBackendAdapter
from bhaasm.voice.benchmark import FIXED_CORPUS
from bhaasm.voice.discourse import classify_utterance_intent, detect_emotion_and_delivery
from bhaasm.voice.engine import GoatTtsEngine
from bhaasm.voice.normalizer import TextNormalizer
from bhaasm.voice.postprocess import concat_with_fade, measure_audio
from bhaasm.voice.prosody import plan_phrases_and_pauses
from bhaasm.voice.speech_plan import (
    EmotionLabel,
    EmotionSpec,
    EmphasisSpan,
    SpeechPlan,
    UtteranceIntent,
    validate_speech_plan,
)


class _MockAdapter(TtsBackendAdapter):
    def __init__(self) -> None:
        self.voice = "orvima_core"
        self.lang = "en"

    def load_model(self) -> None:
        pass

    def unload_model(self) -> None:
        pass

    def get_capabilities(self) -> dict:
        return {
            "backend": "mock",
            "repo_id": "mock-v1",
            "supported_controls": ["speed", "voice_embedding_blend", "lang_code", "streaming_chunks"],
            "unsupported_controls": ["native_f0_contour"],
        }

    def set_voice(self, profile_id: str) -> None:
        self.voice = profile_id

    def set_language(self, language: str) -> None:
        self.lang = language

    def generate(self, text: str, *, speed: float = 1.05) -> tuple[np.ndarray, int]:
        t = np.linspace(0, 0.25, 6000, dtype=np.float32)
        return (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), 24000

    def generate_stream(self, phrases, *, cancel_event=None):
        for idx, (txt, spd, pause_ms) in enumerate(phrases):
            if cancel_event is not None and cancel_event.is_set():
                return
            pcm, sr = self.generate(txt, speed=spd)
            yield AudioChunk(samples=pcm, sample_rate=sr, phrase_index=idx, is_final=(idx == len(phrases) - 1))

    def cancel(self, cancel_event: threading.Event) -> None:
        cancel_event.set()


class TestGoatTts(unittest.TestCase):
    def test_normalizer_coda_and_context_rules(self) -> None:
        norm = TextNormalizer()
        res = norm.normalize("In 2026, RTX 5070 and Qwen3-TTS saved $5,000 for BHAASM and NEBULA-FS.")
        self.assertIn("twenty twenty six", res.normalized)
        self.assertIn("R T X fifty seventy", res.normalized)
        self.assertIn("Chwen three T T S", res.normalized)
        self.assertIn("five thousand dollars", res.normalized)
        self.assertIn("Nebula F S", res.normalized)

    def test_discourse_and_neutral_fallback(self) -> None:
        intent = classify_utterance_intent("Wait, are you serious?")
        self.assertEqual(intent, UtteranceIntent.QUESTION)
        emo, deliv, _ = detect_emotion_and_delivery("Wait, are you serious?", intent)
        self.assertEqual(emo.primary, EmotionLabel.SURPRISED)
        self.assertEqual(deliv.pitch_contour.value, "rising_final")

        # Ambiguous exclamation should stay neutral
        emo2, _, _ = detect_emotion_and_delivery("Open the file!", UtteranceIntent.EXCLAMATION)
        self.assertEqual(emo2.primary, EmotionLabel.NEUTRAL)

    def test_speech_plan_validation_clamps_and_fallbacks(self) -> None:
        plan = SpeechPlan(
            utterance_id="u1",
            text="Hi",
            normalized_text="Hi",
            speaker_profile="nonexistent_voice",
            emotion=EmotionSpec(primary=EmotionLabel.EXCITED, intensity=5.0, confidence=0.1),
            emphasis=[EmphasisSpan(text_span="Hi", strength=2.0, start_char=-1, end_char=99)],
        )
        rep = validate_speech_plan(plan, available_profiles=frozenset({"orvima_core"}))
        self.assertEqual(rep.plan.speaker_profile, "orvima_core")
        self.assertEqual(rep.plan.emotion.primary, EmotionLabel.NEUTRAL)
        self.assertEqual(rep.plan.emphasis[0].strength, 1.0)
        self.assertIsNone(rep.plan.emphasis[0].start_char)
        self.assertIn("native_f0_contour", rep.unsupported_controls)

    def test_kokoro_capability_audit_is_honest(self) -> None:
        caps = KokoroBackendAdapter().get_capabilities()
        self.assertIn("speed", caps["supported_controls"])
        self.assertIn("native_f0_contour", caps["unsupported_controls"])
        self.assertIn("zero_shot_cloning", caps["unsupported_controls"])

        cb_caps = ChatterboxBackendAdapter().get_capabilities()
        self.assertEqual(cb_caps["backend"], "chatterbox_turbo")
        self.assertIn("paralinguistic_tags", cb_caps["supported_controls"])
        self.assertIn("zero_shot_cloning", cb_caps["supported_controls"])
        self.assertIn("native_emotion_conditioning", cb_caps["unsupported_controls"])

    def test_chunk_continuity_and_cancellation(self) -> None:
        engine = GoatTtsEngine(adapter=_MockAdapter())
        rep, stream = engine.synthesize_stream("First sentence here. Second sentence here.")
        self.assertGreaterEqual(len(rep.plan.phrases), 2)
        first = next(stream)
        self.assertTrue(engine.cancel(rep.plan.utterance_id))
        remaining = list(stream)
        self.assertEqual(remaining, [])

        merged = concat_with_fade([first.samples, first.samples], 24000)
        stats = measure_audio(merged, 24000)
        self.assertEqual(stats.clipped_samples, 0)
        self.assertEqual(stats.boundary_clicks, 0)

    def test_fixed_corpus_has_all_15_categories(self) -> None:
        self.assertEqual(len(FIXED_CORPUS), 15)

    def test_stt_engine_capabilities_and_pcm16_decode(self) -> None:
        from types import SimpleNamespace
        from bhaasm.voice.stt import WhisperSttEngine

        stt = WhisperSttEngine(model_size="base.en", device="cpu", compute_type="int8")
        caps = stt.get_capabilities()
        self.assertEqual(caps["backend"], "faster_whisper")
        self.assertEqual(caps["model_size"], "base.en")
        self.assertIn("webm", caps["supported_formats"])
        self.assertIn("pcm16", caps["supported_formats"])

        # Empty bytes should short-circuit without loading model
        empty_res = stt.transcribe_bytes(b"", filename="clip.pcm16")
        self.assertEqual(empty_res.text, "")

        # Mock model for PCM16 decoding test
        stt._model = SimpleNamespace(
            transcribe=lambda arr, **kw: (
                [SimpleNamespace(start=0.0, end=0.5, text=" Hello Orvima ")],
                SimpleNamespace(language="en", language_probability=0.99, duration=0.5),
            )
        )
        stt._active_device = "cpu"
        pcm16 = (np.zeros(800, dtype=np.int16)).tobytes()
        res = stt.transcribe_bytes(pcm16, filename="mic.pcm16")
        self.assertEqual(res.text, "Hello Orvima")
        self.assertEqual(res.language, "en")
        self.assertEqual(len(res.segments), 1)

    def test_normalizer_orvima_pronunciation(self) -> None:
        norm = TextNormalizer()
        res = norm.normalize("Hey, this is Orvima!")
        self.assertIn("Orrvimah", res.normalized)

    def test_normalizer_url_email_emoji_and_backslash(self) -> None:
        norm = TextNormalizer()
        res = norm.normalize("Visit https://orvima.in/chat. Email hi@orvima.in ✨\\test")
        self.assertIn("orrvimah dot in", res.normalized)
        self.assertIn("hi at orrvimah dot in", res.normalized)
        self.assertNotIn("✨", res.normalized)
        self.assertNotIn("\\", res.normalized)

    def test_doc_builder_json_and_html_safety(self) -> None:
        from bhaasm.voice.doc_builder import build_study_doc_html, parse_doc_json

        raw = '```json\n{"title":"RAG <Flow>","flow_steps":[{"label":"Step1","detail":"Superlongunbrokenword123456"}],"sections":[{"heading":"S1","bullets":"single"}]}\n``` extra {ignored}'
        spec = parse_doc_json(raw)
        self.assertEqual(spec["title"], "RAG <Flow>")
        html_out = build_study_doc_html(spec)
        self.assertIn("RAG &lt;Flow&gt;", html_out)
        self.assertIn("<li>single</li>", html_out)

        fb = parse_doc_json("not json at all", fallback_topic="Fallback Topic")
        self.assertEqual(fb["title"], "Fallback Topic")

    def test_stt_odd_pcm16_and_auto_language(self) -> None:
        from types import SimpleNamespace
        from bhaasm.voice.stt import WhisperSttEngine

        seen_langs = []
        stt = WhisperSttEngine(model_size="base.en", device="cpu", compute_type="int8")
        stt._model = SimpleNamespace(
            transcribe=lambda arr, **kw: (
                seen_langs.append(kw.get("language")) or [],
                SimpleNamespace(language="en", language_probability=1.0, duration=0.0),
            )
        )
        stt._active_device = "cpu"
        # 1-byte PCM16 returns empty without crashing
        self.assertEqual(stt.transcribe_bytes(b"\x01", filename="mic.pcm16").text, "")
        # 5-byte odd PCM16 trims trailing byte and normalizes language='auto' -> None
        stt.transcribe_bytes(b"\x00\x00\x00\x00\xff", filename="mic.pcm16", language="auto")
        self.assertEqual(seen_langs[-1], None)

    def test_chatterbox_empty_text_returns_empty_pcm(self) -> None:
        adapter = ChatterboxBackendAdapter()
        adapter._model = object()
        pcm, sr = adapter.generate("   ")
        self.assertEqual(len(pcm), 0)
        self.assertEqual(sr, 24000)


if __name__ == "__main__":
    unittest.main()
