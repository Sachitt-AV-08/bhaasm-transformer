"""GOAT TTS — CODA Expressive Conversational Speech Engine."""

from bhaasm.voice.adapter import KokoroBackendAdapter, TtsBackendAdapter
from bhaasm.voice.engine import GoatTtsEngine, SynthesisTelemetry
from bhaasm.voice.normalizer import TextNormalizer
from bhaasm.voice.profiles import VOICE_PROFILES, VoiceProfile, get_voice_profile
from bhaasm.voice.speech_plan import SpeechPlan, ValidationReport, validate_speech_plan

__all__ = [
    "GoatTtsEngine",
    "KokoroBackendAdapter",
    "SpeechPlan",
    "SynthesisTelemetry",
    "TextNormalizer",
    "TtsBackendAdapter",
    "VOICE_PROFILES",
    "ValidationReport",
    "VoiceProfile",
    "get_voice_profile",
    "validate_speech_plan",
]
