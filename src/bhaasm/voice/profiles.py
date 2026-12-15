"""Speaker identity and voice profile registry (Section 8)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class VoiceProfile:
    profile_id: str
    backend: str
    voice_ref: str
    language: str = "en"
    accent: str = "en-US/GB blend"
    default_rate: float = 1.05
    default_style: str = "conversational"
    supported_controls: frozenset[str] = frozenset(
        {"speed", "voice_embedding_blend", "lang_code", "streaming_chunks"}
    )
    components: tuple[tuple[str, float], ...] = ()
    warmth_db: float = 2.0
    presence_db: float = 1.5
    consent_status: str = "open_weight_kokoro_apache2"
    extra: dict[str, str] = field(default_factory=dict)


VOICE_PROFILES: dict[str, VoiceProfile] = {
    "orvima_core": VoiceProfile(
        profile_id="orvima_core",
        backend="kokoro_82m",
        voice_ref="blend:af_bella:0.45+af_heart:0.35+bf_emma:0.20",
        default_rate=1.06,
        components=(("af_bella", 0.45), ("af_heart", 0.35), ("bf_emma", 0.20)),
        warmth_db=2.0,
        presence_db=1.5,
    ),
    "orvima_atlas": VoiceProfile(
        profile_id="orvima_atlas",
        backend="kokoro_82m",
        voice_ref="blend:am_michael:0.50+bm_george:0.30+am_fenrir:0.20",
        default_rate=1.03,
        components=(("am_michael", 0.50), ("bm_george", 0.30), ("am_fenrir", 0.20)),
        warmth_db=3.0,
        presence_db=1.5,
    ),
    "orvima_nova": VoiceProfile(
        profile_id="orvima_nova",
        backend="kokoro_82m",
        voice_ref="blend:af_sky:0.55+bf_isabella:0.45",
        default_rate=1.08,
        components=(("af_sky", 0.55), ("bf_isabella", 0.45)),
        warmth_db=1.0,
        presence_db=2.0,
    ),
}
VOICE_PROFILES["default"] = VOICE_PROFILES["orvima_core"]


def get_voice_profile(profile_id: str) -> VoiceProfile:
    return VOICE_PROFILES.get(profile_id, VOICE_PROFILES["orvima_core"])
