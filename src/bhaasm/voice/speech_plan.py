"""Speech-Plan Intermediate Representation (IR) and validation contract (Phase 1)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


SCHEMA_VERSION = "1.0"


class UtteranceIntent(str, Enum):
    STATEMENT = "statement"
    YES_NO_QUESTION = "yes_no_question"
    WH_QUESTION = "wh_question"
    RHETORICAL_QUESTION = "rhetorical_question"
    QUESTION = "question"
    EXCLAMATION = "exclamation"
    COMMAND = "command"
    REQUEST = "request"
    SUGGESTION = "suggestion"
    FRAGMENT = "fragment"
    LIST = "list"
    SELF_CORRECTION = "self_correction"
    PARENTHETICAL = "parenthetical"


class EmotionLabel(str, Enum):
    NEUTRAL = "neutral"
    HAPPY = "happy"
    EXCITED = "excited"
    CURIOUS = "curious"
    INTERESTED = "interested"
    SURPRISED = "surprised"
    CONFUSED = "confused"
    UNCERTAIN = "uncertain"
    FRUSTRATED = "frustrated"
    ANGRY = "angry"
    SAD = "sad"
    DISAPPOINTED = "disappointed"
    REASSURING = "reassuring"
    EMPATHETIC = "empathetic"
    SERIOUS = "serious"
    CONFIDENT = "confident"
    PLAYFUL = "playful"
    SARCASTIC = "sarcastic"
    CALM = "calm"
    REFLECTIVE = "reflective"
    CONCERNED = "concerned"
    ENTHUSIASTIC = "enthusiastic"
    PERSUASIVE = "persuasive"
    AUTHORITATIVE = "authoritative"


class DeliveryStyle(str, Enum):
    CONVERSATIONAL = "conversational"
    SHORT_ACKNOWLEDGEMENT = "short_acknowledgement"
    DIRECT_ANSWER = "direct_answer"
    LONG_EXPLANATION = "long_explanation"
    LIST = "list"
    STEP_BY_STEP = "step_by_step"
    QUESTION = "question"
    REASSURANCE = "reassurance"
    SENSITIVE = "sensitive"
    TECHNICAL = "technical"


class RateIntent(str, Enum):
    SLOW = "slow"
    SLIGHTLY_SLOW = "slightly_slow"
    NORMAL = "normal"
    SLIGHTLY_FAST = "slightly_fast"
    FAST = "fast"


class PitchContour(str, Enum):
    RISING = "rising"
    FALLING = "falling"
    RISE_FALL = "rise_fall"
    FALL_RISE = "fall_rise"
    CONTINUATION = "continuation"
    RISING_FINAL = "rising_final"
    UNCERTAINTY = "uncertainty"
    CORRECTION = "correction"
    CONTRASTIVE_FOCUS = "contrastive_focus"
    SENTENCE_COMPLETION = "sentence_completion"


class EnergyIntent(str, Enum):
    SOFT = "soft"
    MODERATE = "moderate"
    ASSERTIVE = "assertive"
    ENERGETIC = "energetic"


class BoundaryType(str, Enum):
    MICRO_PAUSE = "micro_pause"
    SHORT = "short"
    CLAUSE = "clause"
    LIST_ITEM = "list_item"
    THINKING = "thinking"
    DRAMATIC = "dramatic"
    UTTERANCE_END = "utterance_end"


class StreamPriority(str, Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"


@dataclass
class EmotionSpec:
    primary: EmotionLabel = EmotionLabel.NEUTRAL
    secondary: EmotionLabel | None = None
    intensity: float = 0.0
    confidence: float = 1.0


@dataclass
class DeliverySpec:
    style: DeliveryStyle = DeliveryStyle.CONVERSATIONAL
    rate_intent: RateIntent = RateIntent.NORMAL
    pitch_contour: PitchContour = PitchContour.SENTENCE_COMPLETION
    energy_intent: EnergyIntent = EnergyIntent.MODERATE


@dataclass
class EmphasisSpan:
    text_span: str
    strength: float = 0.5
    kind: str = "focus"
    start_char: int | None = None
    end_char: int | None = None


@dataclass
class PhraseUnit:
    text: str
    boundary_after: BoundaryType = BoundaryType.UTTERANCE_END
    pause_ms: int = 0
    rate_multiplier: float = 1.0
    emotion: EmotionLabel = EmotionLabel.NEUTRAL


@dataclass
class PauseIntent:
    after_phrase_index: int
    kind: BoundaryType
    duration_ms: int


@dataclass
class PronunciationOverride:
    token: str
    spoken: str
    phonemes: str | None = None


@dataclass
class StreamingMeta:
    priority: StreamPriority = StreamPriority.NORMAL
    allow_incremental_generation: bool = True


@dataclass
class SpeechPlan:
    utterance_id: str
    text: str
    normalized_text: str
    language: str = "en"
    speaker_profile: str = "orvima_core"
    intent: UtteranceIntent = UtteranceIntent.STATEMENT
    emotion: EmotionSpec = field(default_factory=EmotionSpec)
    delivery: DeliverySpec = field(default_factory=DeliverySpec)
    emphasis: list[EmphasisSpan] = field(default_factory=list)
    phrases: list[PhraseUnit] = field(default_factory=list)
    pronunciation_overrides: list[PronunciationOverride] = field(default_factory=list)
    pause_intents: list[PauseIntent] = field(default_factory=list)
    streaming: StreamingMeta = field(default_factory=StreamingMeta)
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationReport:
    valid: bool
    warnings: list[str]
    requested_controls: dict[str, Any]
    applied_controls: dict[str, Any]
    unsupported_controls: list[str]
    plan: SpeechPlan


def validate_speech_plan(
    plan: SpeechPlan,
    *,
    supported_controls: set[str] | frozenset[str] = frozenset({"speed", "voice_embedding_blend", "lang_code", "streaming_chunks"}),
    available_profiles: set[str] | frozenset[str] | None = None,
    low_confidence_threshold: float = 0.35,
) -> ValidationReport:
    """Validate and clamp a SpeechPlan, falling back to neutral on low confidence."""
    warnings: list[str] = []

    if available_profiles and plan.speaker_profile not in available_profiles:
        warnings.append(f"unknown speaker_profile '{plan.speaker_profile}', falling back to 'orvima_core'")
        plan.speaker_profile = "orvima_core"

    plan.emotion.intensity = max(0.0, min(1.0, float(plan.emotion.intensity)))
    plan.emotion.confidence = max(0.0, min(1.0, float(plan.emotion.confidence)))

    if plan.emotion.confidence < low_confidence_threshold and plan.emotion.primary != EmotionLabel.NEUTRAL:
        warnings.append(
            f"low emotion confidence ({plan.emotion.confidence:.2f} < {low_confidence_threshold}); falling back to neutral"
        )
        plan.emotion.primary = EmotionLabel.NEUTRAL
        plan.emotion.secondary = None
        plan.emotion.intensity = 0.0

    for em in plan.emphasis:
        em.strength = max(0.0, min(1.0, float(em.strength)))
        if em.start_char is not None and em.end_char is not None:
            if em.start_char < 0 or em.end_char > len(plan.normalized_text) or em.start_char >= em.end_char:
                warnings.append(f"invalid emphasis offset ({em.start_char}, {em.end_char}) cleared")
                em.start_char = None
                em.end_char = None

    for ph in plan.phrases:
        ph.pause_ms = max(0, min(1500, int(ph.pause_ms)))
        ph.rate_multiplier = max(0.6, min(1.6, float(ph.rate_multiplier)))

    requested: dict[str, Any] = {
        "speed": plan.delivery.rate_intent.value,
        "voice_embedding_blend": plan.speaker_profile,
        "lang_code": plan.language,
        "streaming_chunks": plan.streaming.allow_incremental_generation,
        "native_f0_contour": plan.delivery.pitch_contour.value,
        "native_emotion_conditioning": plan.emotion.primary.value if plan.emotion.primary != EmotionLabel.NEUTRAL else None,
        "energy_intent": plan.delivery.energy_intent.value,
    }
    applied: dict[str, Any] = {}
    unsupported: list[str] = []
    for k, val in requested.items():
        if val is None:
            continue
        if k in supported_controls:
            applied[k] = val
        else:
            unsupported.append(k)

    return ValidationReport(
        valid=True,
        warnings=warnings,
        requested_controls=requested,
        applied_controls=applied,
        unsupported_controls=unsupported,
        plan=plan,
    )
