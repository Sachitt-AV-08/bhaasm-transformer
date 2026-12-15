"""Linguistic, discourse, and emotion-intent director (Phase 2)."""

from __future__ import annotations

import re

from bhaasm.voice.speech_plan import (
    DeliverySpec,
    DeliveryStyle,
    EmotionLabel,
    EmotionSpec,
    EmphasisSpan,
    EnergyIntent,
    PitchContour,
    RateIntent,
    UtteranceIntent,
)

_WH_WORDS = ("who", "what", "when", "where", "why", "how", "which")
_YES_NO_STARTERS = ("is", "are", "am", "was", "were", "do", "does", "did", "can", "could", "will", "would", "should", "have", "has")


def classify_utterance_intent(text: str) -> UtteranceIntent:
    """Classify sentence/utterance intent using syntax + punctuation cues."""
    s = text.strip()
    low = s.lower()
    words = re.findall(r"[a-z']+", low)

    if not words:
        return UtteranceIntent.FRAGMENT

    if s.endswith("?"):
        if words[0] in _WH_WORDS:
            return UtteranceIntent.WH_QUESTION
        if words[0] in _YES_NO_STARTERS:
            return UtteranceIntent.YES_NO_QUESTION
        return UtteranceIntent.QUESTION

    if re.search(r"\b(wait|actually|i mean|sorry|rather)\b", low) and ("—" in s or "--" in s or "," in s):
        return UtteranceIntent.SELF_CORRECTION

    if "\n-" in s or "\n1." in s or s.count(",") >= 3:
        return UtteranceIntent.LIST

    if len(words) <= 3 and not s.endswith("!"):
        return UtteranceIntent.FRAGMENT

    if s.endswith("!"):
        return UtteranceIntent.EXCLAMATION

    if words[0] in ("please", "open", "run", "stop", "check", "show", "set", "start", "build"):
        return UtteranceIntent.COMMAND if words[0] != "please" else UtteranceIntent.REQUEST

    return UtteranceIntent.STATEMENT


def detect_emotion_and_delivery(
    text: str,
    intent: UtteranceIntent,
    *,
    prior_context: str = "",
) -> tuple[EmotionSpec, DeliverySpec, list[EmphasisSpan]]:
    """Infer emotion + delivery style with strict neutral fallback when ambiguous."""
    low = text.lower()
    words = re.findall(r"[a-z']+", low)

    emotion = EmotionSpec(primary=EmotionLabel.NEUTRAL, intensity=0.0, confidence=0.9)
    style = DeliveryStyle.CONVERSATIONAL
    rate = RateIntent.NORMAL
    contour = PitchContour.SENTENCE_COMPLETION
    energy = EnergyIntent.MODERATE

    if intent in (UtteranceIntent.YES_NO_QUESTION, UtteranceIntent.QUESTION):
        contour = PitchContour.RISING_FINAL
        style = DeliveryStyle.QUESTION
        if re.search(r"\b(really|serious|wait|what)\b", low):
            emotion = EmotionSpec(EmotionLabel.SURPRISED, EmotionLabel.CURIOUS, intensity=0.6, confidence=0.78)
        else:
            emotion = EmotionSpec(EmotionLabel.CURIOUS, intensity=0.35, confidence=0.65)
    elif intent == UtteranceIntent.WH_QUESTION:
        contour = PitchContour.FALLING
        style = DeliveryStyle.QUESTION
        emotion = EmotionSpec(EmotionLabel.CURIOUS, intensity=0.35, confidence=0.65)
    elif intent == UtteranceIntent.LIST:
        style = DeliveryStyle.LIST
        contour = PitchContour.CONTINUATION
    elif intent == UtteranceIntent.SELF_CORRECTION:
        contour = PitchContour.CORRECTION
        rate = RateIntent.SLIGHTLY_SLOW
    elif len(words) <= 4:
        style = DeliveryStyle.SHORT_ACKNOWLEDGEMENT
    elif len(words) >= 40:
        style = DeliveryStyle.LONG_EXPLANATION

    # Lexical emotion cues (never hallucinate from '!' or '?' alone)
    if re.search(r"\b(don't worry|all good|safe|you're covered|no problem)\b", low):
        emotion = EmotionSpec(EmotionLabel.REASSURING, EmotionLabel.CALM, intensity=0.55, confidence=0.8)
        style = DeliveryStyle.REASSURANCE
        energy = EnergyIntent.SOFT
    elif re.search(r"\b(awesome|great news|worked|succeeded|nailed it)\b", low):
        emotion = EmotionSpec(EmotionLabel.ENTHUSIASTIC, EmotionLabel.HAPPY, intensity=0.55, confidence=0.75)
        energy = EnergyIntent.ENERGETIC
    elif re.search(r"\b(failed|error|broken|sorry|unfortunately|warning)\b", low):
        emotion = EmotionSpec(EmotionLabel.CONCERNED, EmotionLabel.SERIOUS, intensity=0.5, confidence=0.75)
        rate = RateIntent.SLIGHTLY_SLOW

    # Contrastive / focus emphasis spans (never over-emphasise every sentence)
    emphasis: list[EmphasisSpan] = []
    for m in re.finditer(r"\b(never|always|only|zero|not|must|exactly|first)\b", text, flags=re.IGNORECASE):
        emphasis.append(
            EmphasisSpan(
                text_span=m.group(0),
                strength=0.65,
                kind="contrastive",
                start_char=m.start(),
                end_char=m.end(),
            )
        )
        if len(emphasis) >= 2:
            break

    # If prior context was a question, treat short reply as direct answer
    if prior_context.strip().endswith("?") and len(words) <= 18:
        style = DeliveryStyle.DIRECT_ANSWER

    delivery = DeliverySpec(
        style=style,
        rate_intent=rate,
        pitch_contour=contour,
        energy_intent=energy,
    )
    return emotion, delivery, emphasis
