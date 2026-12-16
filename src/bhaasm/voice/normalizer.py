"""Context-aware text normaliser and custom pronunciation dictionary (Section 3 & Phase 4)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from bhaasm.voice.speech_plan import PronunciationOverride


DEFAULT_PRONUNCIATION_DICT: dict[str, str] = {
    "AGNI": "Ug-nee",
    "VEDA": "Vay-dah",
    "VIJAY": "Vi-jay",
    "SPECTRA": "Speck-trah",
    "BHAASM": "[BHAASM](/bhˈʌsm/)",
    "Bhaasm": "[Bhaasm](/bhˈʌsm/)",
    "bhaasm": "[bhaasm](/bhˈʌsm/)",
    "NEBULA-FS": "Nebula F S",
    "TRISHUL": "Tri-shool",
    "KARNA": "Kar-nah",
    "ORVIMA": "Orrvimah",
    "Orvima": "Orrvimah",
    "orvima": "orrvimah",
    "RTX 5070": "R T X fifty seventy",
    "Qwen3-TTS": "Chwen three T T S",
    "2FA": "two factor",
    "API": "A P I",
    "GPU": "G P U",
    "CPU": "C P U",
    "TTS": "T T S",
    "HTTP": "H T T P",
    "HTTPS": "H T T P S",
    "JSON": "jay-son",
    "CLI": "C L I",
    "SDK": "S D K",
    "MCP": "M C P",
}

_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def int_to_words(n: int) -> str:
    """Convert non-negative integer (< 1_000_000_000) to natural English words."""
    if n < 0:
        return f"minus {int_to_words(-n)}"
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + (f" { _ONES[n % 10] }" if n % 10 else "")
    if n < 1000:
        rem = n % 100
        return f"{_ONES[n // 100]} hundred" + (f" {int_to_words(rem)}" if rem else "")
    if n < 1_000_000:
        rem = n % 1000
        return f"{int_to_words(n // 1000)} thousand" + (f" {int_to_words(rem)}" if rem else "")
    if n < 1_000_000_000:
        rem = n % 1_000_000
        return f"{int_to_words(n // 1_000_000)} million" + (f" {int_to_words(rem)}" if rem else "")
    return str(n)


def year_to_words(year: int) -> str:
    if 2000 <= year <= 2009:
        return f"two thousand {int_to_words(year - 2000)}" if year > 2000 else "two thousand"
    if 2010 <= year <= 2099:
        return f"twenty {int_to_words(year - 2000)}"
    if 1900 <= year <= 1999:
        return f"nineteen {int_to_words(year - 1900)}"
    return int_to_words(year)


@dataclass
class NormalisationResult:
    original: str
    normalized: str
    overrides_applied: list[PronunciationOverride]


class TextNormalizer:
    """Normalizes numbers, currencies, units, URLs, and CODA/Orvima technical vocabulary."""

    def __init__(self, extra_dict: dict[str, str] | None = None) -> None:
        self.pron_dict = dict(DEFAULT_PRONUNCIATION_DICT)
        if extra_dict:
            self.pron_dict.update(extra_dict)

    def normalize(
        self,
        text: str,
        *,
        overrides: list[PronunciationOverride] | None = None,
        strip_emoji: bool = True,
    ) -> NormalisationResult:
        s = text
        applied: list[PronunciationOverride] = []

        # Preserve code blocks as concise spoken cue without mangling surrounding prose
        s = re.sub(r"```[\s\S]*?```", " code snippet ", s)
        s = re.sub(r"`([^`]+)`", r"\1", s)

        # URLs & emails (strip trailing sentence punctuation before dot-expansion)
        s = re.sub(
            r"https?://([^\s/]+)[^\s]*",
            lambda m: f" {m.group(1).rstrip('.,!?;:)]').replace('.', ' dot ')} ",
            s,
        )
        s = re.sub(r"([\w.-]+)@([\w.-]+)", lambda m: f"{m.group(1)} at {m.group(2).replace('.', ' dot ')}", s)
        s = s.replace("127.0.0.1", "localhost")

        # Currency ($5,000 / ₹5,000)
        def _currency(m: re.Match[str]) -> str:
            sym, raw_num = m.group(1), m.group(2).replace(",", "")
            unit = "dollars" if sym == "$" else "rupees"
            if "." in raw_num:
                whole, frac = raw_num.split(".", 1)
                return f"{int_to_words(int(whole))} point {' '.join(int_to_words(int(d)) for d in frac)} {unit}"
            val = int(raw_num)
            if val == 1:
                unit = unit[:-1]
            return f"{int_to_words(val)} {unit}"

        s = re.sub(r"([$₹])\s*(\d[\d,]*(?:\.\d+)?)", _currency, s)

        # Units (kHz, GB, MB, ms, %)
        s = re.sub(r"\b(\d+(?:\.\d+)?)\s*kHz\b", r"\1 kilohertz", s, flags=re.IGNORECASE)
        s = re.sub(r"\b(\d+(?:\.\d+)?)\s*GB\b", r"\1 gigabytes", s)
        s = re.sub(r"\b(\d+(?:\.\d+)?)\s*MB\b", r"\1 megabytes", s)
        s = re.sub(r"\b(\d+(?:\.\d+)?)\s*ms\b", r"\1 milliseconds", s)
        s = re.sub(r"\b(\d+(?:\.\d+)?)\s*%", r"\1 percent", s)

        # Context-aware 4-digit year (e.g. "in 2026", "year 2026")
        s = re.sub(
            r"\b(in|since|until|by|year|from)\s+(19\d{2}|20\d{2})\b",
            lambda m: f"{m.group(1)} {year_to_words(int(m.group(2)))}",
            s,
            flags=re.IGNORECASE,
        )

        # Apply explicit per-utterance overrides first, then configured dictionary
        merged_dict = dict(self.pron_dict)
        for ov in overrides or []:
            merged_dict[ov.token] = ov.spoken

        for token in sorted(merged_dict.keys(), key=len, reverse=True):
            spoken = merged_dict[token]
            pattern = re.compile(rf"(?<![\w-]){re.escape(token)}(?![\w-])")
            if pattern.search(s):
                s = pattern.sub(lambda _m, rep=spoken: rep, s)
                applied.append(PronunciationOverride(token=token, spoken=spoken))

        if strip_emoji:
            s = re.sub(r"[\U00010000-\U0010ffff\u2600-\u27bf\ufe0f]", "", s)

        s = re.sub(r"[*_#>|\\]", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        return NormalisationResult(original=text, normalized=s, overrides_applied=applied)
