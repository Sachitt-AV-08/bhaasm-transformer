"""Backend abstraction & Kokoro-82M capability adapter (Section 10.4 & Phase 5)."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from bhaasm.voice.profiles import VoiceProfile, get_voice_profile


@dataclass
class AudioChunk:
    samples: np.ndarray
    sample_rate: int
    phrase_index: int
    is_final: bool = False


class TtsBackendAdapter(ABC):
    """Common interface for replaceable acoustic TTS backends (Section 10.4)."""

    @abstractmethod
    def load_model(self) -> None: ...

    @abstractmethod
    def unload_model(self) -> None: ...

    @abstractmethod
    def get_capabilities(self) -> dict[str, Any]: ...

    @abstractmethod
    def set_voice(self, profile_id: str) -> None: ...

    @abstractmethod
    def set_language(self, language: str) -> None: ...

    @abstractmethod
    def generate(self, text: str, *, speed: float = 1.05) -> tuple[np.ndarray, int]: ...

    @abstractmethod
    def generate_stream(
        self,
        phrases: list[tuple[str, float, int]],
        *,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[AudioChunk]: ...

    @abstractmethod
    def cancel(self, cancel_event: threading.Event) -> None: ...


class KokoroBackendAdapter(TtsBackendAdapter):
    """Kokoro-82M backend with explicit capability reporting and tensor blending."""

    SAMPLE_RATE = 24000
    SUPPORTED_CONTROLS = frozenset({"speed", "voice_embedding_blend", "lang_code", "streaming_chunks"})
    UNSUPPORTED_CONTROLS = (
        "native_f0_contour",
        "native_emotion_conditioning",
        "zero_shot_cloning",
        "breathiness_control",
    )

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = cache_dir or (Path.home() / ".bhaasm" / "voices")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._pipeline: Any = None
        self._voice_cache: dict[str, Any] = {}
        self._profile: VoiceProfile = get_voice_profile("orvima_core")
        self._language: str = "en"
        self._loaded_lang_code: str | None = None
        self._device: str = "cpu"
        self._lock = threading.Lock()

    def load_model(self) -> None:
        lang_code = "b" if self._language.startswith("en-GB") else "a"
        if self._pipeline is not None and self._loaded_lang_code == lang_code:
            return
        with self._lock:
            if self._pipeline is not None and self._loaded_lang_code == lang_code:
                return
            import torch
            from kokoro import KPipeline

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._pipeline = KPipeline(lang_code=lang_code, repo_id="hexgrad/Kokoro-82M", device=self._device)
            self._loaded_lang_code = lang_code

    def unload_model(self) -> None:
        self._pipeline = None
        self._voice_cache.clear()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def get_capabilities(self) -> dict[str, Any]:
        return {
            "backend": "kokoro_82m",
            "repo_id": "hexgrad/Kokoro-82M",
            "license": "Apache-2.0",
            "sample_rate": self.SAMPLE_RATE,
            "loaded": self._pipeline is not None,
            "device": self._device,
            "supported_controls": sorted(self.SUPPORTED_CONTROLS),
            "unsupported_controls": list(self.UNSUPPORTED_CONTROLS),
            "active_profile": self._profile.profile_id,
        }

    def set_voice(self, profile_id: str) -> None:
        self._profile = get_voice_profile(profile_id)
        voices_dir = Path.home() / ".bhaasm" / "voices"
        candidate = voices_dir / f"{self._profile.profile_id}_ref.wav"
        default_ref = voices_dir / "orvima_ref.wav"
        if candidate.exists():
            self._reference_wav = candidate
        elif default_ref.exists():
            self._reference_wav = default_ref

    def set_language(self, language: str) -> None:
        self._language = language or "en"

    def _get_voice_tensor(self) -> Any:
        pid = self._profile.profile_id
        if pid in self._voice_cache:
            return self._voice_cache[pid]

        import torch

        pt_path = self.cache_dir / f"{pid}.pt"
        if pt_path.exists():
            try:
                tensor = torch.load(pt_path, map_location="cpu", weights_only=True)
                self._voice_cache[pid] = tensor
                return tensor
            except Exception:
                pt_path.unlink(missing_ok=True)

        if not self._profile.components:
            raise ValueError(f"VoiceProfile {pid!r} has no components")

        self.load_model()
        blended = None
        total_w = sum(w for _, w in self._profile.components) or 1.0
        for voice_id, weight in self._profile.components:
            v_tensor = self._pipeline.load_voice(voice_id).float()
            scaled = v_tensor * (weight / total_w)
            blended = scaled if blended is None else (blended + scaled)

        if blended is None:
            raise ValueError(f"Failed to blend voice components for {pid!r}")
        tmp_pt = self.cache_dir / f".{pid}.{os.getpid()}.pt.tmp"
        torch.save(blended, tmp_pt)
        os.replace(tmp_pt, pt_path)
        self._voice_cache[pid] = blended
        return blended

    def generate(self, text: str, *, speed: float = 1.05) -> tuple[np.ndarray, int]:
        self.load_model()
        voice_tensor = self._get_voice_tensor()
        parts: list[np.ndarray] = []
        for _gs, _ps, audio in self._pipeline(text, voice=voice_tensor, speed=speed):
            if audio is not None and len(audio) > 0:
                arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio, dtype=np.float32)
                parts.append(arr.astype(np.float32))
        if not parts:
            return np.zeros(0, dtype=np.float32), self.SAMPLE_RATE
        return np.concatenate(parts), self.SAMPLE_RATE

    def generate_stream(
        self,
        phrases: list[tuple[str, float, int]],
        *,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[AudioChunk]:
        self.load_model()
        voice_tensor = self._get_voice_tensor()
        total = len(phrases)
        for idx, (phrase_text, speed, pause_ms) in enumerate(phrases):
            if cancel_event is not None and cancel_event.is_set():
                return
            parts: list[np.ndarray] = []
            for _gs, _ps, audio in self._pipeline(phrase_text, voice=voice_tensor, speed=speed):
                if cancel_event is not None and cancel_event.is_set():
                    return
                if audio is not None and len(audio) > 0:
                    arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio, dtype=np.float32)
                    parts.append(arr.astype(np.float32))
            if parts:
                pcm = np.concatenate(parts)
                if pause_ms > 0:
                    silence = np.zeros(int(self.SAMPLE_RATE * (pause_ms / 1000.0)), dtype=np.float32)
                    pcm = np.concatenate([pcm, silence])
                yield AudioChunk(
                    samples=pcm,
                    sample_rate=self.SAMPLE_RATE,
                    phrase_index=idx,
                    is_final=(idx == total - 1),
                )

    def cancel(self, cancel_event: threading.Event) -> None:
        cancel_event.set()


class ChatterboxBackendAdapter(TtsBackendAdapter):
    """Tier-1 GPU conversational TTS backend using Chatterbox-Turbo + warm reference voice."""

    SAMPLE_RATE = 24000
    SUPPORTED_CONTROLS = frozenset(
        {"paralinguistic_tags", "voice_embedding_blend", "streaming_chunks", "zero_shot_cloning"}
    )
    UNSUPPORTED_CONTROLS = ("native_f0_contour", "native_emotion_conditioning", "speed")

    def __init__(self, reference_wav: Path | None = None) -> None:
        self._model: Any = None
        self._device: str = "cuda"
        self._profile: VoiceProfile = get_voice_profile("orvima_core")
        self._language: str = "en"
        self._reference_wav = reference_wav or (Path.home() / ".bhaasm" / "voices" / "orvima_ref.wav")
        self._prepared_ref: str | None = None
        self._lock = threading.Lock()

    def load_model(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            import numpy as np
            import torch
            from chatterbox.tts_turbo import ChatterboxTurboTTS

            def _to_f32_numpy(x: Any) -> np.ndarray:
                if torch.is_tensor(x):
                    return x.detach().cpu().numpy().astype(np.float32)
                return np.asarray(x, dtype=np.float32)

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model = ChatterboxTurboTTS.from_pretrained(device=self._device)
            tok = getattr(getattr(self._model, "s3gen", None), "tokenizer", None)
            if tok is not None and not getattr(tok, "_float32_patched", False):
                orig_log_mel = tok.log_mel_spectrogram

                def _log_mel_f32(audio: Any, *args: Any, **kwargs: Any) -> Any:
                    audio = audio.float() if torch.is_tensor(audio) else torch.as_tensor(audio, dtype=torch.float32)
                    return orig_log_mel(audio, *args, **kwargs)

                tok.log_mel_spectrogram = _log_mel_f32
                tok._float32_patched = True

            if hasattr(self._model, "norm_loudness") and not getattr(self._model, "_norm_f32_patched", False):
                orig_norm = self._model.norm_loudness

                def _norm_f32(wav: Any, sr: int, *args: Any, **kwargs: Any) -> Any:
                    return _to_f32_numpy(orig_norm(wav, sr, *args, **kwargs))

                self._model.norm_loudness = _norm_f32
                self._model._norm_f32_patched = True

            ve = getattr(self._model, "ve", None)
            if ve is not None and hasattr(ve, "embeds_from_wavs") and not getattr(ve, "_float32_patched", False):
                orig_embeds = ve.embeds_from_wavs

                def _embeds_f32(wavs: Any, *args: Any, **kwargs: Any) -> Any:
                    wavs_f32 = [_to_f32_numpy(w) for w in wavs]
                    return orig_embeds(wavs_f32, *args, **kwargs)

                ve.embeds_from_wavs = _embeds_f32
                ve._float32_patched = True

            if self._reference_wav and self._reference_wav.exists():
                ref_str = str(self._reference_wav)
                self._model.prepare_conditionals(ref_str)
                self._prepared_ref = ref_str

    def unload_model(self) -> None:
        self._model = None
        self._prepared_ref = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def get_capabilities(self) -> dict[str, Any]:
        return {
            "backend": "chatterbox_turbo",
            "repo_id": "ResembleAI/chatterbox-turbo",
            "license": "MIT",
            "sample_rate": int(getattr(self._model, "sr", self.SAMPLE_RATE)),
            "loaded": self._model is not None,
            "device": self._device,
            "supported_controls": sorted(self.SUPPORTED_CONTROLS),
            "unsupported_controls": list(self.UNSUPPORTED_CONTROLS),
            "active_profile": self._profile.profile_id,
        }

    def set_voice(self, profile_id: str) -> None:
        self._profile = get_voice_profile(profile_id)
        voices_dir = Path.home() / ".bhaasm" / "voices"
        candidate = voices_dir / f"{self._profile.profile_id}_ref.wav"
        default_ref = voices_dir / "orvima_ref.wav"
        if candidate.exists():
            self._reference_wav = candidate
        elif default_ref.exists():
            self._reference_wav = default_ref

    def set_language(self, language: str) -> None:
        self._language = language or "en"

    def generate(
        self,
        text: str,
        *,
        speed: float = 1.05,
        exaggeration: float = 0.35,
    ) -> tuple[np.ndarray, int]:
        self.load_model()
        # Strip Kokoro Misaki IPA syntax [word](/ipa/) so Chatterbox never reads slashes/IPA literally
        clean_text = re.sub(r"\[([^\]]+)\]\(/([^/]+)/\)", r"\1", text)
        clean_text = re.sub(r"\bbhaasm\b", "bhusm", clean_text, flags=re.IGNORECASE).strip()
        if not clean_text:
            return np.zeros(0, dtype=np.float32), int(getattr(self._model, "sr", self.SAMPLE_RATE))

        ref = str(self._reference_wav) if self._reference_wav and self._reference_wav.exists() else None
        if ref is None and self._prepared_ref is None:
            raise FileNotFoundError(f"Chatterbox reference WAV not found: {self._reference_wav}")
        prompt_path = ref if (ref and ref != self._prepared_ref) else None
        wav_t = self._model.generate(
            clean_text,
            audio_prompt_path=prompt_path,
            temperature=0.72,
            top_p=0.92,
            repetition_penalty=1.15,
        )
        if prompt_path is not None:
            self._prepared_ref = prompt_path
        arr = wav_t.detach().cpu().numpy().reshape(-1).astype(np.float32)
        sr = int(getattr(self._model, "sr", self.SAMPLE_RATE))
        return arr, sr

    def generate_stream(
        self,
        phrases: list[tuple[str, float, int]],
        *,
        cancel_event: threading.Event | None = None,
        exaggeration: float = 0.35,
    ) -> Iterator[AudioChunk]:
        self.load_model()
        total = len(phrases)
        for idx, (phrase_text, speed, pause_ms) in enumerate(phrases):
            if cancel_event is not None and cancel_event.is_set():
                return
            pcm, sr = self.generate(phrase_text, speed=speed, exaggeration=exaggeration)
            if len(pcm) > 0:
                if pause_ms > 0:
                    silence = np.zeros(int(sr * (pause_ms / 1000.0)), dtype=np.float32)
                    pcm = np.concatenate([pcm, silence])
                yield AudioChunk(
                    samples=pcm,
                    sample_rate=sr,
                    phrase_index=idx,
                    is_final=(idx == total - 1),
                )

    def cancel(self, cancel_event: threading.Event) -> None:
        cancel_event.set()


def select_best_adapter(prefer: str = "auto") -> TtsBackendAdapter:
    """Route Tier 1 (Chatterbox-Turbo GPU) vs Tier 2 (Kokoro-82M CPU/Edge) by device capability."""
    pref = (prefer or "auto").strip().lower()
    if pref == "kokoro":
        return KokoroBackendAdapter()
    if pref == "chatterbox":
        return ChatterboxBackendAdapter()

    try:
        import importlib.util
        import torch

        ref_wav = Path.home() / ".bhaasm" / "voices" / "orvima_ref.wav"
        if (
            torch.cuda.is_available()
            and importlib.util.find_spec("chatterbox") is not None
            and ref_wav.exists()
        ):
            free_b, _total_b = torch.cuda.mem_get_info()
            if free_b >= 2_500_000_000:
                return ChatterboxBackendAdapter()
    except Exception:
        pass
    return KokoroBackendAdapter()
