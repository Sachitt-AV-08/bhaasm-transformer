"""Local Speech-to-Text (STT) engine powered by faster-whisper with VAD and GPU/CPU fallback."""

from __future__ import annotations

import os
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_STT_PROMPT = "Orvima, Bhaasm, Kokoro, Chatterbox, Ollama, Android."


@dataclass
class SttResult:
    """Structured result from a speech-to-text transcription."""

    text: str
    language: str = "en"
    language_probability: float = 1.0
    duration_s: float = 0.0
    latency_ms: float = 0.0
    device: str = "cpu"
    model_size: str = "base.en"
    segments: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": True,
            "text": self.text,
            "language": self.language,
            "language_probability": round(self.language_probability, 4),
            "duration_s": round(self.duration_s, 3),
            "latency_ms": round(self.latency_ms, 1),
            "device": self.device,
            "model_size": self.model_size,
            "segments": self.segments,
        }


class WhisperSttEngine:
    """Capability-aware faster-whisper STT engine with CUDA -> CPU int8 fallback."""

    def __init__(
        self,
        model_size: str | None = None,
        *,
        device: str = "auto",
        compute_type: str = "auto",
        initial_prompt: str = DEFAULT_STT_PROMPT,
    ) -> None:
        self.model_size = model_size or os.getenv("BHAASM_STT_MODEL", "base.en")
        self._requested_device = device
        self._requested_compute = compute_type
        self.initial_prompt = initial_prompt
        self._model: Any = None
        self._active_device: str = "unloaded"
        self._active_compute: str = "unloaded"
        self._lock = threading.Lock()

    def _resolve_device_candidates(self) -> list[tuple[str, str]]:
        if self._requested_device != "auto":
            ct = self._requested_compute
            if ct == "auto":
                ct = "float16" if self._requested_device == "cuda" else "int8"
            return [(self._requested_device, ct)]

        candidates: list[tuple[str, str]] = []
        try:
            import torch

            if torch.cuda.is_available():
                candidates.append(("cuda", "float16"))
        except Exception:
            pass
        candidates.append(("cpu", "int8"))
        return candidates

    def load_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            from faster_whisper import WhisperModel

            last_exc: Exception | None = None
            for dev, ct in self._resolve_device_candidates():
                try:
                    self._model = WhisperModel(self.model_size, device=dev, compute_type=ct)
                    self._active_device = dev
                    self._active_compute = ct
                    return self._model
                except Exception as exc:
                    last_exc = exc
            raise RuntimeError(f"Failed to load WhisperModel({self.model_size}): {last_exc}") from last_exc

    def get_capabilities(self) -> dict[str, Any]:
        return {
            "backend": "faster_whisper",
            "model_size": self.model_size,
            "loaded": self._model is not None,
            "device": self._active_device,
            "compute_type": self._active_compute,
            "vad_filter": True,
            "supported_formats": ["wav", "mp3", "webm", "ogg", "m4a", "flac", "pcm16"],
        }

    def transcribe_audio(
        self,
        audio: str | Path | np.ndarray,
        *,
        language: str | None = "en",
        beam_size: int = 1,
        vad_filter: bool = True,
        initial_prompt: str | None = None,
    ) -> SttResult:
        """Transcribe a file path or 16 kHz mono float32 numpy array."""
        t0 = time.perf_counter()
        model = self.load_model()
        prompt = self.initial_prompt if initial_prompt is None else initial_prompt
        norm_lang = None if not language or language.strip().lower() == "auto" else language.strip()
        arg: str | np.ndarray = str(audio) if isinstance(audio, Path) else audio

        try:
            segments_iter, info = model.transcribe(
                arg,
                language=norm_lang,
                beam_size=beam_size,
                vad_filter=vad_filter,
                initial_prompt=prompt or None,
            )
            seg_list: list[dict[str, Any]] = []
            parts: list[str] = []
            for seg in segments_iter:
                txt = seg.text.strip()
                if txt:
                    parts.append(txt)
                    seg_list.append(
                        {
                            "start": round(float(seg.start), 3),
                            "end": round(float(seg.end), 3),
                            "text": txt,
                        }
                    )
        except Exception as exc:
            # Runtime CUDA/cuDNN failure during first inference -> fall back once to CPU int8
            fell_back = False
            with self._lock:
                if self._active_device == "cuda":
                    import gc

                    from faster_whisper import WhisperModel

                    self._model = None
                    gc.collect()
                    try:
                        import torch

                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass
                    self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
                    self._active_device = "cpu"
                    self._active_compute = "int8"
                    fell_back = True
            if fell_back:
                return self.transcribe_audio(
                    audio,
                    language=norm_lang,
                    beam_size=beam_size,
                    vad_filter=vad_filter,
                    initial_prompt=initial_prompt,
                )
            raise RuntimeError(f"STT transcription failed: {exc}") from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return SttResult(
            text=" ".join(parts).strip(),
            language=str(getattr(info, "language", language or "en")),
            language_probability=float(getattr(info, "language_probability", 1.0)),
            duration_s=float(getattr(info, "duration", 0.0)),
            latency_ms=latency_ms,
            device=self._active_device,
            model_size=self.model_size,
            segments=seg_list,
        )

    def transcribe_bytes(
        self,
        data: bytes,
        *,
        filename: str = "audio.webm",
        language: str | None = "en",
        beam_size: int = 1,
        vad_filter: bool = True,
    ) -> SttResult:
        """Transcribe encoded audio bytes (webm/wav/mp3/ogg/m4a) or raw 16kHz PCM16."""
        if not data:
            return SttResult(text="", language=language or "en", device=self._active_device, model_size=self.model_size)

        suffix = Path(filename).suffix.lower() or ".webm"
        if suffix in {".pcm", ".raw", ".pcm16"}:
            aligned = len(data) - (len(data) % 2)
            if aligned <= 0:
                return SttResult(text="", language=language or "en", device=self._active_device, model_size=self.model_size)
            arr = np.frombuffer(data[:aligned], dtype="<i2").astype(np.float32) / 32768.0
            return self.transcribe_audio(arr, language=language, beam_size=beam_size, vad_filter=vad_filter)

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(data)
            return self.transcribe_audio(tmp_path, language=language, beam_size=beam_size, vad_filter=vad_filter)
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except Exception:
                    pass
