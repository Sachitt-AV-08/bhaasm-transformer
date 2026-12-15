"""Orvima Custom Local Voice Engine built on Kokoro-82M speaker tensor blending + DSP mastering."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class VoiceRecipe:
    name: str
    components: tuple[tuple[str, float], ...]
    speed: float = 1.05
    warmth_db: float = 2.0
    presence_db: float = 1.5


ORVIMA_VOICE_RECIPES: dict[str, VoiceRecipe] = {
    "orvima_core": VoiceRecipe(
        name="orvima_core",
        components=(("af_bella", 0.45), ("af_heart", 0.35), ("bf_emma", 0.20)),
        speed=1.06,
        warmth_db=2.0,
        presence_db=1.5,
    ),
    "orvima_atlas": VoiceRecipe(
        name="orvima_atlas",
        components=(("am_michael", 0.50), ("bm_george", 0.30), ("am_fenrir", 0.20)),
        speed=1.03,
        warmth_db=3.0,
        presence_db=1.5,
    ),
    "orvima_nova": VoiceRecipe(
        name="orvima_nova",
        components=(("af_sky", 0.55), ("bf_isabella", 0.45)),
        speed=1.08,
        warmth_db=1.0,
        presence_db=2.0,
    ),
}


def normalize_for_speech(text: str) -> str:
    """Normalize code, URLs, and symbols into natural spoken text."""
    s = re.sub(r"```[\s\S]*?```", " code snippet ", text)
    s = re.sub(r"https?://([^\s/]+)[^\s]*", r" \1 ", s)
    s = s.replace("127.0.0.1", "localhost")
    s = s.replace("2FA", "two factor")
    s = s.replace("$0", "zero dollars")
    s = re.sub(r"[`*_#>|]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


class OrvimaVoiceEngine:
    """Local GPU/CPU neural TTS with custom blended speaker embeddings."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = cache_dir or (Path.home() / ".bhaasm" / "voices")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._pipeline: Any = None
        self._voice_cache: dict[str, Any] = {}

    def _get_pipeline(self) -> Any:
        if self._pipeline is None:
            import torch
            from kokoro import KPipeline

            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device=device)
        return self._pipeline

    def _get_blended_voice(self, recipe: VoiceRecipe) -> Any:
        if recipe.name in self._voice_cache:
            return self._voice_cache[recipe.name]

        import torch

        pt_path = self.cache_dir / f"{recipe.name}.pt"
        if pt_path.exists():
            tensor = torch.load(pt_path, map_location="cpu", weights_only=True)
            self._voice_cache[recipe.name] = tensor
            return tensor

        pipe = self._get_pipeline()
        blended = None
        total_w = sum(w for _, w in recipe.components) or 1.0
        for voice_id, weight in recipe.components:
            v_tensor = pipe.load_voice(voice_id).float()
            scaled = v_tensor * (weight / total_w)
            blended = scaled if blended is None else (blended + scaled)

        assert blended is not None
        torch.save(blended, pt_path)
        self._voice_cache[recipe.name] = blended
        return blended

    def synthesize(self, text: str, out_mp3: Path, *, preset: str = "orvima_core") -> dict[str, Any]:
        import numpy as np
        import soundfile as sf

        recipe = ORVIMA_VOICE_RECIPES.get(preset, ORVIMA_VOICE_RECIPES["orvima_core"])
        clean = normalize_for_speech(text)
        if not clean:
            clean = "Orvima is ready."

        pipe = self._get_pipeline()
        voice_tensor = self._get_blended_voice(recipe)

        chunks: list[Any] = []
        gap = np.zeros(int(24000 * 0.06), dtype=np.float32)
        for _gs, _ps, audio in pipe(clean, voice=voice_tensor, speed=recipe.speed, split_pattern=r"[.!?]+\s*"):
            if audio is not None and len(audio) > 0:
                arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio, dtype=np.float32)
                chunks.append(arr.astype(np.float32))
                chunks.append(gap)

        if not chunks:
            raise RuntimeError("Kokoro produced empty audio")

        pcm = np.concatenate(chunks)
        raw_wav = out_mp3.with_suffix(".raw.wav")
        sf.write(str(raw_wav), pcm, 24000)

        af = (
            f"highpass=f=75,"
            f"equalizer=f=180:t=q:w=1.2:g={recipe.warmth_db},"
            f"equalizer=f=3200:t=q:w=1.4:g={recipe.presence_db},"
            f"acompressor=threshold=-18dB:ratio=2.5:attack=10:release=120,"
            f"loudnorm=I=-16:TP=-1.5:LRA=11"
        )
        proc = subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw_wav), "-af", af, "-b:a", "192k", str(out_mp3)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if raw_wav.exists():
            os.remove(raw_wav)
        if proc.returncode != 0 or not out_mp3.exists():
            raise RuntimeError(f"ffmpeg mastering failed: {proc.stderr[-300:]}")

        return {
            "ok": True,
            "kind": "voice",
            "mode": "kokoro_orvima_custom",
            "executed_on": "local_host",
            "file": str(out_mp3),
            "voice": recipe.name,
            "blend": [f"{k}:{w:.2f}" for k, w in recipe.components],
            "sample_rate": 24000,
        }
