"""Audio post-processing, chunk boundary smoothing, and bypass support (Section 12 & Phase 7)."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class AudioStats:
    duration_s: float
    peak_dbfs: float
    rms_dbfs: float
    clipped_samples: int
    boundary_clicks: int


def measure_audio(samples: np.ndarray, sample_rate: int) -> AudioStats:
    if len(samples) == 0:
        return AudioStats(0.0, -120.0, -120.0, 0, 0)
    abs_s = np.abs(samples)
    peak = float(np.max(abs_s))
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    peak_dbfs = 20.0 * np.log10(max(peak, 1e-9))
    rms_dbfs = 20.0 * np.log10(max(rms, 1e-9))
    clipped = int(np.sum(abs_s >= 0.999))
    diffs = np.abs(np.diff(samples))
    clicks = int(np.sum(diffs > 0.65))
    return AudioStats(
        duration_s=round(len(samples) / float(sample_rate), 3),
        peak_dbfs=round(peak_dbfs, 2),
        rms_dbfs=round(rms_dbfs, 2),
        clipped_samples=clipped,
        boundary_clicks=clicks,
    )


def concat_with_fade(chunks: list[np.ndarray], sample_rate: int, fade_ms: float = 4.0) -> np.ndarray:
    """Concatenate chunks with short zero-click edge fades (never indiscriminate crossfading)."""
    valid = [c.astype(np.float32) for c in chunks if len(c) > 0]
    if not valid:
        return np.zeros(0, dtype=np.float32)
    fade_n = max(1, int(sample_rate * (fade_ms / 1000.0)))
    shaped: list[np.ndarray] = []
    for chunk in valid:
        c = chunk.copy()
        n = min(fade_n, len(c) // 4)
        if n > 1:
            ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
            c[:n] *= ramp
            c[-n:] *= ramp[::-1]
        shaped.append(c)
    return np.concatenate(shaped)


def finish_audio_to_mp3(
    samples: np.ndarray,
    sample_rate: int,
    out_mp3: Path,
    *,
    warmth_db: float = 2.0,
    presence_db: float = 1.5,
    bypass: bool = False,
) -> AudioStats:
    """Write finished MP3 with true-peak protection & EQ, or bypass DSP for A/B comparison."""
    import soundfile as sf

    stats = measure_audio(samples, sample_rate)
    raw_wav = out_mp3.with_suffix(".raw.wav")
    sf.write(str(raw_wav), samples, sample_rate)

    if bypass:
        cmd = ["ffmpeg", "-y", "-i", str(raw_wav), "-b:a", "192k", str(out_mp3)]
    else:
        af = (
            f"highpass=f=75,"
            f"equalizer=f=180:t=q:w=1.2:g={warmth_db},"
            f"equalizer=f=3200:t=q:w=1.4:g={presence_db},"
            f"acompressor=threshold=-18dB:ratio=2.4:attack=10:release=120,"
            f"alimiter=limit=0.95,"
            f"loudnorm=I=-16:TP=-1.5:LRA=11"
        )
        cmd = ["ffmpeg", "-y", "-i", str(raw_wav), "-af", af, "-b:a", "192k", str(out_mp3)]

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    if raw_wav.exists():
        os.remove(raw_wav)
    if proc.returncode != 0 or not out_mp3.exists():
        raise RuntimeError(f"ffmpeg finishing failed: {proc.stderr[-300:]}")
    return stats
