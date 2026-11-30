"""Minimal deterministic PCM WAV synthesis & FFmpeg AAC muxing for 7G shorts."""

from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class AudioCue:
    """One declarative sound event synthesized into the 48 kHz mono soundtrack."""

    kind: str  # "room_ambience" | "mech_click" | "celestial_chime"
    start_sec: float = 0.0
    duration_sec: float = 1.0
    gain: float = 0.25
    freq_hz: float = 440.0


def _seeded_rng(seed: int, tag: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}:{tag}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def synthesize_soundtrack_wav(
    duration_sec: float,
    cues: Sequence[AudioCue],
    out_wav: Path,
    *,
    sample_rate: int = 48000,
    seed: int = 101,
) -> Path:
    """Synthesize original deterministic 16-bit PCM WAV soundtrack from AudioCue specs."""
    n_total = max(1, int(round(duration_sec * sample_rate)))
    buf = np.zeros(n_total, dtype=np.float64)

    for idx, cue in enumerate(cues):
        s0 = max(0, int(round(cue.start_sec * sample_rate)))
        length = max(1, int(round(cue.duration_sec * sample_rate)))
        s1 = min(n_total, s0 + length)
        if s1 <= s0:
            continue
        n = s1 - s0
        t = np.arange(n, dtype=np.float64) / float(sample_rate)

        if cue.kind == "room_ambience":
            rng = _seeded_rng(seed, f"amb_{idx}")
            white = rng.standard_normal(n)
            # Gentle low-passed nocturnal room tone (moving average + subtle low harmonic drift)
            win = max(16, int(sample_rate / 180))
            kernel = np.ones(win, dtype=np.float64) / float(win)
            pinkish = np.convolve(white, kernel, mode="same")
            pinkish = pinkish / max(1e-6, float(np.std(pinkish)))
            hum = 0.35 * np.sin(2.0 * np.pi * 64.0 * t) + 0.20 * np.sin(2.0 * np.pi * 96.0 * t + 0.7)
            env = np.minimum(1.0, t / 0.25) * np.minimum(1.0, (duration_sec - t) / 0.25)
            sig = (pinkish * 0.65 + hum * 0.35) * env * float(cue.gain)
            buf[s0:s1] += sig

        elif cue.kind == "mech_click":
            # Crisp brass escapement click: transient noise impulse + damped metallic partials
            rng = _seeded_rng(seed, f"click_{idx}")
            imp = rng.standard_normal(n) * np.exp(-t * 160.0)
            f0 = max(200.0, float(cue.freq_hz))
            metal = (
                0.55 * np.sin(2.0 * np.pi * f0 * t) * np.exp(-t * 42.0)
                + 0.35 * np.sin(2.0 * np.pi * (f0 * 1.62) * t) * np.exp(-t * 68.0)
                + 0.20 * np.sin(2.0 * np.pi * (f0 * 2.45) * t) * np.exp(-t * 95.0)
            )
            attack = np.minimum(1.0, t / 0.0015)
            sig = (imp * 0.45 + metal * 0.75) * attack * float(cue.gain)
            buf[s0:s1] += sig

        elif cue.kind == "celestial_chime":
            # Soft warm astrolabe resonance swell (pure harmonic triad with gentle vibrato)
            f0 = max(110.0, float(cue.freq_hz))
            attack = np.clip(t / 0.35, 0.0, 1.0) ** 1.5
            decay = np.exp(-t * 0.85)
            lfo = 1.0 + 0.002 * np.sin(2.0 * np.pi * 4.5 * t)
            wave_sum = (
                0.55 * np.sin(2.0 * np.pi * f0 * lfo * t)
                + 0.28 * np.sin(2.0 * np.pi * (f0 * 1.5) * t)
                + 0.14 * np.sin(2.0 * np.pi * (f0 * 2.0) * t)
            )
            sig = wave_sum * attack * decay * float(cue.gain)
            buf[s0:s1] += sig
        else:
            raise ValueError(f"Unknown AudioCue kind {cue.kind!r}")

    # Soft limiter to avoid clipping while preserving dynamic headroom
    peak = float(np.max(np.abs(buf)))
    if peak > 0.92:
        buf = np.tanh(buf / peak * 1.2) * 0.88
    pcm = np.clip(np.rint(buf * 32767.0), -32767, 32767).astype("<i2")

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_wav.name}.", suffix=".tmp.wav", dir=str(out_wav.parent))
    os.close(fd)
    try:
        with wave.open(tmp_name, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm.tobytes())
        os.replace(tmp_name, out_wav)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return out_wav


def mux_wav_into_mp4(
    silent_mp4: Path,
    wav_path: Path,
    out_mp4: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Mux a synthesized WAV soundtrack into a copy of `silent_mp4` using AAC."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_mp4.name}.", suffix=".tmp.mp4", dir=str(out_mp4.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-v",
        "error",
        "-i",
        str(silent_mp4),
        "-i",
        str(wav_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(tmp_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg audio mux failed: {proc.stderr.strip()}")
        os.replace(tmp_path, out_mp4)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return out_mp4
