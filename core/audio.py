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

    kind: str  # "room_ambience" | "mech_click" | "celestial_chime" | "wind_ambience" | "steam_chuff" | "rail_clack" | "steam_whistle" | "steam_hiss"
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

        elif cue.kind == "wind_ambience":
            # Gentle golden-hour countryside wind with slow gust swells
            rng = _seeded_rng(seed, f"wind_{idx}")
            white = rng.standard_normal(n)
            win_lo = max(24, int(sample_rate / 140))
            win_hi = max(8, int(sample_rate / 420))
            low_flow = np.convolve(white, np.ones(win_lo, dtype=np.float64) / float(win_lo), mode="same")
            airy_bed = np.convolve(white, np.ones(win_hi, dtype=np.float64) / float(win_hi), mode="same")
            bed = low_flow * 0.65 + (airy_bed - low_flow) * 0.35
            bed = bed / max(1e-6, float(np.std(bed)))
            gust = 0.62 + 0.38 * np.sin(2.0 * np.pi * 0.32 * t + 0.4) * np.sin(2.0 * np.pi * 0.13 * t + 1.1)
            edge_env = np.minimum(1.0, t / 0.30) * np.minimum(1.0, (cue.duration_sec - t) / 0.35)
            sig = bed * gust * np.clip(edge_env, 0.0, 1.0) * float(cue.gain)
            buf[s0:s1] += sig

        elif cue.kind == "steam_chuff":
            # Crisp cylinder steam exhaust burst + warm low chest thump
            rng = _seeded_rng(seed, f"chuff_{idx}")
            white = rng.standard_normal(n)
            win = max(6, int(sample_rate / max(320.0, float(cue.freq_hz) * 4.5)))
            band = np.convolve(white, np.ones(win, dtype=np.float64) / float(win), mode="same")
            band = band / max(1e-6, float(np.std(band)))
            f0 = max(65.0, min(260.0, float(cue.freq_hz)))
            thump = np.sin(2.0 * np.pi * f0 * np.exp(-t * 4.0) * t) * np.exp(-t * 16.0)
            attack = np.clip(t / 0.018, 0.0, 1.0) ** 0.8
            decay = np.exp(-t * 8.5)
            sig = (band * 0.72 + thump * 0.38) * attack * decay * float(cue.gain)
            buf[s0:s1] += sig

        elif cue.kind == "rail_clack":
            # Characteristic steel-wheel rail-joint double clack ("ba-dum")
            rng = _seeded_rng(seed, f"clack_{idx}")
            f0 = max(140.0, float(cue.freq_hz))
            sig = np.zeros(n, dtype=np.float64)
            for beat_offset, beat_scale in ((0.0, 1.0), (0.095, 0.78)):
                tb = t - beat_offset
                mask = tb >= 0.0
                if not np.any(mask):
                    continue
                tv = tb[mask]
                imp = rng.standard_normal(int(np.sum(mask))) * np.exp(-tv * 120.0)
                ring = (
                    0.55 * np.sin(2.0 * np.pi * f0 * tv) * np.exp(-tv * 42.0)
                    + 0.35 * np.sin(2.0 * np.pi * (f0 * 2.15) * tv) * np.exp(-tv * 65.0)
                )
                att = np.minimum(1.0, tv / 0.002)
                sig[mask] += (imp * 0.35 + ring * 0.75) * att * beat_scale
            buf[s0:s1] += sig * float(cue.gain)

        elif cue.kind == "steam_whistle":
            # Warm antique brass steam locomotive chordal whistle with soft breathiness
            rng = _seeded_rng(seed, f"whistle_{idx}")
            f0 = max(180.0, float(cue.freq_hz))
            breath = np.convolve(rng.standard_normal(n), np.ones(18, dtype=np.float64) / 18.0, mode="same")
            breath = breath / max(1e-6, float(np.std(breath))) * 0.10
            lfo = 1.0 + 0.006 * np.sin(2.0 * np.pi * 5.2 * t)
            slide = 0.96 + 0.04 * np.clip(t / 0.14, 0.0, 1.0)
            tone = (
                0.52 * np.sin(2.0 * np.pi * f0 * slide * lfo * t)
                + 0.30 * np.sin(2.0 * np.pi * (f0 * 1.25) * slide * lfo * t)
                + 0.22 * np.sin(2.0 * np.pi * (f0 * 1.50) * slide * t)
            )
            env = np.clip(t / 0.10, 0.0, 1.0) * np.clip((cue.duration_sec - t) / 0.25, 0.0, 1.0)
            sig = (tone + breath) * env * float(cue.gain)
            buf[s0:s1] += sig

        elif cue.kind == "steam_hiss":
            # Pressurized cylinder valve steam release
            rng = _seeded_rng(seed, f"hiss_{idx}")
            white = rng.standard_normal(n)
            win = max(4, int(sample_rate / 1800))
            smooth = np.convolve(white, np.ones(win, dtype=np.float64) / float(win), mode="same")
            sibilant = white - smooth * 0.72
            sibilant = sibilant / max(1e-6, float(np.std(sibilant)))
            env = np.clip(t / 0.04, 0.0, 1.0) * np.exp(-t * 2.4) * np.clip((cue.duration_sec - t) / 0.08, 0.0, 1.0)
            sig = sibilant * env * float(cue.gain)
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
