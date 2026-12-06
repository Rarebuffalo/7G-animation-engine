"""Minimal deterministic narration manifest, UTF-8 SRT export, external WAV import, and SFX ducking."""

from __future__ import annotations

import json
import math
import os
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class NarrationSegment:
    """Single timed narration & caption block mapped to a film shot/timeline span."""

    id: str
    start_sec: float
    end_sec: float
    text: str
    shot_id: str | None = None


@dataclass(frozen=True)
class NarrationTrack:
    """Language-tagged narration & caption track decoupled from the clean visual master."""

    language: str
    duration_sec: float
    segments: tuple[NarrationSegment, ...]
    external_wav: str | None = None


def load_narration_manifest(
    path: Path,
    *,
    language: str | None = None,
    use_caption_cues: bool = False,
) -> NarrationTrack:
    """Load declarative narration & caption timings JSON into a NarrationTrack."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    lang = str(language or data.get("language", "en")).strip()
    dur = float(data.get("duration_sec", 0.0))
    raw_items = data.get("caption_cues") if (use_caption_cues and lang == "en" and data.get("caption_cues")) else data.get("segments", [])
    segs: list[NarrationSegment] = []
    for raw in raw_items:
        txt = str(raw.get("text_hi_draft" if lang == "hi" and raw.get("text_hi_draft") else "text", "")).strip()
        segs.append(
            NarrationSegment(
                id=str(raw["id"]),
                start_sec=float(raw["start_sec"]),
                end_sec=float(raw["end_sec"]),
                text=txt,
                shot_id=str(raw["shot_id"]) if raw.get("shot_id") else None,
            )
        )
    ext_wav = data.get("external_wav")
    return NarrationTrack(
        language=lang,
        duration_sec=dur,
        segments=tuple(segs),
        external_wav=str(ext_wav) if ext_wav else None,
    )


def _format_srt_timestamp(sec: float) -> str:
    ms_total = max(0, int(round(float(sec) * 1000.0)))
    hh = ms_total // 3600000
    mm = (ms_total % 3600000) // 60000
    ss = (ms_total % 60000) // 1000
    ms = ms_total % 1000
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def export_srt(track: NarrationTrack, out_srt: Path) -> Path:
    """Write UTF-8 `.srt` subtitle file cleanly (supports English, Hindi/Devanagari, and all Unicode text)."""
    lines: list[str] = []
    for idx, seg in enumerate(track.segments, start=1):
        lines.append(str(idx))
        lines.append(f"{_format_srt_timestamp(seg.start_sec)} --> {_format_srt_timestamp(seg.end_sec)}")
        lines.append(seg.text)
        lines.append("")
    out_srt.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_srt.name}.", suffix=".tmp.srt", dir=str(out_srt.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
        os.replace(tmp_name, out_srt)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return out_srt


def load_mono_wav_float64(wav_path: Path, *, target_sr: int = 48000) -> np.ndarray:
    """Import an external PCM WAV narration recording into normalized mono float64 at `target_sr`."""
    p = Path(wav_path)
    if not p.exists():
        raise FileNotFoundError(f"External narration WAV not found: {p}")
    with wave.open(str(p), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        nf = wf.getnframes()
        raw = wf.readframes(nf)

    if sw == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sw == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width {sw} bytes in {p}")

    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    if sr != target_sr and len(arr) > 1:
        new_len = max(1, int(round(len(arr) * (float(target_sr) / float(sr)))))
        x_old = np.linspace(0.0, 1.0, len(arr), dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, new_len, dtype=np.float64)
        arr = np.interp(x_new, x_old, arr)
    return arr.astype(np.float64)


def build_ducking_envelope(
    duration_sec: float,
    segments: Sequence[NarrationSegment],
    *,
    sample_rate: int = 48000,
    duck_db: float = -7.5,
    fade_sec: float = 0.14,
) -> np.ndarray:
    """Build smooth gain envelope attenuating SFX/ambience cleanly beneath active narration segments."""
    n_total = max(1, int(round(float(duration_sec) * float(sample_rate))))
    env = np.ones(n_total, dtype=np.float64)
    duck_gain = float(10.0 ** (float(duck_db) / 20.0))
    fade_n = max(1, int(round(float(fade_sec) * float(sample_rate))))

    for seg in segments:
        s0 = max(0, int(round(seg.start_sec * sample_rate)))
        s1 = min(n_total, int(round(seg.end_sec * sample_rate)))
        if s1 <= s0:
            continue
        a0 = max(0, s0 - fade_n)
        a1 = min(n_total, s1 + fade_n)
        # Smooth raised-cosine ducking curve
        win = np.full(a1 - a0, duck_gain, dtype=np.float64)
        in_len = s0 - a0
        if in_len > 0:
            t_in = np.linspace(0.0, math.pi, in_len, dtype=np.float64)
            win[:in_len] = 1.0 - (1.0 - duck_gain) * 0.5 * (1.0 - np.cos(t_in))
        out_len = a1 - s1
        if out_len > 0:
            t_out = np.linspace(0.0, math.pi, out_len, dtype=np.float64)
            win[-out_len:] = duck_gain + (1.0 - duck_gain) * 0.5 * (1.0 - np.cos(t_out))
        env[a0:a1] = np.minimum(env[a0:a1], win)
    return env


def _apply_restrained_master_leveling(
    buf: np.ndarray,
    *,
    sample_rate: int,
    makeup_db: float,
    comp_thresh_db: float | None,
    comp_ratio: float = 2.2,
    peak_ceiling_dbfs: float = -1.3,
) -> np.ndarray:
    """Apply smooth envelope-tracked leveling + peak ceiling without harsh pumping."""
    out = buf * float(10.0 ** (float(makeup_db) / 20.0))
    if comp_thresh_db is not None and len(out) > 1:
        win = max(64, int(round(0.035 * sample_rate)))
        sq = out * out
        csum = np.cumsum(np.insert(sq, 0, 0.0))
        half = win // 2
        idx0 = np.maximum(0, np.arange(len(out)) - half)
        idx1 = np.minimum(len(out), np.arange(len(out)) + half)
        rms_env = np.sqrt(np.maximum(1e-12, (csum[idx1] - csum[idx0]) / np.maximum(1, idx1 - idx0)))
        env_db = 20.0 * np.log10(np.maximum(1e-6, rms_env))
        over = np.maximum(0.0, env_db - float(comp_thresh_db))
        gain_red_db = over * (1.0 - 1.0 / max(1.0, float(comp_ratio)))
        gain_lin = np.power(10.0, -gain_red_db / 20.0)
        out = out * gain_lin
    ceil = float(10.0 ** (float(peak_ceiling_dbfs) / 20.0))
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > ceil and peak > 1e-9:
        out = np.tanh(out / ceil) * ceil
    return out


def mix_narration_and_sfx(
    sfx_wav: Path,
    out_wav: Path,
    track: NarrationTrack,
    *,
    narration_wav: Path | None = None,
    duck_db: float = -7.5,
    narration_gain: float = 1.0,
    sfx_gain: float = 1.0,
    sample_rate: int = 48000,
    master_makeup_db: float = 0.0,
    master_comp_thresh_db: float | None = None,
    master_comp_ratio: float = 2.2,
    peak_ceiling_dbfs: float = -1.3,
) -> dict[str, Any]:
    """Mix SFX bed (ducked during narration windows) with optional external narration WAV cleanly."""
    sfx = load_mono_wav_float64(sfx_wav, target_sr=sample_rate) * float(sfx_gain)
    dur_sec = max(track.duration_sec, len(sfx) / float(sample_rate))
    n_total = max(len(sfx), int(round(dur_sec * sample_rate)))
    buf = np.zeros(n_total, dtype=np.float64)
    buf[: len(sfx)] += sfx

    ext_path = narration_wav if narration_wav is not None else (
        Path(track.external_wav) if track.external_wav else None
    )
    narration_imported = False
    if ext_path is not None and ext_path.exists():
        duck_env = build_ducking_envelope(dur_sec, track.segments, sample_rate=sample_rate, duck_db=duck_db, fade_sec=0.18)
        buf *= duck_env[:n_total]
        narr = load_mono_wav_float64(ext_path, target_sr=sample_rate) * float(narration_gain)
        n_copy = min(n_total, len(narr))
        buf[:n_copy] += narr[:n_copy]
        narration_imported = True

    if master_makeup_db != 0.0 or master_comp_thresh_db is not None:
        buf = _apply_restrained_master_leveling(
            buf,
            sample_rate=sample_rate,
            makeup_db=master_makeup_db,
            comp_thresh_db=master_comp_thresh_db,
            comp_ratio=master_comp_ratio,
            peak_ceiling_dbfs=peak_ceiling_dbfs,
        )
    else:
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

    return {
        "out_wav": str(out_wav),
        "sfx_wav": str(sfx_wav),
        "narration_imported": narration_imported,
        "external_narration_wav": str(ext_path) if ext_path else None,
        "language": track.language,
        "duration_sec": round(n_total / float(sample_rate), 3),
        "segment_count": len(track.segments),
    }
