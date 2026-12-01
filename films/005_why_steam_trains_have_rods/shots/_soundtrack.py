"""Original deterministic railway/mechanical audio + narration ducking mix builder for Film 005."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from core.audio import AudioCue, synthesize_soundtrack_wav
from core.narration import load_narration_manifest, mix_narration_and_sfx


def build_film_005_sfx_cues() -> list[AudioCue]:
    """Build 36.0s original deterministic mechanical + environmental SFX cues aligned to shot beats."""
    cues: list[AudioCue] = [
        # Shot 1 (0.0-3.2s): vigorous close-up track & wheel motion
        AudioCue(kind="wind_ambience", start_sec=0.0, duration_sec=3.3, gain=0.22),
        # Shot 2 (3.2-10.5s): rhythmic steam chest hiss + alternating double-acting cylinder chuffs
        AudioCue(kind="wind_ambience", start_sec=3.2, duration_sec=7.3, gain=0.10),
        # Shot 3 (10.5-19.5s): slower analytical cranking & metallic crosshead glide ticks
        AudioCue(kind="wind_ambience", start_sec=10.5, duration_sec=9.0, gain=0.11),
        # Shot 4 (19.5-28.0s): heavy tracking coupling lock + synced wheel chuffs
        AudioCue(kind="wind_ambience", start_sec=19.5, duration_sec=8.5, gain=0.20),
        # Shot 5 (28.0-36.0s): golden valley countryside breeze & receding train
        AudioCue(kind="wind_ambience", start_sec=28.0, duration_sec=8.0, gain=0.18),
    ]

    # Shot 1 fast 4-stroke chuffs + rail clack
    t = 0.08
    idx = 0
    while t < 3.15:
        cues.append(AudioCue(kind="steam_chuff", start_sec=round(t, 4), duration_sec=0.16, gain=0.24 if idx % 2 == 0 else 0.19, freq_hz=118.0))
        t += 0.21
        idx += 1
    cues.append(AudioCue(kind="rail_clack", start_sec=0.85, duration_sec=0.25, gain=0.20, freq_hz=260.0))
    cues.append(AudioCue(kind="rail_clack", start_sec=2.15, duration_sec=0.25, gain=0.20, freq_hz=260.0))

    # Shot 2 cylinder beats (`cycle_rpm = 28` -> `28/60 = 0.4667 rev/s`, 2 strokes/rev -> stroke every `1.07s`)
    rev_s2 = 60.0 / 28.0
    t2 = 3.35
    while t2 < 10.3:
        cues.append(AudioCue(kind="steam_hiss", start_sec=round(t2, 4), duration_sec=0.45, gain=0.18))
        cues.append(AudioCue(kind="steam_chuff", start_sec=round(t2 + rev_s2 * 0.45, 4), duration_sec=0.22, gain=0.14, freq_hz=92.0))
        t2 += rev_s2 * 0.5

    # Shot 3 analytical dead-center mechanical click & crosshead stroke (`cycle_rpm = 24`)
    rev_s3 = 60.0 / 24.0
    t3 = 10.7
    while t3 < 19.2:
        cues.append(AudioCue(kind="mech_click", start_sec=round(t3, 4), duration_sec=0.10, gain=0.14, freq_hz=1250.0))
        cues.append(AudioCue(kind="steam_chuff", start_sec=round(t3 + 0.08, 4), duration_sec=0.20, gain=0.12, freq_hz=96.0))
        t3 += rev_s3 * 0.5

    # Shot 4 coupled 3-driver lock & rhythmic traction chuff (`track_speed=500`, `loco_w=1015`)
    loco_h = 1015.0 * (512.0 / 1354.0)
    r_vis = loco_h * 0.1630 * 0.9684
    stroke_dt4 = (math.tau * r_vis / 500.0) / 4.0
    t4 = 19.65
    idx4 = 0
    while t4 < 27.85:
        cues.append(AudioCue(kind="steam_chuff", start_sec=round(t4, 4), duration_sec=0.17, gain=0.22 if idx4 % 2 == 0 else 0.17, freq_hz=108.0))
        t4 += stroke_dt4
        idx4 += 1
    cues.append(AudioCue(kind="mech_click", start_sec=22.20, duration_sec=0.14, gain=0.34, freq_hz=1650.0))  # coupling lock cue!
    for tc in (20.4, 21.6, 23.1, 24.7, 26.3):
        cues.append(AudioCue(kind="rail_clack", start_sec=tc, duration_sec=0.24, gain=0.18, freq_hz=255.0))

    # Shot 5 valley payoff: distant whistle + softening passing chuffs
    cues.append(AudioCue(kind="steam_whistle", start_sec=29.2, duration_sec=0.72, gain=0.16, freq_hz=392.0))
    cues.append(AudioCue(kind="steam_whistle", start_sec=30.1, duration_sec=0.42, gain=0.14, freq_hz=392.0))
    t5 = 28.25
    while t5 < 35.6:
        env = math.exp(-((t5 - 31.5) ** 2) / (2.0 * 2.2 * 2.2))
        cues.append(AudioCue(kind="steam_chuff", start_sec=round(t5, 4), duration_sec=0.19, gain=0.06 + 0.12 * env, freq_hz=90.0))
        t5 += 0.25

    return cues


def build_film_005_audio_masters(film_dir: Path, *, seed: int = 9501, external_narration_wav: Path | None = None) -> dict[str, Any]:
    """Synthesize pure SFX WAV master + optional ducked narration mix WAV."""
    audio_dir = film_dir / "dist" / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    sfx_wav = audio_dir / "005_sfx_master.wav"
    cues = build_film_005_sfx_cues()
    synthesize_soundtrack_wav(36.0, cues, sfx_wav, seed=seed)

    track = load_narration_manifest(film_dir / "captions" / "narration_en.json", language="en")
    default_ext = film_dir / "audio" / "narration_en.wav"
    ext_wav = external_narration_wav if external_narration_wav is not None else (default_ext if default_ext.exists() else None)

    mix_wav = audio_dir / "005_soundtrack_en.wav"
    mix_info = mix_narration_and_sfx(sfx_wav, mix_wav, track, narration_wav=ext_wav, duck_db=-7.5)
    mix_info["sfx_cue_count"] = len(cues)
    return mix_info
