"""Original deterministic railway/mechanical audio + narration ducking mix builder for Film 005 (41.0s)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from core.audio import AudioCue, synthesize_soundtrack_wav
from core.narration import load_narration_manifest, mix_narration_and_sfx


def build_film_005_sfx_cues() -> list[AudioCue]:
    """Build 41.0s deterministic mechanical + environmental SFX cues synced to exact 24fps shot phases."""
    cues: list[AudioCue] = [
        # Shot 1 (0.00-4.50s / 108f): close-up track & spinning macro drivers
        AudioCue(kind="wind_ambience", start_sec=0.0, duration_sec=4.55, gain=0.20),
        # Shot 2 (4.50-12.00s / 180f): rhythmic steam chest hiss + alternating double-acting chuffs
        AudioCue(kind="wind_ambience", start_sec=4.50, duration_sec=7.55, gain=0.10),
        # Shot 3 (12.00-23.00s / 264f): analytical cranking & crosshead glide ticks
        AudioCue(kind="wind_ambience", start_sec=12.00, duration_sec=11.05, gain=0.10),
        # Shot 4 (23.00-32.75s / 234f): side-tracking coupling traction & wheel chuffs
        AudioCue(kind="wind_ambience", start_sec=23.00, duration_sec=9.80, gain=0.18),
        # Shot 5 (32.75-41.00s / 198f): golden valley countryside breeze & receding train
        AudioCue(kind="wind_ambience", start_sec=32.75, duration_sec=8.25, gain=0.17),
    ]

    # Shot 1 (`loco_w=1760`, `r_vis=105.055 px`, `track_speed=540 px/s` -> quarter-stroke = 0.3056s)
    r_vis_s1 = 1760.0 * (512.0 / 1354.0) * 0.1630 * 0.9684
    stroke_dt1 = (math.tau * r_vis_s1 / 540.0) / 4.0
    t = 0.08
    idx = 0
    while t < 4.42:
        cues.append(
            AudioCue(
                kind="steam_chuff",
                start_sec=round(t, 4),
                duration_sec=0.18,
                gain=0.24 if idx % 2 == 0 else 0.18,
                freq_hz=116.0,
            )
        )
        t += stroke_dt1
        idx += 1
    for tc in (1.10, 2.55, 3.95):
        cues.append(AudioCue(kind="rail_clack", start_sec=tc, duration_sec=0.24, gain=0.19, freq_hz=258.0))

    # Shot 2 (`cycle_rpm=28.0` -> half-stroke period = 1.0714s aligned to piston reversals)
    half_p2 = 60.0 / 28.0 / 2.0
    t2 = 4.64
    while t2 < 11.85:
        cues.append(AudioCue(kind="steam_hiss", start_sec=round(t2, 4), duration_sec=0.42, gain=0.17))
        cues.append(AudioCue(kind="steam_chuff", start_sec=round(t2 + half_p2 * 0.42, 4), duration_sec=0.22, gain=0.14, freq_hz=92.0))
        t2 += half_p2

    # Shot 3 (`cycle_rpm=24.0` -> half-stroke period = 1.2500s dead-center ticks + piston exhaust)
    half_p3 = 60.0 / 24.0 / 2.0
    t3 = 12.10
    while t3 < 22.85:
        cues.append(AudioCue(kind="mech_click", start_sec=round(t3, 4), duration_sec=0.10, gain=0.15, freq_hz=1240.0))
        cues.append(AudioCue(kind="steam_chuff", start_sec=round(t3 + 0.09, 4), duration_sec=0.20, gain=0.12, freq_hz=96.0))
        t3 += half_p3

    # Shot 4 (`loco_w=1080`, `r_vis=64.466 px`, `track_speed=500 px/s` -> quarter-stroke = 0.2025s)
    r_vis_s4 = 1080.0 * (512.0 / 1354.0) * 0.1630 * 0.9684
    stroke_dt4 = (math.tau * r_vis_s4 / 500.0) / 4.0
    t4 = 23.06
    idx4 = 0
    while t4 < 32.65:
        cues.append(
            AudioCue(
                kind="steam_chuff",
                start_sec=round(t4, 4),
                duration_sec=0.17,
                gain=0.21 if idx4 % 2 == 0 else 0.16,
                freq_hz=108.0,
            )
        )
        t4 += stroke_dt4
        idx4 += 1
    # Coupling lock click aligns cleanly in brief clause pause (~26.68s) as horizontal rod engages (`f80..f96`)
    cues.append(AudioCue(kind="mech_click", start_sec=26.68, duration_sec=0.16, gain=0.38, freq_hz=1650.0))
    for tc in (23.85, 25.30, 27.60, 29.55, 31.40):
        cues.append(AudioCue(kind="rail_clack", start_sec=tc, duration_sec=0.24, gain=0.18, freq_hz=255.0))

    # Shot 5 (`32.75-41.00s`): receding valley chuffs peaking mid-bridge + warm whistle in post-speech tail (`39.65s+`)
    t5 = 32.90
    while t5 < 40.75:
        env = math.exp(-((t5 - 36.6) ** 2) / (2.0 * 2.4 * 2.4))
        cues.append(AudioCue(kind="steam_chuff", start_sec=round(t5, 4), duration_sec=0.19, gain=0.06 + 0.12 * env, freq_hz=90.0))
        t5 += 0.25
    cues.append(AudioCue(kind="steam_whistle", start_sec=39.65, duration_sec=0.58, gain=0.20, freq_hz=392.0))
    cues.append(AudioCue(kind="steam_whistle", start_sec=40.32, duration_sec=0.45, gain=0.17, freq_hz=392.0))

    return cues


def build_film_005_audio_masters(
    film_dir: Path,
    *,
    seed: int = 9501,
    external_narration_wav: Path | None = None,
    duck_db: float = -10.0,
) -> dict[str, Any]:
    """Synthesize synced SFX WAV master + smoothly ducked final mixed narration/SFX WAV."""
    audio_dir = film_dir / "dist" / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    sfx_wav = audio_dir / "005_sfx_master.wav"
    cues = build_film_005_sfx_cues()
    synthesize_soundtrack_wav(41.0, cues, sfx_wav, seed=seed)

    track = load_narration_manifest(film_dir / "captions" / "narration_en.json", language="en")
    default_ext = film_dir / "audio" / "narration_en.wav"
    ext_wav = external_narration_wav if external_narration_wav is not None else (default_ext if default_ext.exists() else None)

    mix_wav = audio_dir / "005_soundtrack_en.wav"
    mix_info = mix_narration_and_sfx(
        sfx_wav,
        mix_wav,
        track,
        narration_wav=ext_wav,
        duck_db=duck_db,
        narration_gain=1.0,
        sfx_gain=1.0,
        master_makeup_db=10.5,
        master_comp_thresh_db=-13.0,
        master_comp_ratio=2.0,
        peak_ceiling_dbfs=-1.2,
    )
    mix_info["sfx_cue_count"] = len(cues)
    mix_info["duck_db"] = duck_db
    return mix_info
