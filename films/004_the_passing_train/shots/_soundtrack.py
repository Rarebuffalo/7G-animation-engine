"""Deterministic railway mechanical + countryside wind soundtrack cues for Film 004."""

from __future__ import annotations

import math

from core.audio import AudioCue


def build_film_004_cues(
    *,
    loco_w_1080p: float = 1015.0,
    track_speed_px_s: float = 540.0,
) -> list[AudioCue]:
    """Generate synchronized 6.0s AudioCue sequence matching Shots 1 & 2 train motion."""
    cues: list[AudioCue] = [
        # Shot 1 gentle valley wind + Shot 2 higher tracking rush wind
        AudioCue(kind="wind_ambience", start_sec=0.0, duration_sec=3.15, gain=0.16),
        AudioCue(kind="wind_ambience", start_sec=2.95, duration_sec=3.05, gain=0.28),
    ]

    # Shot 1 (0.0-3.0s): wide approach steam chuffs rising in gain near viaduct center (1.5s)
    t = 0.28
    while t < 2.95:
        env = math.exp(-((t - 1.55) ** 2) / (2.0 * 0.85 * 0.85))
        cues.append(
            AudioCue(
                kind="steam_chuff",
                start_sec=round(t, 4),
                duration_sec=0.19,
                gain=0.07 + 0.14 * env,
                freq_hz=88.0 + 18.0 * env,
            )
        )
        t += 0.24

    # Distant vintage brass steam whistle two-part call during Shot 1 passage
    cues.append(AudioCue(kind="steam_whistle", start_sec=0.68, duration_sec=0.68, gain=0.17, freq_hz=392.0))
    cues.append(AudioCue(kind="steam_whistle", start_sec=1.48, duration_sec=0.40, gain=0.15, freq_hz=392.0))

    # Rail-joint double clacks during viaduct bridge crossing
    for tc in (1.12, 2.04):
        cues.append(AudioCue(kind="rail_clack", start_sec=tc, duration_sec=0.28, gain=0.11, freq_hz=235.0))

    # Shot 2 (3.0-6.0s): chuff period derived cleanly from 4 cylinder strokes per visible driving-wheel rev
    loco_h = loco_w_1080p * (512.0 / 1354.0)
    r_drive = loco_h * 0.1630 * 0.9684
    circumference = math.tau * r_drive
    rev_sec = circumference / max(1.0, float(track_speed_px_s))
    stroke_dt = rev_sec / 4.0

    t2 = 3.04
    idx = 0
    while t2 < 5.95:
        freq = 112.0 if (idx % 2 == 0) else 98.0
        gain = 0.24 if (idx % 2 == 0) else 0.19
        cues.append(AudioCue(kind="steam_chuff", start_sec=round(t2, 4), duration_sec=0.17, gain=gain, freq_hz=freq))
        t2 += stroke_dt
        idx += 1

    # Rhythmic rail-joint clacks & valve steam releases alongside locomotive
    for tc in (3.42, 4.34, 5.26):
        cues.append(AudioCue(kind="rail_clack", start_sec=tc, duration_sec=0.26, gain=0.21, freq_hz=260.0))
    cues.append(AudioCue(kind="steam_hiss", start_sec=3.75, duration_sec=0.58, gain=0.16))
    cues.append(AudioCue(kind="steam_hiss", start_sec=5.12, duration_sec=0.52, gain=0.14))
    return cues
