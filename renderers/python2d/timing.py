"""Artistic animation exposure controls (ones, twos, threes) independent of 24 FPS container."""

from __future__ import annotations

from typing import Sequence


def quantize_exposure(local_frame: int, exposure: int = 2) -> int:
    """Return held drawing index for traditional exposure timing (1=ones, 2=twos, 3=threes)."""
    if exposure < 1:
        raise ValueError(f"exposure must be >= 1, got {exposure}")
    return (local_frame // exposure) * exposure


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 == edge0:
        return 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def ease_in_out_cubic(t: float) -> float:
    u = max(0.0, min(1.0, t))
    return 4.0 * u * u * u if u < 0.5 else 1.0 - ((-2.0 * u + 2.0) ** 3) * 0.5


def ease_out_cubic(t: float) -> float:
    u = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - u) ** 3


def keyed_scalar(frame_or_t: float, keyframes: Sequence[tuple[float, float]]) -> float:
    """Piecewise smoothstep interpolation across sorted (time_or_frame, value) keyframes."""
    if not keyframes:
        raise ValueError("keyframes must not be empty")
    if frame_or_t <= keyframes[0][0]:
        return float(keyframes[0][1])
    if frame_or_t >= keyframes[-1][0]:
        return float(keyframes[-1][1])
    for (t0, v0), (t1, v1) in zip(keyframes[:-1], keyframes[1:]):
        if t0 <= frame_or_t <= t1:
            u = smoothstep(t0, t1, frame_or_t)
            return float(v0 + (v1 - v0) * u)
    return float(keyframes[-1][1])


def cycle_phase(frame_or_t: float, period: float, phase: float = 0.0) -> float:
    """Return normalized repeating cycle position in [0.0, 1.0)."""
    if period <= 0.0:
        raise ValueError(f"period must be > 0, got {period}")
    return ((float(frame_or_t) / float(period)) + float(phase)) % 1.0


def cycle_index(local_frame: int, cycle_len: int, exposure: int = 1, offset: int = 0) -> int:
    """Return deterministic looping drawing index in [0, cycle_len) honoring twos/threes hold exposure."""
    if cycle_len < 1:
        raise ValueError(f"cycle_len must be >= 1, got {cycle_len}")
    if exposure < 1:
        raise ValueError(f"exposure must be >= 1, got {exposure}")
    held = int(local_frame) // int(exposure)
    return (held + int(offset)) % int(cycle_len)
