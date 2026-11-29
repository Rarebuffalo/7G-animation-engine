"""Linear-light premultiplied RGBA compositing and final sRGB conversion."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from core.color import f32, linear_to_srgb


def over_premult(base: np.ndarray, layer: np.ndarray, opacity: float = 1.0) -> np.ndarray:
    """Porter-Duff 'over' in linear light using premultiplied float32 RGBA layer.

    Supports `base` as either linear RGB (H, W, 3) or premultiplied linear RGBA (H, W, 4).
    """
    b = np.asarray(base, dtype=f32)
    l = np.asarray(layer, dtype=f32)
    if l.ndim != 3 or l.shape[2] != 4:
        raise ValueError(f"Layer must be premultiplied RGBA (H, W, 4), got {l.shape}")
    if b.shape[:2] != l.shape[:2]:
        raise ValueError(f"Spatial mismatch between base {b.shape[:2]} and layer {l.shape[:2]}")

    op = float(np.clip(opacity, 0.0, 1.0))
    la = np.clip(l[..., 3:4] * op, 0.0, 1.0)
    lrgb = l[..., :3] * op

    if b.ndim == 3 and b.shape[2] == 3:
        return (lrgb + b * (1.0 - la)).astype(f32)
    if b.ndim == 3 and b.shape[2] == 4:
        out_rgb = lrgb + b[..., :3] * (1.0 - la)
        out_a = la + b[..., 3:4] * (1.0 - la)
        return np.concatenate([out_rgb, out_a], axis=-1).astype(f32)
    raise ValueError(f"Base must have 3 or 4 channels, got {b.shape}")


def composite_layers(base_rgb: np.ndarray, layers: Iterable[tuple[np.ndarray, float] | np.ndarray]) -> np.ndarray:
    """Composite ordered premultiplied linear RGBA layers onto an opaque linear RGB base."""
    out = np.asarray(base_rgb, dtype=f32).copy()
    for item in layers:
        if isinstance(item, tuple):
            layer, op = item
        else:
            layer, op = item, 1.0
        out = over_premult(out, layer, opacity=op)
    return out


def linear_rgb_to_srgb_u8(linear_rgb: np.ndarray) -> np.ndarray:
    """Explicitly convert linear RGB float32 frame to sRGB uint8 [0..255]."""
    srgb = linear_to_srgb(linear_rgb)
    return np.rint(np.clip(srgb, 0.0, 1.0) * 255.0).astype(np.uint8)
