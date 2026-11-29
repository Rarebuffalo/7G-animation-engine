"""Linear-light premultiplied RGBA compositing and final sRGB conversion."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from core.color import f32, linear_to_srgb


def _alpha_roi_slice(alpha_2d: np.ndarray, threshold: float = 0.0) -> tuple[int, int, int, int] | None:
    rows = np.any(alpha_2d > threshold, axis=1)
    if not rows.any():
        return None
    cols = np.any(alpha_2d > threshold, axis=0)
    y0 = int(np.argmax(rows))
    y1 = int(len(rows) - np.argmax(rows[::-1]))
    x0 = int(np.argmax(cols))
    x1 = int(len(cols) - np.argmax(cols[::-1]))
    return x0, y0, x1, y1


def over_premult_roi(
    base: np.ndarray,
    patch_rgba: np.ndarray,
    x0: int,
    y0: int,
    opacity: float = 1.0,
) -> np.ndarray:
    """Porter-Duff 'over' compositing a local premultiplied patch `(bh, bw, 4)` at `(x0, y0)`."""
    b = np.asarray(base, dtype=f32)
    p = np.asarray(patch_rgba, dtype=f32)
    if p.ndim != 3 or p.shape[2] != 4:
        raise ValueError(f"Patch must be premultiplied RGBA (H, W, 4), got {p.shape}")
    fh, fw = b.shape[:2]
    ph, pw = p.shape[:2]

    rx0 = max(0, int(x0))
    ry0 = max(0, int(y0))
    rx1 = min(fw, int(x0) + pw)
    ry1 = min(fh, int(y0) + ph)
    out = b.copy()
    if rx1 <= rx0 or ry1 <= ry0:
        return out

    sx0, sy0 = rx0 - int(x0), ry0 - int(y0)
    sx1, sy1 = sx0 + (rx1 - rx0), sy0 + (ry1 - ry0)
    patch = p[sy0:sy1, sx0:sx1]
    op = float(np.clip(opacity, 0.0, 1.0))
    if op <= 0.0:
        return out
    la = np.clip(patch[..., 3:4] * op, 0.0, 1.0)
    lrgb = patch[..., :3] * op

    if b.ndim == 3 and b.shape[2] == 3:
        out[ry0:ry1, rx0:rx1] = lrgb + out[ry0:ry1, rx0:rx1] * (1.0 - la)
        return out
    if b.ndim == 3 and b.shape[2] == 4:
        dst = out[ry0:ry1, rx0:rx1]
        dst[..., :3] = lrgb + dst[..., :3] * (1.0 - la)
        dst[..., 3:4] = la + dst[..., 3:4] * (1.0 - la)
        return out
    raise ValueError(f"Base must have 3 or 4 channels, got {b.shape}")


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
    if b.ndim != 3 or b.shape[2] not in (3, 4):
        raise ValueError(f"Base must have 3 or 4 channels, got {b.shape}")

    op = float(np.clip(opacity, 0.0, 1.0))
    if op <= 0.0:
        return b.copy()

    # ROI fast path for large sparse overlays (exact pixel equality, skips zero-alpha regions)
    h, w = b.shape[:2]
    if h * w >= 65536:
        bbox = _alpha_roi_slice(l[..., 3], threshold=0.0)
        if bbox is None:
            return b.copy()
        x0, y0, x1, y1 = bbox
        if (x1 - x0) * (y1 - y0) <= int(0.72 * h * w):
            return over_premult_roi(b, l[y0:y1, x0:x1], x0, y0, opacity=op)

    la = np.clip(l[..., 3:4] * op, 0.0, 1.0)
    lrgb = l[..., :3] * op

    if b.shape[2] == 3:
        return (lrgb + b * (1.0 - la)).astype(f32)
    out_rgb = lrgb + b[..., :3] * (1.0 - la)
    out_a = la + b[..., 3:4] * (1.0 - la)
    return np.concatenate([out_rgb, out_a], axis=-1).astype(f32)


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
