"""Minimal linear-light color pipeline (sRGB <-> Linear RGB + Cairo ARGB32 decoding)."""

from __future__ import annotations

import numpy as np

f32 = np.float32


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Convert sRGB float array in [0, 1] to linear RGB float32 via IEC 61966-2-1."""
    arr = np.clip(np.asarray(srgb, dtype=f32), 0.0, 1.0)
    return np.where(
        arr <= 0.04045,
        arr / 12.92,
        ((arr + 0.055) / 1.055) ** 2.4,
    ).astype(f32)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Convert linear RGB float array in [0, 1] to sRGB float32 via IEC 61966-2-1."""
    arr = np.clip(np.asarray(linear, dtype=f32), 0.0, 1.0)
    return np.where(
        arr <= 0.0031308,
        arr * 12.92,
        1.055 * (np.maximum(arr, 1e-12) ** (1.0 / 2.4)) - 0.055,
    ).astype(f32)


def hex_to_srgb(hex_color: str) -> np.ndarray:
    """Parse '#RRGGBB' into float32 sRGB triplet in [0, 1]."""
    h = hex_color.strip().lstrip("#")
    if len(h) != 6:
        raise ValueError(f"Expected 6-digit hex color, got {hex_color!r}")
    vals = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return np.array(vals, dtype=f32)


def hex_to_linear(hex_color: str) -> np.ndarray:
    """Parse '#RRGGBB' sRGB hex color and convert to linear RGB float32."""
    return srgb_to_linear(hex_to_srgb(hex_color))


def srgb_rgba_u8_to_linear_premult_rgba(rgba_u8: np.ndarray, *, already_premultiplied: bool = False) -> np.ndarray:
    """Convert uint8 sRGB RGBA (straight or premultiplied) to linear-RGB premultiplied float32 RGBA."""
    arr = np.asarray(rgba_u8, dtype=f32) / 255.0
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"Expected shape (H, W, 4), got {arr.shape}")

    rgb = arr[..., :3]
    alpha = np.clip(arr[..., 3:4], 0.0, 1.0)

    if already_premultiplied:
        safe_a = np.maximum(alpha, 1e-6)
        straight_srgb = np.where(alpha > 1e-6, np.clip(rgb / safe_a, 0.0, 1.0), 0.0)
    else:
        straight_srgb = np.clip(rgb, 0.0, 1.0)

    linear_rgb = srgb_to_linear(straight_srgb)
    premult_rgb = linear_rgb * alpha
    return np.concatenate([premult_rgb, alpha], axis=-1).astype(f32)


def cairo_argb32_to_linear_premult_rgba(cairo_bgra_u8: np.ndarray) -> np.ndarray:
    """Convert PyCairo ARGB32 (little-endian BGRA premultiplied sRGB uint8) to linear premultiplied RGBA float32."""
    arr = np.asarray(cairo_bgra_u8)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"Expected Cairo buffer shape (H, W, 4), got {arr.shape}")
    # Reorder little-endian BGRA -> RGBA without mutating caller buffer
    rgba_u8 = arr[..., [2, 1, 0, 3]]
    return srgb_rgba_u8_to_linear_premult_rgba(rgba_u8, already_premultiplied=True)
