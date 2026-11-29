"""Minimal linear-light color pipeline (sRGB <-> Linear RGB + Cairo ARGB32 decoding)."""

from __future__ import annotations

import numpy as np

f32 = np.float32

_ALPHA_U8_F32: np.ndarray | None = None
_STRAIGHT_SRGB_U8_LUT: np.ndarray | None = None
_PREMULT_SRGB_U8_2D_LUT: np.ndarray | None = None


def _ensure_u8_luts() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lazily initialize exact 1D straight and 2D alpha-aware premultiplied 8-bit sRGB LUTs (~258 KiB)."""
    global _ALPHA_U8_F32, _STRAIGHT_SRGB_U8_LUT, _PREMULT_SRGB_U8_2D_LUT
    if _PREMULT_SRGB_U8_2D_LUT is not None:
        assert _ALPHA_U8_F32 is not None and _STRAIGHT_SRGB_U8_LUT is not None
        return _ALPHA_U8_F32, _STRAIGHT_SRGB_U8_LUT, _PREMULT_SRGB_U8_2D_LUT

    u8 = np.arange(256, dtype=np.uint8)
    alpha_f = (u8.astype(f32) / 255.0).astype(f32)
    straight_lin = srgb_to_linear(alpha_f)

    # 2D lookup table indexed as lut[alpha_u8, premult_val_u8] -> linear premultiplied float32
    a_grid = alpha_f[:, None]
    v_grid = alpha_f[None, :]
    safe_a = np.maximum(a_grid, 1e-6)
    straight_grid = np.where(a_grid > 1e-6, np.clip(v_grid / safe_a, 0.0, 1.0), 0.0)
    premult_lin_2d = (srgb_to_linear(straight_grid) * a_grid).astype(f32)
    premult_lin_2d[0, :] = 0.0

    _ALPHA_U8_F32 = alpha_f
    _STRAIGHT_SRGB_U8_LUT = straight_lin
    _PREMULT_SRGB_U8_2D_LUT = premult_lin_2d
    return alpha_f, straight_lin, premult_lin_2d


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
    raw = np.asarray(rgba_u8)
    if raw.ndim != 3 or raw.shape[2] != 4:
        raise ValueError(f"Expected shape (H, W, 4), got {raw.shape}")

    if raw.dtype == np.uint8:
        alpha_lut, straight_lut, premult_2d = _ensure_u8_luts()
        h, w = raw.shape[:2]
        out = np.empty((h, w, 4), dtype=f32)
        a_u8 = raw[..., 3]
        out[..., 3] = alpha_lut[a_u8]
        if already_premultiplied:
            out[..., 0] = premult_2d[a_u8, raw[..., 0]]
            out[..., 1] = premult_2d[a_u8, raw[..., 1]]
            out[..., 2] = premult_2d[a_u8, raw[..., 2]]
        else:
            a_f = out[..., 3:4]
            out[..., :3] = straight_lut[raw[..., :3]] * a_f
        return out

    arr = np.asarray(raw, dtype=f32) / 255.0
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
    if arr.dtype == np.uint8:
        alpha_lut, _, premult_2d = _ensure_u8_luts()
        h, w = arr.shape[:2]
        out = np.empty((h, w, 4), dtype=f32)
        a_u8 = arr[..., 3]
        # BGRA [0,1,2,3] -> RGBA [2,1,0,3] via 2D alpha-aware premult lookup without copy
        out[..., 0] = premult_2d[a_u8, arr[..., 2]]
        out[..., 1] = premult_2d[a_u8, arr[..., 1]]
        out[..., 2] = premult_2d[a_u8, arr[..., 0]]
        out[..., 3] = alpha_lut[a_u8]
        return out
    rgba_u8 = arr[..., [2, 1, 0, 3]]
    return srgb_rgba_u8_to_linear_premult_rgba(rgba_u8, already_premultiplied=True)
