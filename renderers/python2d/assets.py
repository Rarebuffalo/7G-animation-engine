"""Minimal local-asset loader for hybrid workflow (Gemini-painted plates & transparent layers)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from core.color import f32, srgb_to_linear


def _normalize_image_array(raw: np.ndarray) -> np.ndarray:
    if raw.dtype == np.uint8:
        return raw.astype(f32) / f32(255.0)
    if raw.dtype == np.uint16:
        return raw.astype(f32) / f32(65535.0)
    return np.clip(raw.astype(f32), 0.0, 1.0)


def resize_premult_rgba(rgba: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    """Resize a linear premultiplied RGBA (H, W, 4) or RGB (H, W, 3) array cleanly."""
    tw, th = int(target_size[0]), int(target_size[1])
    h, w = rgba.shape[:2]
    if (w, h) == (tw, th):
        return rgba.astype(f32)
    interp = cv2.INTER_AREA if (tw < w or th < h) else cv2.INTER_LINEAR
    return cv2.resize(rgba.astype(f32), (tw, th), interpolation=interp).astype(f32)


def load_srgb_plate(path: str | Path, target_size: tuple[int, int] | None = None) -> np.ndarray:
    """Load a local sRGB PNG/WebP plate into linear float32 RGB (H, W, 3)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Hybrid background plate not found: {p}")
    raw = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"Failed to decode image plate: {p}")

    arr = _normalize_image_array(raw)
    if arr.ndim == 2:
        rgb_srgb = np.repeat(arr[..., None], 3, axis=2)
    elif arr.shape[2] == 4:
        rgb_srgb = arr[..., 2::-1]
    else:
        rgb_srgb = arr[..., :3][..., ::-1]

    rgb_lin = srgb_to_linear(rgb_srgb).astype(f32)
    if target_size is not None:
        rgb_lin = resize_premult_rgba(rgb_lin, target_size)
    return np.clip(rgb_lin, 0.0, 1.0).astype(f32)


def load_rgba_asset(
    path: str | Path,
    target_size: tuple[int, int] | None = None,
    *,
    premultiplied_srgb: bool = False,
) -> np.ndarray:
    """Load a local transparent sRGB RGBA asset into linear premultiplied float32 RGBA (H, W, 4)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Hybrid transparent asset not found: {p}")
    raw = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"Failed to decode transparent asset: {p}")

    arr = _normalize_image_array(raw)
    if arr.ndim == 2:
        rgb_srgb = np.repeat(arr[..., None], 3, axis=2)
        alpha = np.ones(arr.shape[:2], dtype=f32)
    elif arr.shape[2] == 3:
        rgb_srgb = arr[..., ::-1]
        alpha = np.ones(arr.shape[:2], dtype=f32)
    else:
        rgb_srgb = arr[..., 2::-1]
        alpha = np.clip(arr[..., 3], 0.0, 1.0).astype(f32)

    if premultiplied_srgb:
        safe_a = np.maximum(alpha[..., None], f32(1e-5))
        rgb_srgb = np.where(alpha[..., None] > 1e-4, np.clip(rgb_srgb / safe_a, 0.0, 1.0), 0.0)

    rgb_lin = srgb_to_linear(rgb_srgb).astype(f32) * alpha[..., None]
    out = np.dstack([rgb_lin, alpha]).astype(f32)
    if target_size is not None:
        out = resize_premult_rgba(out, target_size)
        out[..., :3] = np.clip(out[..., :3], 0.0, out[..., 3:4] + f32(1e-6))
    return np.clip(out, 0.0, 1.0).astype(f32)
