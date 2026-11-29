"""Visual QA utilities: PNG stills, 1:1 actual-pixel crops, and contact sheets."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw

from core.compositor import linear_rgb_to_srgb_u8


def save_still_png(linear_rgb: np.ndarray, out_path: Path) -> Path:
    """Explicitly convert linear-RGB float32 frame to sRGB uint8 and save as PNG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    u8 = linear_rgb_to_srgb_u8(linear_rgb)
    Image.fromarray(u8, mode="RGB").save(out_path)
    return out_path


def extract_crop_u8(srgb_u8: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
    """Extract a 1:1 pixel crop clamped cleanly to frame bounds."""
    fh, fw = srgb_u8.shape[:2]
    if w <= 0 or h <= 0:
        raise ValueError(f"Crop width/height must be positive, got {w}x{h}")
    x0 = max(0, min(x, max(0, fw - w)))
    y0 = max(0, min(y, max(0, fh - h)))
    x1 = min(fw, x0 + w)
    y1 = min(fh, y0 + h)
    return srgb_u8[y0:y1, x0:x1].copy()


def save_crop_png(linear_rgb: np.ndarray, x: int, y: int, w: int, h: int, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    srgb_u8 = linear_rgb_to_srgb_u8(linear_rgb)
    crop = extract_crop_u8(srgb_u8, x, y, w, h)
    Image.fromarray(crop, mode="RGB").save(out_path)
    return out_path


def save_contact_sheet(
    frames_linear: Sequence[np.ndarray],
    labels: Sequence[str],
    out_path: Path,
    *,
    cols: int = 4,
    thumb_width: int = 270,
) -> Path:
    """Build a labeled sequential QA contact sheet from linear-RGB frames."""
    if not frames_linear:
        raise ValueError("frames_linear must not be empty")
    if len(frames_linear) != len(labels):
        raise ValueError("frames_linear and labels must have equal length")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fh, fw = frames_linear[0].shape[:2]
    thumb_h = max(1, int(round(fh * (thumb_width / float(fw)))))
    rows = (len(frames_linear) + cols - 1) // cols
    pad = 12
    label_h = 24

    sheet_w = cols * (thumb_width + pad) + pad
    sheet_h = rows * (thumb_h + label_h + pad) + pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), color=(18, 20, 26))
    draw = ImageDraw.Draw(sheet)

    for idx, (frame_lin, label) in enumerate(zip(frames_linear, labels)):
        r = idx // cols
        c = idx % cols
        ox = pad + c * (thumb_width + pad)
        oy = pad + r * (thumb_h + label_h + pad)
        u8 = linear_rgb_to_srgb_u8(frame_lin)
        thumb = Image.fromarray(u8, mode="RGB").resize((thumb_width, thumb_h), Image.Resampling.LANCZOS)
        sheet.paste(thumb, (ox, oy))
        draw.text((ox + 4, oy + thumb_h + 4), label, fill=(235, 225, 195))

    sheet.save(out_path)
    return out_path
