"""Shared staging, lighting-integration, and dust helpers for 003_astronomer_discovery."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.color import f32, hex_to_linear
from core.context import RenderContext
from renderers.python2d import add_lantern_illumination, add_surface_rim_highlight, render_dust_motes


def assets_prepared_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "assets" / "prepared"


def crop_zoom_plate(
    plate: np.ndarray,
    out_w: int,
    out_h: int,
    zoom: float,
    focus_u: float = 0.5,
    focus_v: float = 0.5,
) -> tuple[np.ndarray, float, float, int, int]:
    """Crop and resize a background/foreground plate smoothly for camera push/pan."""
    ph, pw = plate.shape[:2]
    cw = max(16, int(round(pw / max(1.0, zoom))))
    ch = max(16, int(round(ph / max(1.0, zoom))))
    ox = max(0, min(pw - cw, int(round((pw - cw) * focus_u))))
    oy = max(0, min(ph - ch, int(round((ph - ch) * focus_v))))
    cropped = cv2.resize(plate[oy : oy + ch, ox : ox + cw], (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    return cropped, float(ox), float(oy), cw, ch


def paint_character_wall_shadow(
    bg_linear: np.ndarray,
    *,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    opacity: float = 0.34,
) -> np.ndarray:
    """Softly darken the stone wall behind the astronomer to ground figure-ground separation."""
    h, w = bg_linear.shape[:2]
    x0 = max(0, int(cx - rx * 1.6))
    x1 = min(w, int(cx + rx * 1.6))
    y0 = max(0, int(cy - ry * 1.6))
    y1 = min(h, int(cy + ry * 1.6))
    if x1 <= x0 or y1 <= y0:
        return bg_linear
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(f32)
    d = np.hypot((xx - cx) / max(8.0, rx), (yy - cy) / max(8.0, ry))
    mask = np.clip(1.0 - d, 0.0, 1.0) ** 1.6
    att = np.clip(mask * opacity, 0.0, 0.65)[..., None]
    sh_col = hex_to_linear("#16152b")[None, None, :]
    out = bg_linear.copy()
    patch = out[y0:y1, x0:x1]
    out[y0:y1, x0:x1] = patch * (1.0 - att) + sh_col * (att * 0.25)
    return out.astype(f32)


def grade_character_layer_rgba(
    char_rgba: np.ndarray,
    *,
    scale: float,
    cool_rim_strength: float = 0.22,
    warm_rim_strength: float = 0.0,
    warm_wash_strength: float = 0.0,
) -> np.ndarray:
    """Apply subtle atmospheric light wrap (cool indigo moonlight + reactive warm astrolabe glow) to a character ROI."""
    alpha = char_rgba[..., 3]
    if not np.any(alpha > 1e-4):
        return char_rgba
    rgb = char_rgba[..., :3].copy()
    if warm_wash_strength > 0.0:
        h, w = rgb.shape[:2]
        xn = np.linspace(0.0, 1.0, w, dtype=f32)[None, :, None]
        # Stronger warm golden bounce on the right side facing the astrolabe light
        right_grad = np.clip((xn - 0.22) / 0.78, 0.0, 1.0) ** 1.3
        c_warm = hex_to_linear("#ffb34d")[None, None, :]
        rgb = rgb * (1.0 + c_warm * (right_grad * warm_wash_strength * 0.62))
        rgb = np.clip(rgb, 0.0, alpha[..., None] + f32(1e-6))

    if cool_rim_strength > 0.0:
        rgb = add_surface_rim_highlight(
            rgb, alpha, dir_xy=(-0.65, -0.75), rim_hex="#8ea8e6",
            width_px=max(1.2, 2.4 * scale), strength=cool_rim_strength,
        )
    if warm_rim_strength > 0.0:
        rgb = add_surface_rim_highlight(
            rgb, alpha, dir_xy=(0.85, -0.25), rim_hex="#ffc166",
            width_px=max(1.4, 3.2 * scale), strength=warm_rim_strength,
        )
    return np.dstack([np.clip(rgb, 0.0, alpha[..., None] + f32(1e-6)), alpha]).astype(f32)


def make_dust_specs(ctx: RenderContext, count: int = 24, tag: str = "dust") -> tuple[tuple[float, float, float, float, float], ...]:
    specs = []
    for i in range(count):
        rng = ctx.rng("dust", object_id=f"{tag}_{i}")
        specs.append((
            float(rng.uniform(0.08, 0.94)),
            float(rng.uniform(0.10, 0.85)),
            float(rng.uniform(0.025, 0.065)),
            float(rng.uniform(1.4, 3.0)),
            float(rng.uniform(0.0, math.tau)),
        ))
    return tuple(specs)


def apply_warm_side_glow_and_dust(
    frame_rgb: np.ndarray,
    ctx: RenderContext,
    style: Any,
    dust_specs: tuple[tuple[float, float, float, float, float], ...],
    t_cam: float,
    *,
    left_candle_intensity: float = 0.26,
    right_golden_intensity: float = 0.0,
) -> np.ndarray:
    """Add soft candle bounce from left desk and reactive golden glow from off-screen right."""
    out = frame_rgb
    if left_candle_intensity > 0.0:
        out = add_lantern_illumination(
            out,
            ctx.width * 0.04,
            ctx.height * 0.64,
            radius_px=max(80.0, 480.0 * ctx.scale),
            warm_hex="#ff9f40",
            intensity=left_candle_intensity,
            core_hex="#ffe2a3",
        )
    if right_golden_intensity > 0.0:
        out = add_lantern_illumination(
            out,
            ctx.width * 1.02,
            ctx.height * 0.44,
            radius_px=max(120.0, 860.0 * ctx.scale),
            warm_hex="#ffb045",
            intensity=right_golden_intensity,
            core_hex="#ffe6ad",
        )
    return render_dust_motes(
        out,
        dust_specs,
        t_cam,
        ctx.scale,
        lantern_xy=(ctx.width * 0.85, ctx.height * 0.48),
        lantern_radius=max(100.0, 620.0 * ctx.scale),
        warm_hex=style.palette.accent_core,
        cool_hex=style.palette.key_cool,
    )
