"""Lightweight deterministic multiplane parallax, localized ROI wind sway, and painted steam plumes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from core.color import f32, hex_to_linear
from core.compositor import over_premult_roi


@dataclass(frozen=True)
class SteamPuffSpec:
    """Seeded deterministic specification for one repeating painted steam/smoke cluster."""

    phase_offset: float
    speed_x: float
    rise_y: float
    sway_amp: float
    sway_freq: float
    base_radius: float
    grow_scale: float
    seed: int


def horizontal_drift_offset(
    t_sec: float,
    speed_px_s: float,
    *,
    parallax: float = 1.0,
    phase_px: float = 0.0,
) -> float:
    """Compute continuous deterministic pixel scroll distance for a multiplane depth tier."""
    return float(phase_px) + float(t_sec) * float(speed_px_s) * float(parallax)


def tracking_camera_x(
    object_world_x_px: float,
    *,
    track_factor: float = 1.0,
    lead_offset_px: float = 0.0,
) -> float:
    """Separate camera tracking travel from world object motion (`0.0` = locked, `1.0` = matched tracking)."""
    return float(object_world_x_px) * float(track_factor) + float(lead_offset_px)


def pan_seamless_layer(
    layer: np.ndarray,
    offset_x_px: float,
    out_w: int,
    out_h: int,
    *,
    src_y0: int = 0,
    src_h: int | None = None,
    wrap_x: bool = True,
) -> np.ndarray:
    """Extract an `(out_h, out_w, C)` view from a linear RGB/RGBA plate scrolling seamlessly in X."""
    lh, lw = layer.shape[:2]
    y0 = max(0, min(lh - 1, int(src_y0)))
    sh = lh - y0 if src_h is None else max(1, min(lh - y0, int(src_h)))
    band = layer[y0 : y0 + sh]

    sx0 = (float(offset_x_px) % float(lw)) if wrap_x else max(0.0, min(float(lw - out_w), float(offset_x_px)))
    x_idx = (np.arange(out_w, dtype=np.float32) + np.float32(sx0))
    if wrap_x:
        x_idx = np.mod(x_idx, np.float32(lw))
    else:
        x_idx = np.clip(x_idx, 0.0, np.float32(lw - 1))

    y_idx = np.linspace(0.0, float(max(0, sh - 1)), int(out_h), dtype=np.float32)
    map_x = np.broadcast_to(x_idx[None, :], (int(out_h), int(out_w)))
    map_y = np.broadcast_to(y_idx[:, None], (int(out_h), int(out_w)))
    border = cv2.BORDER_WRAP if wrap_x else cv2.BORDER_REPLICATE
    return cv2.remap(band.astype(f32), map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=border).astype(f32)


def make_seamless_horizontal_tile(plate: np.ndarray, *, overlap_frac: float = 0.16) -> np.ndarray:
    """Convert any wide painted strip into a direction-preserving periodic horizontal tile (`W - overlap`)."""
    h, w = plate.shape[:2]
    ov = max(8, min(w // 3, int(round(w * float(overlap_frac)))))
    period_w = max(16, w - ov)
    out = plate[:, :period_w].astype(f32).copy()
    # Cross-fade the trailing `ov` columns smoothly over the leading `ov` columns so directional lighting never flips
    t = np.linspace(0.0, 1.0, ov, dtype=f32)[None, :, None]
    left_edge = plate[:, :ov].astype(f32)
    right_tail = plate[:, period_w : period_w + ov].astype(f32)
    out[:, :ov] = right_tail * (1.0 - t) + left_edge * t
    return out


def multiplane_composite(
    base_rgb: np.ndarray,
    layers: Sequence[tuple[np.ndarray, float, float, float]],
    scroll_x_px: float,
    *,
    y_band: tuple[int, int] | None = None,
) -> np.ndarray:
    """Composite ordered `(layer_rgba, parallax_factor, y_offset_px, opacity)` planes seamlessly."""
    out = np.asarray(base_rgb, dtype=f32).copy()
    fh, fw = out.shape[:2]
    for item in layers:
        layer_rgba, parallax, y_off, opacity = item
        if opacity <= 0.0:
            continue
        sh = layer_rgba.shape[0]
        dst_y = int(round(y_off))
        ry0 = max(0, dst_y)
        ry1 = min(fh, dst_y + sh)
        if ry1 <= ry0:
            continue
        sy0 = ry0 - dst_y
        vis_h = ry1 - ry0
        panned = pan_seamless_layer(
            layer_rgba,
            offset_x_px=float(scroll_x_px) * float(parallax),
            out_w=fw,
            out_h=vis_h,
            src_y0=sy0,
            src_h=vis_h,
            wrap_x=True,
        )
        out = over_premult_roi(out, panned, 0, ry0, opacity=float(opacity))
    _ = y_band
    return out


def apply_wind_sway_roi(
    layer_rgba: np.ndarray,
    t_sec: float,
    *,
    amplitude_px: float = 8.0,
    gust_speed: float = 2.2,
    wavelength_norm: float = 0.35,
    root_y_norm: float = 0.96,
    wind_dir: float = 1.0,
    phase: float = 0.0,
) -> np.ndarray:
    """Apply localized travelling wind-wave sway via `cv2.remap`, keeping roots strictly anchored."""
    h, w = layer_rgba.shape[:2]
    alpha = layer_rgba[..., 3]
    rows = np.any(alpha > 1e-4, axis=1)
    if not rows.any() or abs(amplitude_px) < 1e-3:
        return layer_rgba
    y0 = max(0, int(np.argmax(rows)) - int(math.ceil(abs(amplitude_px) + 4)))
    y1 = min(h, int(len(rows) - np.argmax(rows[::-1])) + 2)
    if y1 <= y0:
        return layer_rgba

    rh = y1 - y0
    yy_n = (np.arange(y0, y1, dtype=np.float32)[:, None] / max(1.0, float(h - 1)))
    xx_n = (np.arange(w, dtype=np.float32)[None, :] / max(1.0, float(w - 1)))

    # Roots anchored (`weight = 0` at `y >= root_y_norm`), smoothly flexible up to tips
    height_above_root = np.clip((np.float32(root_y_norm) - yy_n) / max(0.05, np.float32(root_y_norm)), 0.0, 1.0)
    weight = height_above_root ** np.float32(1.65)

    w_len = max(0.08, float(wavelength_norm))
    theta = (
        np.float32(t_sec * gust_speed + phase)
        - (xx_n / np.float32(w_len)) * np.float32(math.tau * (1.0 if wind_dir >= 0.0 else -1.0))
        + yy_n * np.float32(0.85)
    )
    wave = np.sin(theta) * np.float32(0.72) + np.sin(theta * np.float32(1.85) + np.float32(1.1)) * np.float32(0.28)
    lean = np.float32(0.35 * wind_dir)
    dx_map = np.float32(amplitude_px) * weight * (wave * np.float32(0.78) + lean)
    # Slight vertical arc compression when blades bend horizontally
    dy_map = np.abs(dx_map) * np.float32(0.18)

    map_x = np.arange(w, dtype=np.float32)[None, :] - dx_map
    map_y = np.arange(rh, dtype=np.float32)[:, None] - dy_map

    out = layer_rgba.copy()
    roi = layer_rgba[y0:y1]
    warped = cv2.remap(
        roi.astype(f32),
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0, 0.0, 0.0, 0.0),
    )
    out[y0:y1] = warped
    out[..., :3] = np.clip(out[..., :3], 0.0, out[..., 3:4] + f32(1e-6))
    return out.astype(f32)


def make_steam_plume_specs(
    rng_factory,
    *,
    count: int = 14,
    tag: str = "steam",
    speed_x_range: tuple[float, float] = (-110.0, -70.0),
    rise_y_range: tuple[float, float] = (-95.0, -55.0),
    radius_range: tuple[float, float] = (14.0, 26.0),
) -> tuple[SteamPuffSpec, ...]:
    """Build deterministic repeating steam puff specifications using `ctx.rng(...)`."""
    specs: list[SteamPuffSpec] = []
    for i in range(count):
        rng = rng_factory("steam_plume", object_id=f"{tag}_{i}")
        specs.append(
            SteamPuffSpec(
                phase_offset=float(i) / float(max(1, count)) + float(rng.uniform(-0.025, 0.025)),
                speed_x=float(rng.uniform(*speed_x_range)),
                rise_y=float(rng.uniform(*rise_y_range)),
                sway_amp=float(rng.uniform(4.0, 12.0)),
                sway_freq=float(rng.uniform(2.0, 3.8)),
                base_radius=float(rng.uniform(*radius_range)),
                grow_scale=float(rng.uniform(1.8, 2.8)),
                seed=int(rng.integers(100, 99999)),
            )
        )
    return tuple(specs)


def render_steam_plume(
    canvas_rgb: np.ndarray,
    nozzle_xy: tuple[float, float],
    specs: Sequence[SteamPuffSpec],
    t_sec: float,
    scale: float,
    *,
    cycle_sec: float = 1.65,
    wind_x_px_s: float = -120.0,
    lit_hex: str = "#ffe5be",
    mid_hex: str = "#e6cbbd",
    shadow_hex: str = "#686b8f",
    ink_hex: str = "#3d3b54",
    opacity: float = 0.84,
) -> np.ndarray:
    """Composite sculpted golden-hour anime gouache steam puffs inside a tight ROI."""
    if not specs or opacity <= 0.0:
        return canvas_rgb
    h, w = canvas_rgb.shape[:2]
    nx, ny = float(nozzle_xy[0]), float(nozzle_xy[1])
    c_lit = hex_to_linear(lit_hex)
    c_mid = hex_to_linear(mid_hex)
    c_sh = hex_to_linear(shadow_hex)
    c_ink = hex_to_linear(ink_hex)

    clusters: list[tuple[float, float, float, float, int, float]] = []
    min_x, min_y = nx, ny
    max_x, max_y = nx, ny
    for sp in specs:
        age = ((float(t_sec) / max(0.2, float(cycle_sec))) + sp.phase_offset) % 1.0
        px = nx + (sp.speed_x + wind_x_px_s) * age * scale + math.sin(age * math.tau + sp.seed) * sp.sway_amp * scale * age
        py = ny + sp.rise_y * (age ** 0.78) * scale + math.cos(age * math.pi * sp.sway_freq + sp.seed) * sp.sway_amp * 0.4 * scale
        rad = sp.base_radius * scale * (0.42 + sp.grow_scale * (age ** 0.65))
        alpha_p = math.sin(min(1.0, age / 0.12) * math.pi * 0.5) * ((1.0 - age) ** 1.08) * opacity
        if alpha_p <= 0.025 or rad < 1.5:
            continue
        clusters.append((px, py, rad, alpha_p, sp.seed, age))
        pad_r = rad * 2.2
        min_x = min(min_x, px - pad_r)
        min_y = min(min_y, py - pad_r)
        max_x = max(max_x, px + pad_r)
        max_y = max(max_y, py + pad_r)

    if not clusters:
        return canvas_rgb

    rx0 = max(0, int(math.floor(min_x)) - 4)
    ry0 = max(0, int(math.floor(min_y)) - 4)
    rx1 = min(w, int(math.ceil(max_x)) + 4)
    ry1 = min(h, int(math.ceil(max_y)) + 4)
    if rx1 <= rx0 or ry1 <= ry0:
        return canvas_rgb

    rw, rh = rx1 - rx0, ry1 - ry0
    # Split fresh crisp anime cel billows from older softly dispersed wisps
    fresh_layer = np.zeros((rh, rw, 4), dtype=f32)
    trail_layer = np.zeros((rh, rw, 4), dtype=f32)
    clusters.sort(key=lambda item: item[2], reverse=True)

    for px, py, rad, alpha_p, s_id, age in clusters:
        lx, ly = px - rx0, py - ry0
        target = fresh_layer if age < 0.42 else trail_layer
        # Multi-lobe cauliflower silhouette: crisp outer ink-tint ring (fresh), cool shaded belly, mid body, warm sun crown
        lobes = [
            (-rad * 0.26, rad * 0.19, rad * 0.86, c_sh, alpha_p * 0.84),
            (-rad * 0.48, rad * 0.05, rad * 0.54, c_sh, alpha_p * 0.72),
            (0.0, 0.0, rad * 0.92, c_mid, alpha_p * 0.90),
            (rad * 0.34, -rad * 0.14, rad * 0.62, c_mid, alpha_p * 0.86),
            (rad * 0.22, -rad * 0.24, rad * 0.66, c_lit, alpha_p * 0.95),
            (-rad * 0.10, -rad * 0.32, rad * 0.44, c_lit, alpha_p * 0.88),
        ]
        # Subtle delicate painter's contour rim on fresh billowing exhaust close to chimney
        if age < 0.36:
            tmp_rim = np.zeros((rh, rw), dtype=f32)
            for ox_l, oy_l, lr, _, _ in lobes[:3]:
                ax_m = max(2, int(round(lr * 1.06)))
                ax_n = max(2, int(round(lr * 0.90)))
                cv2.ellipse(tmp_rim, (int(round(lx + ox_l)), int(round(ly + oy_l))), (ax_m, ax_n), float((s_id % 31) - 15), 0.0, 360.0, 1.0, max(1, int(round(1.5 * scale))), cv2.LINE_AA)
            a_rim = tmp_rim * np.float32(alpha_p * 0.24 * (1.0 - age / 0.36))
            inv_r = 1.0 - a_rim[..., None]
            target[..., :3] = target[..., :3] * inv_r + c_ink[None, None, :] * a_rim[..., None]
            target[..., 3:4] = a_rim[..., None] + target[..., 3:4] * inv_r

        for sub_idx, (ox_l, oy_l, lr, col_lin, a_l) in enumerate(lobes):
            tmp = np.zeros((rh, rw), dtype=f32)
            ax_major = max(2, int(round(lr * (1.08 + 0.09 * math.sin(s_id + sub_idx)))))
            ax_minor = max(2, int(round(lr * (0.86 + 0.08 * math.cos(s_id + sub_idx)))))
            ang = float(((s_id + sub_idx * 11) % 39) - 19)
            cv2.ellipse(tmp, (int(round(lx + ox_l)), int(round(ly + oy_l))), (ax_major, ax_minor), ang, 0.0, 360.0, 1.0, -1, cv2.LINE_AA)
            a_mask = tmp * np.float32(a_l)
            inv = 1.0 - a_mask[..., None]
            target[..., :3] = target[..., :3] * inv + (col_lin[None, None, :] * a_mask[..., None])
            target[..., 3:4] = a_mask[..., None] + target[..., 3:4] * inv

    fresh_layer = cv2.GaussianBlur(fresh_layer, (0, 0), max(0.55, 1.15 * scale))
    trail_layer = cv2.GaussianBlur(trail_layer, (0, 0), max(1.0, 2.75 * scale))
    out = over_premult_roi(canvas_rgb, trail_layer, rx0, ry0)
    return over_premult_roi(out, fresh_layer, rx0, ry0)
