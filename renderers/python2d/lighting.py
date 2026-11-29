"""Linear-light illumination, contact shadows, volumetric shafts, bokeh, and 35mm finishing."""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Sequence

import cv2
import numpy as np

from core.color import f32, hex_to_linear


@lru_cache(maxsize=12)
def _cached_vignette_mask(h: int, w: int, vignette_amt: float) -> np.ndarray:
    """Cache immutable read-only vignette multiplier tensor `(h, w, 1)`."""
    y_n = np.linspace(-1.0, 1.0, h, dtype=f32)[:, None]
    x_n = np.linspace(-1.0, 1.0, w, dtype=f32)[None, :]
    r2 = x_n * x_n + (y_n * 0.92) ** 2
    vig = np.clip(1.0 - vignette_amt * (r2 * 0.55), 0.55, 1.0)[..., None].astype(f32)
    vig.setflags(write=False)
    return vig


def _lum(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def _fast_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.3:
        return arr
    if sigma > 12.0:
        q = 2 if sigma < 26.0 else 4
        h, w = arr.shape[:2]
        sm = cv2.resize(arr, (max(2, w // q), max(2, h // q)), interpolation=cv2.INTER_AREA)
        sm = cv2.GaussianBlur(sm, (0, 0), sigma / q)
        return cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(arr, (0, 0), sigma)


def apply_directional_and_ambient(
    linear_rgb: np.ndarray,
    *,
    ambient_hex: str = "#22294a",
    ambient_strength: float = 0.25,
    key_hex: str = "#a6bef2",
    key_dir_xy: tuple[float, float] = (0.7, -0.7),
    key_strength: float = 0.85,
) -> np.ndarray:
    """Modulate a linear-RGB surface by directional gradient + colored shadow ambient fill."""
    h, w = linear_rgb.shape[:2]
    yn, xn = np.mgrid[0:h, 0:w].astype(f32)
    xn = (xn / max(1, w - 1)) * 2.0 - 1.0
    yn = (yn / max(1, h - 1)) * 2.0 - 1.0

    dx, dy = key_dir_xy
    norm = max(1e-6, math.hypot(dx, dy))
    proj = (xn * (dx / norm) + yn * (dy / norm)) * 0.5 + 0.5
    light_field = hex_to_linear(ambient_hex)[None, None, :] * ambient_strength + hex_to_linear(key_hex)[
        None, None, :
    ] * (key_strength * np.clip(proj[..., None], 0.0, 1.0))
    return (linear_rgb * light_field).astype(f32)


def _alpha_bbox(alpha: np.ndarray, threshold: float = 1e-7) -> tuple[int, int, int, int] | None:
    rows = np.any(alpha > threshold, axis=1)
    if not rows.any():
        return None
    cols = np.any(alpha > threshold, axis=0)
    y0 = int(np.argmax(rows))
    y1 = int(len(rows) - np.argmax(rows[::-1]))
    x0 = int(np.argmax(cols))
    x1 = int(len(cols) - np.argmax(cols[::-1]))
    return x0, y0, x1, y1


def add_surface_rim_highlight(
    linear_rgb: np.ndarray,
    occluder_alpha: np.ndarray,
    *,
    dir_xy: tuple[float, float] = (0.7, -0.7),
    rim_hex: str = "#9eb8eb",
    width_px: float = 3.5,
    strength: float = 0.42,
) -> np.ndarray:
    """Catch directional rim light along a surface silhouette border toward dir_xy."""
    h, w = linear_rgb.shape[:2]
    dx, dy = float(dir_xy[0]), float(dir_xy[1])
    norm = max(1e-6, math.hypot(dx, dy))
    sx = -(dx / norm) * width_px
    sy = -(dy / norm) * width_px
    c_rim = hex_to_linear(rim_hex)[None, None, :]

    bbox = _alpha_bbox(occluder_alpha)
    if bbox is None:
        return linear_rgb.astype(f32).copy()
    x0, y0, x1, y1 = bbox
    blur_sig = max(0.8, width_px * 0.35)
    pad = int(math.ceil(max(abs(sx), abs(sy)) + blur_sig * 4.5)) + 4
    rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
    rx1, ry1 = min(w, x1 + pad), min(h, y1 + pad)
    rw, rh = rx1 - rx0, ry1 - ry0

    if rw * rh < int(0.75 * w * h):
        M = np.float32([[1.0, 0.0, sx], [0.0, 1.0, sy]])
        a_roi = occluder_alpha[ry0:ry1, rx0:rx1].astype(f32)
        shifted = cv2.warpAffine(a_roi, M, (rw, rh), borderMode=cv2.BORDER_REPLICATE)
        edge = np.clip(a_roi * (1.0 - np.clip(shifted, 0.0, 1.0)), 0.0, 1.0)
        edge = _fast_blur(edge, blur_sig)[..., None]
        out = linear_rgb.astype(f32).copy()
        patch = out[ry0:ry1, rx0:rx1]
        out[ry0:ry1, rx0:rx1] = patch + c_rim * (edge * strength) * (1.0 - np.clip(patch, 0.0, 1.0) * 0.35)
        return out

    M = np.float32([[1.0, 0.0, sx], [0.0, 1.0, sy]])
    shifted = cv2.warpAffine(occluder_alpha.astype(f32), M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    edge = np.clip(occluder_alpha.astype(f32) * (1.0 - np.clip(shifted, 0.0, 1.0)), 0.0, 1.0)
    edge = _fast_blur(edge, blur_sig)[..., None]
    return (linear_rgb + c_rim * (edge * strength) * (1.0 - np.clip(linear_rgb, 0.0, 1.0) * 0.35)).astype(f32)


def add_lantern_illumination(
    linear_rgb: np.ndarray,
    lx: float,
    ly: float,
    radius_px: float,
    *,
    warm_hex: str = "#ff9d3b",
    intensity: float = 0.72,
    core_hex: str = "#ffe3a8",
) -> np.ndarray:
    """Add localized inverse-falloff warm lantern light coupled to surface luminance in linear light."""
    h, w = linear_rgb.shape[:2]
    x0 = max(0, int(lx - radius_px * 1.1))
    x1 = min(w, int(lx + radius_px * 1.1))
    y0 = max(0, int(ly - radius_px * 1.1))
    y1 = min(h, int(ly + radius_px * 1.1))
    if x1 <= x0 or y1 <= y0:
        return linear_rgb

    out = linear_rgb.copy()
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(f32)
    d = np.hypot(xx - lx, yy - ly) / max(1.0, radius_px)
    falloff = np.clip(1.0 - d, 0.0, 1.0) ** 2.1
    core = np.clip(1.0 - d * 3.4, 0.0, 1.0) ** 2.4

    c_warm = hex_to_linear(warm_hex)[None, None, :]
    c_core = hex_to_linear(core_hex)[None, None, :]
    patch = out[y0:y1, x0:x1]
    # Preserve deep crevices via surface-luminance coupling while lifting lit faces organically
    surf_l = np.clip(_lum(np.clip(patch, 0.0, 1.0)) * 3.2 + 0.18, 0.18, 1.0)[..., None]
    lit = patch * (1.0 + c_warm * (falloff[..., None] * intensity * 1.45))
    scatter = c_warm * (falloff[..., None] * intensity * 0.11 * surf_l) + c_core * (core[..., None] * intensity * 0.40)
    out[y0:y1, x0:x1] = lit + scatter * (1.0 - np.clip(lit, 0.0, 1.0))
    return out.astype(f32)


def project_contact_shadow(
    base_linear: np.ndarray,
    occluder_alpha: np.ndarray,
    *,
    shift_x: float,
    shift_y: float,
    blur_sigma: float,
    shadow_hex: str = "#161933",
    opacity: float = 0.62,
) -> np.ndarray:
    """Cast a coherent directional contact shadow from an occluder's alpha silhouette."""
    h, w = base_linear.shape[:2]
    c_sh = hex_to_linear(shadow_hex)[None, None, :]
    bbox = _alpha_bbox(occluder_alpha)
    if bbox is None or opacity <= 0.0:
        return base_linear.astype(f32).copy()

    x0, y0, x1, y1 = bbox
    pad = int(math.ceil(max(0.0, float(blur_sigma)) * 4.5)) + 6
    dx0 = max(0, int(math.floor(x0 + shift_x)) - pad)
    dy0 = max(0, int(math.floor(y0 + shift_y)) - pad)
    dx1 = min(w, int(math.ceil(x1 + shift_x)) + pad)
    dy1 = min(h, int(math.ceil(y1 + shift_y)) + pad)
    if dx1 <= dx0 or dy1 <= dy0:
        return base_linear.astype(f32).copy()

    rw, rh = dx1 - dx0, dy1 - dy0
    if rw * rh < int(0.75 * w * h):
        # Shift cropped non-zero source region directly into destination ROI coordinates (exact match)
        sx0 = max(0, x0 - 2)
        sy0 = max(0, y0 - 2)
        sx1 = min(w, x1 + 2)
        sy1 = min(h, y1 + 2)
        M = np.float32([[1.0, 0.0, shift_x + (sx0 - dx0)], [0.0, 1.0, shift_y + (sy0 - dy0)]])
        shifted = cv2.warpAffine(
            occluder_alpha[sy0:sy1, sx0:sx1].astype(f32), M, (rw, rh), borderMode=cv2.BORDER_CONSTANT
        )
        soft = np.clip(_fast_blur(shifted, blur_sigma), 0.0, 1.0)[..., None] * opacity
        out = base_linear.astype(f32).copy()
        patch = out[dy0:dy1, dx0:dx1]
        out[dy0:dy1, dx0:dx1] = patch * (1.0 - soft) + patch * c_sh * soft
        return out

    M = np.float32([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y]])
    shifted = cv2.warpAffine(occluder_alpha.astype(f32), M, (w, h), borderMode=cv2.BORDER_CONSTANT)
    soft = np.clip(_fast_blur(shifted, blur_sigma), 0.0, 1.0)[..., None] * opacity
    return (base_linear * (1.0 - soft) + base_linear * c_sh * soft).astype(f32)


def add_volumetric_shaft(
    linear_rgb: np.ndarray,
    quad_pts: Sequence[tuple[float, float]],
    *,
    color_hex: str = "#8eaee8",
    intensity: float = 0.16,
    soft_px: float = 28.0,
    seed: int = 0,
) -> np.ndarray:
    """Blend a soft streaked atmospheric light shaft from a 4-point screen quad."""
    h, w = linear_rgb.shape[:2]
    q = np.asarray(quad_pts, dtype=np.float64)
    pad = int(math.ceil(max(0.0, float(soft_px)) * 4.5)) + 8
    rx0 = max(0, ((int(math.floor(float(q[:, 0].min()))) - pad) // 4) * 4)
    ry0 = max(0, ((int(math.floor(float(q[:, 1].min()))) - pad) // 4) * 4)
    rx1 = min(w, ((int(math.ceil(float(q[:, 0].max()))) + pad + 3) // 4) * 4)
    ry1 = min(h, ((int(math.ceil(float(q[:, 1].max()))) + pad + 3) // 4) * 4)
    if rx1 <= rx0 or ry1 <= ry0:
        return linear_rgb.astype(f32).copy()

    rw, rh = rx1 - rx0, ry1 - ry0
    mask = np.zeros((rh, rw), dtype=f32)
    poly_local = np.asarray(quad_pts, dtype=np.int32) - np.array([[rx0, ry0]], dtype=np.int32)
    cv2.fillPoly(mask, [poly_local], 1.0, cv2.LINE_AA)
    mask = _fast_blur(mask, soft_px)

    top = (q[0] + q[1]) * 0.5
    bot = (q[2] + q[3]) * 0.5
    d = bot - top
    d_len = max(1e-5, math.hypot(d[0], d[1]))
    nrm = np.array([-d[1] / d_len, d[0] / d_len], dtype=f32)

    yy, xx = np.mgrid[ry0:ry1, rx0:rx1].astype(f32)
    u = (xx - float(top[0])) * nrm[0] + (yy - float(top[1])) * nrm[1]
    rng = np.random.default_rng(seed)
    noise_1d = rng.standard_normal(256).astype(f32)
    noise_1d = np.convolve(noise_1d, np.hanning(9) / 4.5, mode="same").astype(f32)
    uu = np.clip((u + w * 0.4) / max(1.0, w * 0.8) * 255.0, 0.0, 255.0)
    streaks = np.interp(uu.ravel(), np.arange(256), noise_1d).reshape(rh, rw).astype(f32)

    beam = np.clip(mask * (1.0 + 0.28 * streaks), 0.0, 1.0)[..., None] * intensity
    c_beam = hex_to_linear(color_hex)[None, None, :]
    out = linear_rgb.astype(f32).copy()
    patch = out[ry0:ry1, rx0:rx1]
    out[ry0:ry1, rx0:rx1] = patch + c_beam * beam * (1.0 - np.clip(patch, 0.0, 1.0) * 0.45)
    return out


def render_dust_motes(
    linear_rgb: np.ndarray,
    dust_specs: Sequence[tuple[float, float, float, float, float]],
    t_sec: float,
    scale: float,
    *,
    lantern_xy: tuple[float, float],
    lantern_radius: float,
    warm_hex: str = "#ffd28a",
    cool_hex: str = "#a6c2f0",
) -> np.ndarray:
    """Render deterministic drifting dust motes that catch warm lantern light when nearby."""
    h, w = linear_rgb.shape[:2]
    layer = np.zeros((h, w, 3), dtype=f32)
    c_warm = hex_to_linear(warm_hex)
    c_cool = hex_to_linear(cool_hex)
    lx, ly = lantern_xy

    for x0, y0, spd, rad_base, phase in dust_specs:
        px = (x0 * w) + math.sin(t_sec * 1.1 + phase) * (22.0 * scale)
        py = ((y0 - spd * t_sec) % 1.0) * h
        r = max(1, int(round(rad_base * scale)))

        d_lan = math.hypot(px - lx, py - ly) / max(1.0, lantern_radius)
        warm_w = max(0.0, min(1.0, 1.0 - d_lan)) ** 1.4
        alpha = (0.28 + 0.55 * warm_w) * (0.7 + 0.3 * math.sin(t_sec * 2.6 + phase))
        col = c_cool * (1.0 - warm_w) + c_warm * warm_w
        cv2.circle(layer, (int(round(px)), int(round(py))), r, [float(v * alpha) for v in col], -1, cv2.LINE_AA)

    layer = cv2.GaussianBlur(layer, (0, 0), max(0.8, 1.4 * scale))
    return (linear_rgb + layer).astype(f32)


def disc_aperture_kernel(radius_px: float, rim_weight: float = 0.22) -> np.ndarray:
    rad = max(1.0, float(radius_px))
    n = int(math.ceil(rad)) * 2 + 1
    y, x = np.mgrid[:n, :n] - n // 2
    d = np.hypot(x, y)
    k = np.clip(rad + 0.5 - d, 0.0, 1.0) * (1.0 + rim_weight * np.clip(d / rad, 0.0, 1.0) ** 4)
    s = float(k.sum())
    return (k / max(s, 1e-8)).astype(f32)


def apply_disc_bokeh(layer_rgba: np.ndarray, radius_px: float, *, chromatic_px: float = 0.8) -> np.ndarray:
    """Apply circular-aperture lens defocus and subtle lateral chromatic shift to foreground RGBA."""
    if radius_px <= 0.6:
        return layer_rgba
    kernel = disc_aperture_kernel(radius_px)
    out = cv2.filter2D(layer_rgba.astype(f32), -1, kernel, borderType=cv2.BORDER_REPLICATE)
    if chromatic_px > 0.0:
        h, w = out.shape[:2]
        for ch, shift in ((0, chromatic_px), (2, -chromatic_px)):
            M = np.float32([[1.0, 0.0, shift], [0.0, 1.0, 0.0]])
            out[..., ch] = cv2.warpAffine(out[..., ch], M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return out.astype(f32)


def apply_film_finishing(
    linear_rgb: np.ndarray,
    frame_idx: int,
    seed: int,
    scale: float,
    *,
    halation_thresh: float = 0.68,
    halation_amt: float = 0.14,
    grain_amt: float = 0.0085,
    vignette_amt: float = 0.22,
) -> np.ndarray:
    """Apply restrained highlight halation, optical vignette, and perceptual silver-halide film grain."""
    img = np.array(linear_rgb, dtype=f32, copy=True)
    h, w = img.shape[:2]

    # 1. Subtle warm highlight halation around bright apertures/lantern core
    if halation_amt > 0.0:
        hi = img - halation_thresh
        np.maximum(hi, 0.0, out=hi)
        if float(hi.max()) > 1e-6:
            halo = _fast_blur(hi, max(2.0, 16.0 * scale))
            np.multiply(halo, 0.65, out=halo)
            halo2 = _fast_blur(hi, max(4.0, 44.0 * scale))
            np.multiply(halo2, 0.35, out=halo2)
            np.add(halo, halo2, out=halo)
            del halo2, hi
            tint = np.array([1.15 * halation_amt, 0.92 * halation_amt, 0.72 * halation_amt], dtype=f32)[None, None, :]
            np.multiply(halo, tint, out=halo)
            np.add(img, halo, out=img)
            del halo

    # 2. Gentle optical vignette (immutable resolution-cached mask, in-place multiply)
    if vignette_amt > 0.0:
        vig = _cached_vignette_mask(h, w, float(vignette_amt))
        np.multiply(img, vig, out=img)

    # Soft highlight shoulder evaluated strictly on above-knee highlights
    knee = 0.85
    over_mask = img > knee
    if bool(over_mask.any()):
        over = img[over_mask] - f32(knee)
        img[over_mask] = f32(knee) + f32(0.14) * np.tanh(over / f32(0.14))
    np.clip(img, 0.0, 1.0, out=img)

    # 3. Perceptual-domain silver-halide grain using preallocated buffers via NumPy out=
    if grain_amt > 0.0:
        rng = np.random.default_rng(abs(int(seed)) * 31337 + int(frame_idx) * 997)
        noise = rng.normal(0.0, 1.0, size=(h, w, 1)).astype(f32)
        img_p = np.empty_like(img)
        np.power(img, f32(1.0 / 2.2), out=img_p)
        L_p = (img_p[..., 0] * f32(0.2126) + img_p[..., 1] * f32(0.7152) + img_p[..., 2] * f32(0.0722))[..., None]
        env = L_p * f32(-0.78)
        np.add(env, f32(1.0), out=env)
        np.multiply(env, L_p, out=env)
        np.multiply(env, f32(1.15), out=env)
        np.add(env, f32(0.35), out=env)
        np.clip(env, f32(0.25), f32(0.95), out=env)
        np.multiply(env, f32(grain_amt), out=env)
        np.multiply(noise, env, out=noise)
        np.add(img_p, noise, out=img_p)
        np.clip(img_p, 0.0, 1.0, out=img_p)
        np.power(img_p, f32(2.2), out=img)
        np.clip(img, 0.0, 1.0, out=img)

    return img
