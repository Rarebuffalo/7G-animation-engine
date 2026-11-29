"""Procedural gouache painting engine and material generators in linear RGB."""

from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np

from core.color import f32, hex_to_linear
from renderers.python2d.camera import voronoi_blocks


def fbm_multiscale(
    h: int,
    w: int,
    scales: Sequence[float] = (96.0, 38.0, 14.0, 5.5),
    weights: Sequence[float] | None = None,
    *,
    seed: int = 0,
    aspect: float = 1.0,
) -> np.ndarray:
    """Zero-mean unit-variance isotropic/anisotropic bicubic FBM noise."""
    rng = np.random.default_rng(seed)
    if weights is None:
        weights = [0.55**i for i in range(len(scales))]
    out = np.zeros((h, w), dtype=f32)
    norm_sum = 0.0
    for sc, wt in zip(scales, weights):
        gh = max(2, int(h / max(1.0, sc)) + 3)
        gw = max(2, int(w / max(1.0, sc * aspect)) + 3)
        grid = rng.standard_normal((gh, gw)).astype(f32)
        up = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        out += float(wt) * up
        norm_sum += float(wt) ** 2
    if norm_sum > 0.0:
        out /= math.sqrt(norm_sum)
    return out


def gouache_brush_pass(
    img: np.ndarray,
    *,
    seed: int,
    stroke_angle_deg: float = 0.0,
    stroke_len_px: float = 28.0,
    dab_count: int = 260,
    contrast_jitter: float = 0.08,
    paper_tooth: float = 0.014,
) -> np.ndarray:
    """Apply vectorized directional gouache brush marks and fine cold-press paper tooth."""
    h, w = img.shape[:2]
    rng = np.random.default_rng(seed)
    out = img.astype(f32).copy()

    # Multiscale pigment mottling (avoids synthetic flat fills)
    mottle = fbm_multiscale(h, w, (84.0, 30.0, 11.0), seed=seed + 11)
    out = out * (1.0 + mottle[..., None] * 0.055)

    # Vectorized flat-brush dabs rendered at 1/2 resolution for speed & soft paint edges
    sw, sh = max(16, w // 2), max(16, h // 2)
    dab_layer = np.zeros((sh, sw, 3), dtype=f32)
    dab_mask = np.zeros((sh, sw), dtype=f32)

    cx_arr = rng.integers(0, sw, size=dab_count)
    cy_arr = rng.integers(0, sh, size=dab_count)
    len_arr = rng.uniform(stroke_len_px * 0.35, stroke_len_px * 0.85, size=dab_count)
    wid_arr = rng.uniform(max(2.0, stroke_len_px * 0.09), max(4.0, stroke_len_px * 0.22), size=dab_count)
    ang_arr = stroke_angle_deg + rng.normal(0.0, 14.0, size=dab_count)
    tint_arr = rng.normal(0.0, contrast_jitter, size=dab_count)

    # Sample underlying local pigment color at each dab center so strokes follow form
    for i in range(dab_count):
        px = int(cx_arr[i])
        py = int(cy_arr[i])
        base_col = out[min(h - 1, py * 2), min(w - 1, px * 2)]
        dab_col = np.clip(base_col * (1.0 + float(tint_arr[i])), 0.0, 1.5)
        axes = (max(2, int(len_arr[i] * 0.5)), max(1, int(wid_arr[i] * 0.5)))
        ang = float(ang_arr[i])
        cv2.ellipse(dab_layer, (px, py), axes, ang, 0, 360, [float(v) for v in dab_col], -1, cv2.LINE_AA)
        cv2.ellipse(dab_mask, (px, py), axes, ang, 0, 360, 0.42, -1, cv2.LINE_AA)

    dab_up = cv2.resize(dab_layer, (w, h), interpolation=cv2.INTER_LINEAR)
    mask_up = np.clip(cv2.resize(dab_mask, (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 0.52)[..., None]
    out = out * (1.0 - mask_up) + dab_up * mask_up

    # Fine isotropic cold-press paper tooth
    tooth = fbm_multiscale(h, w, (4.0, 2.2), weights=(0.65, 0.35), seed=seed + 97)
    out = out * (1.0 + tooth[..., None] * paper_tooth)
    return np.clip(out, 0.0, 1.5).astype(f32)


def paint_weathered_stone(
    w: int,
    h: int,
    scale: float,
    *,
    seed: int = 101,
    base_hex: str = "#4b526e",
    warm_hex: str = "#686272",
    mortar_hex: str = "#22253a",
    moss_hex: str = "#384f48",
) -> np.ndarray:
    """Paint weathered ashlar masonry courses with chiseled bevels, mineral stains, and brushwork."""
    y, x = np.mgrid[0:h, 0:w].astype(f32)
    cell_w = max(28.0, 168.0 * scale)
    cell_h = max(16.0, 76.0 * scale)

    # Irregular running-bond ashlar blocks distorted by low-frequency organic stone hand-break
    warp_x = fbm_multiscale(h, w, (72.0, 24.0), seed=seed + 1) * (8.5 * scale)
    warp_y = fbm_multiscale(h, w, (72.0, 24.0), seed=seed + 2) * (5.0 * scale)
    wx = x + warp_x
    wy = y + warp_y

    row = np.floor(wy / cell_h).astype(np.int32)
    row_offset = (row % 2).astype(f32) * (0.48 * cell_w)
    # Vary block widths gently per row via deterministic hash
    bx_coord = (wx + row_offset) / cell_w
    col = np.floor(bx_coord).astype(np.int32)
    fy = (wy / cell_h) - row
    fx = bx_coord - col

    # Edge distances to broken horizontal & vertical mortar seams
    dv = np.minimum(fx, 1.0 - fx) * (cell_w / max(1.0, cell_h))
    dh = np.minimum(fy, 1.0 - fy)
    seam_dist = np.minimum(dv, dh)

    # Deterministic per-stone hash for tone/temperature variation
    rng = np.random.default_rng(seed + 3)
    h_idx = ((row * 73856093) ^ (col * 19349663)) & 0xFF
    lut_val = rng.uniform(0.0, 1.0, size=256).astype(f32)
    lut_warm = rng.uniform(0.0, 1.0, size=256).astype(f32)
    cid = lut_val[h_idx]
    warm_w = lut_warm[h_idx]

    c_base = hex_to_linear(base_hex)
    c_warm = hex_to_linear(warm_hex)
    c_mortar = hex_to_linear(mortar_hex)
    c_moss = hex_to_linear(moss_hex)

    # Multi-tone ashlar block wash + subtle stone surface pitting
    grain = fbm_multiscale(h, w, (36.0 * scale, 12.0 * scale, 4.5), seed=seed + 17)
    stone_col = c_base[None, None, :] * (1.0 - warm_w[..., None] * 0.58) + c_warm[None, None, :] * (
        warm_w[..., None] * 0.58
    )
    stone_col = stone_col * (0.74 + 0.42 * cid[..., None] + 0.14 * grain[..., None])

    # Chiseled top block bevel highlight + darkened lower overhang shadow
    top_bevel = np.clip(1.0 - np.abs(fy - 0.08) / 0.06, 0.0, 1.0)[..., None] * 0.24
    bot_under = np.clip(1.0 - (1.0 - fy) / 0.11, 0.0, 1.0)[..., None] * 0.30
    stone_col = stone_col * (1.0 + top_bevel - bot_under)

    # Mortar crevices & darkened edge chips
    crev_mask = np.clip(1.0 - seam_dist / 0.072, 0.0, 1.0)[..., None]
    stone_col = stone_col * (1.0 - crev_mask * 0.86) + c_mortar[None, None, :] * (crev_mask * 0.86)

    # Damp moss / mineral patina concentrated near crevices and weathering pockets
    moss_noise = fbm_multiscale(h, w, (95.0, 32.0), seed=seed + 21)
    moss_mask = np.clip((moss_noise - 0.30) * 0.90, 0.0, 0.62)[..., None] * (0.35 + 0.65 * crev_mask)
    stone_col = stone_col * (1.0 - moss_mask) + c_moss[None, None, :] * moss_mask

    return gouache_brush_pass(
        stone_col,
        seed=seed + 31,
        stroke_angle_deg=8.0,
        stroke_len_px=max(14.0, 38.0 * scale),
        dab_count=280,
        contrast_jitter=0.11,
    )


def paint_aged_timber(
    w: int,
    h: int,
    scale: float,
    *,
    seed: int = 202,
    base_hex: str = "#5b3b2c",
    highlight_hex: str = "#7a533c",
    seam_hex: str = "#261816",
    plank_count: int = 6,
) -> np.ndarray:
    """Paint aged timber planks with bevel seams, warped wood grain, and gouache brushwork."""
    y, x = np.mgrid[0:h, 0:w].astype(f32)
    rng = np.random.default_rng(seed)

    plank_h = h / float(max(1, plank_count))
    plank_idx = np.clip((y / plank_h).astype(np.int32), 0, plank_count - 1)
    plank_tint = rng.uniform(0.84, 1.16, size=plank_count).astype(f32)[plank_idx]

    # Wood grain waves distorted along plank length
    grain_warp = fbm_multiscale(h, w, (180.0 * scale, 22.0 * scale), seed=seed + 5, aspect=3.5)
    grain_freq = np.sin((y / max(6.0, 14.0 * scale)) + grain_warp * 3.2) * 0.5 + 0.5

    c_base = hex_to_linear(base_hex)
    c_hi = hex_to_linear(highlight_hex)
    c_seam = hex_to_linear(seam_hex)

    wood = c_base[None, None, :] * (1.0 - grain_freq[..., None] * 0.55) + c_hi[None, None, :] * (
        grain_freq[..., None] * 0.55
    )
    wood = wood * plank_tint[..., None]

    # Plank seams + subtle wear near plank joints
    local_y = (y % plank_h) / plank_h
    seam_dist = np.minimum(local_y, 1.0 - local_y) * plank_h
    seam_mask = np.clip(1.0 - seam_dist / max(2.0, 4.5 * scale), 0.0, 1.0)[..., None]
    wood = wood * (1.0 - seam_mask * 0.85) + c_seam[None, None, :] * (seam_mask * 0.85)

    return gouache_brush_pass(
        wood,
        seed=seed + 41,
        stroke_angle_deg=2.0,
        stroke_len_px=max(16.0, 46.0 * scale),
        dab_count=220,
        contrast_jitter=0.08,
    )


def paint_aged_brass(
    w: int,
    h: int,
    scale: float,
    *,
    seed: int = 303,
    bright_hex: str = "#f0c869",
    mid_hex: str = "#a6752d",
    patina_hex: str = "#384e45",
    center: tuple[float, float] = (0.5, 0.5),
) -> np.ndarray:
    """Paint antique brushed brass with concentric lathe-turning grooves and oxidized patina."""
    y, x = np.mgrid[0:h, 0:w].astype(f32)
    cx, cy = w * center[0], h * center[1]
    dx = x - cx
    dy = y - cy
    ang = np.arctan2(dy, dx)
    rad = np.hypot(dx, dy) / max(1.0, min(w, h) * 0.5)

    # Anisotropic brushed sheen + fine lathe concentric machining rings + subtle surface scratches
    lathe = np.sin(rad * 72.0) * 0.065 + np.sin(rad * 165.0) * 0.035
    brushed = np.cos(ang * 2.0 - 0.85) * 0.28 + np.cos(ang * 6.0 + 0.4) * 0.08
    tarnish = fbm_multiscale(h, w, (64.0 * scale, 20.0 * scale, 6.0 * scale), seed=seed + 7)
    sheen = np.clip(0.46 + brushed + lathe + tarnish * 0.16, 0.0, 1.0)[..., None]

    c_bright = hex_to_linear(bright_hex)[None, None, :]
    c_mid = hex_to_linear(mid_hex)[None, None, :]
    c_patina = hex_to_linear(patina_hex)[None, None, :]

    metal = c_mid * (1.0 - sheen) + c_bright * sheen
    # Subtle verdigris & dark oil oxidation pooling in low-sheen mottled pockets
    patina_mask = np.clip((tarnish - 0.42) * 0.95, 0.0, 0.52)[..., None]
    oil_shade = np.clip(0.84 + 0.26 * np.sin(rad * 28.0 + tarnish * 4.0), 0.72, 1.08)[..., None]
    metal = (metal * (1.0 - patina_mask) + c_patina * patina_mask) * oil_shade
    return np.clip(metal, 0.0, 1.5).astype(f32)


def paint_night_clouds(
    w: int,
    h: int,
    scale: float,
    *,
    seed: int = 404,
    horizon_y_norm: float = 0.68,
    moon_center: tuple[float, float] = (0.62, 0.24),
) -> np.ndarray:
    """Paint atmospheric moonlit twilight sky and layered cel/gouache cloud deck."""
    y_norm = np.linspace(0.0, 1.0, h, dtype=f32)[:, None]
    x_norm = np.linspace(0.0, 1.0, w, dtype=f32)[None, :]

    sky_top = hex_to_linear("#121936")[None, None, :]
    sky_mid = hex_to_linear("#263466")[None, None, :]
    sky_hor = hex_to_linear("#4b5891")[None, None, :]

    t_sky = np.clip(y_norm / max(0.2, horizon_y_norm), 0.0, 1.0)[..., None]
    sky = np.where(
        t_sky < 0.55,
        sky_top * (1.0 - t_sky / 0.55) + sky_mid * (t_sky / 0.55),
        sky_mid * (1.0 - (t_sky - 0.55) / 0.45) + sky_hor * ((t_sky - 0.55) / 0.45),
    )

    # Moon glow & crisp pale disc
    mx, my = moon_center
    aspect = h / float(w)
    mdist = np.sqrt((x_norm - mx) ** 2 + ((y_norm - my) * aspect) ** 2)
    halo = np.clip(1.0 - mdist / 0.52, 0.0, 1.0) ** 2.2
    moon_col = hex_to_linear("#dfe7ff")[None, None, :]
    sky = sky + moon_col * (halo[..., None] * 0.36)
    disc_mask = np.clip((0.068 - mdist) / 0.004, 0.0, 1.0)[..., None]
    sky = sky * (1.0 - disc_mask) + hex_to_linear("#f5f7ff")[None, None, :] * disc_mask

    # Crisp night starfield in upper sky away from the bright moon halo
    rng = np.random.default_rng(seed + 71)
    for _ in range(52):
        sx = float(rng.uniform(0.08, 0.92))
        sy = float(rng.uniform(0.06, horizon_y_norm - 0.14))
        d_m = math.hypot(sx - mx, (sy - my) * aspect)
        if d_m > 0.11:
            px, py = int(sx * w), int(sy * h)
            rad = max(1, int(round((1.0 if rng.random() > 0.25 else 2.0) * scale)))
            bright = float(rng.uniform(0.28, 0.85))
            cv2.circle(sky, (px, py), rad, [float(v * bright) for v in hex_to_linear("#eef2ff")], -1, cv2.LINE_AA)

    # Layered moonlit clouds anchored to lower sky deck (avoids isolated high-altitude blobs)
    cloud_noise = fbm_multiscale(h, w, (145.0 * scale, 54.0 * scale, 20.0 * scale), seed=seed + 13, aspect=2.4)
    cloud_band = np.clip((y_norm - (horizon_y_norm - 0.22)) / 0.26, 0.0, 1.0)
    upper_gate = np.clip((y_norm - 0.22) / 0.24, 0.0, 1.0)
    density = np.clip(cloud_band * 0.92 + np.maximum(0.0, cloud_noise) * 0.38 * upper_gate, 0.0, 1.25)

    c_shadow = hex_to_linear("#263163")[None, None, :]
    c_mid = hex_to_linear("#5666a6")[None, None, :]
    c_lit = hex_to_linear("#b6c4f2")[None, None, :]

    # Stepped gouache cloud value bands with silvery moonlit top crests
    crest = np.clip(0.60 + 0.40 * np.clip(1.0 - mdist / 0.45, 0.0, 1.0), 0.60, 1.0)[..., None]
    cloud_rgb = np.where(
        density[..., None] < 0.48,
        c_shadow,
        np.where(density[..., None] < 0.84, c_mid, c_lit * crest),
    )
    cloud_alpha = np.clip((density - 0.32) / 0.32, 0.0, 0.94)[..., None]
    out = sky * (1.0 - cloud_alpha) + cloud_rgb * cloud_alpha

    return gouache_brush_pass(
        out,
        seed=seed + 51,
        stroke_angle_deg=-4.0,
        stroke_len_px=max(16.0, 42.0 * scale),
        dab_count=180,
        contrast_jitter=0.05,
        paper_tooth=0.01,
    )
