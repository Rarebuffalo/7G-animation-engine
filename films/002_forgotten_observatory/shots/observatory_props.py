"""Shared hero props, architecture, and storyteller workshop clutter for 002_forgotten_observatory."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from core.color import f32, hex_to_linear
from core.compositor import over_premult
from core.context import RenderContext
from renderers.python2d import (
    LocalizedCel,
    add_surface_rim_highlight,
    apply_directional_and_ambient,
    boil_points,
    catmull_rom_spline,
    coupled_angle,
    draw_cel_gear,
    draw_curved_bracket_cel,
    draw_engraved_ring_cel,
    fbm_multiscale,
)


def build_workshop_arch_and_shelves_rgba(
    w: int,
    h: int,
    ctx: RenderContext,
    style: Any,
    *,
    arch_cx_norm: float = 0.56,
    arch_cy_norm: float = 0.31,
    arch_rx_norm: float = 0.27,
    arch_ry_norm: float = 0.20,
) -> np.ndarray:
    """Paint weathered stone observatory interior wall, recessed shelves/books, and 3D gothic arch."""
    stone_rgb = style.paint_stone(w, h, ctx, seed=ctx.film_seed + 11)
    stone_lit = apply_directional_and_ambient(
        stone_rgb,
        ambient_hex=style.palette.shadow_deep,
        ambient_strength=0.38,
        key_hex=style.palette.key_cool,
        key_dir_xy=(0.65, -0.65),
        key_strength=0.72,
    )

    y, x = np.mgrid[0:h, 0:w].astype(f32)
    acx = w * arch_cx_norm
    acy = h * arch_cy_norm
    rx = w * arch_rx_norm
    ry = h * arch_ry_norm

    offset = rx * 0.22
    r_arc = rx + offset
    dx = np.abs(x - acx)
    dy_arch = np.maximum(0.0, (acy - y) * (rx / max(1.0, ry)))
    dist_arc = np.hypot(dx + offset, dy_arch) - r_arc
    dist_jamb = dx - rx
    arch_sdf = np.where(y < acy, dist_arc, dist_jamb)
    sill_y = h * 0.65
    opening_sdf = np.maximum(arch_sdf, y - sill_y)

    aa = max(1.2, 2.0 * ctx.scale)
    wall_alpha = np.clip(opening_sdf / aa + 0.5, 0.0, 1.0)

    # Recessed 3D arch reveal shadow
    recess_w = max(8.0, 34.0 * ctx.scale)
    recess_mask = np.clip(1.0 - np.abs(opening_sdf - recess_w * 0.5) / (recess_w * 0.55), 0.0, 1.0) * wall_alpha
    c_recess = hex_to_linear(style.palette.shadow_deep)[None, None, :]
    stone_lit = stone_lit * (1.0 - recess_mask[..., None] * 0.56) + c_recess * (recess_mask[..., None] * 0.56)

    cel = LocalizedCel(0, 0, w, h, supersample=1)
    ink_w = style.ink_width(ctx, 0.90)

    # Recessed timber library bookshelves flanking the archway (soft painted edges, low ink emphasis)
    shelf_niches = [
        (w * 0.05, acx - rx - recess_w * 1.45, h * 0.16, h * 0.58),
        (acx + rx + recess_w * 1.45, w * 0.96, h * 0.20, h * 0.58),
    ]
    book_palette = ("#592b2c", "#2d434f", "#664d2b", "#3d3354", "#4d593e", "#70422b")
    rng = np.random.default_rng(ctx.film_seed + 451)

    for nx0, nx1, ny0, ny1 in shelf_niches:
        if nx1 - nx0 < 36.0 * ctx.scale:
            continue
        # Deep niche shadow cavity
        niche_poly = np.array([[nx0, ny0], [nx1, ny0], [nx1, ny1], [nx0, ny1]], dtype=np.float64)
        cel.fill(niche_poly, "#15152b", alpha=0.88, closed=True)
        n_tiers = 3
        tier_h = (ny1 - ny0) / n_tiers
        for tier in range(n_tiers):
            sy = ny0 + (tier + 1) * tier_h
            # Populate asymmetrical rows of worn leather volumes & rolled parchment tubes
            cursor_x = nx0 + 8.0 * ctx.scale
            while cursor_x < nx1 - 14.0 * ctx.scale:
                bw = float(rng.uniform(10.0, 20.0)) * ctx.scale
                bh = tier_h * float(rng.uniform(0.55, 0.86))
                if cursor_x + bw > nx1 - 6.0 * ctx.scale:
                    break
                if rng.random() < 0.14:
                    cursor_x += bw * 0.9  # Gap for negative space / small phial silhouette
                    continue
                lean = float(rng.uniform(-3.0, 3.0)) * ctx.scale if rng.random() < 0.28 else 0.0
                b_col = book_palette[int(rng.integers(0, len(book_palette)))]
                book = np.array(
                    [
                        [cursor_x + lean, sy - bh],
                        [cursor_x + bw + lean, sy - bh],
                        [cursor_x + bw, sy - 3.0 * ctx.scale],
                        [cursor_x, sy - 3.0 * ctx.scale],
                    ],
                    dtype=np.float64,
                )
                cel.fill(book, b_col, alpha=0.92, closed=True)
                # Subtle worn gilt spine rib
                if rng.random() < 0.55:
                    rib = np.array(
                        [
                            [cursor_x + lean * 0.7 + 1.0, sy - bh * 0.72],
                            [cursor_x + bw + lean * 0.7 - 1.0, sy - bh * 0.72],
                        ],
                        dtype=np.float64,
                    )
                    cel.stroke_tapered(rib, "#bfa062", max(1.0, 1.8 * ctx.scale), alpha=0.55, pressure_seed=int(cursor_x))
                cursor_x += bw + float(rng.uniform(1.5, 4.5)) * ctx.scale

            # Walnut shelf plank catching soft cool edge
            plank = np.array([[nx0 - 4, sy - 4 * ctx.scale], [nx1 + 4, sy - 4 * ctx.scale], [nx1 + 4, sy + 6 * ctx.scale], [nx0 - 4, sy + 6 * ctx.scale]])
            cel.fill(plank, "#332426", alpha=0.96, closed=True)
            cel.stroke_tapered(np.array([[nx0, sy - 4 * ctx.scale], [nx1, sy - 4 * ctx.scale]]), "#6e7aa8", max(1.0, 1.5 * ctx.scale), alpha=0.35, pressure_seed=tier + 7)

    # Carved stone sill + voussoirs around the pointed gothic opening (subtle painted contour lines, low ink contrast)
    sill_thick = max(8.0, 26.0 * ctx.scale)
    sill_poly = np.array(
        [
            [acx - rx - recess_w * 1.15, sill_y - sill_thick * 0.15],
            [acx + rx + recess_w * 1.15, sill_y - sill_thick * 0.15],
            [acx + rx + recess_w * 1.25, sill_y + sill_thick * 0.85],
            [acx - rx - recess_w * 1.25, sill_y + sill_thick * 0.85],
        ],
        dtype=np.float64,
    )
    cel.fill(sill_poly, "#2b314b", alpha=0.94, closed=True)
    cel.fill(
        np.array(
            [
                [acx - rx - recess_w * 1.15, sill_y - sill_thick * 0.15],
                [acx + rx + recess_w * 1.15, sill_y - sill_thick * 0.15],
                [acx + rx + recess_w * 1.18, sill_y + sill_thick * 0.18],
                [acx - rx - recess_w * 1.18, sill_y + sill_thick * 0.18],
            ],
            dtype=np.float64,
        ),
        "#6878ab",
        alpha=0.58,
        closed=True,
    )

    arch_pts_l, arch_pts_r, arch_outer_l, arch_outer_r = [], [], [], []
    voussoir_w = max(14.0, 42.0 * ctx.scale)
    for deg in np.linspace(0.0, 82.0, 14):
        rad = math.radians(deg)
        ca, sa = math.cos(rad), math.sin(rad)
        px_l = acx + offset - r_arc * ca
        py_l = acy - (r_arc * sa) * (ry / max(1.0, rx))
        ox_l = acx + offset - (r_arc + voussoir_w) * ca
        oy_l = acy - ((r_arc + voussoir_w) * sa) * (ry / max(1.0, rx))
        if px_l <= acx + 2.0:
            arch_pts_l.append((px_l, py_l))
            arch_outer_l.append((ox_l, oy_l))

        px_r = acx - offset + r_arc * ca
        py_r = acy - (r_arc * sa) * (ry / max(1.0, rx))
        ox_r = acx - offset + (r_arc + voussoir_w) * ca
        oy_r = acy - ((r_arc + voussoir_w) * sa) * (ry / max(1.0, rx))
        if px_r >= acx - 2.0:
            arch_pts_r.append((px_r, py_r))
            arch_outer_r.append((ox_r, oy_r))

    for inner_pts, outer_pts, side_seed in ((arch_pts_l, arch_outer_l, 19), (arch_pts_r, arch_outer_r, 21)):
        if len(inner_pts) >= 2:
            cel.stroke_tapered(catmull_rom_spline(inner_pts, samples_per_seg=4), "#1f1d33", ink_w * 0.85, alpha=0.72, pressure_seed=side_seed)
            cel.stroke_tapered(catmull_rom_spline(outer_pts, samples_per_seg=4), "#21233a", ink_w * 0.62, alpha=0.45, pressure_seed=side_seed + 5)
            for k in range(1, len(inner_pts), 2):
                cel.stroke_tapered(np.array([inner_pts[k], outer_pts[k]]), "#21233a", ink_w * 0.58, alpha=0.48, pressure_seed=side_seed + k)

    for jx, ox in ((acx - rx, acx - rx - voussoir_w), (acx + rx, acx + rx + voussoir_w)):
        cel.stroke_tapered(np.array([[jx, acy], [jx, sill_y]]), "#1f1d33", ink_w * 0.85, alpha=0.72, pressure_seed=23)
        for jy in np.linspace(acy + 36 * ctx.scale, sill_y - 24 * ctx.scale, 5):
            cel.stroke_tapered(np.array([[jx, jy], [ox, jy]]), "#21233a", ink_w * 0.55, alpha=0.45, pressure_seed=int(jy))

    cel.stroke_tapered(sill_poly, "#1f1d33", ink_w * 0.90, alpha=0.76, pressure_seed=29, closed=True)

    wall_premult = np.dstack([stone_lit * wall_alpha[..., None], wall_alpha]).astype(f32)
    wall_premult[..., :3] = add_surface_rim_highlight(
        wall_premult[..., :3],
        wall_alpha,
        dir_xy=(0.75, -0.55),
        rim_hex=style.palette.key_cool,
        width_px=max(1.5, 4.0 * ctx.scale),
        strength=0.44,
    ) * wall_alpha[..., None]
    _, _, arch_details = cel.to_roi_linear_premult()
    return over_premult(wall_premult, arch_details).astype(f32)


def draw_workshop_clutter_props_cel(
    w: int,
    h: int,
    ctx: RenderContext,
    style: Any,
    *,
    bench_y: float,
    lantern_x: float,
    astro_x: float,
    draw_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Render storyteller workbench clutter: leather folios, unrolled celestial scroll, inkwell, calipers & hourglass."""
    cel = LocalizedCel(0, 0, w, h, supersample=1)
    ink_w = style.ink_width(ctx, 0.72)
    s = ctx.scale

    # 1. Left-center stacked leather astrological folios (full leather covers wrapping cream page blocks)
    bx0 = lantern_x + 90.0 * s
    by0 = bench_y + 18.0 * s
    tome_specs = [
        (0.0, 136.0 * s, 26.0 * s, "#4b252a", "#d6c8a8"),
        (-6.0 * s, 118.0 * s, 23.0 * s, "#2d4252", "#dfd1b0"),
        (8.0 * s, 96.0 * s, 20.0 * s, "#5c4628", "#e4d8ba"),
    ]
    cur_y = by0
    for dx_off, tw, th, cov_hex, page_hex in tome_specs:
        tx = bx0 + dx_off
        # Top leather cover board peeking over page edge + front spine cover
        top_board = np.array(
            [
                [tx + 10.0 * s, cur_y - 10.0 * s],
                [tx + tw + 12.0 * s, cur_y - 4.0 * s],
                [tx + tw, cur_y + 6.0 * s],
                [tx, cur_y],
            ],
            dtype=np.float64,
        )
        cover = np.array(
            [
                [tx, cur_y],
                [tx + tw, cur_y + 6.0 * s],
                [tx + tw - 8.0 * s, cur_y + th + 6.0 * s],
                [tx - 8.0 * s, cur_y + th],
            ],
            dtype=np.float64,
        )
        pages = np.array(
            [
                [tx + 24.0 * s, cur_y + 4.0 * s],
                [tx + tw - 4.0 * s, cur_y + 8.0 * s],
                [tx + tw - 9.0 * s, cur_y + th + 2.0 * s],
                [tx + 18.0 * s, cur_y + th - 2.0 * s],
            ],
            dtype=np.float64,
        )
        cel.fill(cover, cov_hex, closed=True)
        cel.fill(top_board, cov_hex, closed=True)
        cel.fill(pages, page_hex, closed=True)
        cel.stroke_tapered(cover, style.ink.ink_hex, ink_w * 0.85, pressure_seed=int(cur_y), closed=True)
        cel.stroke_tapered(top_board, style.ink.ink_hex, ink_w * 0.72, pressure_seed=int(cur_y) + 5, closed=True)
        cur_y -= th * 0.94

    # Dark brass inkwell + quill beside the lantern base
    ix, iy = lantern_x + 48.0 * s, bench_y + 62.0 * s
    well = np.array([[ix - 14 * s, iy - 12 * s], [ix + 14 * s, iy - 12 * s], [ix + 18 * s, iy + 8 * s], [ix - 18 * s, iy + 8 * s]])
    cel.fill(well, "#2f2438", closed=True)
    cel.stroke_tapered(well, style.ink.ink_hex, ink_w * 0.8, pressure_seed=31, closed=True)
    quill = catmull_rom_spline([(ix + 4 * s, iy - 8 * s), (ix + 24 * s, iy - 42 * s), (ix + 46 * s, iy - 66 * s)], samples_per_seg=6)
    cel.stroke_tapered(quill, "#dfd1b0", max(2.2, 4.5 * s), taper_start=0.2, taper_end=0.1, pressure_seed=33)

    # 2. Unrolled star-chart parchment scroll resting down-front across the walnut workbench
    sx0 = lantern_x + 44.0 * s
    sy0 = bench_y + 106.0 * s
    sw = max(175.0 * s, (astro_x - lantern_x) * 0.72)
    sh = 118.0 * s
    top_edge = catmull_rom_spline([(sx0, sy0 + 16 * s), (sx0 + sw * 0.48, sy0 + 4 * s), (sx0 + sw, sy0 + 10 * s)], samples_per_seg=6)
    bot_edge = catmull_rom_spline([(sx0 + sw + 28 * s, sy0 + sh), (sx0 + sw * 0.45, sy0 + sh + 18 * s), (sx0 - 16 * s, sy0 + sh + 16 * s)], samples_per_seg=6)
    parchment = np.vstack([top_edge, bot_edge])
    cel.fill(parchment, "#dfd1b0", alpha=0.96, closed=True)
    cel.shade_clipped(
        parchment,
        np.array([[sx0 - 25.0 * s, sy0 + sh * 0.56], [sx0 + sw + 38.0 * s, sy0 + sh * 0.48], [sx0 + sw + 38.0 * s, sy0 + sh + 45.0 * s], [sx0 - 25.0 * s, sy0 + sh + 45.0 * s]]),
        "#8f7e72",
        alpha=0.40,
    )
    # Detailed astrolabe projection circles + celestial meridians + star chart points
    pcx, pcy = sx0 + sw * 0.52, sy0 + sh * 0.54
    for r_mul in (0.38, 0.25, 0.13):
        rr = sh * r_mul
        ring_p = np.array([(pcx + rr * 1.18 * math.cos(a), pcy + rr * 0.62 * math.sin(a)) for a in np.linspace(0.0, math.tau, 28, endpoint=False)])
        cel.stroke_tapered(ring_p, "#593b2a", max(0.9, 1.3 * s), alpha=0.72, pressure_seed=int(rr), closed=True)
    for deg in (12, 78, 132):
        ra = math.radians(deg)
        cel.stroke_tapered(
            np.array([[pcx - sh * 0.44 * math.cos(ra), pcy - sh * 0.25 * math.sin(ra)], [pcx + sh * 0.44 * math.cos(ra), pcy + sh * 0.25 * math.sin(ra)]]),
            "#593b2a", max(0.8, 1.0 * s), alpha=0.52, pressure_seed=deg
        )
    cel.stroke_tapered(parchment, style.ink.ink_hex, ink_w * 0.85, pressure_seed=53, closed=True)

    # Rolled end cylinder + brass paperweight pinning parchment corner
    roll = np.array(
        [
            [sx0 - 18.0 * s, sy0 + 10.0 * s],
            [sx0 + 3.0 * s, sy0 + 14.0 * s],
            [sx0 - 13.0 * s, sy0 + sh + 20.0 * s],
            [sx0 - 34.0 * s, sy0 + sh + 14.0 * s],
        ],
        dtype=np.float64,
    )
    cel.fill(roll, "#c4b28e", closed=True)
    cel.stroke_tapered(roll, style.ink.ink_hex, ink_w * 0.85, pressure_seed=57, closed=True)

    # Brass drafting dividers lying diagonally on the parchment
    cx_d, cy_d = sx0 + sw * 0.82, sy0 + sh * 0.24
    for leg, pseed in ((np.array([[cx_d, cy_d], [cx_d - 66.0 * s, cy_d + 54.0 * s]]), 63), (np.array([[cx_d, cy_d], [cx_d - 22.0 * s, cy_d + 72.0 * s]]), 65)):
        cel.stroke_tapered(leg, style.materials.metal_lit, max(2.2, 4.5 * s), pressure_seed=pseed)
        cel.stroke_tapered(leg, style.ink.ink_hex, max(1.0, 1.5 * s), pressure_seed=pseed + 1)

    # 3. Brass-framed workshop hourglass seated firmly on bench plane right of astrolabe cradle
    hx = astro_x + 280.0 * s
    hy = bench_y + 42.0 * s
    if hx < w - 35.0 * s:
        hw, hh = 42.0 * s, 96.0 * s
        glass_u = np.array([[hx - hw * 0.68, hy - hh * 0.42], [hx + hw * 0.68, hy - hh * 0.42], [hx, hy]], dtype=np.float64)
        glass_l = np.array([[hx, hy], [hx + hw * 0.68, hy + hh * 0.42], [hx - hw * 0.68, hy + hh * 0.42]], dtype=np.float64)
        sand_l = np.array([[hx, hy + hh * 0.14], [hx + hw * 0.60, hy + hh * 0.42], [hx - hw * 0.60, hy + hh * 0.42]], dtype=np.float64)
        cel.fill(glass_u, "#8aa2cc", alpha=0.42, closed=True)
        cel.fill(glass_l, "#8aa2cc", alpha=0.42, closed=True)
        cel.fill(sand_l, "#dec18e", alpha=0.92, closed=True)
        for cap_y in (hy - hh * 0.46, hy + hh * 0.46):
            cap = np.array([[hx - hw, cap_y - 6 * s], [hx + hw, cap_y - 6 * s], [hx + hw, cap_y + 6 * s], [hx - hw, cap_y + 6 * s]])
            cel.fill(cap, style.materials.metal_lit, closed=True)
            cel.stroke_tapered(cap, style.ink.ink_hex, ink_w * 0.8, pressure_seed=71, closed=True)
        for px in (-hw * 0.78, hw * 0.78):
            cel.stroke_tapered(np.array([[hx + px, hy - hh * 0.44], [hx + px, hy + hh * 0.44]]), style.ink.ink_hex, max(1.2, 2.2 * s), pressure_seed=73)

    _, _, roi = cel.to_roi_linear_premult()
    return roi, roi[..., 3]


def draw_observatory_astrolabe_cel(
    w: int,
    h: int,
    ctx: RenderContext,
    style: Any,
    *,
    cx: float,
    cy: float,
    radius_px: float,
    t_held: float,
    draw_idx: int,
    base_rpm: float,
    brass_tex: np.ndarray,
    light_angle_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Render ornate heirloom brass astrolabe mechanism with machined bevels & cradle bearings."""
    pad = int(radius_px * 0.48) + 18
    stand_h = int(radius_px * 0.68)
    bx0 = max(0, int(cx - radius_px - pad))
    by0 = max(0, int(cy - radius_px - pad))
    bx1 = min(w, int(cx + radius_px + pad))
    by1 = min(h, int(cy + radius_px + stand_h))
    bw = max(16, bx1 - bx0)
    bh = max(16, by1 - by0)

    cel = LocalizedCel(bx0, by0, bw, bh, supersample=style.ink.supersample)
    ink_w = style.ink_width(ctx, 0.92)
    boil = style.boil_amp(ctx)

    base_y = cy + radius_px * 1.15
    for sgn, seed_off in ((-1.0, 0), (1.0, 2)):
        draw_curved_bracket_cel(
            cel,
            [
                (cx + sgn * radius_px * 0.44, base_y + radius_px * 0.01),
                (cx + sgn * radius_px * 0.88, cy + radius_px * 0.68),
                (cx + sgn * radius_px * 1.03, cy + radius_px * 0.02),
            ],
            thickness=max(5.5, radius_px * 0.115),
            lit_hex=style.materials.metal_lit,
            shadow_hex=style.materials.metal_shadow,
            ink_hex=style.ink.ink_hex,
            ink_width=ink_w,
            draw_index=draw_idx + seed_off,
            boil_amp=boil,
        )

    # Stepped bronze pedestal plinth
    plinth = np.array(
        [
            [cx - radius_px * 0.76, base_y + radius_px * 0.18],
            [cx - radius_px * 0.68, base_y + radius_px * 0.01],
            [cx + radius_px * 0.68, base_y + radius_px * 0.01],
            [cx + radius_px * 0.76, base_y + radius_px * 0.18],
        ],
        dtype=np.float64,
    )
    plinth_cap = np.array(
        [
            [cx - radius_px * 0.56, base_y + radius_px * 0.01],
            [cx - radius_px * 0.50, base_y - radius_px * 0.09],
            [cx + radius_px * 0.50, base_y - radius_px * 0.09],
            [cx + radius_px * 0.56, base_y + radius_px * 0.01],
        ],
        dtype=np.float64,
    )
    cel.fill(plinth, style.materials.metal_shadow, closed=True)
    cel.shade_clipped(
        plinth,
        np.array([[cx - radius_px * 0.68, base_y + radius_px * 0.01], [cx - radius_px * 0.08, base_y + radius_px * 0.01], [cx - radius_px * 0.12, base_y + radius_px * 0.18], [cx - radius_px * 0.76, base_y + radius_px * 0.18]]),
        style.materials.metal_lit,
        alpha=0.58,
    )
    cel.stroke_tapered(plinth, style.ink.ink_hex, ink_w * 1.1, pressure_seed=draw_idx + 1, closed=True)
    cel.fill(plinth_cap, style.materials.metal_lit, closed=True)
    cel.shade_clipped(
        plinth_cap,
        np.array([[cx, base_y - radius_px * 0.10], [cx + radius_px * 0.6, base_y - radius_px * 0.10], [cx + radius_px * 0.6, base_y + radius_px * 0.02], [cx, base_y + radius_px * 0.02]]),
        style.materials.metal_shadow,
        alpha=0.80,
    )
    cel.stroke_tapered(plinth_cap, style.ink.ink_hex, ink_w, pressure_seed=draw_idx + 3, closed=True)

    # Riveted trunnion bearing bosses
    for sgn, so in ((-1.0, 11), (1.0, 13)):
        bx, by = cx + sgn * radius_px * 0.99, cy + radius_px * 0.02
        br = max(3.5, radius_px * 0.085)
        boss = np.array([(bx + br * math.cos(a), by + br * math.sin(a)) for a in np.linspace(0.0, math.tau, 14, endpoint=False)])
        cel.fill(boss, style.materials.metal_lit if sgn < 0 else style.materials.metal_shadow, closed=True)
        cel.stroke_tapered(boss, style.ink.ink_hex, ink_w * 0.85, pressure_seed=draw_idx + so, closed=True)

    # Outer engraved meridian bezel + planetary toothed gear + zodiac dial + inner pinion + pointer
    draw_engraved_ring_cel(
        cel, cx, cy, outer_r=radius_px * 1.03, inner_r=radius_px * 0.90, angle_rad=0.12,
        lit_hex=style.materials.metal_lit, shadow_hex=style.materials.metal_shadow, rim_hex=style.materials.metal_rim,
        ink_hex=style.ink.ink_hex, ink_width=ink_w, tick_count=48, rivet_count=12,
        light_angle_rad=light_angle_rad, draw_index=draw_idx, boil_amp=boil,
    )
    draw_cel_gear(
        cel, cx, cy, outer_r=radius_px * 0.89, inner_r=radius_px * 0.21, teeth=24,
        angle_rad=coupled_angle(t_held, base_rpm, ratio=1.0),
        lit_hex=style.materials.metal_lit, shadow_hex=style.materials.metal_shadow, rim_hex=style.materials.metal_rim,
        ink_hex=style.ink.ink_hex, ink_width=ink_w * 0.90, spokes=6,
        light_angle_rad=light_angle_rad, draw_index=draw_idx, boil_amp=boil,
    )
    draw_engraved_ring_cel(
        cel, cx, cy, outer_r=radius_px * 0.66, inner_r=radius_px * 0.50,
        angle_rad=coupled_angle(t_held, base_rpm, ratio=-1.45, phase_rad=0.4),
        lit_hex=style.materials.metal_rim, shadow_hex=style.materials.metal_lit, rim_hex="#fff2c2",
        ink_hex=style.ink.ink_hex, ink_width=ink_w * 0.84, tick_count=24, rivet_count=6,
        light_angle_rad=light_angle_rad, draw_index=draw_idx, boil_amp=boil,
    )
    draw_cel_gear(
        cel, cx, cy, outer_r=radius_px * 0.34, inner_r=radius_px * 0.11, teeth=12,
        angle_rad=coupled_angle(t_held, base_rpm, ratio=2.4, phase_rad=-0.2),
        lit_hex=style.materials.metal_rim, shadow_hex=style.materials.metal_shadow, rim_hex="#fff4cc",
        ink_hex=style.ink.ink_hex, ink_width=ink_w * 0.84, spokes=4,
        light_angle_rad=light_angle_rad, draw_index=draw_idx, boil_amp=boil,
    )

    a_needle = coupled_angle(t_held, base_rpm, ratio=-0.85, phase_rad=0.9)
    nx, ny = math.cos(a_needle), math.sin(a_needle)
    tx, ty = -ny, nx
    tip = np.array([cx + nx * radius_px * 0.85, cy + ny * radius_px * 0.85], dtype=np.float64)
    tail = np.array([cx - nx * radius_px * 0.56, cy - ny * radius_px * 0.56], dtype=np.float64)
    cheek_a = np.array([cx + tx * radius_px * 0.062, cy + ty * radius_px * 0.062], dtype=np.float64)
    cheek_b = np.array([cx - tx * radius_px * 0.062, cy - ty * radius_px * 0.062], dtype=np.float64)
    cel.fill(np.array([tip, cheek_a, tail]), "#fff4c6", closed=True)
    cel.fill(np.array([tip, tail, cheek_b]), style.materials.metal_lit, closed=True)
    cel.stroke_tapered(np.array([tip, tail]), style.ink.ink_hex, ink_w * 0.45, alpha=0.55, pressure_seed=draw_idx + 69)
    cel.stroke_tapered(np.array([tip, cheek_a, tail, cheek_b]), style.ink.ink_hex, ink_w * 0.82, pressure_seed=draw_idx + 71, closed=True)

    cap_r = radius_px * 0.105
    cap_pts = np.array([(cx + cap_r * math.cos(a), cy + cap_r * math.sin(a)) for a in np.linspace(0.0, math.tau, 20, endpoint=False)])
    cel.fill(cap_pts, style.materials.metal_lit, closed=True)
    cel.stroke_tapered(cap_pts, style.ink.ink_hex, ink_w * 0.85, pressure_seed=draw_idx + 79, closed=True)
    pin_r = cap_r * 0.42
    pin_pts = np.array([(cx + pin_r * math.cos(a), cy + pin_r * math.sin(a)) for a in np.linspace(0.0, math.tau, 12, endpoint=False)])
    cel.fill(pin_pts, "#fff4cc", closed=True)
    cel.stroke_tapered(pin_pts, style.ink.ink_hex, ink_w * 0.55, pressure_seed=draw_idx + 81, closed=True)

    rx0, ry0, roi_rgba = cel.to_roi_linear_premult()
    bh_t, bw_t = brass_tex.shape[:2]
    brass_crop = cv2.resize(brass_tex, (bw, bh), interpolation=cv2.INTER_LINEAR)
    brass_mod = np.clip(0.76 + 0.44 * (brass_crop / max(0.05, float(brass_crop.mean()))), 0.65, 1.32)
    roi_rgba[..., :3] = roi_rgba[..., :3] * brass_mod
    # Subtle cool moonlight upper-right catchlight across physical astrolabe edges
    roi_rgba[..., :3] = add_surface_rim_highlight(
        roi_rgba[..., :3],
        roi_rgba[..., 3],
        dir_xy=(0.75, -0.65),
        rim_hex=style.palette.key_cool,
        width_px=max(1.2, 2.5 * ctx.scale),
        strength=0.28,
    ) * roi_rgba[..., 3:4]

    full_rgba = np.zeros((h, w, 4), dtype=f32)
    full_rgba[ry0 : ry0 + bh, rx0 : rx0 + bw] = roi_rgba
    return full_rgba, full_rgba[..., 3]


def draw_workshop_lantern_cel(
    w: int,
    h: int,
    ctx: RenderContext,
    style: Any,
    *,
    lx: float,
    ly: float,
    lantern_h: float,
    draw_idx: int,
    flicker: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw the inked oil lantern with burnished burner, 3-zone flickering flame & cage struts."""
    lw = lantern_h * 0.62
    pad = int(lantern_h * 0.45) + 12
    bx0 = max(0, int(lx - lw - pad))
    by0 = max(0, int(ly - lantern_h - pad))
    bx1 = min(w, int(lx + lw + pad))
    by1 = min(h, int(ly + lantern_h * 0.65 + pad))
    bw, bh = max(16, bx1 - bx0), max(16, by1 - by0)

    cel = LocalizedCel(bx0, by0, bw, bh, supersample=style.ink.supersample)
    ink_w = style.ink_width(ctx, 0.90)
    boil = style.boil_amp(ctx)

    glass = np.array([[lx - lw * 0.36, ly - lantern_h * 0.38], [lx + lw * 0.36, ly - lantern_h * 0.38], [lx + lw * 0.42, ly + lantern_h * 0.22], [lx - lw * 0.42, ly + lantern_h * 0.22]], dtype=np.float64)
    cel.fill(glass, "#e8882e", alpha=0.88, closed=True)
    inner_pane = np.array([[lx - lw * 0.26, ly - lantern_h * 0.30], [lx + lw * 0.26, ly - lantern_h * 0.30], [lx + lw * 0.31, ly + lantern_h * 0.19], [lx - lw * 0.31, ly + lantern_h * 0.19]], dtype=np.float64)
    cel.fill(inner_pane, style.palette.accent_warm, alpha=0.88, closed=True)

    burner = np.array([[lx - lw * 0.16, ly + lantern_h * 0.22], [lx - lw * 0.11, ly + lantern_h * 0.13], [lx + lw * 0.11, ly + lantern_h * 0.13], [lx + lw * 0.16, ly + lantern_h * 0.22]], dtype=np.float64)
    cel.fill(burner, style.materials.metal_lit, closed=True)
    cel.stroke_tapered(burner, style.ink.ink_hex, ink_w * 0.65, pressure_seed=draw_idx + 2)

    fh = lantern_h * (0.31 + 0.06 * flicker)
    flame = boil_points(np.array([[lx, ly + lantern_h * 0.14], [lx - lw * 0.17, ly + lantern_h * 0.01], [lx + (flicker - 0.5) * lw * 0.14, ly + lantern_h * 0.14 - fh], [lx + lw * 0.17, ly + lantern_h * 0.01]], dtype=np.float64), boil * 0.5, draw_idx, seed=88)
    cel.fill(catmull_rom_spline(flame, closed=True, samples_per_seg=5), style.palette.accent_core, closed=True)
    flame_core = np.array([[lx, ly + lantern_h * 0.13], [lx - lw * 0.08, ly + lantern_h * 0.03], [lx + (flicker - 0.5) * lw * 0.08, ly + lantern_h * 0.13 - fh * 0.58], [lx + lw * 0.08, ly + lantern_h * 0.03]], dtype=np.float64)
    cel.fill(catmull_rom_spline(flame_core, closed=True, samples_per_seg=4), "#fff8df", closed=True)

    base = np.array([[lx - lw * 0.50, ly + lantern_h * 0.22], [lx + lw * 0.50, ly + lantern_h * 0.22], [lx + lw * 0.57, ly + lantern_h * 0.37], [lx - lw * 0.57, ly + lantern_h * 0.37]], dtype=np.float64)
    cap = np.array([[lx - lw * 0.56, ly - lantern_h * 0.38], [lx - lw * 0.28, ly - lantern_h * 0.55], [lx + lw * 0.28, ly - lantern_h * 0.55], [lx + lw * 0.56, ly - lantern_h * 0.38]], dtype=np.float64)
    chimney = np.array([[lx - lw * 0.20, ly - lantern_h * 0.55], [lx - lw * 0.14, ly - lantern_h * 0.65], [lx + lw * 0.14, ly - lantern_h * 0.65], [lx + lw * 0.20, ly - lantern_h * 0.55]], dtype=np.float64)
    for part in (base, cap, chimney):
        cel.fill(part, "#30263b", closed=True)
    cel.fill(np.array([[lx - lw * 0.50, ly + lantern_h * 0.22], [lx + lw * 0.50, ly + lantern_h * 0.22], [lx + lw * 0.52, ly + lantern_h * 0.27], [lx - lw * 0.52, ly + lantern_h * 0.27]]), style.materials.metal_lit, alpha=0.82, closed=True)
    cel.fill(np.array([[lx - lw * 0.54, ly - lantern_h * 0.38], [lx + lw * 0.54, ly - lantern_h * 0.38], [lx + lw * 0.48, ly - lantern_h * 0.42], [lx - lw * 0.48, ly - lantern_h * 0.42]]), style.materials.metal_lit, alpha=0.72, closed=True)
    for part in (base, cap, chimney):
        cel.stroke_tapered(part, style.ink.ink_hex, ink_w, pressure_seed=draw_idx + 12, closed=True)

    for sx in (-lw * 0.37, 0.0, lw * 0.37):
        cel.stroke_tapered(np.array([[lx + sx, ly - lantern_h * 0.38], [lx + sx * 1.12, ly + lantern_h * 0.22]]), style.ink.ink_hex, ink_w * 0.90, pressure_seed=draw_idx + 5)

    ring = np.array([(lx + lw * 0.17 * math.cos(a), ly - lantern_h * 0.72 + lw * 0.17 * math.sin(a)) for a in np.linspace(0.0, math.tau, 18, endpoint=False)])
    cel.stroke_tapered(ring, style.materials.metal_lit, ink_w * 1.1, alpha=0.88, pressure_seed=draw_idx + 9, closed=True)
    cel.stroke_tapered(ring, style.ink.ink_hex, ink_w * 0.65, pressure_seed=draw_idx + 11, closed=True)

    rx0, ry0, roi_rgba = cel.to_roi_linear_premult()
    full_rgba = np.zeros((h, w, 4), dtype=f32)
    full_rgba[ry0 : ry0 + bh, rx0 : rx0 + bw] = roi_rgba
    return full_rgba, full_rgba[..., 3]
