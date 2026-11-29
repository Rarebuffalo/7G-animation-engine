"""Shot 1: The Midnight Astrolabe — 5s continuous procedural cel-shaded observatory shot."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from core.color import f32, hex_to_linear
from core.compositor import over_premult
from core.context import RenderContext
from core.shot import Shot
from renderers.python2d import (
    Camera3D,
    LocalizedCel,
    add_lantern_illumination,
    add_volumetric_shaft,
    apply_directional_and_ambient,
    apply_disc_bokeh,
    boil_points,
    catmull_rom_spline,
    coupled_angle,
    draw_cel_gear,
    draw_curved_bracket_cel,
    draw_engraved_ring_cel,
    ease_in_out_cubic,
    project_contact_shadow,
    render_dust_motes,
)
from style_packs.cel import CEL_NOCTURNAL_WARM_COOL


def _build_arch_wall_rgba(
    w: int,
    h: int,
    ctx: RenderContext,
    style: Any,
    arch_cx_norm: float,
    arch_cy_norm: float,
    arch_rx_norm: float,
    arch_ry_norm: float,
) -> np.ndarray:
    """Paint weathered stone observatory wall with recessed 3D gothic arch & carved voussoirs."""
    stone_rgb = style.paint_stone(w, h, ctx, seed=ctx.film_seed + 11)
    # Cool moonlight gradient across stone wall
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

    # Pointed arch SDF: upper pointed ogive + vertical jambs down to y = 0.72*h
    dx = np.abs(x - acx)
    # Two circular centers offset inward to create a classic subtle pointed arch
    offset = rx * 0.22
    r_arc = rx + offset
    dy_arch = np.maximum(0.0, (acy - y) * (rx / max(1.0, ry)))
    dist_arc = np.hypot(dx + offset, dy_arch) - r_arc
    # Rectangular jamb region below arch springline (y >= acy)
    dist_jamb = dx - rx
    arch_sdf = np.where(y < acy, dist_arc, dist_jamb)
    # Close arch bottom at window sill (y ~ 0.69*h)
    sill_y = h * 0.67
    sill_sdf = y - sill_y
    opening_sdf = np.maximum(arch_sdf, sill_sdf)

    # Anti-aliased wall alpha (1 inside stone wall, 0 inside sky window opening)
    aa = max(1.2, 2.0 * ctx.scale)
    wall_alpha = np.clip(opening_sdf / aa + 0.5, 0.0, 1.0)

    # Recessed inner stone arch thickness (reveals 3D wall depth along left/top bevel)
    recess_w = max(8.0, 34.0 * ctx.scale)
    recess_mask = np.clip(1.0 - np.abs(opening_sdf - recess_w * 0.5) / (recess_w * 0.55), 0.0, 1.0) * wall_alpha
    # Darken recessed inner stone edge toward colored indigo shadow
    c_recess = hex_to_linear(style.palette.shadow_deep)[None, None, :]
    stone_lit = stone_lit * (1.0 - recess_mask[..., None] * 0.52) + c_recess * (recess_mask[..., None] * 0.52)

    # Subtle carved voussoir arch ring blocks & projecting stone sill
    cel = LocalizedCel(0, 0, w, h, supersample=1)
    # Recessed sill ledge protruding into observatory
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
    cel.fill(sill_poly, "#2b3048", alpha=0.92, closed=True)
    # Moonlit top bevel along projecting stone sill
    sill_top = np.array(
        [
            [acx - rx - recess_w * 1.15, sill_y - sill_thick * 0.15],
            [acx + rx + recess_w * 1.15, sill_y - sill_thick * 0.15],
            [acx + rx + recess_w * 1.18, sill_y + sill_thick * 0.16],
            [acx - rx - recess_w * 1.18, sill_y + sill_thick * 0.16],
        ],
        dtype=np.float64,
    )
    cel.fill(sill_top, "#5e6a96", alpha=0.55, closed=True)

    # Radial voussoir keystone surround arcs around the gothic opening
    arch_pts_l: list[tuple[float, float]] = []
    arch_pts_r: list[tuple[float, float]] = []
    arch_outer_l: list[tuple[float, float]] = []
    arch_outer_r: list[tuple[float, float]] = []
    voussoir_w = max(14.0, 44.0 * ctx.scale)
    ink_w = style.ink_width(ctx, 1.05)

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

    for inner_pts, outer_pts, side_seed in (
        (arch_pts_l, arch_outer_l, 19),
        (arch_pts_r, arch_outer_r, 21),
    ):
        if len(inner_pts) >= 2:
            cel.stroke_tapered(catmull_rom_spline(inner_pts, samples_per_seg=4), style.ink.ink_hex, ink_w, alpha=0.86, pressure_seed=side_seed)
            cel.stroke_tapered(catmull_rom_spline(outer_pts, samples_per_seg=4), style.ink.ink_hex, ink_w * 0.72, alpha=0.62, pressure_seed=side_seed + 5)
            for k in range(1, len(inner_pts), 2):
                cel.stroke_tapered(
                    np.array([inner_pts[k], outer_pts[k]]),
                    style.ink.ink_hex,
                    ink_w * 0.68,
                    alpha=0.65,
                    pressure_seed=side_seed + k,
                )

    # Vertical jamb lines down to sill + carved horizontal coursing notches
    for jx, ox in ((acx - rx, acx - rx - voussoir_w), (acx + rx, acx + rx + voussoir_w)):
        cel.stroke_tapered(np.array([[jx, acy], [jx, sill_y]]), style.ink.ink_hex, ink_w, alpha=0.86, pressure_seed=23)
        cel.stroke_tapered(np.array([[ox, acy], [ox, sill_y]]), style.ink.ink_hex, ink_w * 0.68, alpha=0.58, pressure_seed=25)
        for jy in np.linspace(acy + 36 * ctx.scale, sill_y - 24 * ctx.scale, 5):
            cel.stroke_tapered(np.array([[jx, jy], [ox, jy]]), style.ink.ink_hex, ink_w * 0.62, alpha=0.58, pressure_seed=int(jy))

    cel.stroke_tapered(sill_poly, style.ink.ink_hex, ink_w * 1.05, alpha=0.88, pressure_seed=29, closed=True)
    cel.stroke_tapered(
        np.array([[acx - rx - recess_w * 1.15, sill_y + sill_thick * 0.16], [acx + rx + recess_w * 1.15, sill_y + sill_thick * 0.16]]),
        "#8da0d8",
        ink_w * 0.55,
        alpha=0.55,
        pressure_seed=31,
    )

    wall_premult = np.dstack([stone_lit * wall_alpha[..., None], wall_alpha]).astype(f32)
    _, _, arch_ink = cel.to_roi_linear_premult()
    # Mask ink slightly to wall + edge
    return over_premult(wall_premult, arch_ink).astype(f32)


def _build_foreground_bokeh_rgba(w: int, h: int, ctx: RenderContext, style: Any) -> np.ndarray:
    """Create out-of-focus foreground framing silhouette (stone column edge + hanging chain)."""
    cel = LocalizedCel(0, 0, w, h, supersample=1)
    # Left dark stone mullion edge framing vertical height
    col_poly = np.array(
        [
            [0.0, 0.0],
            [w * 0.095, 0.0],
            [w * 0.072, h * 0.45],
            [w * 0.088, h],
            [0.0, h],
        ],
        dtype=np.float64,
    )
    cel.fill(col_poly, style.palette.shadow_deep, alpha=0.96, closed=True)

    # Hanging iron chain & weight silhouette in upper-left foreground
    cx = w * 0.145
    for idx in range(11):
        ly = idx * (h * 0.036)
        link_pts = np.array(
            [
                (cx + (w * 0.014) * math.cos(a), ly + (h * 0.019) * math.sin(a))
                for a in np.linspace(0.0, math.tau, 16, endpoint=False)
            ]
        )
        cel.stroke_tapered(link_pts, style.palette.shadow_deep, max(2.5, 8.0 * ctx.scale), closed=True)

    # Bottom-right foreground sill corner silhouette
    corner = np.array([[w * 0.78, h], [w, h * 0.87], [w, h]], dtype=np.float64)
    cel.fill(corner, style.palette.shadow_deep, alpha=0.95, closed=True)

    _, _, fg_rgba = cel.to_roi_linear_premult()
    return apply_disc_bokeh(fg_rgba, style.bokeh_radius(ctx), chromatic_px=0.9 * ctx.scale)


def _draw_astrolabe_assembly(
    w: int,
    h: int,
    ctx: RenderContext,
    style: Any,
    cx: float,
    cy: float,
    radius_px: float,
    t_held: float,
    draw_idx: int,
    base_rpm: float,
    brass_tex: np.ndarray,
    light_angle_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Render the rotating brass astrolabe + cradle stand on a localized 2x cel; return (rgb_over_ready_rgba, alpha_mask)."""
    pad = int(radius_px * 0.45) + 16
    stand_h = int(radius_px * 0.65)
    bx0 = max(0, int(cx - radius_px - pad))
    by0 = max(0, int(cy - radius_px - pad))
    bx1 = min(w, int(cx + radius_px + pad))
    by1 = min(h, int(cy + radius_px + stand_h))
    bw = max(16, bx1 - bx0)
    bh = max(16, by1 - by0)

    cel = LocalizedCel(bx0, by0, bw, bh, supersample=style.ink.supersample)
    ink_w = style.ink_width(ctx)
    boil = style.boil_amp(ctx)

    # 1. Curved cradle arms drawn FIRST so trunnion shoes and stepped plinth seat cleanly over their bases
    base_y = cy + radius_px * 1.15
    draw_curved_bracket_cel(
        cel,
        [
            (cx - radius_px * 0.44, base_y + radius_px * 0.01),
            (cx - radius_px * 0.88, cy + radius_px * 0.68),
            (cx - radius_px * 1.03, cy + radius_px * 0.02),
        ],
        thickness=max(5.5, radius_px * 0.115),
        lit_hex=style.materials.metal_lit,
        shadow_hex=style.materials.metal_shadow,
        ink_hex=style.ink.ink_hex,
        ink_width=ink_w,
        draw_index=draw_idx,
        boil_amp=boil,
    )
    draw_curved_bracket_cel(
        cel,
        [
            (cx + radius_px * 0.44, base_y + radius_px * 0.01),
            (cx + radius_px * 0.88, cy + radius_px * 0.68),
            (cx + radius_px * 1.03, cy + radius_px * 0.02),
        ],
        thickness=max(5.5, radius_px * 0.115),
        lit_hex=style.materials.metal_lit,
        shadow_hex=style.materials.metal_shadow,
        ink_hex=style.ink.ink_hex,
        ink_width=ink_w,
        draw_index=draw_idx + 2,
        boil_amp=boil,
    )

    # Stepped antique bronze pedestal plinth + top rim collar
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
    plinth_lit = np.array(
        [
            [cx - radius_px * 0.68, base_y + radius_px * 0.01],
            [cx - radius_px * 0.08, base_y + radius_px * 0.01],
            [cx - radius_px * 0.12, base_y + radius_px * 0.18],
            [cx - radius_px * 0.76, base_y + radius_px * 0.18],
        ],
        dtype=np.float64,
    )
    cel.fill(plinth, style.materials.metal_shadow, closed=True)
    cel.shade_clipped(plinth, plinth_lit, style.materials.metal_lit, alpha=0.55)
    cel.stroke_tapered(plinth, style.ink.ink_hex, ink_w * 1.15, pressure_seed=draw_idx + 1, closed=True)
    cel.fill(plinth_cap, style.materials.metal_lit, closed=True)
    cel.shade_clipped(
        plinth_cap,
        np.array([[cx, base_y - radius_px * 0.10], [cx + radius_px * 0.6, base_y - radius_px * 0.10], [cx + radius_px * 0.6, base_y + radius_px * 0.02], [cx, base_y + radius_px * 0.02]]),
        style.materials.metal_shadow,
        alpha=0.82,
    )
    cel.stroke_tapered(plinth_cap, style.ink.ink_hex, ink_w, pressure_seed=draw_idx + 3, closed=True)

    # Trunnion axle bearings locking cradle arms onto meridian ring
    for side, sgn in (("l", -1.0), ("r", 1.0)):
        bx, by = cx + sgn * radius_px * 0.99, cy + radius_px * 0.02
        br = max(3.5, radius_px * 0.085)
        boss = np.array([(bx + br * math.cos(a), by + br * math.sin(a)) for a in np.linspace(0.0, math.tau, 14, endpoint=False)])
        cel.fill(boss, style.materials.metal_lit if sgn < 0 else style.materials.metal_shadow, closed=True)
        cel.stroke_tapered(boss, style.ink.ink_hex, ink_w * 0.85, pressure_seed=draw_idx + (11 if sgn < 0 else 13), closed=True)

    # 2. Fixed outer meridian cradle ring
    draw_engraved_ring_cel(
        cel,
        cx,
        cy,
        outer_r=radius_px * 1.03,
        inner_r=radius_px * 0.90,
        angle_rad=0.12,
        lit_hex=style.materials.metal_lit,
        shadow_hex=style.materials.metal_shadow,
        rim_hex=style.materials.metal_rim,
        ink_hex=style.ink.ink_hex,
        ink_width=ink_w,
        tick_count=48,
        rivet_count=12,
        light_angle_rad=light_angle_rad,
        draw_index=draw_idx,
        boil_amp=boil,
    )

    # 3. Rotating outer toothed planetary ring gear (open skeletonized spokes showing starry night behind)
    a_outer = coupled_angle(t_held, base_rpm, ratio=1.0)
    draw_cel_gear(
        cel,
        cx,
        cy,
        outer_r=radius_px * 0.89,
        inner_r=radius_px * 0.21,
        teeth=24,
        angle_rad=a_outer,
        lit_hex=style.materials.metal_lit,
        shadow_hex=style.materials.metal_shadow,
        rim_hex=style.materials.metal_rim,
        ink_hex=style.ink.ink_hex,
        ink_width=ink_w * 0.92,
        spokes=6,
        light_angle_rad=light_angle_rad,
        draw_index=draw_idx,
        boil_amp=boil,
    )

    # 4. Counter-rotating engraved zodiac/ecliptic ring
    a_mid = coupled_angle(t_held, base_rpm, ratio=-1.45, phase_rad=0.4)
    draw_engraved_ring_cel(
        cel,
        cx,
        cy,
        outer_r=radius_px * 0.66,
        inner_r=radius_px * 0.50,
        angle_rad=a_mid,
        lit_hex=style.materials.metal_rim,
        shadow_hex=style.materials.metal_lit,
        rim_hex="#fff2c2",
        ink_hex=style.ink.ink_hex,
        ink_width=ink_w * 0.85,
        tick_count=24,
        rivet_count=6,
        light_angle_rad=light_angle_rad,
        draw_index=draw_idx,
        boil_amp=boil,
    )

    # 5. Inner meshing core pinion gear + two-facet beveled celestial pointer + central axle cap
    a_core = coupled_angle(t_held, base_rpm, ratio=2.4, phase_rad=-0.2)
    draw_cel_gear(
        cel,
        cx,
        cy,
        outer_r=radius_px * 0.34,
        inner_r=radius_px * 0.11,
        teeth=12,
        angle_rad=a_core,
        lit_hex=style.materials.metal_rim,
        shadow_hex=style.materials.metal_shadow,
        rim_hex="#fff4cc",
        ink_hex=style.ink.ink_hex,
        ink_width=ink_w * 0.85,
        spokes=4,
        light_angle_rad=light_angle_rad,
        draw_index=draw_idx,
        boil_amp=boil,
    )

    # Faceted pointer alidade blade sweeping across center
    a_needle = coupled_angle(t_held, base_rpm, ratio=-0.85, phase_rad=0.9)
    nx, ny = math.cos(a_needle), math.sin(a_needle)
    tx, ty = -ny, nx
    tip = np.array([cx + nx * radius_px * 0.85, cy + ny * radius_px * 0.85], dtype=np.float64)
    tail = np.array([cx - nx * radius_px * 0.56, cy - ny * radius_px * 0.56], dtype=np.float64)
    cheek_a = np.array([cx + tx * radius_px * 0.062, cy + ty * radius_px * 0.062], dtype=np.float64)
    cheek_b = np.array([cx - tx * radius_px * 0.062, cy - ty * radius_px * 0.062], dtype=np.float64)
    needle = np.array([tip, cheek_a, tail, cheek_b], dtype=np.float64)
    half_lit = np.array([tip, cheek_a, tail], dtype=np.float64)
    half_shd = np.array([tip, tail, cheek_b], dtype=np.float64)
    cel.fill(half_lit, "#fff4c6", closed=True)
    cel.fill(half_shd, style.materials.metal_lit, closed=True)
    cel.stroke_tapered(np.array([tip, tail]), style.ink.ink_hex, ink_w * 0.45, alpha=0.55, pressure_seed=draw_idx + 69)
    cel.stroke_tapered(needle, style.ink.ink_hex, ink_w * 0.82, pressure_seed=draw_idx + 71, closed=True)

    # Raised central brass axle hub cap + lock pin
    cap_r = radius_px * 0.105
    cap_pts = np.array([(cx + cap_r * math.cos(a), cy + cap_r * math.sin(a)) for a in np.linspace(0.0, math.tau, 20, endpoint=False)])
    cel.fill(cap_pts, style.materials.metal_lit, closed=True)
    cel.stroke_tapered(cap_pts, style.ink.ink_hex, ink_w * 0.85, pressure_seed=draw_idx + 79, closed=True)
    pin_r = cap_r * 0.42
    pin_pts = np.array([(cx + pin_r * math.cos(a), cy + pin_r * math.sin(a)) for a in np.linspace(0.0, math.tau, 12, endpoint=False)])
    cel.fill(pin_pts, "#fff4cc", closed=True)
    cel.stroke_tapered(pin_pts, style.ink.ink_hex, ink_w * 0.55, pressure_seed=draw_idx + 81, closed=True)

    rx0, ry0, roi_rgba = cel.to_roi_linear_premult()

    # Modulate brass surface subtly with cached brushed-brass texture so metal feels aged, not flat
    bh_t, bw_t = brass_tex.shape[:2]
    brass_crop = cv2.resize(brass_tex, (bw, bh), interpolation=cv2.INTER_LINEAR)
    # Normalize brass around 1.0 mean luminance modulation so cel values stay accurate
    brass_mod = np.clip(0.76 + 0.44 * (brass_crop / max(0.05, float(brass_crop.mean()))), 0.65, 1.32)
    roi_rgba[..., :3] = roi_rgba[..., :3] * brass_mod

    full_rgba = np.zeros((h, w, 4), dtype=f32)
    full_rgba[ry0 : ry0 + bh, rx0 : rx0 + bw] = roi_rgba
    return full_rgba, full_rgba[..., 3]


def _draw_oil_lantern_cel(
    w: int,
    h: int,
    ctx: RenderContext,
    style: Any,
    lx: float,
    ly: float,
    lantern_h: float,
    draw_idx: int,
    flicker: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw the inked cel oil lantern on the workbench with flickering inner flame."""
    lw = lantern_h * 0.62
    pad = int(lantern_h * 0.4) + 12
    bx0 = max(0, int(lx - lw - pad))
    by0 = max(0, int(ly - lantern_h - pad))
    bx1 = min(w, int(lx + lw + pad))
    by1 = min(h, int(ly + lantern_h * 0.65 + pad))
    bw, bh = max(16, bx1 - bx0), max(16, by1 - by0)

    cel = LocalizedCel(bx0, by0, bw, bh, supersample=style.ink.supersample)
    ink_w = style.ink_width(ctx)
    boil = style.boil_amp(ctx)

    # Glass chamber warm amber housing + soft inner flame glow + wick + flame core
    glass = np.array(
        [
            [lx - lw * 0.36, ly - lantern_h * 0.38],
            [lx + lw * 0.36, ly - lantern_h * 0.38],
            [lx + lw * 0.42, ly + lantern_h * 0.22],
            [lx - lw * 0.42, ly + lantern_h * 0.22],
        ],
        dtype=np.float64,
    )
    cel.fill(glass, "#e8882e", alpha=0.88, closed=True)
    inner_pane = np.array(
        [
            [lx - lw * 0.26, ly - lantern_h * 0.30],
            [lx + lw * 0.26, ly - lantern_h * 0.30],
            [lx + lw * 0.31, ly + lantern_h * 0.19],
            [lx - lw * 0.31, ly + lantern_h * 0.19],
        ],
        dtype=np.float64,
    )
    cel.fill(inner_pane, style.palette.accent_warm, alpha=0.88, closed=True)

    # Burnished brass wick burner cup
    burner = np.array(
        [
            [lx - lw * 0.16, ly + lantern_h * 0.22],
            [lx - lw * 0.11, ly + lantern_h * 0.13],
            [lx + lw * 0.11, ly + lantern_h * 0.13],
            [lx + lw * 0.16, ly + lantern_h * 0.22],
        ],
        dtype=np.float64,
    )
    cel.fill(burner, style.materials.metal_lit, closed=True)
    cel.stroke_tapered(burner, style.ink.ink_hex, ink_w * 0.65, pressure_seed=draw_idx + 2)

    # Animated outer orange & inner cream flame tongue (on twos)
    fh = lantern_h * (0.31 + 0.06 * flicker)
    flame = boil_points(
        np.array(
            [
                [lx, ly + lantern_h * 0.14],
                [lx - lw * 0.17, ly + lantern_h * 0.01],
                [lx + (flicker - 0.5) * lw * 0.14, ly + lantern_h * 0.14 - fh],
                [lx + lw * 0.17, ly + lantern_h * 0.01],
            ],
            dtype=np.float64,
        ),
        boil * 0.5,
        draw_idx,
        seed=88,
    )
    cel.fill(catmull_rom_spline(flame, closed=True, samples_per_seg=5), style.palette.accent_core, closed=True)
    flame_core = np.array(
        [
            [lx, ly + lantern_h * 0.13],
            [lx - lw * 0.08, ly + lantern_h * 0.03],
            [lx + (flicker - 0.5) * lw * 0.08, ly + lantern_h * 0.13 - fh * 0.58],
            [lx + lw * 0.08, ly + lantern_h * 0.03],
        ],
        dtype=np.float64,
    )
    cel.fill(catmull_rom_spline(flame_core, closed=True, samples_per_seg=4), "#fff8df", closed=True)

    # Stepped iron/brass oil reservoir base, beveled eave hood & chimney dome
    base = np.array(
        [
            [lx - lw * 0.50, ly + lantern_h * 0.22],
            [lx + lw * 0.50, ly + lantern_h * 0.22],
            [lx + lw * 0.57, ly + lantern_h * 0.37],
            [lx - lw * 0.57, ly + lantern_h * 0.37],
        ],
        dtype=np.float64,
    )
    cap = np.array(
        [
            [lx - lw * 0.56, ly - lantern_h * 0.38],
            [lx - lw * 0.28, ly - lantern_h * 0.55],
            [lx + lw * 0.28, ly - lantern_h * 0.55],
            [lx + lw * 0.56, ly - lantern_h * 0.38],
        ],
        dtype=np.float64,
    )
    chimney = np.array(
        [
            [lx - lw * 0.20, ly - lantern_h * 0.55],
            [lx - lw * 0.14, ly - lantern_h * 0.65],
            [lx + lw * 0.14, ly - lantern_h * 0.65],
            [lx + lw * 0.20, ly - lantern_h * 0.55],
        ],
        dtype=np.float64,
    )
    for part in (base, cap, chimney):
        cel.fill(part, "#30263b", closed=True)
    # Warm brass specular rims along base collar and underside of hood
    cel.fill(
        np.array(
            [
                [lx - lw * 0.50, ly + lantern_h * 0.22],
                [lx + lw * 0.50, ly + lantern_h * 0.22],
                [lx + lw * 0.52, ly + lantern_h * 0.27],
                [lx - lw * 0.52, ly + lantern_h * 0.27],
            ],
            dtype=np.float64,
        ),
        style.materials.metal_lit,
        alpha=0.82,
        closed=True,
    )
    cel.fill(
        np.array(
            [
                [lx - lw * 0.54, ly - lantern_h * 0.38],
                [lx + lw * 0.54, ly - lantern_h * 0.38],
                [lx + lw * 0.48, ly - lantern_h * 0.42],
                [lx - lw * 0.48, ly - lantern_h * 0.42],
            ],
            dtype=np.float64,
        ),
        style.materials.metal_lit,
        alpha=0.72,
        closed=True,
    )
    for part in (base, cap, chimney):
        cel.stroke_tapered(part, style.ink.ink_hex, ink_w, pressure_seed=draw_idx + 12, closed=True)

    # Brass cage uprights + diagonal mullion lattice over glass panes
    for sx in (-lw * 0.37, 0.0, lw * 0.37):
        cel.stroke_tapered(
            np.array([[lx + sx, ly - lantern_h * 0.38], [lx + sx * 1.12, ly + lantern_h * 0.22]]),
            style.ink.ink_hex,
            ink_w * 0.90,
            pressure_seed=draw_idx + 5,
        )
    # Warm rim glow on top bail ring so it separates cleanly from dark wall
    ring = np.array(
        [
            (lx + lw * 0.17 * math.cos(a), ly - lantern_h * 0.72 + lw * 0.17 * math.sin(a))
            for a in np.linspace(0.0, math.tau, 18, endpoint=False)
        ]
    )
    cel.stroke_tapered(ring, style.materials.metal_lit, ink_w * 1.1, alpha=0.88, pressure_seed=draw_idx + 9, closed=True)
    cel.stroke_tapered(ring, style.ink.ink_hex, ink_w * 0.65, pressure_seed=draw_idx + 11, closed=True)

    rx0, ry0, roi_rgba = cel.to_roi_linear_premult()
    full_rgba = np.zeros((h, w, 4), dtype=f32)
    full_rgba[ry0 : ry0 + bh, rx0 : rx0 + bw] = roi_rgba
    return full_rgba, full_rgba[..., 3]


class Shot(Shot):
    def __init__(self) -> None:
        self._style = CEL_NOCTURNAL_WARM_COOL
        self._params: dict[str, Any] = {}
        self._sky_plate: np.ndarray | None = None
        self._arch_plate: np.ndarray | None = None
        self._timber_tex: np.ndarray | None = None
        self._brass_tex: np.ndarray | None = None
        self._fg_bokeh: np.ndarray | None = None
        self._dust_specs: tuple[tuple[float, float, float, float, float], ...] = ()

    def setup(self, ctx: RenderContext, params: dict[str, Any]) -> None:
        self._params = params
        st = self._style

        # 1. Oversized cached sky + cloud sea plate (for smooth parallax push-in)
        sky_w = int(round(ctx.width * 1.12))
        sky_h = int(round(ctx.height * 1.12))
        horizon_y_norm = float(params.get("horizon_y_norm", 0.58))
        moon_center_raw = params.get("moon_center", [0.64, 0.27])
        moon_center = (float(moon_center_raw[0]), float(moon_center_raw[1]))
        self._sky_plate = ctx.cache.get_or_build(
            "sky_clouds",
            lambda: st.paint_sky_clouds(
                sky_w,
                sky_h,
                ctx,
                seed=ctx.film_seed + 101,
                horizon_y_norm=horizon_y_norm,
                moon_center=moon_center,
            ),
            extra_key={"horizon_y_norm": horizon_y_norm, "moon_center": moon_center},
            compact_f16=False,
        )

        # 2. Cached weathered stone observatory arch plate (slightly oversized for parallax)
        arch_w = int(round(ctx.width * 1.08))
        arch_h = int(round(ctx.height * 1.08))
        arch_cx_norm = float(params.get("arch_cx_norm", 0.55))
        arch_cy_norm = float(params.get("arch_cy_norm", 0.33))
        arch_rx_norm = float(params.get("arch_rx_norm", 0.30))
        arch_ry_norm = float(params.get("arch_ry_norm", 0.22))
        self._arch_plate = ctx.cache.get_or_build(
            "stone_arch",
            lambda: _build_arch_wall_rgba(
                arch_w,
                arch_h,
                ctx,
                st,
                arch_cx_norm=arch_cx_norm,
                arch_cy_norm=arch_cy_norm,
                arch_rx_norm=arch_rx_norm,
                arch_ry_norm=arch_ry_norm,
            ),
            extra_key={
                "arch_cx_norm": arch_cx_norm,
                "arch_cy_norm": arch_cy_norm,
                "arch_rx_norm": arch_rx_norm,
                "arch_ry_norm": arch_ry_norm,
            },
            compact_f16=True,
        )

        # 3. Cached aged timber workbench texture (projected per-frame via Camera3D.warp_plane)
        tw = max(256, int(round(900 * ctx.scale)))
        th = max(256, int(round(760 * ctx.scale)))
        self._timber_tex = ctx.cache.get_or_build(
            "timber_bench",
            lambda: st.paint_timber(tw, th, ctx, seed=ctx.film_seed + 202, plank_count=7),
            compact_f16=True,
        )

        # 4. Cached brushed aged brass surface texture
        bw = max(128, int(round(512 * ctx.scale)))
        self._brass_tex = ctx.cache.get_or_build(
            "aged_brass",
            lambda: st.paint_brass(bw, bw, ctx, seed=ctx.film_seed + 303),
            compact_f16=True,
        )

        # 5. Cached foreground disc-aperture bokeh silhouette
        self._fg_bokeh = ctx.cache.get_or_build(
            "fg_bokeh",
            lambda: _build_foreground_bokeh_rgba(ctx.width, ctx.height, ctx, st),
            compact_f16=True,
        )

        # 6. Persistent deterministic atmospheric dust motes
        specs: list[tuple[float, float, float, float, float]] = []
        for i in range(46):
            rng = ctx.rng("dust", object_id=f"mote_{i}")
            specs.append(
                (
                    float(rng.uniform(0.12, 0.92)),
                    float(rng.uniform(0.12, 0.88)),
                    float(rng.uniform(0.03, 0.09)),
                    float(rng.uniform(1.8, 4.2)),
                    float(rng.uniform(0.0, math.tau)),
                )
            )
        self._dust_specs = tuple(specs)

    def frame(self, local_frame: int, ctx: RenderContext) -> np.ndarray:
        assert (
            self._sky_plate is not None
            and self._arch_plate is not None
            and self._timber_tex is not None
            and self._brass_tex is not None
            and self._fg_bokeh is not None
        )
        st = self._style
        t_cam = ctx.time_sec(local_frame)
        # Held exposure "on twos" for mechanical motion & ink boil
        draw_idx = st.draw_index(local_frame, role="prop")
        t_held = ctx.time_sec(draw_idx)

        progress = ease_in_out_cubic(local_frame / max(1.0, float(ctx.shot_frames - 1)))
        eye_start = np.asarray(self._params["eye_start"], dtype=np.float64)
        eye_end = np.asarray(self._params["eye_end"], dtype=np.float64)
        eye = eye_start + (eye_end - eye_start) * progress

        cam = Camera3D.from_fov(
            eye=eye,
            target=self._params["target"],
            fov_vertical_deg=float(self._params["fov_deg"]),
            width=ctx.width,
            height=ctx.height,
            cx_norm=float(self._params["cx_norm"]),
            cy_norm=float(self._params["cy_norm"]),
        )

        # Parallax crop from cached sky & stone arch plates driven by camera push-in
        def _crop_parallax(plate: np.ndarray, zoom: float) -> np.ndarray:
            ph, pw = plate.shape[:2]
            cw = int(round(ctx.width / zoom))
            ch = int(round(ctx.height / zoom))
            ox = max(0, min(pw - cw, int(round((pw - cw) * (0.5 + 0.08 * progress)))))
            oy = max(0, min(ph - ch, int(round((ph - ch) * (0.5 - 0.05 * progress)))))
            return cv2.resize(plate[oy : oy + ch, ox : ox + cw], (ctx.width, ctx.height), interpolation=cv2.INTER_LINEAR)

        sky_zoom = 1.0 + 0.025 * progress
        arch_zoom = 1.0 + 0.065 * progress
        frame_rgb = _crop_parallax(self._sky_plate, sky_zoom)
        arch_rgba = _crop_parallax(self._arch_plate, arch_zoom)
        frame_rgb = over_premult(frame_rgb, arch_rgba)

        # 3D perspective-projected aged timber workbench (plane at z = 0.72m extending past bottom foreground)
        bench_rgba = cam.warp_plane(
            self._timber_tex,
            p0=(-1.65, 0.78, 0.72),
            e1=(1.0, 0.0, 0.0),
            e2=(0.0, 1.0, 0.0),
            meters_w=3.3,
            meters_h=2.9,
            fog=(hex_to_linear(st.palette.shadow_deep), 2.8, 0.14),
        )
        # Apply cool moonlight gradient onto workbench before contact shadows
        bench_lit = apply_directional_and_ambient(
            bench_rgba[..., :3],
            ambient_hex=st.palette.shadow_deep,
            ambient_strength=0.58,
            key_hex=st.palette.key_cool,
            key_dir_xy=(0.6, -0.7),
            key_strength=0.78,
        )
        bench_rgba = np.dstack([bench_lit * bench_rgba[..., 3:4], bench_rgba[..., 3:4]]).astype(f32)
        frame_rgb = over_premult(frame_rgb, bench_rgba)

        # Project 3D anchor coordinates for astrolabe and oil lantern
        astro_xy, _ = cam.project(np.array(self._params["astrolabe_world"], dtype=np.float64))
        astro_scale_px = cam.scale_at(self._params["astrolabe_world"])
        astro_r = astro_scale_px * float(self._params.get("astro_scale_factor", 0.44))

        lantern_xy, _ = cam.project(np.array(self._params["lantern_world"], dtype=np.float64))
        lantern_scale_px = cam.scale_at(self._params["lantern_world"])
        lantern_h = lantern_scale_px * float(self._params.get("lantern_scale_factor", 0.30))

        lx, ly = float(lantern_xy[0]), float(lantern_xy[1])
        ax, ay = float(astro_xy[0]), float(astro_xy[1])

        # Subtle warm oil lantern flicker (on twos for flame core, smooth on glow)
        flicker = 0.5 + 0.5 * math.sin(t_held * 9.5 + 0.4 * math.cos(t_held * 17.0))
        glow_flicker = 0.94 + 0.08 * math.sin(t_cam * 8.2)

        # Direction vector from lantern -> astrolabe determines cel light angle & cast shadow
        dx_la = ax - lx
        dy_la = ay - ly
        light_angle_rad = math.atan2(-dy_la, -dx_la)

        astro_rgba, astro_alpha = _draw_astrolabe_assembly(
            ctx.width,
            ctx.height,
            ctx,
            st,
            cx=ax,
            cy=ay,
            radius_px=astro_r,
            t_held=t_held,
            draw_idx=draw_idx,
            base_rpm=float(self._params["base_rpm"]),
            brass_tex=self._brass_tex,
            light_angle_rad=light_angle_rad,
        )
        lantern_rgba, lantern_alpha = _draw_oil_lantern_cel(
            ctx.width,
            ctx.height,
            ctx,
            st,
            lx=lx,
            ly=ly,
            lantern_h=lantern_h,
            draw_idx=draw_idx,
            flicker=flicker,
        )

        # Cast tight AO contact shadow + elongated directional shadow onto the timber workbench
        frame_rgb = project_contact_shadow(
            frame_rgb,
            astro_alpha,
            shift_x=4.0 * ctx.scale,
            shift_y=12.0 * ctx.scale,
            blur_sigma=max(1.5, 4.5 * ctx.scale),
            shadow_hex=st.palette.shadow_deep,
            opacity=0.80,
        )
        frame_rgb = project_contact_shadow(
            frame_rgb,
            astro_alpha,
            shift_x=26.0 * ctx.scale,
            shift_y=36.0 * ctx.scale,
            blur_sigma=max(2.5, 11.0 * ctx.scale),
            shadow_hex=st.palette.shadow_deep,
            opacity=0.56,
        )
        frame_rgb = project_contact_shadow(
            frame_rgb,
            lantern_alpha,
            shift_x=-4.0 * ctx.scale,
            shift_y=14.0 * ctx.scale,
            blur_sigma=max(1.5, 5.0 * ctx.scale),
            shadow_hex=st.palette.shadow_deep,
            opacity=0.72,
        )

        # Composite astrolabe and lantern cels
        frame_rgb = over_premult(frame_rgb, astro_rgba)
        frame_rgb = over_premult(frame_rgb, lantern_rgba)

        # Warm localized lantern illumination across bench, left arch stones & astrolabe brass
        lantern_radius = max(80.0, 520.0 * ctx.scale)
        frame_rgb = add_lantern_illumination(
            frame_rgb,
            lx,
            ly - lantern_h * 0.05,
            radius_px=lantern_radius,
            warm_hex=st.palette.accent_warm,
            intensity=0.78 * glow_flicker,
            core_hex=st.palette.accent_core,
        )

        # Volumetric cool moonlight shaft entering from upper-right arch
        w, h = ctx.width, ctx.height
        shaft_quad = [
            (w * 0.44, h * 0.14),
            (w * 0.80, h * 0.18),
            (w * 0.68, h * 0.78),
            (w * 0.18, h * 0.74),
        ]
        frame_rgb = add_volumetric_shaft(
            frame_rgb,
            shaft_quad,
            color_hex=st.palette.key_cool,
            intensity=0.14,
            soft_px=max(8.0, 32.0 * ctx.scale),
            seed=ctx.film_seed + 55,
        )

        # Atmospheric drifting dust motes (on ones)
        frame_rgb = render_dust_motes(
            frame_rgb,
            self._dust_specs,
            t_cam,
            ctx.scale,
            lantern_xy=(lx, ly),
            lantern_radius=lantern_radius,
            warm_hex=st.palette.accent_core,
            cool_hex=st.palette.key_cool,
        )

        # Foreground out-of-focus depth silhouette with amplified parallax
        fg_zoom = 1.0 + 0.14 * progress
        M_fg = np.float32([[fg_zoom, 0.0, (1.0 - fg_zoom) * w * 0.5], [0.0, fg_zoom, (1.0 - fg_zoom) * h * 0.5]])
        fg_warped = cv2.warpAffine(self._fg_bokeh, M_fg, (w, h), borderMode=cv2.BORDER_CONSTANT)
        frame_rgb = over_premult(frame_rgb, fg_warped)

        # Restrained 35mm cel finishing
        return st.finish(frame_rgb, local_frame, ctx)
