"""Reusable procedural mechanical geometry: involute gears, engraved rings, shafts, and brackets."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from renderers.python2d.ink import LocalizedCel, boil_points, catmull_rom_spline


def coupled_angle(t_sec: float, base_rpm: float, ratio: float = 1.0, phase_rad: float = 0.0) -> float:
    """Compute coupled angular position in radians from RPM and gear ratio."""
    return phase_rad + t_sec * (base_rpm / 60.0) * math.tau * ratio


def wheel_angle_from_distance(
    distance_px: float,
    wheel_radius_px: float,
    initial_rad: float = 0.0,
) -> float:
    """Compute exact slip-free rolling wheel angle (radians) from linear track displacement."""
    return float(initial_rad) + float(distance_px) / max(1e-6, float(wheel_radius_px))


def crank_pin_xy(
    wheel_center_xy: tuple[float, float],
    crank_radius_px: float,
    wheel_angle_rad: float,
    phase_rad: float = 0.0,
) -> tuple[float, float]:
    """Return screen-space `(x, y)` coordinates of a crankpin mounted on a rotating driving wheel."""
    a = float(wheel_angle_rad) + float(phase_rad)
    return (
        float(wheel_center_xy[0]) + float(crank_radius_px) * math.cos(a),
        float(wheel_center_xy[1]) + float(crank_radius_px) * math.sin(a),
    )


def connecting_rod_endpoints(
    crank_xy: tuple[float, float],
    crosshead_y: float,
    rod_length_px: float,
    direction: float = 1.0,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Solve horizontal slider-crank crosshead position `(x_cross, crosshead_y)` preserving rod length."""
    cx, cy = float(crank_xy[0]), float(crank_xy[1])
    dy = float(crosshead_y) - cy
    L = max(abs(dy) + 1.0, float(rod_length_px))
    dx = math.sqrt(max(0.0, L * L - dy * dy))
    sign = 1.0 if direction >= 0.0 else -1.0
    return (cx, cy), (cx + sign * dx, float(crosshead_y))


def gear_outline_points(
    cx: float,
    cy: float,
    outer_r: float,
    root_r: float,
    teeth: int,
    angle_rad: float,
) -> np.ndarray:
    """Generate clean closed polyline for an involute-profile gear."""
    pts: list[tuple[float, float]] = []
    step = math.tau / float(teeth)
    for i in range(teeth):
        a0 = angle_rad + i * step
        a1 = a0 + step * 0.16
        a2 = a0 + step * 0.30
        a3 = a0 + step * 0.56
        a4 = a0 + step * 0.70
        pts.extend(
            [
                (cx + root_r * math.cos(a0), cy + root_r * math.sin(a0)),
                (cx + root_r * math.cos(a1), cy + root_r * math.sin(a1)),
                (cx + outer_r * math.cos(a2), cy + outer_r * math.sin(a2)),
                (cx + outer_r * math.cos(a3), cy + outer_r * math.sin(a3)),
                (cx + root_r * math.cos(a4), cy + root_r * math.sin(a4)),
            ]
        )
    return np.asarray(pts, dtype=np.float64)


def draw_cel_gear(
    cel: LocalizedCel,
    cx: float,
    cy: float,
    outer_r: float,
    inner_r: float,
    teeth: int,
    angle_rad: float,
    *,
    lit_hex: str,
    shadow_hex: str,
    rim_hex: str,
    ink_hex: str,
    ink_width: float,
    spokes: int = 6,
    light_angle_rad: float = -math.pi * 0.75,
    draw_index: int = 0,
    boil_amp: float = 0.0,
) -> None:
    """Draw a cel-shaded, ink-outlined mechanical gear with spoke cutouts onto a LocalizedCel."""
    root_r = outer_r * 0.85
    pts = gear_outline_points(cx, cy, outer_r, root_r, teeth, angle_rad)
    if boil_amp > 0.0:
        pts = boil_points(pts, boil_amp, draw_index, seed=teeth * 13 + 7)

    ctx = cel.ctx
    # Build main silhouette + EVEN_ODD spoke/bore cutouts
    ctx.save()
    ctx.set_fill_rule(1)  # CAIRO_FILL_RULE_EVEN_ODD
    cel.path(pts, closed=True)

    ring_outer = root_r * 0.76
    ring_inner = inner_r * 1.38
    if spokes > 0 and ring_outer > ring_inner * 1.12:
        spoke_step = math.tau / float(spokes)
        gap = spoke_step * 0.62
        for s in range(spokes):
            sa0 = angle_rad + s * spoke_step + (spoke_step - gap) * 0.5
            sa1 = sa0 + gap
            ctx.new_sub_path()
            ctx.arc(cx, cy, ring_outer, sa0, sa1)
            ctx.arc_negative(cx, cy, ring_inner, sa1, sa0)
            ctx.close_path()

    ctx.new_sub_path()
    ctx.arc(cx, cy, inner_r * 0.44, 0.0, math.tau)
    ctx.close_path()

    # Clip region for machined multi-tone cel fill + recessed web bevel + rim catchlight
    ctx.clip_preserve()
    cel.fill(pts, lit_hex, closed=True)

    # Stepped concentric rim & recessed web pocket (breaks up flat geometric plane)
    n_arc = 40
    ang_full = np.linspace(0.0, math.tau, n_arc, endpoint=False)
    web_r = root_r * 0.86
    web_pts = np.column_stack([cx + web_r * np.cos(ang_full), cy + web_r * np.sin(ang_full)])
    cel.fill(web_pts, shadow_hex, alpha=0.22, closed=True)

    # Curved shadow zone opposite light_angle_rad
    nx, ny = math.cos(light_angle_rad), math.sin(light_angle_rad)
    tx, ty = -ny, nx
    R = outer_r * 1.35
    shadow_poly = np.array(
        [
            [cx + tx * R + nx * outer_r * 0.14, cy + ty * R + ny * outer_r * 0.14],
            [cx - nx * outer_r * 0.20, cy - ny * outer_r * 0.20],
            [cx - tx * R + nx * outer_r * 0.14, cy - ty * R + ny * outer_r * 0.14],
            [cx - tx * R - nx * R * 1.5, cy - ty * R - ny * R * 1.5],
            [cx + tx * R - nx * R * 1.5, cy + ty * R - ny * R * 1.5],
        ],
        dtype=np.float64,
    )
    cel.fill(shadow_poly, shadow_hex, alpha=0.78, closed=True)

    # Crisp rim band & machined specular bevel facing light_angle_rad
    rim_band = np.array(
        [
            [cx + nx * outer_r * 0.72 + tx * R, cy + ny * outer_r * 0.72 + ty * R],
            [cx + nx * outer_r * 0.72 - tx * R, cy + ny * outer_r * 0.72 - ty * R],
            [cx + nx * R * 1.3 - tx * R, cy + ny * R * 1.3 - ty * R],
            [cx + nx * R * 1.3 + tx * R, cy + ny * R * 1.3 + ty * R],
        ],
        dtype=np.float64,
    )
    cel.fill(rim_band, rim_hex, alpha=0.50, closed=True)
    ctx.restore()

    # Concentric machined chamfer arc facing light source
    arc_ang = np.linspace(light_angle_rad - 1.15, light_angle_rad + 1.15, 18)
    arc_pts = np.column_stack([cx + root_r * 0.90 * np.cos(arc_ang), cy + root_r * 0.90 * np.sin(arc_ang)])
    cel.stroke_tapered(arc_pts, rim_hex, max(1.0, ink_width * 0.65), alpha=0.72, pressure_seed=draw_index + 61)

    # Variable-width organic ink outline around gear perimeter
    cel.stroke_tapered(
        pts,
        ink_hex,
        ink_width,
        pressure_seed=draw_index + teeth * 17,
        closed=True,
    )

    # Inner hub ink ring + spoke cutout perimeter ink edges
    hub_pts = np.array(
        [
            (cx + ring_inner * math.cos(a), cy + ring_inner * math.sin(a))
            for a in np.linspace(0.0, math.tau, 36, endpoint=False)
        ]
    )
    cel.stroke_tapered(hub_pts, ink_hex, ink_width * 0.75, pressure_seed=draw_index + 31, closed=True)
    if spokes > 0 and ring_outer > ring_inner * 1.12:
        spoke_step = math.tau / float(spokes)
        gap = spoke_step * 0.62
        for s in range(spokes):
            sa0 = angle_rad + s * spoke_step + (spoke_step - gap) * 0.5
            sa1 = sa0 + gap
            a_arc = np.linspace(sa0, sa1, 8)
            win = np.vstack(
                [
                    np.column_stack([cx + ring_outer * np.cos(a_arc), cy + ring_outer * np.sin(a_arc)]),
                    np.column_stack([cx + ring_inner * np.cos(a_arc[::-1]), cy + ring_inner * np.sin(a_arc[::-1])]),
                ]
            )
            cel.stroke_tapered(win, ink_hex, ink_width * 0.58, pressure_seed=draw_index + 40 + s, closed=True)


def draw_engraved_ring_cel(
    cel: LocalizedCel,
    cx: float,
    cy: float,
    outer_r: float,
    inner_r: float,
    angle_rad: float,
    *,
    lit_hex: str,
    shadow_hex: str,
    rim_hex: str,
    ink_hex: str,
    ink_width: float,
    tick_count: int = 36,
    rivet_count: int = 8,
    light_angle_rad: float = -math.pi * 0.75,
    draw_index: int = 0,
    boil_amp: float = 0.0,
) -> None:
    """Draw a concentric engraved astronomical brass ring with degree ticks and rivets."""
    n_seg = 64
    angles = np.linspace(0.0, math.tau, n_seg, endpoint=False)
    outer_pts = np.column_stack([cx + outer_r * np.cos(angles), cy + outer_r * np.sin(angles)])
    inner_pts = np.column_stack([cx + inner_r * np.cos(angles), cy + inner_r * np.sin(angles)])
    if boil_amp > 0.0:
        outer_pts = boil_points(outer_pts, boil_amp, draw_index, seed=int(outer_r) + 3)
        inner_pts = boil_points(inner_pts, boil_amp, draw_index, seed=int(inner_r) + 5)

    ctx = cel.ctx
    ctx.save()
    ctx.set_fill_rule(1)
    cel.path(outer_pts, closed=True, new_path=True)
    ctx.new_sub_path()
    cel.path(inner_pts[::-1], closed=True, new_path=False)
    ctx.clip_preserve()

    cel.fill(outer_pts, lit_hex, closed=True)
    nx, ny = math.cos(light_angle_rad), math.sin(light_angle_rad)
    tx, ty = -ny, nx
    R = outer_r * 1.25
    shadow_poly = np.array(
        [
            [cx + tx * R, cy + ty * R],
            [cx - tx * R, cy - ty * R],
            [cx - tx * R - nx * R * 1.4, cy - ty * R - ny * R * 1.4],
            [cx + tx * R - nx * R * 1.4, cy + ty * R - ny * R * 1.4],
        ],
        dtype=np.float64,
    )
    cel.fill(shadow_poly, shadow_hex, alpha=0.82, closed=True)

    # Degree ticks & inner hairline groove
    band_w = outer_r - inner_r
    tick_r0 = inner_r + band_w * 0.16
    for i in range(tick_count):
        a = angle_rad + i * (math.tau / float(tick_count))
        is_major = (i % 3) == 0
        tick_r1 = inner_r + band_w * (0.62 if is_major else 0.38)
        seg = np.array(
            [
                [cx + tick_r0 * math.cos(a), cy + tick_r0 * math.sin(a)],
                [cx + tick_r1 * math.cos(a), cy + tick_r1 * math.sin(a)],
            ]
        )
        cel.stroke_tapered(
            seg,
            ink_hex,
            ink_width * (0.65 if is_major else 0.38),
            taper_start=0.7,
            taper_end=0.7,
            pressure_seed=i + draw_index,
        )

    # Rim highlight on inner & outer machined bevels facing light source
    bevel_pts = np.column_stack(
        [
            cx + (inner_r + band_w * 0.14) * np.cos(angles),
            cy + (inner_r + band_w * 0.14) * np.sin(angles),
        ]
    )
    cel.stroke_tapered(bevel_pts, rim_hex, ink_width * 0.55, alpha=0.68, pressure_seed=draw_index + 9, closed=True)
    lit_arc = np.linspace(light_angle_rad - 1.25, light_angle_rad + 1.25, 20)
    outer_bev = np.column_stack([cx + (outer_r - band_w * 0.10) * np.cos(lit_arc), cy + (outer_r - band_w * 0.10) * np.sin(lit_arc)])
    cel.stroke_tapered(outer_bev, "#fff6d1", max(1.0, ink_width * 0.55), alpha=0.76, pressure_seed=draw_index + 15)
    ctx.restore()

    cel.stroke_tapered(outer_pts, ink_hex, ink_width, pressure_seed=draw_index + 101, closed=True)
    cel.stroke_tapered(inner_pts, ink_hex, ink_width * 0.9, pressure_seed=draw_index + 103, closed=True)

    # Brass rivets around ring midline
    mid_r = (outer_r + inner_r) * 0.5
    riv_r = max(1.8, band_w * 0.12)
    for k in range(rivet_count):
        a = angle_rad + k * (math.tau / float(rivet_count))
        rx, ry = cx + mid_r * math.cos(a), cy + mid_r * math.sin(a)
        riv_pts = np.array(
            [(rx + riv_r * math.cos(b), ry + riv_r * math.sin(b)) for b in np.linspace(0.0, math.tau, 10, endpoint=False)]
        )
        cel.fill(riv_pts, rim_hex, closed=True)
        cel.stroke_tapered(riv_pts, ink_hex, max(1.0, ink_width * 0.45), pressure_seed=k + 7, closed=True)


def draw_curved_bracket_cel(
    cel: LocalizedCel,
    ctrl_pts: Sequence[tuple[float, float]],
    thickness: float,
    *,
    lit_hex: str,
    shadow_hex: str,
    ink_hex: str,
    ink_width: float,
    draw_index: int = 0,
    boil_amp: float = 0.0,
) -> None:
    """Draw an organic curved mechanical strut/bracket via Catmull-Rom centerline + ink edge."""
    center = catmull_rom_spline(ctrl_pts, closed=False, samples_per_seg=10)
    if boil_amp > 0.0:
        center = boil_points(center, boil_amp, draw_index, seed=41)
    # Build ribbon polygon from centerline normals
    tangents = np.gradient(center, axis=0)
    norms = np.hypot(tangents[:, 0], tangents[:, 1])[:, None]
    tangents /= np.maximum(norms, 1e-6)
    normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])

    half = thickness * 0.5
    left = center + normals * half
    right = (center - normals * half)[::-1]
    poly = np.vstack([left, right])

    cel.fill(poly, lit_hex, closed=True)
    # Bottom-half cel shadow along the strut
    shadow_poly = np.vstack([center, (center - normals * half)[::-1]])
    cel.shade_clipped(poly, shadow_poly, shadow_hex, alpha=0.82)
    cel.stroke_tapered(poly, ink_hex, ink_width, pressure_seed=draw_index + 55, closed=True)


def draw_steel_rod_cel(
    cel: LocalizedCel,
    p0: tuple[float, float],
    p1: tuple[float, float],
    thickness: float,
    *,
    lit_hex: str,
    shadow_hex: str,
    rim_hex: str,
    ink_hex: str,
    ink_width: float,
    end_boss_radius: float = 0.0,
    draw_index: int = 0,
) -> None:
    """Draw a rigid straight locomotive coupling/connecting rod with end bosses and ink shading."""
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    dx, dy = x1 - x0, y1 - y0
    seg_len = max(1e-4, math.hypot(dx, dy))
    ux, uy = dx / seg_len, dy / seg_len
    nx, ny = -uy, ux
    # Ensure normal points downward in screen coordinates for underside shadow
    if ny < 0.0:
        nx, ny = -nx, -ny
    half = max(1.0, float(thickness) * 0.5)

    poly = np.array(
        [
            [x0 - nx * half, y0 - ny * half],
            [x1 - nx * half, y1 - ny * half],
            [x1 + nx * half, y1 + ny * half],
            [x0 + nx * half, y0 + ny * half],
        ],
        dtype=np.float64,
    )
    cel.fill(poly, lit_hex, closed=True)
    shadow_poly = np.array(
        [
            [x0 + nx * half * 0.12, y0 + ny * half * 0.12],
            [x1 + nx * half * 0.12, y1 + ny * half * 0.12],
            [x1 + nx * half, y1 + ny * half],
            [x0 + nx * half, y0 + ny * half],
        ],
        dtype=np.float64,
    )
    cel.shade_clipped(poly, shadow_poly, shadow_hex, alpha=0.80)
    top_edge = np.array([[x0 - nx * (half * 0.65), y0 - ny * (half * 0.65)], [x1 - nx * (half * 0.65), y1 - ny * (half * 0.65)]])
    cel.stroke_tapered(top_edge, rim_hex, max(0.8, ink_width * 0.55), alpha=0.72, pressure_seed=draw_index + 17)
    cel.stroke_tapered(poly, ink_hex, ink_width, pressure_seed=draw_index + 33, closed=True)

    if end_boss_radius > 0.5:
        ang = np.linspace(0.0, math.tau, 16, endpoint=False)
        for idx, (bx, by) in enumerate(((x0, y0), (x1, y1))):
            boss = np.column_stack([bx + end_boss_radius * np.cos(ang), by + end_boss_radius * np.sin(ang)])
            cel.fill(boss, lit_hex, closed=True)
            cel.stroke_tapered(boss, ink_hex, ink_width * 0.85, pressure_seed=draw_index + 70 + idx, closed=True)
