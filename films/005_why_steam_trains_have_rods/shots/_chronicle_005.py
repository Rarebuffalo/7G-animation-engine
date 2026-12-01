"""Shared locomotive rig, double-acting steam cutaway, and mobile callout helpers for Film 005."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw

from core.color import f32, hex_to_linear, linear_to_srgb, srgb_rgba_u8_to_linear_premult_rgba
from core.compositor import over_premult_roi
from renderers.python2d import (
    LocalizedCel,
    add_lantern_illumination,
    add_surface_rim_highlight,
    connecting_rod_endpoints,
    crank_pin_xy,
    draw_steel_rod_cel,
    load_rgba_asset,
    wheel_angle_from_distance,
)
from renderers.python2d.captions import resolve_caption_font
from renderers.python2d.rig import warp_sprite_to_roi
from renderers.python2d.spatial import AttachedFollower, GroundPath2D, solve_grounded_vehicle

LOCO_ANCHORS: dict[str, object] = {
    "drivers_u": (0.3785, 0.5391, 0.7001),
    "drivers_v": 0.8267,
    "drive_radius_norm_h": 0.1630,
    "drive_visible_frac": 0.9684,
    "pony_u": (0.0886, 0.1990, 0.8741),
    "pony_v": 0.8999,
    "pony_radius_norm_h": 0.0898,
    "pony_visible_frac": 0.9669,
    "crosshead_v": 0.7808,
    "cylinder_front_u": 0.798,
    "chimney_uv": (0.8006, 0.012),
    "headlamp_uv": (0.8708, 0.2840),
    "cab_window_uv": (0.340, 0.365),
    "crank_radius_ratio": 0.43,
}

COACH_BOGIE_US: tuple[float, ...] = (0.1738, 0.3228, 0.6893, 0.8383)
COACH_BOGIE_V: float = 0.888
COACH_WHEEL_RADIUS_NORM_H: float = 0.098
COACH_RAIL_V: float = 0.9879


def assets_prepared_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "assets" / "prepared"


def loco_visible_drive_radius(loco_h: float) -> float:
    return float(loco_h) * float(LOCO_ANCHORS["drive_radius_norm_h"]) * float(LOCO_ANCHORS["drive_visible_frac"])


def load_train_assets(ctx_cache, target_loco_w: int, *, include_coach: bool = False, macro_wheel: bool = False) -> dict[str, np.ndarray]:
    pdir = assets_prepared_dir()
    loco_w = max(96, int(target_loco_w))
    loco_h = max(48, int(round(loco_w * (512.0 / 1354.0))))
    drv_d = max(16, int(round(loco_h * (2.0 * float(LOCO_ANCHORS["drive_radius_norm_h"])))))
    pony_d = max(10, int(round(loco_h * (2.0 * float(LOCO_ANCHORS["pony_radius_norm_h"])))))

    tag = f"f5_w{loco_w}"
    drv_file = "loco_wheel_drive_macro.png" if macro_wheel else "loco_wheel_drive.png"
    out: dict[str, np.ndarray] = {
        "loco_hull": ctx_cache.get_or_build(
            f"loco_hull_{tag}", lambda: load_rgba_asset(pdir / "loco_hull.png", (loco_w, loco_h)), compact_f16=True
        ),
        "wheel_drive": ctx_cache.get_or_build(
            f"wheel_drv_{tag}_{int(macro_wheel)}", lambda: load_rgba_asset(pdir / drv_file, (drv_d, drv_d)), compact_f16=True
        ),
        "wheel_pony": ctx_cache.get_or_build(
            f"wheel_pony_{tag}", lambda: load_rgba_asset(pdir / "loco_wheel_pony.png", (pony_d, pony_d)), compact_f16=True
        ),
    }
    if include_coach:
        coach_h = max(48, int(round(loco_h * 0.93)))
        coach_w = max(96, int(round(coach_h * (1033.0 / 496.0))))
        cw_d = max(8, int(round(coach_h * (2.0 * COACH_WHEEL_RADIUS_NORM_H))))
        out["coach"] = ctx_cache.get_or_build(
            f"coach_{tag}", lambda: load_rgba_asset(pdir / "coach_carriage.png", (coach_w, coach_h)), compact_f16=True
        )
        out["coach_wheel"] = ctx_cache.get_or_build(
            f"coach_whl_{tag}", lambda: load_rgba_asset(pdir / "loco_wheel_pony.png", (cw_d, cw_d)), compact_f16=True
        )
    return out


def paint_rail_contact_shadow(
    canvas_rgb: np.ndarray,
    *,
    x0: float,
    x1: float,
    rail_y: float,
    thickness_px: float,
    wheel_contacts_x: Sequence[tuple[float, float]] | None = None,
    shadow_hex: str = "#1c1c36",
    opacity: float = 0.72,
) -> np.ndarray:
    h, w = canvas_rgb.shape[:2]
    rx0 = max(0, int(math.floor(x0 - thickness_px * 1.6)))
    rx1 = min(w, int(math.ceil(x1 + thickness_px * 1.6)))
    ry0 = max(0, int(math.floor(rail_y - thickness_px * 1.45)))
    ry1 = min(h, int(math.ceil(rail_y + thickness_px * 0.95)))
    if rx1 <= rx0 or ry1 <= ry0:
        return canvas_rgb

    rw, rh = rx1 - rx0, ry1 - ry0
    mask = np.zeros((rh, rw), dtype=f32)
    cy = rail_y - ry0 - thickness_px * 0.30
    cx = 0.5 * (x0 + x1) - rx0 - thickness_px * 0.35
    half_len = max(8.0, 0.49 * (x1 - x0))
    cv2.ellipse(
        mask,
        (int(round(cx)), int(round(cy))),
        (int(round(half_len)), max(2, int(round(thickness_px * 0.72)))),
        0.0,
        0.0,
        360.0,
        0.82,
        -1,
        cv2.LINE_AA,
    )
    mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, thickness_px * 0.42))

    if wheel_contacts_x:
        ao = np.zeros((rh, rw), dtype=f32)
        for wx, w_rad in wheel_contacts_x:
            lx = int(round(wx - rx0))
            ly = int(round(rail_y - ry0 + max(0.5, thickness_px * 0.05)))
            cv2.ellipse(
                ao,
                (lx, ly),
                (max(3, int(round(w_rad * 0.62))), max(1, int(round(max(1.5, thickness_px * 0.18))))),
                0.0,
                0.0,
                360.0,
                1.0,
                -1,
                cv2.LINE_AA,
            )
        ao = cv2.GaussianBlur(ao, (0, 0), max(0.6, thickness_px * 0.14))
        mask = np.clip(np.maximum(mask * opacity, ao * min(0.92, opacity + 0.16)), 0.0, 0.92)
    else:
        mask = np.clip(mask * opacity, 0.0, 0.85)

    att = mask[..., None]
    c_sh = hex_to_linear(shadow_hex)[None, None, :]
    out = canvas_rgb.copy()
    patch = out[ry0:ry1, rx0:rx1]
    out[ry0:ry1, rx0:rx1] = patch * (1.0 - att) + patch * c_sh * att
    return out.astype(f32)


def _draw_wheel_well_backing(
    canvas_rgb: np.ndarray,
    centers_xy: list[tuple[float, float, float]],
    chassis_top_y: float,
    rail_y: float,
    *,
    backing_hex: str = "#1a1b2c",
) -> np.ndarray:
    if not centers_xy:
        return canvas_rgb
    h, w = canvas_rgb.shape[:2]
    xs = [cx for cx, _, _ in centers_xy]
    max_r = max(r for _, _, r in centers_xy)
    rx0 = max(0, int(math.floor(min(xs) - max_r * 1.1)))
    rx1 = min(w, int(math.ceil(max(xs) + max_r * 1.1)))
    ry0 = max(0, int(math.floor(chassis_top_y)))
    ry1 = min(h, int(math.ceil(rail_y - max_r * 0.12)))
    if rx1 <= rx0 or ry1 <= ry0:
        return canvas_rgb

    rw, rh = rx1 - rx0, ry1 - ry0
    alpha = np.zeros((rh, rw), dtype=f32)
    for cx, cy, rad in centers_xy:
        cv2.ellipse(
            alpha,
            (int(round(cx - rx0)), int(round(cy - ry0 - rad * 0.08))),
            (max(2, int(round(rad * 0.92))), max(2, int(round(rad * 0.72)))),
            0.0,
            0.0,
            360.0,
            0.90,
            -1,
            cv2.LINE_AA,
        )
    alpha = cv2.GaussianBlur(alpha, (0, 0), 1.4)
    c_bg = hex_to_linear(backing_hex)[None, None, :]
    patch = np.dstack([c_bg * alpha[..., None], alpha]).astype(f32)
    return over_premult_roi(canvas_rgb, patch, rx0, ry0)


def _harmonize_sprite_atmosphere(
    sprite_rgba: np.ndarray,
    *,
    haze_mix: float = 0.032,
    haze_hex: str = "#8a6d6b",
    soften_sigma: float = 0.35,
) -> np.ndarray:
    out = sprite_rgba.copy()
    a = out[..., 3:4]
    if haze_mix > 0.0:
        c_haze = hex_to_linear(haze_hex)[None, None, :]
        out[..., :3] = out[..., :3] * (1.0 - haze_mix) + c_haze * (a * haze_mix)
    if soften_sigma > 0.2:
        out = cv2.GaussianBlur(out, (0, 0), soften_sigma)
        out[..., :3] = np.clip(out[..., :3], 0.0, out[..., 3:4] + f32(1e-6))
    return out.astype(f32)


def draw_articulated_rods(
    canvas_rgb: np.ndarray,
    *,
    driver_centers: list[tuple[float, float]],
    crank_radius_px: float,
    wheel_angle_rad: float,
    crosshead_y: float,
    cylinder_front_x: float,
    scale_ref: float,
    draw_index: int = 0,
    highlight_coupling: float = 0.0,
    highlight_main: float = 0.0,
) -> np.ndarray:
    """Render articulated coupling rod, main connecting rod, and crosshead with selective highlight support."""
    h, w = canvas_rgb.shape[:2]
    pins = [crank_pin_xy(c, crank_radius_px, wheel_angle_rad) for c in driver_centers]
    mid_pin = pins[1]
    rod_len = max(20.0, abs(cylinder_front_x - driver_centers[1][0]) - crank_radius_px * 0.55)
    p_crank, p_cross = connecting_rod_endpoints(mid_pin, crosshead_y, rod_len, direction=1.0)

    all_x = [p[0] for p in pins] + [p_cross[0], cylinder_front_x + 8.0]
    all_y = [p[1] for p in pins] + [p_cross[1], crosshead_y]
    pad = int(math.ceil(max(14.0, 32.0 * scale_ref)))
    rx0 = max(0, int(math.floor(min(all_x))) - pad)
    ry0 = max(0, int(math.floor(min(all_y))) - pad)
    rx1 = min(w, int(math.ceil(max(all_x))) + pad)
    ry1 = min(h, int(math.ceil(max(all_y))) + pad)
    if rx1 <= rx0 or ry1 <= ry0:
        return canvas_rgb

    rw, rh = rx1 - rx0, ry1 - ry0
    cel = LocalizedCel(rx0, ry0, rw, rh, supersample=2)

    rod_thick = max(2.2, 6.4 * scale_ref)
    ink_w = max(0.9, 1.8 * scale_ref)

    guide_x0 = p_crank[0] + rod_len * 0.62 - crank_radius_px * 1.15
    guide_x1 = cylinder_front_x
    draw_steel_rod_cel(
        cel,
        (guide_x0, crosshead_y - rod_thick * 0.85),
        (guide_x1, crosshead_y - rod_thick * 0.85),
        max(1.4, rod_thick * 0.48),
        lit_hex="#9c938c",
        shadow_hex="#292c44",
        rim_hex="#f5dbb0",
        ink_hex="#201d28",
        ink_width=ink_w * 0.8,
        draw_index=draw_index,
    )
    draw_steel_rod_cel(
        cel,
        p_cross,
        (cylinder_front_x + 2.0, crosshead_y),
        max(1.8, rod_thick * 0.62),
        lit_hex="#bfb2a3",
        shadow_hex="#343752",
        rim_hex="#ffe4b5",
        ink_hex="#201d28",
        ink_width=ink_w * 0.85,
        draw_index=draw_index + 1,
    )

    c_lit = "#ffd578" if highlight_coupling > 0.35 else "#b5a99c"
    c_rim = "#fff4cf" if highlight_coupling > 0.35 else "#ffe2b0"
    draw_steel_rod_cel(
        cel,
        pins[0],
        pins[2],
        rod_thick * (1.12 if highlight_coupling > 0.35 else 1.0),
        lit_hex=c_lit,
        shadow_hex="#594024" if highlight_coupling > 0.35 else "#2d3048",
        rim_hex=c_rim,
        ink_hex="#201d28",
        ink_width=ink_w,
        end_boss_radius=rod_thick * 0.74,
        draw_index=draw_index + 2,
    )
    draw_steel_rod_cel(
        cel,
        pins[1],
        (pins[1][0] + 0.5, pins[1][1]),
        rod_thick * 1.08,
        lit_hex=c_lit,
        shadow_hex="#2d3048",
        rim_hex=c_rim,
        ink_hex="#201d28",
        ink_width=ink_w * 0.9,
        end_boss_radius=rod_thick * 0.80,
        draw_index=draw_index + 3,
    )

    m_lit = "#ffd578" if highlight_main > 0.35 else "#c7baa8"
    draw_steel_rod_cel(
        cel,
        p_crank,
        p_cross,
        rod_thick * (1.14 if highlight_main > 0.35 else 1.05),
        lit_hex=m_lit,
        shadow_hex="#594024" if highlight_main > 0.35 else "#323550",
        rim_hex="#fff4cf" if highlight_main > 0.35 else "#ffe7ba",
        ink_hex="#201d28",
        ink_width=ink_w,
        end_boss_radius=rod_thick * 0.82,
        draw_index=draw_index + 4,
    )

    bx, by = p_cross
    bw, bh = max(4.0, rod_thick * 1.65), max(4.0, rod_thick * 1.45)
    block = np.array(
        [[bx - bw, by - bh], [bx + bw, by - bh], [bx + bw, by + bh], [bx - bw, by + bh]],
        dtype=np.float64,
    )
    cel.fill(block, "#b5a899", closed=True)
    cel.stroke_tapered(block, "#201d28", ink_w * 0.9, pressure_seed=draw_index + 9, closed=True)
    return cel.composite_onto(canvas_rgb)


def render_locomotive_assembly(
    canvas_rgb: np.ndarray,
    assets: dict[str, np.ndarray],
    *,
    rail_path: GroundPath2D,
    world_front_s_px: float,
    cam_x_px: float = 0.0,
    t_sec: float = 0.0,
    scale: float = 1.0,
    draw_index: int = 0,
    with_coach: bool = False,
    suspension_bounce_px: float = 0.0,
    headlamp_intensity: float = 0.58,
    rim_strength: float = 0.24,
    atmosphere_haze: float = 0.035,
    soften_sigma: float = 0.35,
    highlight_coupling: float = 0.0,
    highlight_main: float = 0.0,
    highlight_driver_idx: int | None = None,
) -> tuple[np.ndarray, tuple[float, float], float]:
    """Composite grounded Akatsuki No. 7 bound to `rail_path`; returns `(rgb, chimney_xy, theta_drive)`."""
    hull = assets["loco_hull"]
    wh_drv = assets["wheel_drive"]
    wh_pony = assets["wheel_pony"]
    lh, lw = hull.shape[:2]

    r_drive_vis = loco_visible_drive_radius(lh)
    r_pony_vis = float(lh) * float(LOCO_ANCHORS["pony_radius_norm_h"]) * float(LOCO_ANCHORS["pony_visible_frac"])
    flange_sink = 1.6 * scale

    pose = solve_grounded_vehicle(
        rail_path,
        world_front_s_px,
        cam_x_px=cam_x_px,
        wheel_visible_radius_px=r_drive_vis,
        contact_sink_px=flange_sink,
    )
    loco_front_x = pose.screen_front_x
    effective_rail_y = pose.screen_rail_y
    theta_drive = pose.wheel_angle_rad
    loco_x0 = float(loco_front_x) - float(lw)
    loco_y0 = effective_rail_y - (float(LOCO_ANCHORS["drivers_v"]) * float(lh) + r_drive_vis)

    ang_drv_deg = math.degrees(theta_drive)
    ang_pony_deg = math.degrees(wheel_angle_from_distance(world_front_s_px, r_pony_vis))
    out = canvas_rgb

    if with_coach and "coach" in assets:
        coach = assets["coach"]
        ch, cw = coach.shape[:2]
        gap = max(2.0, lw * 0.008)
        follower = AttachedFollower(coupling_gap_px=-gap)
        coach_front_s = follower.follower_arc_s(float(world_front_s_px) - float(lw))
        coach_sample = rail_path.sample_at_s(coach_front_s)
        coach_x0 = coach_sample.world_x - cam_x_px - float(cw)
        coach_rail_y = coach_sample.world_y + flange_sink
        coach_y0 = coach_rail_y - COACH_RAIL_V * float(ch)
        c_r_vis = COACH_WHEEL_RADIUS_NORM_H * float(ch) * float(LOCO_ANCHORS["pony_visible_frac"])
        coach_wheel_xs = [(coach_x0 + bu * float(cw), c_r_vis) for bu in COACH_BOGIE_US]

        out = paint_rail_contact_shadow(
            out,
            x0=coach_x0 + cw * 0.06,
            x1=coach_x0 + cw * 0.94,
            rail_y=coach_rail_y - flange_sink * 0.4,
            thickness_px=max(5.0, ch * 0.060),
            wheel_contacts_x=coach_wheel_xs,
            opacity=0.68,
        )
        coach_graded = _harmonize_sprite_atmosphere(coach, haze_mix=atmosphere_haze, soften_sigma=soften_sigma * scale)
        out = over_premult_roi(
            out, coach_graded, int(round(coach_x0)), int(round(coach_y0 + suspension_bounce_px * 0.55))
        )
        if "coach_wheel" in assets:
            c_wh = assets["coach_wheel"]
            c_deg = math.degrees(wheel_angle_from_distance(world_front_s_px, c_r_vis))
            wy_c = coach_rail_y - c_r_vis
            for wx_c, _ in coach_wheel_xs:
                out = warp_sprite_to_roi(out, c_wh, center_xy=(wx_c, wy_c), pivot_norm=(0.5, 0.5), angle_deg=c_deg)

    drv_centers = [
        (loco_x0 + float(u) * float(lw), effective_rail_y - r_drive_vis)
        for u in LOCO_ANCHORS["drivers_u"]  # type: ignore[index]
    ]
    pony_centers = [
        (loco_x0 + float(u) * float(lw), effective_rail_y - r_pony_vis)
        for u in LOCO_ANCHORS["pony_u"]  # type: ignore[index]
    ]
    all_contacts = [(cx, r_drive_vis) for cx, _ in drv_centers] + [(cx, r_pony_vis) for cx, _ in pony_centers]

    out = paint_rail_contact_shadow(
        out,
        x0=loco_x0 + lw * 0.05,
        x1=loco_x0 + lw * 0.97,
        rail_y=effective_rail_y - flange_sink * 0.4,
        thickness_px=max(6.0, lh * 0.072),
        wheel_contacts_x=all_contacts,
        opacity=0.74,
    )
    backing_list = [(cx, cy, r_drive_vis * 1.03) for cx, cy in drv_centers] + [
        (cx, cy, r_pony_vis * 1.03) for cx, cy in pony_centers
    ]
    out = _draw_wheel_well_backing(out, backing_list, loco_y0 + lh * 0.72 + suspension_bounce_px, effective_rail_y)

    wh_pony_h = _harmonize_sprite_atmosphere(wh_pony, haze_mix=atmosphere_haze * 0.85, soften_sigma=soften_sigma * 0.7 * scale)
    wh_drv_h = _harmonize_sprite_atmosphere(wh_drv, haze_mix=atmosphere_haze * 0.85, soften_sigma=soften_sigma * 0.7 * scale)
    for wx, wy in pony_centers:
        out = warp_sprite_to_roi(out, wh_pony_h, center_xy=(wx, wy), pivot_norm=(0.5, 0.5), angle_deg=ang_pony_deg)
    for idx_d, (wx, wy) in enumerate(drv_centers):
        w_img = wh_drv_h
        if highlight_driver_idx is not None and idx_d == highlight_driver_idx:
            glow_rgb = add_surface_rim_highlight(
                w_img[..., :3], w_img[..., 3], dir_xy=(0.75, -0.65), rim_hex="#ffdf80", width_px=max(2.0, 4.0 * scale), strength=0.72
            )
            w_img = np.dstack([np.clip(glow_rgb, 0.0, w_img[..., 3:4] + f32(1e-6)), w_img[..., 3]]).astype(f32)
        out = warp_sprite_to_roi(out, w_img, center_xy=(wx, wy), pivot_norm=(0.5, 0.5), angle_deg=ang_drv_deg)

    hull_graded = _harmonize_sprite_atmosphere(hull, haze_mix=atmosphere_haze, soften_sigma=soften_sigma * scale)
    if rim_strength > 0.0:
        h_rgb = add_surface_rim_highlight(
            hull_graded[..., :3],
            hull_graded[..., 3],
            dir_xy=(0.75, -0.65),
            rim_hex="#ffcf82",
            width_px=max(1.2, 2.4 * (lw / 1000.0)),
            strength=rim_strength,
        )
        hull_graded = np.dstack([np.clip(h_rgb, 0.0, hull_graded[..., 3:4] + f32(1e-6)), hull_graded[..., 3]]).astype(f32)
    out = over_premult_roi(out, hull_graded, int(round(loco_x0)), int(round(loco_y0 + suspension_bounce_px)))

    crank_r = r_drive_vis * float(LOCO_ANCHORS["crank_radius_ratio"])
    cross_y = loco_y0 + float(LOCO_ANCHORS["crosshead_v"]) * float(lh) + suspension_bounce_px * 0.65
    cyl_front_x = loco_x0 + float(LOCO_ANCHORS["cylinder_front_u"]) * float(lw)
    out = draw_articulated_rods(
        out,
        driver_centers=drv_centers,
        crank_radius_px=crank_r,
        wheel_angle_rad=theta_drive,
        crosshead_y=cross_y,
        cylinder_front_x=cyl_front_x,
        scale_ref=lw / 1000.0,
        draw_index=draw_index,
        highlight_coupling=highlight_coupling,
        highlight_main=highlight_main,
    )

    hl_u, hl_v = LOCO_ANCHORS["headlamp_uv"]  # type: ignore[misc]
    hl_x = loco_x0 + float(hl_u) * float(lw)
    hl_y = loco_y0 + float(hl_v) * float(lh) + suspension_bounce_px
    if headlamp_intensity > 0.0:
        flicker = 0.94 + 0.06 * math.sin(t_sec * 11.0)
        out = add_lantern_illumination(
            out,
            hl_x + lw * 0.04,
            hl_y + lh * 0.02,
            radius_px=max(24.0, lw * 0.16),
            warm_hex="#ffba55",
            intensity=headlamp_intensity * flicker,
            core_hex="#fff0ba",
        )
        cab_u, cab_v = LOCO_ANCHORS["cab_window_uv"]  # type: ignore[misc]
        out = add_lantern_illumination(
            out,
            loco_x0 + float(cab_u) * float(lw),
            loco_y0 + float(cab_v) * float(lh) + suspension_bounce_px,
            radius_px=max(14.0, lw * 0.07),
            warm_hex="#ff9a38",
            intensity=0.22 * (0.85 + 0.15 * math.sin(t_sec * 17.3 + 0.8)),
            core_hex="#ffe09e",
        )

    ch_u, ch_v = LOCO_ANCHORS["chimney_uv"]  # type: ignore[misc]
    chimney_xy = (loco_x0 + float(ch_u) * float(lw), loco_y0 + float(ch_v) * float(lh) + suspension_bounce_px)
    return out, chimney_xy, theta_drive


def build_telegraph_pole_tile(tile_w: int, tile_h: int, scale: float) -> np.ndarray:
    cel = LocalizedCel(0, 0, tile_w, tile_h, supersample=1)
    y_base = float(tile_h)
    y_top = float(tile_h) * 0.16
    x_posts = [tile_w * 0.25, tile_w * 0.75]
    ink_w = max(1.0, 2.0 * scale)

    xs = np.linspace(0.0, float(tile_w), 72)
    for wire_y, alpha_w in ((y_top + 12.0 * scale, 0.78), (y_top + 26.0 * scale, 0.62)):
        sag = 18.0 * scale * np.abs(np.sin(math.pi * (xs / float(tile_w) - 0.25) * 2.0))
        pts = np.column_stack([xs, wire_y + sag])
        cel.stroke_tapered(pts, "#2d2c45", max(1.0, 1.8 * scale), alpha=alpha_w, pressure_seed=12)

    for idx, px in enumerate(x_posts):
        pw = max(3.5, 9.0 * scale)
        pole_poly = np.array(
            [[px - pw * 0.42, y_top], [px + pw * 0.42, y_top], [px + pw * 0.58, y_base], [px - pw * 0.58, y_base]],
            dtype=np.float64,
        )
        cel.fill(pole_poly, "#66554b", closed=True)
        shade = np.array(
            [[px - pw * 0.42, y_top], [px + pw * 0.05, y_top], [px + pw * 0.05, y_base], [px - pw * 0.58, y_base]],
            dtype=np.float64,
        )
        cel.shade_clipped(pole_poly, shade, "#2b3054", alpha=0.68)
        draw_steel_rod_cel(
            cel,
            (px + pw * 0.30, y_top),
            (px + pw * 0.44, y_base),
            max(1.2, 2.0 * scale),
            lit_hex="#e6b06c",
            shadow_hex="#66554b",
            rim_hex="#ffe1a8",
            ink_hex="#272233",
            ink_width=ink_w * 0.6,
            draw_index=idx,
        )
        cel.stroke_tapered(pole_poly, "#272233", ink_w * 0.85, pressure_seed=idx + 4, closed=True)
        for cy_off in (12.0 * scale, 26.0 * scale):
            arm_w = 24.0 * scale
            draw_steel_rod_cel(
                cel,
                (px - arm_w, y_top + cy_off),
                (px + arm_w, y_top + cy_off),
                max(2.0, 4.5 * scale),
                lit_hex="#8a6c56",
                shadow_hex="#2b3054",
                rim_hex="#f2be7a",
                ink_hex="#272233",
                ink_width=ink_w * 0.75,
                draw_index=idx + 10,
            )

    _, _, rgba = cel.to_roi_linear_premult()
    return rgba


def draw_double_acting_cylinder_cutaway(
    canvas_rgb: np.ndarray,
    *,
    center_xy: tuple[float, float],
    cyl_w: float,
    cyl_h: float,
    crank_angle_rad: float,
    brass_tex_lin: np.ndarray,
    scale: float,
    draw_index: int = 0,
    extend_piston_rod_left_px: float | None = None,
) -> tuple[np.ndarray, tuple[float, float], tuple[float, float]]:
    """Render gouache-textured brass double-acting steam cylinder with exact D-slide valve & port physics.

    Returns `(updated_canvas, piston_rod_end_xy, blastpipe_top_xy)`.
    """
    cx, cy = float(center_xy[0]), float(center_xy[1])
    pad_x = max(24.0, cyl_w * 0.16)
    pad_top = max(48.0, cyl_h * 0.55)
    pad_bot = max(24.0, cyl_h * 0.18)
    rod_extra_l = max(0.0, float(extend_piston_rod_left_px or cyl_w * 0.35))

    rx0 = max(0, int(math.floor(cx - cyl_w * 0.5 - rod_extra_l - pad_x)))
    ry0 = max(0, int(math.floor(cy - cyl_h * 0.5 - pad_top)))
    rx1 = min(canvas_rgb.shape[1], int(math.ceil(cx + cyl_w * 0.5 + pad_x)))
    ry1 = min(canvas_rgb.shape[0], int(math.ceil(cy + cyl_h * 0.5 + pad_bot)))
    if rx1 <= rx0 or ry1 <= ry0:
        return canvas_rgb, (cx - cyl_w * 0.5, cy), (cx, cy - cyl_h * 0.5)

    rw, rh = rx1 - rx0, ry1 - ry0
    cel = LocalizedCel(rx0, ry0, rw, rh, supersample=2)
    ink_w = max(1.2, 2.8 * scale)

    # Geometry breakdown:
    # Upper box: Steam chest (`y_chest_t .. y_chest_b`), Lower bore: main cylinder (`y_bore_t .. y_bore_b`)
    x_l = cx - cyl_w * 0.44
    x_r = cx + cyl_w * 0.44
    bore_w = x_r - x_l
    y_bore_b = cy + cyl_h * 0.40
    y_bore_t = cy - cyl_h * 0.08
    y_bore_mid = 0.5 * (y_bore_t + y_bore_b)

    y_chest_b = y_bore_t - cyl_h * 0.09
    y_chest_t = y_chest_b - cyl_h * 0.30
    x_chest_l = cx - cyl_w * 0.36
    x_chest_r = cx + cyl_w * 0.36

    # Physics: theta=0 -> piston rightmost (+cos); theta=0..pi -> moving LEFT (push from RIGHT port!)
    piston_x = cx + (bore_w * 0.30) * math.cos(crank_angle_rad)
    piston_half_w = max(8.0, cyl_w * 0.048)

    # 90-degree-led D-slide valve: when sin(theta) > 0 (theta in 0..pi, moving left), valve shifts LEFT uncovering RIGHT port
    valve_shift = -math.sin(crank_angle_rad) * (cyl_w * 0.095)
    vx = cx + valve_shift

    # Left and Right port X channels + Central Exhaust cavity leading up to Blastpipe
    p_left_x = cx - cyl_w * 0.22
    p_right_x = cx + cyl_w * 0.22
    p_exh_x = cx
    port_w = max(6.0, cyl_w * 0.046)

    # Pressure intensities (`[0..1]`): right admission active during theta in [0..pi] (`sin > 0`), left during [pi..2pi]
    s_th = math.sin(crank_angle_rad)
    live_r = max(0.0, min(1.0, s_th * 1.15))
    live_l = max(0.0, min(1.0, -s_th * 1.15))

    # 1. Cutaway interior dark iron pocket background (steam chest + ports + main bore)
    chest_rect = np.array(
        [[x_chest_l, y_chest_t], [x_chest_r, y_chest_t], [x_chest_r, y_chest_b], [x_chest_l, y_chest_b]], dtype=np.float64
    )
    cel.fill(chest_rect, "#242538", closed=True)

    bore_rect = np.array([[x_l, y_bore_t], [x_r, y_bore_t], [x_r, y_bore_b], [x_l, y_bore_b]], dtype=np.float64)
    cel.fill(bore_rect, "#1f2030", closed=True)

    # Vertical port passages linking steam chest floor (`y_chest_b`) down into cylinder bore ends
    for px_c, x_into_bore in ((p_left_x, x_l + port_w * 0.9), (p_right_x, x_r - port_w * 0.9)):
        port_poly = np.array(
            [
                [px_c - port_w * 0.5, y_chest_b],
                [px_c + port_w * 0.5, y_chest_b],
                [x_into_bore + port_w * 0.5, y_bore_t],
                [x_into_bore - port_w * 0.5, y_bore_t],
            ],
            dtype=np.float64,
        )
        cel.fill(port_poly, "#242538", closed=True)

    # Central exhaust stack rising upward through top of steam chest
    exh_stack = np.array(
        [
            [p_exh_x - port_w * 0.85, y_chest_t - cyl_h * 0.34],
            [p_exh_x + port_w * 0.85, y_chest_t - cyl_h * 0.34],
            [p_exh_x + port_w * 0.72, y_chest_b + cyl_h * 0.03],
            [p_exh_x - port_w * 0.72, y_chest_b + cyl_h * 0.03],
        ],
        dtype=np.float64,
    )
    cel.fill(exh_stack, "#2a2f47", closed=True)

    # 2. Live warm amber steam fill inside steam chest + active chamber vs cool blue spent exhaust!
    cel.fill(chest_rect, "#ffba58", alpha=0.42, closed=True)
    # Left chamber of main cylinder
    if piston_x - piston_half_w > x_l + 2.0:
        l_cham = np.array(
            [
                [x_l + 1.0, y_bore_t + 1.0],
                [piston_x - piston_half_w, y_bore_t + 1.0],
                [piston_x - piston_half_w, y_bore_b - 1.0],
                [x_l + 1.0, y_bore_b - 1.0],
            ],
            dtype=np.float64,
        )
        cel.fill(l_cham, "#ffbe5c" if live_l > 0.05 else "#89a3cf", alpha=(0.24 + 0.60 * live_l) if live_l > 0.05 else 0.42, closed=True)

    # Right chamber of main cylinder
    if x_r - (piston_x + piston_half_w) > 2.0:
        r_cham = np.array(
            [
                [piston_x + piston_half_w, y_bore_t + 1.0],
                [x_r - 1.0, y_bore_t + 1.0],
                [x_r - 1.0, y_bore_b - 1.0],
                [piston_x + piston_half_w, y_bore_b - 1.0],
            ],
            dtype=np.float64,
        )
        cel.fill(r_cham, "#ffbe5c" if live_r > 0.05 else "#89a3cf", alpha=(0.24 + 0.60 * live_r) if live_r > 0.05 else 0.42, closed=True)

    # Active port color streams + exhaust blastpipe plume
    l_port_col = "#ffbe5c" if live_l > 0.05 else "#95add6"
    r_port_col = "#ffbe5c" if live_r > 0.05 else "#95add6"
    for px_c, x_into_bore, col, al in (
        (p_left_x, x_l + port_w * 0.9, l_port_col, 0.35 + 0.55 * live_l),
        (p_right_x, x_r - port_w * 0.9, r_port_col, 0.35 + 0.55 * live_r),
    ):
        poly_p = np.array(
            [
                [px_c - port_w * 0.42, y_chest_b],
                [px_c + port_w * 0.42, y_chest_b],
                [x_into_bore + port_w * 0.42, y_bore_t],
                [x_into_bore - port_w * 0.42, y_bore_t],
            ],
            dtype=np.float64,
        )
        cel.fill(poly_p, col, alpha=al, closed=True)

    cel.fill(exh_stack, "#a4badf", alpha=0.58 + 0.25 * max(live_l, live_r), closed=True)

    # 3. Sliding D-Slide Valve block (`vx`) bridging exhaust port & opposite port while leaving live port uncovered!
    vw = cyl_w * 0.28
    vh = (y_chest_b - y_chest_t) * 0.56
    vy_b = y_chest_b
    vy_t = vy_b - vh
    cav_w = vw * 0.46
    valve_poly = np.array(
        [
            [vx - vw * 0.5, vy_t],
            [vx + vw * 0.5, vy_t],
            [vx + vw * 0.5, vy_b],
            [vx + cav_w * 0.5, vy_b],
            [vx + cav_w * 0.42, vy_b - vh * 0.52],
            [vx - cav_w * 0.42, vy_b - vh * 0.52],
            [vx - cav_w * 0.5, vy_b],
            [vx - vw * 0.5, vy_b],
        ],
        dtype=np.float64,
    )
    cel.fill(valve_poly, "#d9a24c", closed=True)
    cel.stroke_tapered(valve_poly, "#201d28", ink_w * 0.85, pressure_seed=draw_index + 3, closed=True)
    # Valve stem rod entering left side of steam chest
    draw_steel_rod_cel(
        cel,
        (x_chest_l - cyl_w * 0.14, 0.5 * (vy_t + vy_b)),
        (vx - vw * 0.48, 0.5 * (vy_t + vy_b)),
        max(2.0, cyl_h * 0.032),
        lit_hex="#d4c7b4",
        shadow_hex="#2d3048",
        rim_hex="#ffe8bd",
        ink_hex="#201d28",
        ink_width=ink_w * 0.7,
        draw_index=draw_index + 5,
    )

    # 4. Outer Cutaway Metal Jacket & Brass Flange Walls (textured cleanly with hand-painted gouache brass!)
    wall = max(8.0, cyl_h * 0.085)
    outer_top = np.array(
        [
            [x_chest_l - wall, y_chest_t - wall],
            [p_exh_x - port_w * 0.95, y_chest_t - wall],
            [p_exh_x - port_w * 0.95, y_chest_t],
            [x_chest_l, y_chest_t],
            [x_chest_l, y_chest_b + wall * 0.4],
            [x_chest_l - wall, y_chest_b + wall * 0.4],
        ],
        dtype=np.float64,
    )
    outer_top_r = np.array(
        [
            [p_exh_x + port_w * 0.95, y_chest_t - wall],
            [x_chest_r + wall, y_chest_t - wall],
            [x_chest_r + wall, y_chest_b + wall * 0.4],
            [x_chest_r, y_chest_b + wall * 0.4],
            [x_chest_r, y_chest_t],
            [p_exh_x + port_w * 0.95, y_chest_t],
        ],
        dtype=np.float64,
    )
    outer_bot = np.array(
        [
            [x_l - wall * 1.1, y_bore_b],
            [x_r + wall * 1.1, y_bore_b],
            [x_r + wall * 1.1, y_bore_b + wall * 1.15],
            [x_l - wall * 1.1, y_bore_b + wall * 1.15],
        ],
        dtype=np.float64,
    )
    cap_r = np.array(
        [
            [x_r, y_bore_t - wall * 0.6],
            [x_r + wall * 1.3, y_bore_t - wall * 0.6],
            [x_r + wall * 1.3, y_bore_b + wall * 1.15],
            [x_r, y_bore_b + wall * 1.15],
        ],
        dtype=np.float64,
    )
    # Rear stuffing box left cap (with gap for piston rod!)
    rod_r = max(3.5, cyl_h * 0.048)
    cap_lt = np.array(
        [
            [x_l - wall * 1.4, y_bore_t - wall * 0.6],
            [x_l, y_bore_t - wall * 0.6],
            [x_l, y_bore_mid - rod_r * 1.25],
            [x_l - wall * 1.4, y_bore_mid - rod_r * 1.25],
        ],
        dtype=np.float64,
    )
    cap_lb = np.array(
        [
            [x_l - wall * 1.4, y_bore_mid + rod_r * 1.25],
            [x_l, y_bore_mid + rod_r * 1.25],
            [x_l, y_bore_b + wall * 1.15],
            [x_l - wall * 1.4, y_bore_b + wall * 1.15],
        ],
        dtype=np.float64,
    )
    mid_wall_l = np.array(
        [[x_l, y_chest_b], [p_left_x - port_w * 0.65, y_chest_b], [x_l + port_w * 0.3, y_bore_t], [x_l, y_bore_t]],
        dtype=np.float64,
    )
    mid_wall_c = np.array(
        [
            [p_left_x + port_w * 0.65, y_chest_b],
            [p_right_x - port_w * 0.65, y_chest_b],
            [x_r - port_w * 1.5, y_bore_t],
            [x_l + port_w * 1.5, y_bore_t],
        ],
        dtype=np.float64,
    )
    mid_wall_r = np.array(
        [[p_right_x + port_w * 0.65, y_chest_b], [x_r, y_chest_b], [x_r, y_bore_t], [x_r - port_w * 0.3, y_bore_t]],
        dtype=np.float64,
    )

    # Render brass shell onto a separate mask first so we can multiply hand-painted `brass_gouache_tex` onto ONLY the jacket!
    jacket_cel = LocalizedCel(rx0, ry0, rw, rh, supersample=2)
    for part in (outer_top, outer_top_r, outer_bot, cap_r, cap_lt, cap_lb, mid_wall_l, mid_wall_c, mid_wall_r):
        jacket_cel.fill(part, "#cf9b48", closed=True)
        jacket_cel.shade_clipped(part, outer_bot, "#473742", alpha=0.35)
        jacket_cel.stroke_tapered(part, "#231d29", ink_w, pressure_seed=draw_index + 21, closed=True)

    _, _, jacket_rgba = jacket_cel.to_roi_linear_premult()
    # Apply authentic hand-painted gouache brushwork inside brass wall alpha!
    tex_tile = cv2.resize(brass_tex_lin, (rw, rh), interpolation=cv2.INTER_LINEAR).astype(f32)
    tex_luma = np.mean(tex_tile, axis=2, keepdims=True)
    tex_mod = np.clip(0.65 + tex_luma * 1.35, 0.55, 1.38)
    jacket_rgba[..., :3] = np.clip(jacket_rgba[..., :3] * tex_mod, 0.0, jacket_rgba[..., 3:4] + f32(1e-6))

    # 5. Moving Piston Rod + Brass-Ringed Piston Head (drawn clearly inside & protruding left!)
    rod_end_x = cx - cyl_w * 0.5 - rod_extra_l
    draw_steel_rod_cel(
        cel,
        (rod_end_x, y_bore_mid),
        (piston_x, y_bore_mid),
        rod_r * 1.9,
        lit_hex="#d4c7b4",
        shadow_hex="#2d3048",
        rim_hex="#fff0cc",
        ink_hex="#201d28",
        ink_width=ink_w * 0.9,
        draw_index=draw_index + 31,
    )
    piston_poly = np.array(
        [
            [piston_x - piston_half_w, y_bore_t + 2.0],
            [piston_x + piston_half_w, y_bore_t + 2.0],
            [piston_x + piston_half_w, y_bore_b - 2.0],
            [piston_x - piston_half_w, y_bore_b - 2.0],
        ],
        dtype=np.float64,
    )
    cel.fill(piston_poly, "#c9beb0", closed=True)
    # Twin golden sealing rings
    for ring_x in (piston_x - piston_half_w * 0.52, piston_x + piston_half_w * 0.52):
        ring_p = np.array([[ring_x, y_bore_t + 2.0], [ring_x, y_bore_b - 2.0]], dtype=np.float64)
        cel.stroke_tapered(ring_p, "#e6a844", max(1.5, 3.2 * scale), pressure_seed=draw_index + 40)
    cel.stroke_tapered(piston_poly, "#201d28", ink_w, pressure_seed=draw_index + 41, closed=True)

    _, _, inner_rgba = cel.to_roi_linear_premult()
    out = over_premult_roi(canvas_rgb, inner_rgba, rx0, ry0)
    out = over_premult_roi(out, jacket_rgba, rx0, ry0)
    return out, (rod_end_x, y_bore_mid), (p_exh_x, y_chest_t - cyl_h * 0.34)


def draw_callout_tag(
    canvas_rgb: np.ndarray,
    *,
    anchor_xy: tuple[float, float] | None,
    label_xy: tuple[float, float],
    text: str,
    scale: float,
    highlight: bool = True,
    alpha: float = 1.0,
) -> np.ndarray:
    """Draw a mobile-legible hand-inked leader dot, fine connector line, and label pill."""
    if alpha <= 0.02:
        return canvas_rgb
    h, w = canvas_rgb.shape[:2]
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)
    font = resolve_caption_font("en", max(14, int(round(30 * scale))))

    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pad_x, pad_y = int(round(18 * scale)), int(round(12 * scale))
    bw, bh = tw + pad_x * 2, th + pad_y * 2
    lx, ly = int(round(label_xy[0])), int(round(label_xy[1]))
    bx0 = max(12, min(w - bw - 12, lx - bw // 2))
    by0 = max(12, min(h - bh - 12, ly - bh // 2))
    bx1, by1 = bx0 + bw, by0 + bh

    line_col = (255, 212, 118, int(round(235 * alpha))) if highlight else (210, 218, 235, int(round(180 * alpha)))
    fill_col = (22, 23, 38, int(round(224 * alpha))) if highlight else (24, 25, 40, int(round(170 * alpha)))
    text_col = (255, 240, 200, int(round(255 * alpha))) if highlight else (218, 224, 240, int(round(215 * alpha)))

    if anchor_xy is not None:
        ax, ay = float(anchor_xy[0]), float(anchor_xy[1])
        cx_pill = max(bx0, min(bx1, ax))
        cy_pill = max(by0, min(by1, ay))
        draw.line([(ax, ay), (cx_pill, cy_pill)], fill=line_col, width=max(2, int(round(3.0 * scale))))
        r_dot = max(4, int(round(6.5 * scale)))
        draw.ellipse(
            [ax - r_dot, ay - r_dot, ax + r_dot, ay + r_dot],
            fill=line_col,
            outline=(24, 22, 36, 255),
            width=max(1, int(round(2 * scale))),
        )

    draw.rounded_rectangle([bx0, by0, bx1, by1], radius=int(round(11 * scale)), fill=fill_col, outline=line_col, width=max(2, int(round(2.5 * scale))))
    draw.text((bx0 + pad_x - bb[0], by0 + pad_y - bb[1]), text, font=font, fill=text_col)

    lin_rgba = srgb_rgba_u8_to_linear_premult_rgba(np.array(ov, dtype=np.uint8), already_premultiplied=False).astype(f32)
    return over_premult_roi(canvas_rgb, lin_rgba, 0, 0)


def draw_hook_banner(
    canvas_rgb: np.ndarray,
    *,
    title: str,
    subtitle: str,
    scale: float,
    opacity: float = 1.0,
) -> np.ndarray:
    """Render concise mobile-safe upper-third curiosity hook title without covering action below."""
    if opacity <= 0.02:
        return canvas_rgb
    h, w = canvas_rgb.shape[:2]
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)
    f_sub = resolve_caption_font("en", max(12, int(round(26 * scale))))
    f_main = resolve_caption_font("en", max(18, int(round(52 * scale))))

    bb_s = draw.textbbox((0, 0), subtitle, font=f_sub)
    bb_m = draw.textbbox((0, 0), title, font=f_main)
    cy = int(round(h * 0.145))
    cx = w // 2
    a_u8 = int(round(255 * min(1.0, opacity)))

    sw, sh = bb_s[2] - bb_s[0], bb_s[3] - bb_s[1]
    pad_sx, pad_sy = int(round(20 * scale)), int(round(9 * scale))
    pill_bw = sw + pad_sx * 2
    pill_bh = sh + pad_sy * 2
    pill_x0 = cx - pill_bw // 2
    pill_y0 = cy - pill_bh - int(round(12 * scale))
    draw.rounded_rectangle(
        [pill_x0, pill_y0, pill_x0 + pill_bw, pill_y0 + pill_bh],
        radius=int(round(11 * scale)),
        fill=(22, 23, 40, int(round(212 * opacity))),
        outline=(255, 194, 102, int(round(205 * opacity))),
        width=max(2, int(round(2.2 * scale))),
    )
    draw.text(
        (pill_x0 + pad_sx - bb_s[0], pill_y0 + pad_sy - bb_s[1]),
        subtitle,
        font=f_sub,
        fill=(255, 212, 134, a_u8),
    )

    mw = bb_m[2] - bb_m[0]
    draw.text(
        (cx - mw // 2 - bb_m[0], cy + int(round(8 * scale)) - bb_m[1]),
        title,
        font=f_main,
        fill=(255, 248, 232, a_u8),
        stroke_width=max(2, int(round(5 * scale))),
        stroke_fill=(22, 22, 38, a_u8),
    )

    lin_rgba = srgb_rgba_u8_to_linear_premult_rgba(np.array(ov, dtype=np.uint8), already_premultiplied=False).astype(f32)
    return over_premult_roi(canvas_rgb, lin_rgba, 0, 0)
