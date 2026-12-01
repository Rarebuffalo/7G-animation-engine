"""Shared canonical locomotive rig anchors, spatial grounding, and linear compositing for Film 004."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from core.color import f32, hex_to_linear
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
from renderers.python2d.rig import warp_sprite_to_roi
from renderers.python2d.spatial import AttachedFollower, GroundPath2D, solve_grounded_vehicle

# Normalized anchor points inside `loco_hull.png` (cropped from [0.008, 0.155, 0.992, 0.822] of 1376x768)
LOCO_ANCHORS: dict[str, object] = {
    "drivers_u": (0.3785, 0.5391, 0.7001),
    "drivers_v": 0.8267,
    "drive_radius_norm_h": 0.1630,
    "drive_visible_frac": 0.9684,  # measured steel tire radius vs square wheel sprite half-width
    "pony_u": (0.0886, 0.1990, 0.8741),  # tender1, tender2, front pony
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

# Normalized bogie wheel positions inside `coach_carriage.png` (1033x496)
COACH_BOGIE_US: tuple[float, ...] = (0.1738, 0.3228, 0.6893, 0.8383)
COACH_BOGIE_V: float = 0.888
COACH_WHEEL_RADIUS_NORM_H: float = 0.098
COACH_RAIL_V: float = 0.9879


def assets_prepared_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "assets" / "prepared"


def loco_visible_drive_radius(loco_h: float) -> float:
    """Return actual visible driving-wheel tire radius in pixels for slip-free rotation & rail contact."""
    return float(loco_h) * float(LOCO_ANCHORS["drive_radius_norm_h"]) * float(LOCO_ANCHORS["drive_visible_frac"])


def load_train_assets(ctx_cache, target_loco_w: int, *, include_coach: bool = True) -> dict[str, np.ndarray]:
    """Load and scale prepared locomotive, wheel, and optional coach sprites cleanly via PlateCache."""
    pdir = assets_prepared_dir()
    loco_w = max(96, int(target_loco_w))
    loco_h = max(48, int(round(loco_w * (512.0 / 1354.0))))

    drv_d = max(16, int(round(loco_h * (2.0 * float(LOCO_ANCHORS["drive_radius_norm_h"])))))
    pony_d = max(10, int(round(loco_h * (2.0 * float(LOCO_ANCHORS["pony_radius_norm_h"])))))

    tag = f"w{loco_w}"
    out: dict[str, np.ndarray] = {
        "loco_hull": ctx_cache.get_or_build(
            f"loco_hull_{tag}", lambda: load_rgba_asset(pdir / "loco_hull.png", (loco_w, loco_h)), compact_f16=True
        ),
        "wheel_drive": ctx_cache.get_or_build(
            f"wheel_drv_{tag}", lambda: load_rgba_asset(pdir / "loco_wheel_drive.png", (drv_d, drv_d)), compact_f16=True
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
    wheel_contacts_x: list[tuple[float, float]] | None = None,
    shadow_hex: str = "#1c1c36",
    opacity: float = 0.72,
) -> np.ndarray:
    """Paint under-chassis shadow across sleepers + sharp wheel-tread ambient-occlusion creases on the rail."""
    h, w = canvas_rgb.shape[:2]
    rx0 = max(0, int(math.floor(x0 - thickness_px * 1.6)))
    rx1 = min(w, int(math.ceil(x1 + thickness_px * 1.6)))
    ry0 = max(0, int(math.floor(rail_y - thickness_px * 1.45)))
    ry1 = min(h, int(math.ceil(rail_y + thickness_px * 0.95)))
    if rx1 <= rx0 or ry1 <= ry0:
        return canvas_rgb

    rw, rh = rx1 - rx0, ry1 - ry0
    mask = np.zeros((rh, rw), dtype=f32)
    # Broad under-chassis & sleeper shadow behind/under axles (sun is upper-right, shadow drops slightly left & back)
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

    # Crisp dark contact crease directly under each steel wheel tread resting on the railhead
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
    """Place dark under-boiler chassis shadow pockets behind wheel openings so spokes read crisply."""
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


def _draw_articulated_rods(
    canvas_rgb: np.ndarray,
    *,
    driver_centers: list[tuple[float, float]],
    crank_radius_px: float,
    wheel_angle_rad: float,
    crosshead_y: float,
    cylinder_front_x: float,
    scale_ref: float,
    draw_index: int = 0,
) -> np.ndarray:
    """Draw articulated side coupling rod, main connecting rod, and sliding crosshead via PyCairo ROI."""
    h, w = canvas_rgb.shape[:2]
    pins = [crank_pin_xy(c, crank_radius_px, wheel_angle_rad) for c in driver_centers]
    mid_pin = pins[1]
    rod_len = max(20.0, abs(cylinder_front_x - driver_centers[1][0]) - crank_radius_px * 0.55)
    p_crank, p_cross = connecting_rod_endpoints(mid_pin, crosshead_y, rod_len, direction=1.0)

    all_x = [p[0] for p in pins] + [p_cross[0], cylinder_front_x + 8.0]
    all_y = [p[1] for p in pins] + [p_cross[1], crosshead_y]
    pad = int(math.ceil(max(12.0, 26.0 * scale_ref)))
    rx0 = max(0, int(math.floor(min(all_x))) - pad)
    ry0 = max(0, int(math.floor(min(all_y))) - pad)
    rx1 = min(w, int(math.ceil(max(all_x))) + pad)
    ry1 = min(h, int(math.ceil(max(all_y))) + pad)
    if rx1 <= rx0 or ry1 <= ry0:
        return canvas_rgb

    rw, rh = rx1 - rx0, ry1 - ry0
    cel = LocalizedCel(rx0, ry0, rw, rh, supersample=2)

    def _loc(pt: tuple[float, float]) -> tuple[float, float]:
        return (float(pt[0]), float(pt[1]))

    rod_thick = max(2.2, 6.2 * scale_ref)
    ink_w = max(0.9, 1.8 * scale_ref)

    guide_x0 = p_crank[0] + rod_len * 0.62 - crank_radius_px * 1.15
    guide_x1 = cylinder_front_x
    draw_steel_rod_cel(
        cel,
        _loc((guide_x0, crosshead_y - rod_thick * 0.85)),
        _loc((guide_x1, crosshead_y - rod_thick * 0.85)),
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
        _loc(p_cross),
        _loc((cylinder_front_x + 2.0, crosshead_y)),
        max(1.8, rod_thick * 0.62),
        lit_hex="#bfb2a3",
        shadow_hex="#343752",
        rim_hex="#ffe4b5",
        ink_hex="#201d28",
        ink_width=ink_w * 0.85,
        draw_index=draw_index + 1,
    )
    draw_steel_rod_cel(
        cel,
        _loc(pins[0]),
        _loc(pins[2]),
        rod_thick,
        lit_hex="#b5a99c",
        shadow_hex="#2d3048",
        rim_hex="#ffe2b0",
        ink_hex="#201d28",
        ink_width=ink_w,
        end_boss_radius=rod_thick * 0.72,
        draw_index=draw_index + 2,
    )
    draw_steel_rod_cel(
        cel,
        _loc(pins[1]),
        _loc((pins[1][0] + 0.5, pins[1][1])),
        rod_thick * 1.05,
        lit_hex="#c2b6a6",
        shadow_hex="#2d3048",
        rim_hex="#ffe2b0",
        ink_hex="#201d28",
        ink_width=ink_w * 0.9,
        end_boss_radius=rod_thick * 0.78,
        draw_index=draw_index + 3,
    )
    draw_steel_rod_cel(
        cel,
        _loc(p_crank),
        _loc(p_cross),
        rod_thick * 1.05,
        lit_hex="#c7baa8",
        shadow_hex="#323550",
        rim_hex="#ffe7ba",
        ink_hex="#201d28",
        ink_width=ink_w,
        end_boss_radius=rod_thick * 0.80,
        draw_index=draw_index + 4,
    )

    bx, by = _loc(p_cross)
    bw, bh = max(4.0, rod_thick * 1.65), max(4.0, rod_thick * 1.45)
    block = np.array(
        [[bx - bw, by - bh], [bx + bw, by - bh], [bx + bw, by + bh], [bx - bw, by + bh]],
        dtype=np.float64,
    )
    cel.fill(block, "#b5a899", closed=True)
    cel.stroke_tapered(block, "#201d28", ink_w * 0.9, pressure_seed=draw_index + 9, closed=True)
    return cel.composite_onto(canvas_rgb)


def _harmonize_sprite_atmosphere(
    sprite_rgba: np.ndarray,
    *,
    haze_mix: float = 0.035,
    haze_hex: str = "#8a6d6b",
    soften_sigma: float = 0.0,
) -> np.ndarray:
    """Softly marry sharp cel ink/fills to golden-hour painted backgrounds via subtle dusk aerial veil."""
    out = sprite_rgba.copy()
    a = out[..., 3:4]
    if haze_mix > 0.0:
        c_haze = hex_to_linear(haze_hex)[None, None, :]
        # Lift very dark shadows slightly toward warm atmospheric slate-rose matching distant background
        out[..., :3] = out[..., :3] * (1.0 - haze_mix) + c_haze * (a * haze_mix)
    if soften_sigma > 0.2:
        out = cv2.GaussianBlur(out, (0, 0), soften_sigma)
        out[..., :3] = np.clip(out[..., :3], 0.0, out[..., 3:4] + f32(1e-6))
    return out.astype(f32)


def render_locomotive_assembly(
    canvas_rgb: np.ndarray,
    assets: dict[str, np.ndarray],
    *,
    rail_path: GroundPath2D | None = None,
    world_front_s_px: float | None = None,
    cam_x_px: float = 0.0,
    loco_front_x: float = 0.0,
    rail_y: float = 0.0,
    travel_distance_px: float = 0.0,
    t_sec: float = 0.0,
    scale: float = 1.0,
    draw_index: int = 0,
    with_coach: bool = True,
    suspension_bounce_px: float = 0.0,
    headlamp_intensity: float = 0.58,
    rim_strength: float = 0.24,
    atmosphere_haze: float = 0.035,
    soften_sigma: float = 0.35,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Composite Akatsuki No. 7 bound to `rail_path` (or explicit `(loco_front_x, rail_y)`), wheels firmly seated."""
    hull = assets["loco_hull"]
    wh_drv = assets["wheel_drive"]
    wh_pony = assets["wheel_pony"]
    lh, lw = hull.shape[:2]

    r_drive_vis = loco_visible_drive_radius(lh)
    r_pony_vis = float(lh) * float(LOCO_ANCHORS["pony_radius_norm_h"]) * float(LOCO_ANCHORS["pony_visible_frac"])
    flange_sink = 1.6 * scale

    if rail_path is not None and world_front_s_px is not None:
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
        travel_dist = float(world_front_s_px)
    else:
        effective_rail_y = float(rail_y) + flange_sink
        travel_dist = float(travel_distance_px)
        theta_drive = wheel_angle_from_distance(travel_dist, r_drive_vis)

    loco_x0 = float(loco_front_x) - float(lw)
    # Seat visible steel wheel tread bottom (`drivers_v * lh + r_drive_vis`) squarely onto `effective_rail_y`
    loco_y0 = effective_rail_y - (float(LOCO_ANCHORS["drivers_v"]) * float(lh) + r_drive_vis)
    theta_pony = wheel_angle_from_distance(travel_dist, r_pony_vis)
    ang_drv_deg = math.degrees(theta_drive)
    ang_pony_deg = math.degrees(theta_pony)

    out = canvas_rgb

    # 1. Optional trailing vintage passenger coach coupled via AttachedFollower along same rail path
    if with_coach and "coach" in assets:
        coach = assets["coach"]
        ch, cw = coach.shape[:2]
        gap = max(2.0, lw * 0.008)
        follower = AttachedFollower(coupling_gap_px=-gap)
        if rail_path is not None and world_front_s_px is not None:
            coach_front_s = follower.follower_arc_s(float(world_front_s_px) - float(lw))
            coach_sample = rail_path.sample_at_s(coach_front_s)
            coach_x0 = coach_sample.world_x - cam_x_px - float(cw)
            coach_rail_y = coach_sample.world_y + flange_sink
        else:
            coach_x0 = loco_x0 - float(cw) + gap
            coach_rail_y = effective_rail_y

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
            out,
            coach_graded,
            int(round(coach_x0)),
            int(round(coach_y0 + suspension_bounce_px * 0.55)),
        )
        if "coach_wheel" in assets:
            c_wh = assets["coach_wheel"]
            c_deg = math.degrees(wheel_angle_from_distance(travel_dist, c_r_vis))
            # Wheels stay locked vertically onto railhead (`0` vertical bounce lift!)
            wy_c = coach_rail_y - c_r_vis
            for wx_c, _ in coach_wheel_xs:
                out = warp_sprite_to_roi(out, c_wh, center_xy=(wx_c, wy_c), pivot_norm=(0.5, 0.5), angle_deg=c_deg)

    # 2. Locomotive rail contact shadow (AO creases directly beneath all 6 wheel treads + sleeper shadow)
    drv_centers: list[tuple[float, float]] = [
        (loco_x0 + float(u) * float(lw), effective_rail_y - r_drive_vis)
        for u in LOCO_ANCHORS["drivers_u"]  # type: ignore[index]
    ]
    pony_centers: list[tuple[float, float]] = [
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
    out = _draw_wheel_well_backing(
        out,
        backing_list,
        chassis_top_y=loco_y0 + lh * 0.72 + suspension_bounce_px,
        rail_y=effective_rail_y,
    )

    # 3. Rotating wheels strictly tangent to near railhead (`0` vertical lift)
    wh_pony_h = _harmonize_sprite_atmosphere(wh_pony, haze_mix=atmosphere_haze * 0.85, soften_sigma=soften_sigma * 0.7 * scale)
    wh_drv_h = _harmonize_sprite_atmosphere(wh_drv, haze_mix=atmosphere_haze * 0.85, soften_sigma=soften_sigma * 0.7 * scale)
    for wx, wy in pony_centers:
        out = warp_sprite_to_roi(out, wh_pony_h, center_xy=(wx, wy), pivot_norm=(0.5, 0.5), angle_deg=ang_pony_deg)
    for wx, wy in drv_centers:
        out = warp_sprite_to_roi(out, wh_drv_h, center_xy=(wx, wy), pivot_norm=(0.5, 0.5), angle_deg=ang_drv_deg)

    # 4. Locomotive hull body (sprung superstructure bounce, golden rim light, atmospheric haze integration)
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
    out = over_premult_roi(
        out,
        hull_graded,
        int(round(loco_x0)),
        int(round(loco_y0 + suspension_bounce_px)),
    )

    # 5. Articulated coupling rod, main connecting rod, and reciprocating piston crosshead
    crank_r = r_drive_vis * float(LOCO_ANCHORS["crank_radius_ratio"])
    cross_y = loco_y0 + float(LOCO_ANCHORS["crosshead_v"]) * float(lh) + suspension_bounce_px * 0.65
    cyl_front_x = loco_x0 + float(LOCO_ANCHORS["cylinder_front_u"]) * float(lw)
    out = _draw_articulated_rods(
        out,
        driver_centers=drv_centers,
        crank_radius_px=crank_r,
        wheel_angle_rad=theta_drive,
        crosshead_y=cross_y,
        cylinder_front_x=cyl_front_x,
        scale_ref=lw / 1000.0,
        draw_index=draw_index,
    )

    # 6. Headlamp warm beam cone + cab firebox amber flicker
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
    return out, chimney_xy
