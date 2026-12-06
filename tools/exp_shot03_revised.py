"""R&D Experiment 01 Revised Variant B: Staged 4-beat kinematic macro sequence on Akatsuki No. 7."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.color import f32, hex_to_linear
from core.compositor import over_premult_roi
from core.context import RenderContext
from core.shot import Shot as BaseShot
from renderers.python2d import (
    LocalizedCel,
    apply_disc_bokeh,
    apply_film_finishing,
    connecting_rod_endpoints,
    crank_pin_xy,
    draw_steel_rod_cel,
    ease_in_out_cubic,
    load_rgba_asset,
    load_srgb_plate,
)
from renderers.python2d.env_motion import (
    apply_wind_sway_roi,
    make_seamless_horizontal_tile,
    make_steam_plume_specs,
    pan_seamless_layer,
    render_steam_plume,
)
from renderers.python2d.rig import warp_sprite_to_roi


def _load_chronicle_005():
    p = Path(__file__).resolve().parent.parent / "films" / "005_why_steam_trains_have_rods" / "shots" / "_chronicle_005.py"
    spec = importlib.util.spec_from_file_location("chronicle_005_shared", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_C5 = _load_chronicle_005()
LOCO_ANCHORS = _C5.LOCO_ANCHORS
_draw_wheel_well_backing = _C5._draw_wheel_well_backing
assets_prepared_dir = _C5.assets_prepared_dir
draw_callout_tag = _C5.draw_callout_tag
paint_rail_contact_shadow = _C5.paint_rail_contact_shadow


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _piecewise_camera(u: float) -> tuple[float, float, float]:
    """Return `(focus_u_on_loco, rail_y_frac, zoom)` choreographed cleanly across Beats 1-4."""
    u = max(0.0, min(1.0, float(u)))
    # Beat 1 (0.00-0.25): Tight Piston & Crosshead focus (front cylinder chest + crosshead clear of driver #3)
    # Beat 2 (0.25-0.50): Connecting Rod transfer pan leftward along main rod
    # Beat 3 (0.50-0.75): Offset Crankpin boss & lever-arm reveal on Driver #2
    # Beat 4 (0.75-1.00): Pull-back payoff showing full crimson drivers rolling solidly on near railhead
    if u < 0.25:
        t = ease_in_out_cubic(u / 0.25)
        return _lerp(0.818, 0.785, t), _lerp(0.695, 0.695, t), _lerp(1.78, 1.70, t)
    if u < 0.50:
        t = ease_in_out_cubic((u - 0.25) / 0.25)
        return _lerp(0.785, 0.665, t), _lerp(0.695, 0.700, t), _lerp(1.70, 1.46, t)
    if u < 0.75:
        t = ease_in_out_cubic((u - 0.50) / 0.25)
        return _lerp(0.665, 0.555, t), _lerp(0.700, 0.705, t), _lerp(1.46, 1.38, t)
    t = ease_in_out_cubic((u - 0.75) / 0.25)
    return _lerp(0.555, 0.618, t), _lerp(0.705, 0.655, t), _lerp(1.38, 1.06, t)


def _scale_composite_premult(
    canvas_rgb: np.ndarray,
    src_rgba: np.ndarray,
    dst_x0: float,
    dst_y0: float,
    zoom_rel: float,
    *,
    opacity: float = 1.0,
) -> np.ndarray:
    """Scale & composite linear premultiplied `src_rgba` into exact ROI with subpixel affine."""
    ch, cw = canvas_rgb.shape[:2]
    sh, sw = src_rgba.shape[:2]
    dw = max(1.0, float(sw) * zoom_rel)
    dh = max(1.0, float(sh) * zoom_rel)
    rx0 = max(0, int(math.floor(dst_x0)))
    ry0 = max(0, int(math.floor(dst_y0)))
    rx1 = min(cw, int(math.ceil(dst_x0 + dw)))
    ry1 = min(ch, int(math.ceil(dst_y0 + dh)))
    if rx1 <= rx0 or ry1 <= ry0:
        return canvas_rgb

    rw, rh = rx1 - rx0, ry1 - ry0
    m = np.array(
        [[zoom_rel, 0.0, float(dst_x0) - float(rx0)], [0.0, zoom_rel, float(dst_y0) - float(ry0)]],
        dtype=np.float32,
    )
    warped = cv2.warpAffine(
        src_rgba,
        m,
        (rw, rh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0, 0.0, 0.0, 0.0),
    )
    return over_premult_roi(canvas_rgb, warped, rx0, ry0, opacity=opacity)


def _draw_embedded_painterly_cutaway(
    canvas_rgb: np.ndarray,
    *,
    cyl_cx: float,
    cyl_cy: float,
    cyl_w: float,
    cyl_h: float,
    crank_angle_rad: float,
    piston_x: float,
    brass_tex_lin: np.ndarray,
    scale_eff: float,
    piston_focus: float,
    draw_index: int,
) -> tuple[np.ndarray, tuple[float, float], tuple[float, float]]:
    """Draw milled hand-painted gouache cylinder cutaway inset cleanly into Akatsuki No. 7 saddle."""
    h, w = canvas_rgb.shape[:2]
    pad = int(math.ceil(max(20.0, 26.0 * scale_eff)))
    rx0 = max(0, int(math.floor(cyl_cx - cyl_w * 0.60)) - pad)
    ry0 = max(0, int(math.floor(cyl_cy - cyl_h * 0.92)) - pad)
    rx1 = min(w, int(math.ceil(cyl_cx + cyl_w * 0.60)) + pad)
    ry1 = min(h, int(math.ceil(cyl_cy + cyl_h * 0.62)) + pad)
    if rx1 <= rx0 or ry1 <= ry0:
        return canvas_rgb, (piston_x, cyl_cy), (cyl_cx, cyl_cy - cyl_h * 0.7)

    rw, rh = rx1 - rx0, ry1 - ry0
    cel = LocalizedCel(rx0, ry0, rw, rh, supersample=2)
    ink_w = max(1.0, 2.0 * scale_eff)

    x_l = cyl_cx - cyl_w * 0.44
    x_r = cyl_cx + cyl_w * 0.44
    y_bore_b = cyl_cy + cyl_h * 0.38
    y_bore_t = cyl_cy - cyl_h * 0.10
    y_bore_mid = 0.5 * (y_bore_t + y_bore_b)

    y_chest_b = y_bore_t - cyl_h * 0.08
    y_chest_t = y_chest_b - cyl_h * 0.28
    x_chest_l = cyl_cx - cyl_w * 0.36
    x_chest_r = cyl_cx + cyl_w * 0.36

    # Valve kinematics (`90-deg` crank lead: `sin > 0` uncovers right steam port -> pushes piston left)
    s_th = math.sin(crank_angle_rad)
    valve_shift = -s_th * (cyl_w * 0.095)
    vx = cyl_cx + valve_shift

    p_left_x = cyl_cx - cyl_w * 0.21
    p_right_x = cyl_cx + cyl_w * 0.21
    port_w = max(4.0, cyl_w * 0.048)

    live_r = max(0.0, min(1.0, s_th * 1.15))
    live_l = max(0.0, min(1.0, -s_th * 1.15))

    # Outer dark cast-iron mounting jacket embedding cutaway directly inside painted locomotive hull
    jacket = np.array(
        [
            [x_l - cyl_w * 0.09, y_chest_t - cyl_h * 0.11],
            [x_r + cyl_w * 0.09, y_chest_t - cyl_h * 0.11],
            [x_r + cyl_w * 0.11, y_bore_b + cyl_h * 0.14],
            [x_l - cyl_w * 0.11, y_bore_b + cyl_h * 0.14],
        ],
        dtype=np.float64,
    )
    cel.fill(jacket, "#26283a", closed=True)

    # Interior dark iron shadow cavity (steam chest + ports + main cylindrical bore)
    chest_poly = np.array(
        [[x_chest_l, y_chest_t], [x_chest_r, y_chest_t], [x_chest_r, y_chest_b], [x_chest_l, y_chest_b]], dtype=np.float64
    )
    cel.fill(chest_poly, "#1b1c2c", closed=True)
    bore_poly = np.array([[x_l, y_bore_t], [x_r, y_bore_t], [x_r, y_bore_b], [x_l, y_bore_b]], dtype=np.float64)
    cel.fill(bore_poly, "#171826", closed=True)

    # Upper/lower bore concave curvature shadows so bore feels cylindrical rather than flat rectangle
    cel.fill(
        np.array([[x_l, y_bore_t], [x_r, y_bore_t], [x_r, y_bore_t + (y_bore_b - y_bore_t) * 0.20], [x_l, y_bore_t + (y_bore_b - y_bore_t) * 0.20]]),
        "#11121d",
        alpha=0.72,
        closed=True,
    )
    cel.fill(
        np.array([[x_l, y_bore_b - (y_bore_b - y_bore_t) * 0.18], [x_r, y_bore_b - (y_bore_b - y_bore_t) * 0.18], [x_r, y_bore_b], [x_l, y_bore_b]]),
        "#11121d",
        alpha=0.68,
        closed=True,
    )

    for px_c, x_into in ((p_left_x, x_l + port_w * 0.9), (p_right_x, x_r - port_w * 0.9)):
        p_poly = np.array(
            [
                [px_c - port_w * 0.5, y_chest_b],
                [px_c + port_w * 0.5, y_chest_b],
                [x_into + port_w * 0.5, y_bore_t],
                [x_into - port_w * 0.5, y_bore_t],
            ],
            dtype=np.float64,
        )
        cel.fill(p_poly, "#1b1d2e", closed=True)

    exh_top_y = y_chest_t - cyl_h * 0.28
    cel.fill(
        np.array(
            [
                [cyl_cx - port_w * 0.80, exh_top_y],
                [cyl_cx + port_w * 0.80, exh_top_y],
                [cyl_cx + port_w * 0.65, y_chest_b + cyl_h * 0.02],
                [cyl_cx - port_w * 0.65, y_chest_b + cyl_h * 0.02],
            ]
        ),
        "#21253b",
        closed=True,
    )

    p_half = max(5.0, cyl_w * 0.048)
    # Soft layered pressurized steam fill in bore (`amber gold` for live admission, `cool dusk slate` for exhaust)
    l_end = max(x_l + 2.0, piston_x - p_half)
    r_start = min(x_r - 2.0, piston_x + p_half)

    if l_end > x_l + 2.0:
        # Left chamber
        col_core = "#ffbe5c" if live_l > live_r else "#6d84ad"
        col_hi = "#fff0c4" if live_l > live_r else "#b5c9eb"
        alp = 0.28 + 0.56 * live_l if live_l > live_r else 0.34 + 0.32 * live_r
        cel.fill(np.array([[x_l, y_bore_t], [l_end, y_bore_t], [l_end, y_bore_b], [x_l, y_bore_b]]), col_core, alpha=alp, closed=True)
        # Inner bright pressure streak along centerline to avoid flat rectangle fill look
        cy_s0, cy_s1 = y_bore_mid - (y_bore_b - y_bore_t) * 0.20, y_bore_mid + (y_bore_b - y_bore_t) * 0.12
        cel.fill(np.array([[x_l + 2, cy_s0], [l_end - 1, cy_s0], [l_end - 1, cy_s1], [x_l + 2, cy_s1]]), col_hi, alpha=alp * 0.62, closed=True)

    if x_r - 2.0 > r_start:
        # Right chamber
        col_core = "#ffbe5c" if live_r >= live_l else "#6d84ad"
        col_hi = "#fff0c4" if live_r >= live_l else "#b5c9eb"
        alp = 0.28 + 0.56 * live_r if live_r >= live_l else 0.34 + 0.32 * live_l
        cel.fill(np.array([[r_start, y_bore_t], [x_r, y_bore_t], [x_r, y_bore_b], [r_start, y_bore_b]]), col_core, alpha=alp, closed=True)
        cy_s0, cy_s1 = y_bore_mid - (y_bore_b - y_bore_t) * 0.20, y_bore_mid + (y_bore_b - y_bore_t) * 0.12
        cel.fill(np.array([[r_start + 1, cy_s0], [x_r - 2, cy_s0], [x_r - 2, cy_s1], [r_start + 1, cy_s1]]), col_hi, alpha=alp * 0.62, closed=True)

    # Steam chest atmospheric warm steam haze + exhaust plume column
    cel.fill(chest_poly, "#e09f4c", alpha=0.28, closed=True)
    cel.fill(
        np.array([[cyl_cx - port_w * 0.65, exh_top_y], [cyl_cx + port_w * 0.65, exh_top_y], [cyl_cx + port_w * 0.55, y_chest_b], [cyl_cx - port_w * 0.55, y_chest_b]]),
        "#8fa5cc",
        alpha=0.58 + 0.25 * abs(s_th),
        closed=True,
    )

    # D-slide valve body (`milled bronze`) + valve stem
    vw = cyl_w * 0.24
    vh = cyl_h * 0.16
    valve = np.array(
        [
            [vx - vw * 0.5, y_chest_b],
            [vx - vw * 0.24, y_chest_b],
            [vx - vw * 0.18, y_chest_b - vh * 0.55],
            [vx + vw * 0.18, y_chest_b - vh * 0.55],
            [vx + vw * 0.24, y_chest_b],
            [vx + vw * 0.5, y_chest_b],
            [vx + vw * 0.5, y_chest_b - vh],
            [vx - vw * 0.5, y_chest_b - vh],
        ],
        dtype=np.float64,
    )
    cel.fill(valve, "#d49b46", closed=True)
    cel.stroke_tapered(valve, "#201b16", ink_w * 0.85, pressure_seed=draw_index, closed=True)
    draw_steel_rod_cel(
        cel,
        (x_chest_l - cyl_w * 0.08, y_chest_b - vh * 0.5),
        (vx - vw * 0.48, y_chest_b - vh * 0.5),
        max(1.5, 3.0 * scale_eff),
        lit_hex="#bdb2a6",
        shadow_hex="#2c2f44",
        rim_hex="#ffe8bf",
        ink_hex="#201d28",
        ink_width=ink_w * 0.65,
        draw_index=draw_index + 1,
    )

    # 3D-shaded cylindrical Piston Head + dual cast-iron seal rings + selective Beat 1 golden rim!
    pist = np.array([[piston_x - p_half, y_bore_t + 1.0], [piston_x + p_half, y_bore_t + 1.0], [piston_x + p_half, y_bore_b - 1.0], [piston_x - p_half, y_bore_b - 1.0]], dtype=np.float64)
    p_lit = "#ffe59e" if piston_focus > 0.35 else "#ded2c3"
    cel.fill(pist, p_lit, closed=True)
    # Cylindrical top highlight & lower shadow band
    cel.fill(
        np.array([[piston_x - p_half, y_bore_t + 1.0], [piston_x + p_half, y_bore_t + 1.0], [piston_x + p_half, y_bore_t + (y_bore_b - y_bore_t) * 0.26], [piston_x - p_half, y_bore_t + (y_bore_b - y_bore_t) * 0.26]]),
        "#fff6dc",
        alpha=0.75,
        closed=True,
    )
    cel.fill(
        np.array([[piston_x - p_half, y_bore_b - (y_bore_b - y_bore_t) * 0.25], [piston_x + p_half, y_bore_b - (y_bore_b - y_bore_t) * 0.25], [piston_x + p_half, y_bore_b - 1.0], [piston_x - p_half, y_bore_b - 1.0]]),
        "#4d4e66",
        alpha=0.65,
        closed=True,
    )
    for ring_u in (-0.30, 0.30):
        rx = piston_x + p_half * ring_u
        cel.stroke_tapered(np.array([[rx, y_bore_t + 2], [rx, y_bore_b - 2]]), "#3a394e", max(1.0, 1.5 * scale_eff))
    cel.stroke_tapered(pist, "#1f1d28", ink_w * 0.9, pressure_seed=draw_index + 2, closed=True)

    # Milled gouache brass frame chamfer surrounding the cutaway opening (masked via boolean polygon/over)
    _, _, inner_rgba = cel.to_roi_linear_premult()
    out = over_premult_roi(canvas_rgb, inner_rgba, rx0, ry0)

    # Gouache-textured milled brass bezel around outer chest walls (`brass_tex_lin` modulated!)
    cel_b = LocalizedCel(rx0, ry0, rw, rh, supersample=2)
    outer_frame = np.array(
        [[x_l - cyl_w * 0.08, y_chest_t - cyl_h * 0.08], [x_r + cyl_w * 0.08, y_chest_t - cyl_h * 0.08], [x_r + cyl_w * 0.08, y_bore_b + cyl_h * 0.09], [x_l - cyl_w * 0.08, y_bore_b + cyl_h * 0.09]],
        dtype=np.float64,
    )
    # Build bezel rim bands cleanly (left cap, right cap, bottom wall, divider bridge, chest side pillars)
    bezel_polys = [
        np.array([[x_l - cyl_w * 0.08, y_bore_t - cyl_h * 0.05], [x_l, y_bore_t - cyl_h * 0.05], [x_l, y_bore_b + cyl_h * 0.09], [x_l - cyl_w * 0.08, y_bore_b + cyl_h * 0.09]]),
        np.array([[x_r, y_bore_t - cyl_h * 0.05], [x_r + cyl_w * 0.08, y_bore_t - cyl_h * 0.05], [x_r + cyl_w * 0.08, y_bore_b + cyl_h * 0.09], [x_r, y_bore_b + cyl_h * 0.09]]),
        np.array([[x_l - cyl_w * 0.08, y_bore_b], [x_r + cyl_w * 0.08, y_bore_b], [x_r + cyl_w * 0.08, y_bore_b + cyl_h * 0.09], [x_l - cyl_w * 0.08, y_bore_b + cyl_h * 0.09]]),
        np.array([[x_l - cyl_w * 0.04, y_chest_b], [p_left_x - port_w * 0.5, y_chest_b], [x_l + port_w * 0.4, y_bore_t], [x_l - cyl_w * 0.04, y_bore_t]]),
        np.array([[p_left_x + port_w * 0.5, y_chest_b], [cyl_cx - port_w * 0.65, y_chest_b], [cyl_cx - port_w * 0.65, y_bore_t], [x_l + port_w * 1.4, y_bore_t]]),
        np.array([[cyl_cx + port_w * 0.65, y_chest_b], [p_right_x - port_w * 0.5, y_chest_b], [x_r - port_w * 1.4, y_bore_t], [cyl_cx + port_w * 0.65, y_bore_t]]),
        np.array([[p_right_x + port_w * 0.5, y_chest_b], [x_r + cyl_w * 0.04, y_chest_b], [x_r + cyl_w * 0.04, y_bore_t], [x_r - port_w * 0.4, y_bore_t]]),
        np.array([[x_chest_l - cyl_w * 0.06, y_chest_t - cyl_h * 0.08], [cyl_cx - port_w * 0.80, y_chest_t - cyl_h * 0.08], [cyl_cx - port_w * 0.80, y_chest_t], [x_chest_l, y_chest_t], [x_chest_l, y_chest_b], [x_chest_l - cyl_w * 0.06, y_chest_b]]),
        np.array([[cyl_cx + port_w * 0.80, y_chest_t - cyl_h * 0.08], [x_chest_r + cyl_w * 0.06, y_chest_t - cyl_h * 0.08], [x_chest_r + cyl_w * 0.06, y_chest_b], [x_chest_r, y_chest_b], [x_chest_r, y_chest_t], [cyl_cx + port_w * 0.80, y_chest_t]]),
    ]
    for bp in bezel_polys:
        cel_b.fill(bp, "#c99645", closed=True)
        cel_b.stroke_tapered(bp, "#211d24", ink_w * 0.72, pressure_seed=draw_index + 5, closed=True)
    # Warm sunlit top bevel edge (`#ffe2a6`) along chest cap & lower rim matching golden-hour direction
    cel_b.stroke_tapered(
        np.array([[x_chest_l - cyl_w * 0.06, y_chest_t - cyl_h * 0.08], [x_chest_r + cyl_w * 0.06, y_chest_t - cyl_h * 0.08]]),
        "#ffe3aa",
        max(1.2, 2.2 * scale_eff),
        alpha=0.85,
    )
    _ = outer_frame

    _, _, bezel_rgba = cel_b.to_roi_linear_premult()
    # Multiply subtle gouache texture cleanly into milled brass bezel RGB
    tex_resized = cv2.resize(brass_tex_lin, (rw, rh), interpolation=cv2.INTER_AREA)
    tex_luma = np.clip(0.75 + 0.55 * (tex_resized[..., 0] * 0.3 + tex_resized[..., 1] * 0.55 + tex_resized[..., 2] * 0.15), 0.65, 1.35)
    bezel_rgba[..., :3] *= tex_luma[..., None]

    out = over_premult_roi(out, bezel_rgba, rx0, ry0)
    return out, (piston_x, y_bore_mid), (cyl_cx, exh_top_y)


class Shot(BaseShot):
    """Staged 4-beat kinematic explanation (`PISTON -> CONNECTING ROD -> CRANKPIN -> WHEEL`)."""

    def __init__(self) -> None:
        self._params: dict[str, Any] = {}
        self._bg_tile: np.ndarray | None = None
        self._railbed_tile: np.ndarray | None = None
        self._cloud_l: np.ndarray | None = None
        self._fg_grass_tile: np.ndarray | None = None
        self._brass_tex: np.ndarray | None = None
        self._loco_hull: np.ndarray | None = None
        self._wheel_drive: np.ndarray | None = None
        self._wheel_pony: np.ndarray | None = None
        self._steam_specs = ()

    def setup(self, ctx: RenderContext, params: dict[str, Any]) -> None:
        self._params = params
        pdir = assets_prepared_dir()

        bg_w = max(256, int(round(ctx.width * 1.8)))
        bg_h = max(256, int(round(ctx.height * 0.72)))
        self._bg_tile = ctx.cache.get_or_build(
            "exp_s03_bg_tile",
            lambda: make_seamless_horizontal_tile(
                apply_disc_bokeh(
                    load_srgb_plate(pdir / "macro_valley_dusk.png", (bg_w, bg_h)),
                    radius_px=max(1.0, 2.8 * ctx.scale),
                    chromatic_px=0.5 * ctx.scale,
                ),
                overlap_frac=0.18,
            ),
            compact_f16=False,
        )

        # Render macro railbed tile once at high detail (`~1.52x` overscan so Beat 1 zoom stays sharp!)
        rail_h = max(180, int(round(ctx.height * 0.48 * 1.45)))
        rail_w = max(256, int(round(rail_h * (1376.0 / 323.0))))
        self._railbed_tile = ctx.cache.get_or_build(
            "exp_s03_rail_tile_hq",
            lambda: make_seamless_horizontal_tile(load_srgb_plate(pdir / "track_railbed.png", (rail_w, rail_h)), overlap_frac=0.14),
            compact_f16=False,
        )

        cl_w = max(96, int(round(620 * ctx.scale)))
        cl_h = max(48, int(round(cl_w * 0.62)))
        self._cloud_l = ctx.cache.get_or_build(
            "exp_s03_cloud_l", lambda: load_rgba_asset(pdir / "cloud_left.png", (cl_w, cl_h)), compact_f16=True
        )

        grass_w = max(256, int(round(ctx.width * 1.65)))
        grass_h = max(64, int(round(ctx.height * 0.18)))
        self._fg_grass_tile = ctx.cache.get_or_build(
            "exp_s03_fg_grass",
            lambda: make_seamless_horizontal_tile(
                apply_disc_bokeh(
                    load_rgba_asset(pdir / "fg_meadow_grass.png", (grass_w, grass_h)),
                    radius_px=max(1.0, 3.0 * ctx.scale),
                    chromatic_px=0.6 * ctx.scale,
                ),
                overlap_frac=0.18,
            ),
            compact_f16=True,
        )

        self._brass_tex = ctx.cache.get_or_build(
            "exp_s03_brass_tex",
            lambda: load_srgb_plate(pdir / "brass_gouache_tex.png", (256, 256)),
            compact_f16=False,
        )

        # Cache crisp native-detail locomotive components at canonical macro base width (`1760 * ctx.scale`, zoom 1.0x)
        # Note: at `1.52x` Beat 1 zoom, `loco_w_base * 1.52` stays near source 1354px / 560px macro quality!
        loco_w_hq = max(256, int(round(1760 * ctx.scale * 1.40)))
        loco_h_hq = max(128, int(round(loco_w_hq * (512.0 / 1354.0))))
        drv_d_hq = max(32, int(round(loco_h_hq * (2.0 * float(LOCO_ANCHORS["drive_radius_norm_h"])))))
        pony_d_hq = max(16, int(round(loco_h_hq * (2.0 * float(LOCO_ANCHORS["pony_radius_norm_h"])))))

        self._loco_hull = ctx.cache.get_or_build(
            "exp_s03_loco_hull_hq", lambda: load_rgba_asset(pdir / "loco_hull.png", (loco_w_hq, loco_h_hq)), compact_f16=True
        )
        self._wheel_drive = ctx.cache.get_or_build(
            "exp_s03_wheel_drv_hq", lambda: load_rgba_asset(pdir / "loco_wheel_drive_macro.png", (drv_d_hq, drv_d_hq)), compact_f16=True
        )
        self._wheel_pony = ctx.cache.get_or_build(
            "exp_s03_wheel_pony_hq", lambda: load_rgba_asset(pdir / "loco_wheel_pony.png", (pony_d_hq, pony_d_hq)), compact_f16=True
        )

        self._steam_specs = make_steam_plume_specs(
            ctx.rng,
            count=12,
            tag="exp_s03_steam",
            speed_x_range=(-230.0, -150.0),
            rise_y_range=(-85.0, -35.0),
            radius_range=(13.0, 25.0),
        )

    def frame(self, local_frame: int, ctx: RenderContext) -> np.ndarray:
        assert self._bg_tile is not None and self._railbed_tile is not None and self._cloud_l is not None
        assert self._fg_grass_tile is not None and self._brass_tex is not None
        assert self._loco_hull is not None and self._wheel_drive is not None and self._wheel_pony is not None

        t_sec = ctx.time_sec(local_frame)
        # Window progress `0..1` across the 96-frame experiment window (pass `window_start`/`window_len` in params)
        win_start = int(self._params.get("window_start", 72))
        win_len = max(2, int(self._params.get("window_len", 96)))
        u = max(0.0, min(1.0, float(local_frame - win_start) / float(win_len - 1)))

        # Physical kinematics identical to Shot 3 (`cycle_rpm = 24.0`, continuous rotation & travel)
        cycle_rpm = float(self._params.get("cycle_rpm", 24.0))
        theta = (t_sec * (cycle_rpm / 60.0)) * math.tau

        loco_w_base = 1760.0 * ctx.scale
        loco_h_base = loco_w_base * (512.0 / 1354.0)
        r_vis_base = loco_h_base * float(LOCO_ANCHORS["drive_radius_norm_h"]) * float(LOCO_ANCHORS["drive_visible_frac"])
        world_travel_px = theta * r_vis_base

        # Dynamic staged camera choreography across Beats 1-4
        focus_u, rail_y_frac, zoom = _piecewise_camera(u)
        scale_eff = ctx.scale * zoom
        loco_w_scr = loco_w_base * zoom
        loco_h_scr = loco_h_base * zoom
        zoom_rel = loco_w_scr / float(self._loco_hull.shape[1])

        # World-to-screen mapping placing `focus_u` on *Akatsuki No. 7* cleanly at portrait center `0.50 * W`
        rail_y = float(ctx.height) * rail_y_frac
        loco_x0_scr = 0.50 * float(ctx.width) - focus_u * loco_w_scr
        loco_front_scr = loco_x0_scr + loco_w_scr
        # Equivalent world camera offset so background parallax tracks smoothly with continuous train speed + Beat pan!
        cam_x_world = (world_travel_px - loco_front_scr / zoom)

        # 1. Backdrop sky + hills (`0.14x` parallax, matches golden-hour palette cleanly)
        frame_rgb = np.zeros((ctx.height, ctx.width, 3), dtype=f32)
        bg_h_dst = max(128, int(round(ctx.height * 0.72)))
        bg_view = pan_seamless_layer(self._bg_tile, cam_x_world * 0.14 * zoom, ctx.width, bg_h_dst, wrap_x=True)
        frame_rgb[: bg_h_dst] = bg_view * np.float32(0.86)
        frame_rgb[bg_h_dst:] = bg_view[-1:] * np.float32(0.86)

        cl_x = (ctx.width * 0.68 - t_sec * 32.0 * ctx.scale) % (ctx.width + self._cloud_l.shape[1]) - self._cloud_l.shape[1] * 0.8
        frame_rgb = over_premult_roi(frame_rgb, self._cloud_l, int(round(cl_x)), int(round(ctx.height * 0.05)), opacity=0.40)

        # 2. Track ballast & gleaming steel near railhead (`1.00x` exact wheel-to-rail contact at `rail_y`!)
        rail_tile_h = self._railbed_tile.shape[0]
        rail_h_scr = int(round(ctx.height * 0.44 * zoom))
        rail_dst_y = int(round(rail_y - float(rail_h_scr) * 0.1510))
        rail_crop_raw = pan_seamless_layer(self._railbed_tile, cam_x_world * zoom, ctx.width, rail_tile_h, wrap_x=True)
        rail_view = cv2.resize(rail_crop_raw, (ctx.width, max(32, rail_h_scr)), interpolation=cv2.INTER_LINEAR)

        feather = max(4, int(round(10.0 * scale_eff)))
        y_top = max(0, rail_dst_y)
        y_bot = min(ctx.height, rail_dst_y + rail_view.shape[0])
        if y_bot > y_top:
            src_y0 = y_top - rail_dst_y
            src_y1 = src_y0 + (y_bot - y_top)
            rail_slice = rail_view[src_y0:src_y1]
            f_len = min(feather, rail_slice.shape[0])
            if f_len > 0 and rail_dst_y >= 0:
                w_top = np.linspace(0.0, 1.0, f_len, dtype=f32)[:, None, None]
                frame_rgb[y_top : y_top + f_len] = rail_slice[:f_len] * w_top + frame_rgb[y_top : y_top + f_len] * (1.0 - w_top)
                frame_rgb[y_top + f_len : y_bot] = rail_slice[f_len:]
            else:
                frame_rgb[y_top:y_bot] = rail_slice
            if y_bot < ctx.height:
                frame_rgb[y_bot:] = rail_view[-1:]

        # 3. Grounded *Akatsuki No. 7* locomotive assembly aligned flush to `rail_y`
        r_drv_vis = r_vis_base * zoom
        r_pony_vis = loco_h_scr * float(LOCO_ANCHORS["pony_radius_norm_h"]) * float(LOCO_ANCHORS["pony_visible_frac"])
        flange_sink = 1.6 * scale_eff
        eff_rail_y = rail_y + flange_sink
        loco_y0_scr = eff_rail_y - (float(LOCO_ANCHORS["drivers_v"]) * loco_h_scr + r_drv_vis)

        drv_centers = [
            (loco_x0_scr + float(du) * loco_w_scr, eff_rail_y - r_drv_vis)
            for du in LOCO_ANCHORS["drivers_u"]  # type: ignore[index]
        ]
        pony_centers = [
            (loco_x0_scr + float(pu) * loco_w_scr, eff_rail_y - r_pony_vis)
            for pu in LOCO_ANCHORS["pony_u"]  # type: ignore[index]
        ]

        frame_rgb = paint_rail_contact_shadow(
            frame_rgb,
            x0=loco_x0_scr + loco_w_scr * 0.05,
            x1=loco_x0_scr + loco_w_scr * 0.96,
            rail_y=eff_rail_y - flange_sink * 0.4,
            thickness_px=max(5.0, loco_h_scr * 0.070),
            wheel_contacts_x=[(cx, r_drv_vis) for cx, _ in drv_centers] + [(cx, r_pony_vis) for cx, _ in pony_centers],
            opacity=0.74,
        )

        backing = [(cx, cy, r_drv_vis * 1.03) for cx, cy in drv_centers] + [(cx, cy, r_pony_vis * 1.03) for cx, cy in pony_centers]
        frame_rgb = _draw_wheel_well_backing(frame_rgb, backing, loco_y0_scr + 0.64 * loco_h_scr, eff_rail_y)

        # Beat highlight curves (Beat 1: Piston & Crosshead | Beat 2: Main Rod | Beat 3: Crankpin | Beat 4: Wheel Rotation)
        beat1_f = max(0.0, 1.0 - abs(u - 0.125) / 0.16)
        beat2_f = max(0.0, 1.0 - abs(u - 0.375) / 0.17)
        beat3_f = max(0.0, 1.0 - abs(u - 0.625) / 0.17)

        # Subtle atmospheric separation on locomotive hull (`_harmonize_sprite_atmosphere`)
        hull_graded = _C5._harmonize_sprite_atmosphere(self._loco_hull, haze_mix=0.025, soften_sigma=0.20)
        frame_rgb = _scale_composite_premult(frame_rgb, hull_graded, loco_x0_scr, loco_y0_scr, zoom_rel)

        # Composite rotating driving wheels & pony wheels cleanly over wheel wells
        wh_drv_scaled = cv2.resize(
            self._wheel_drive,
            (max(16, int(round(self._wheel_drive.shape[1] * zoom_rel))), max(16, int(round(self._wheel_drive.shape[0] * zoom_rel)))),
            interpolation=cv2.INTER_AREA if zoom_rel < 1.0 else cv2.INTER_LINEAR,
        )
        wh_pony_scaled = cv2.resize(
            self._wheel_pony,
            (max(12, int(round(self._wheel_pony.shape[1] * zoom_rel))), max(12, int(round(self._wheel_pony.shape[0] * zoom_rel)))),
            interpolation=cv2.INTER_AREA if zoom_rel < 1.0 else cv2.INTER_LINEAR,
        )
        ang_drv_deg = math.degrees(theta)
        ang_pony_deg = math.degrees(theta * (r_drv_vis / max(1e-3, r_pony_vis)))
        for idx_d, (dx, dy) in enumerate(drv_centers):
            w_im = wh_drv_scaled
            if idx_d == 1 and u > 0.72:
                # Subtle golden highlight pulse on main driven wheel during Beat 4 payoff
                w_im = wh_drv_scaled.copy()
                w_im[..., :3] *= np.array([1.08, 1.04, 0.96], dtype=f32)
            frame_rgb = warp_sprite_to_roi(frame_rgb, w_im, center_xy=(dx, dy), pivot_norm=(0.5, 0.5), angle_deg=ang_drv_deg)
        for px, py in pony_centers:
            frame_rgb = warp_sprite_to_roi(frame_rgb, wh_pony_scaled, center_xy=(px, py), pivot_norm=(0.5, 0.5), angle_deg=ang_pony_deg)

        # 4. Exact Kinematic Chain anchored directly into *Akatsuki No. 7*'s front cylinder saddle
        drv2_cx, drv2_cy = drv_centers[1]
        crank_radius = r_drv_vis * float(LOCO_ANCHORS["crank_radius_ratio"])
        crosshead_y = loco_y0_scr + float(LOCO_ANCHORS["crosshead_v"]) * loco_h_scr

        # Match piston stroke (`0.29 * cyl_w == crank_radius`) & place cylinder + crosshead clearly ahead of Driver #3 (`0.7001`)
        cyl_cx = loco_x0_scr + 0.855 * loco_w_scr
        cyl_w = crank_radius / 0.29
        cyl_h = cyl_w * 0.78
        cyl_cy = crosshead_y - 0.14 * cyl_h  # guarantees `y_bore_mid == crosshead_y` identically!

        # Solve connecting rod from Driver #2 crankpin -> sliding crosshead block cleanly (`u = 0.778` clears Driver #3)
        pins = [crank_pin_xy(c, crank_radius, theta) for c in drv_centers]
        p_crank = pins[1]
        rest_cross_x = loco_x0_scr + 0.778 * loco_w_scr
        rod_len = max(24.0, rest_cross_x - drv2_cx)
        p_crank_end, p_cross = connecting_rod_endpoints(p_crank, crosshead_y, rod_len, direction=1.0)
        # Keep piston X synced seamlessly with `p_cross` travel so rod-to-piston length is invariant!
        piston_x = cyl_cx + (p_cross[0] - rest_cross_x)

        # Draw embedded gouache-brass cutaway cylinder right onto the locomotive chest
        frame_rgb, piston_end_xy, blastpipe_top_xy = _draw_embedded_painterly_cutaway(
            frame_rgb,
            cyl_cx=cyl_cx,
            cyl_cy=cyl_cy,
            cyl_w=cyl_w,
            cyl_h=cyl_h,
            crank_angle_rad=theta,
            piston_x=piston_x,
            brass_tex_lin=self._brass_tex,
            scale_eff=scale_eff,
            piston_focus=beat1_f,
            draw_index=local_frame,
        )

        # Draw guide bars, piston rod, coupling rod, main connecting rod & offset crankpin lever arc in LocalizedCel(2x)
        all_x = [p[0] for p in pins] + [p_cross[0], cyl_cx]
        all_y = [p[1] for p in pins] + [p_cross[1], crosshead_y, drv2_cy - crank_radius, drv2_cy + crank_radius]
        pad = int(math.ceil(max(18.0, 32.0 * scale_eff)))
        cel_rx0 = max(0, int(math.floor(min(all_x))) - pad)
        cel_ry0 = max(0, int(math.floor(min(all_y))) - pad)
        cel_rx1 = min(ctx.width, int(math.ceil(max(all_x))) + pad)
        cel_ry1 = min(ctx.height, int(math.ceil(max(all_y))) + pad)
        if cel_rx1 > cel_rx0 and cel_ry1 > cel_ry0:
            cel = LocalizedCel(cel_rx0, cel_ry0, cel_rx1 - cel_rx0, cel_ry1 - cel_ry0, supersample=2)
            rod_t = max(2.5, 6.6 * scale_eff)
            ink_w = max(1.0, 1.9 * scale_eff)

            # Beat 3: hand-inked architectural lever-arm & orbit arc showing off-center crankpin drive!
            if beat3_f > 0.08 or u > 0.72:
                arc_op = max(beat3_f * 0.90, 0.28 if u > 0.72 else 0.0)
                # Radius spoke from Driver #2 axle hub center -> offset crankpin boss
                cel.stroke_tapered(
                    np.array([[drv2_cx, drv2_cy], [p_crank_end[0], p_crank_end[1]]]),
                    "#ffe49a",
                    max(1.8, 3.0 * scale_eff),
                    alpha=arc_op * 0.88,
                    pressure_seed=local_frame + 3,
                )
                arc_pts = np.array(
                    [
                        [drv2_cx + crank_radius * math.cos(a), drv2_cy + crank_radius * math.sin(a)]
                        for a in np.linspace(theta - 1.55, theta + 0.25, 34)
                    ],
                    dtype=np.float64,
                )
                cel.stroke_tapered(arc_pts, "#ffda82", max(1.6, 3.0 * scale_eff), alpha=arc_op, pressure_seed=local_frame + 5)

            # Upper & lower guide bars anchoring crosshead straight
            gx0 = rest_cross_x - crank_radius * 1.15
            gx1 = cyl_cx - cyl_w * 0.44
            bar_sep = rod_t * 1.48
            for sign in (-1.0, 1.0):
                draw_steel_rod_cel(
                    cel,
                    (gx0, crosshead_y + sign * bar_sep),
                    (gx1, crosshead_y + sign * bar_sep),
                    rod_t * 0.56,
                    lit_hex="#d4b97c" if beat1_f > 0.35 else "#8d8680",
                    shadow_hex="#26283c",
                    rim_hex="#ffe5b4",
                    ink_hex="#1d1b26",
                    ink_width=ink_w * 0.8,
                    draw_index=local_frame + int(sign + 2),
                )

            # Piston rod seamlessly linking piston face -> crosshead wrist block
            draw_steel_rod_cel(
                cel,
                piston_end_xy,
                p_cross,
                rod_t * 0.62,
                lit_hex="#ffdf8a" if beat1_f > 0.35 else "#c7baa8",
                shadow_hex="#333650",
                rim_hex="#fff0c9",
                ink_hex="#1f1d28",
                ink_width=ink_w * 0.85,
                draw_index=local_frame + 4,
            )

            # Horizontal coupling rod tying all 3 drivers solidly (subtle secondary context, never competing with main rod!)
            draw_steel_rod_cel(
                cel,
                pins[0],
                pins[2],
                rod_t * 0.92,
                lit_hex="#9e958b",
                shadow_hex="#282b40",
                rim_hex="#eed0a0",
                ink_hex="#1e1b24",
                ink_width=ink_w * 0.9,
                end_boss_radius=rod_t * 0.68,
                draw_index=local_frame + 6,
            )

            # Main Connecting Rod (selective Beat 2 golden rim & highlight!)
            hl_m = beat2_f > 0.35
            draw_steel_rod_cel(
                cel,
                p_crank_end,
                p_cross,
                rod_t * (1.14 if hl_m else 1.04),
                lit_hex="#ffd982" if hl_m else "#c9bca9",
                shadow_hex="#523c22" if hl_m else "#30334d",
                rim_hex="#fff4cf" if hl_m else "#ffe4b5",
                ink_hex="#1f1d28",
                ink_width=ink_w,
                end_boss_radius=rod_t * 0.86,
                draw_index=local_frame + 8,
            )

            # Sliding crosshead block locked between upper/lower guide bars
            bx, by = p_cross
            bw, bh = rod_t * 1.65, rod_t * 1.24
            block = np.array([[bx - bw, by - bh], [bx + bw, by - bh], [bx + bw, by + bh], [bx - bw, by + bh]], dtype=np.float64)
            cel.fill(block, "#ffd982" if beat1_f > 0.35 else "#b8ab9c", closed=True)
            cel.stroke_tapered(block, "#1f1d28", ink_w, pressure_seed=local_frame + 11, closed=True)

            # Offset Crankpin Boss highlighted cleanly during Beat 3
            if beat3_f > 0.25:
                pin_r = rod_t * 1.25
                pin_ring = np.array(
                    [[p_crank_end[0] + pin_r * math.cos(a), p_crank_end[1] + pin_r * math.sin(a)] for a in np.linspace(0.0, math.tau, 25)],
                    dtype=np.float64,
                )
                cel.stroke_tapered(pin_ring, "#ffdf85", max(1.8, 3.2 * scale_eff), alpha=min(1.0, beat3_f * 1.2), closed=True)

            frame_rgb = cel.composite_onto(frame_rgb)

        # 5. Restrained atmospheric blastpipe wisp (scaled tight so it integrates smoothly behind boiler silhouette)
        frame_rgb = render_steam_plume(
            frame_rgb,
            (blastpipe_top_xy[0], blastpipe_top_xy[1] - 2.0 * scale_eff),
            self._steam_specs,
            t_sec,
            scale_eff * 0.45,
            cycle_sec=1.10,
            wind_x_px_s=-160.0,
            lit_hex="#d8e3f5",
            mid_hex="#9eb3d6",
            shadow_hex="#475578",
            ink_hex="#262c42",
            opacity=0.32,
        )

        # Foreground bokeh meadow blades whipping past bottom rail margin (`1.42x` parallax)
        fg_h = self._fg_grass_tile.shape[0]
        fg_view = pan_seamless_layer(self._fg_grass_tile, cam_x_world * 1.42 * zoom, ctx.width, fg_h, wrap_x=True)
        fg_sway = apply_wind_sway_roi(
            fg_view,
            t_sec,
            amplitude_px=12.0 * ctx.scale,
            gust_speed=3.5,
            wavelength_norm=0.42,
            root_y_norm=0.98,
            wind_dir=-1.0,
        )
        frame_rgb = over_premult_roi(frame_rgb, fg_sway, 0, int(round(ctx.height - fg_h * 0.65)), opacity=0.80)

        # 6. Strict ONE-LABEL-AT-A-TIME mobile typography cleanly in upper sky above domes (`0.22 * H`)
        def _win_u(u0: float, u1: float) -> float:
            if u < u0 or u > u1:
                return 0.0
            fade = 0.038
            return ease_in_out_cubic(min(1.0, min((u - u0) / fade, (u1 - u) / fade)))

        frame_rgb = draw_callout_tag(
            frame_rgb,
            anchor_xy=(piston_x, cyl_cy),
            label_xy=(0.48 * ctx.width, 0.22 * ctx.height),
            text="PISTON",
            scale=ctx.scale * 1.05,
            highlight=True,
            alpha=_win_u(0.02, 0.245),
        )
        mid_rod_xy = (0.5 * (p_crank_end[0] + p_cross[0]), 0.5 * (p_crank_end[1] + p_cross[1]))
        frame_rgb = draw_callout_tag(
            frame_rgb,
            anchor_xy=mid_rod_xy,
            label_xy=(0.50 * ctx.width, 0.22 * ctx.height),
            text="CONNECTING ROD",
            scale=ctx.scale * 1.05,
            highlight=True,
            alpha=_win_u(0.265, 0.495),
        )
        frame_rgb = draw_callout_tag(
            frame_rgb,
            anchor_xy=p_crank_end,
            label_xy=(0.48 * ctx.width, 0.22 * ctx.height),
            text="CRANKPIN",
            scale=ctx.scale * 1.05,
            highlight=True,
            alpha=_win_u(0.515, 0.745),
        )

        return apply_film_finishing(
            frame_rgb,
            local_frame,
            ctx.film_seed + ctx.shot_seed_offset,
            ctx.scale,
            halation_thresh=0.76,
            halation_amt=0.11,
            grain_amt=0.007,
            vignette_amt=0.16,
        )
