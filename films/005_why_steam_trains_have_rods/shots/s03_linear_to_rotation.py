"""Shot 3 (`252-468f` / `10.5-19.5s`): Piston rod, crosshead, guide bars, main connecting rod, crankpin & wheel."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from core.color import f32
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
    make_seamless_horizontal_tile,
    pan_seamless_layer,
    tracking_camera_x,
)
from renderers.python2d.rig import warp_sprite_to_roi
from ._chronicle_005 import (
    LOCO_ANCHORS,
    assets_prepared_dir,
    draw_callout_tag,
    draw_double_acting_cylinder_cutaway,
    paint_rail_contact_shadow,
)


class Shot(BaseShot):
    def __init__(self) -> None:
        self._params: dict[str, Any] = {}
        self._bg_bokeh: np.ndarray | None = None
        self._railbed_tile: np.ndarray | None = None
        self._brass_tex: np.ndarray | None = None
        self._wheel_macro: np.ndarray | None = None
        self._wheel_r_vis: float = 200.0

    def setup(self, ctx: RenderContext, params: dict[str, Any]) -> None:
        self._params = params
        pdir = assets_prepared_dir()

        bg_w = max(256, int(round(ctx.width * 1.6)))
        bg_h = max(256, int(round(ctx.height * 0.72)))
        self._bg_bokeh = ctx.cache.get_or_build(
            "s03_bg_bokeh",
            lambda: make_seamless_horizontal_tile(
                apply_disc_bokeh(
                    load_srgb_plate(pdir / "macro_valley_dusk.png", (bg_w, bg_h)),
                    radius_px=max(1.2, 3.4 * ctx.scale),
                    chromatic_px=0.6 * ctx.scale,
                ),
                overlap_frac=0.18,
            ),
            compact_f16=False,
        )

        rail_h = max(160, int(round(ctx.height * 0.44)))
        rail_w = max(256, int(round(rail_h * (1376.0 / 323.0))))
        self._railbed_tile = ctx.cache.get_or_build(
            "s03_railbed_tile",
            lambda: make_seamless_horizontal_tile(
                load_srgb_plate(pdir / "track_railbed.png", (rail_w, rail_h)),
                overlap_frac=0.14,
            ),
            compact_f16=False,
        )

        self._brass_tex = ctx.cache.get_or_build(
            "s03_brass_tex",
            lambda: load_srgb_plate(
                pdir / "brass_gouache_tex.png",
                (max(96, int(round(380 * ctx.scale))), max(96, int(round(280 * ctx.scale)))),
            ),
            compact_f16=False,
        )

        drv_d = max(128, int(round(416 * ctx.scale)))
        self._wheel_r_vis = 0.5 * float(drv_d) * float(LOCO_ANCHORS["drive_visible_frac"])
        self._wheel_macro = ctx.cache.get_or_build(
            "s03_wheel_macro",
            lambda: load_rgba_asset(pdir / "loco_wheel_drive_macro.png", (drv_d, drv_d)),
            compact_f16=True,
        )

    def frame(self, local_frame: int, ctx: RenderContext) -> np.ndarray:
        assert self._bg_bokeh is not None and self._railbed_tile is not None
        assert self._brass_tex is not None and self._wheel_macro is not None

        t_sec = ctx.time_sec(local_frame)
        cycle_rpm = float(self._params.get("cycle_rpm", 24.0))
        theta = (t_sec * (cycle_rpm / 60.0)) * math.tau
        # Match track scroll exactly to angular wheel rotation (`v = theta * r_vis`) so wheel rolls dead-true on rail
        world_travel_px = theta * self._wheel_r_vis
        cam_x = tracking_camera_x(world_travel_px, track_factor=1.0)

        frame_rgb = np.zeros((ctx.height, ctx.width, 3), dtype=f32)
        bg_view = pan_seamless_layer(self._bg_bokeh, cam_x * 0.14, ctx.width, self._bg_bokeh.shape[0], wrap_x=True)
        frame_rgb[: bg_view.shape[0]] = bg_view * np.float32(0.84)
        frame_rgb[bg_view.shape[0] :] = bg_view[-1:] * np.float32(0.84)

        rail_h = self._railbed_tile.shape[0]
        rail_dst_y = ctx.height - rail_h
        rail_view = pan_seamless_layer(self._railbed_tile, cam_x * 1.0, ctx.width, rail_h, wrap_x=True)
        feather = max(6, int(round(12.0 * ctx.scale)))
        w_top = np.linspace(0.0, 1.0, feather, dtype=f32)[:, None, None]
        frame_rgb[rail_dst_y : rail_dst_y + feather] = (
            rail_view[:feather] * w_top + frame_rgb[rail_dst_y : rail_dst_y + feather] * (1.0 - w_top)
        )
        frame_rgb[rail_dst_y + feather :] = rail_view[feather:]

        rail_y = float(rail_dst_y) + float(rail_h) * 0.1510
        flange_sink = 2.0 * ctx.scale
        effective_rail_y = rail_y + flange_sink

        driver_cx = 0.285 * ctx.width
        driver_cy = effective_rail_y - self._wheel_r_vis
        crank_radius = self._wheel_r_vis * 0.43

        # Grounded locomotive frame chassis beam & saddle bracket behind wheel/cylinder so cutaway never floats in mid-air
        cyl_w = crank_radius / 0.264
        cyl_h = cyl_w * 0.72
        cyl_cx = 0.79 * ctx.width
        crosshead_y = driver_cy
        cyl_cy = crosshead_y - 0.16 * cyl_h  # guarantees `y_bore_mid == crosshead_y` identically!

        frame_rx0 = max(0, int(math.floor(driver_cx - self._wheel_r_vis * 1.05)))
        frame_ry0 = max(0, int(math.floor(driver_cy - self._wheel_r_vis * 0.95)))
        frame_rx1 = min(ctx.width, int(math.ceil(cyl_cx + cyl_w * 0.48)))
        frame_ry1 = min(ctx.height, int(math.ceil(effective_rail_y + 6.0 * ctx.scale)))
        if frame_rx1 > frame_rx0 and frame_ry1 > frame_ry0:
            cel_frm = LocalizedCel(frame_rx0, frame_ry0, frame_rx1 - frame_rx0, frame_ry1 - frame_ry0, supersample=1)
            ink_fw = max(1.4, 2.8 * ctx.scale)
            # Horizontal locomotive cast-iron plate frame bar + running board with gold pinstripe
            beam_t = driver_cy - 54.0 * ctx.scale
            beam_b = driver_cy + 58.0 * ctx.scale
            beam = np.array(
                [
                    [driver_cx - self._wheel_r_vis * 0.96, beam_t],
                    [cyl_cx + cyl_w * 0.44, beam_t],
                    [cyl_cx + cyl_w * 0.44, beam_b],
                    [driver_cx - self._wheel_r_vis * 0.96, beam_b],
                ],
                dtype=np.float64,
            )
            cel_frm.fill(beam, "#26283b", closed=True)
            # Vertical slidebar hanger & cylinder saddle leg dropping cleanly toward ballast apron
            saddle = np.array(
                [
                    [cyl_cx - cyl_w * 0.38, cyl_cy + cyl_h * 0.35],
                    [cyl_cx + cyl_w * 0.36, cyl_cy + cyl_h * 0.35],
                    [cyl_cx + cyl_w * 0.30, effective_rail_y - 16.0 * ctx.scale],
                    [cyl_cx - cyl_w * 0.32, effective_rail_y - 16.0 * ctx.scale],
                ],
                dtype=np.float64,
            )
            cel_frm.fill(saddle, "#1f2030", closed=True)
            cel_frm.stroke_tapered(saddle, "#151624", ink_fw * 0.85, closed=True)
            yoke_x = 0.555 * ctx.width - crank_radius * 1.16
            yoke = np.array(
                [
                    [yoke_x - 16.0 * ctx.scale, beam_t - 10.0 * ctx.scale],
                    [yoke_x + 16.0 * ctx.scale, beam_t - 10.0 * ctx.scale],
                    [yoke_x + 12.0 * ctx.scale, beam_b + 30.0 * ctx.scale],
                    [yoke_x - 12.0 * ctx.scale, beam_b + 30.0 * ctx.scale],
                ],
                dtype=np.float64,
            )
            cel_frm.fill(yoke, "#2b2d42", closed=True)
            cel_frm.stroke_tapered(yoke, "#151624", ink_fw * 0.85, closed=True)
            cel_frm.stroke_tapered(beam, "#151624", ink_fw, closed=True)
            # Subtle brass trim line along top frame edge
            cel_frm.stroke_tapered(
                np.array([[driver_cx - self._wheel_r_vis * 0.96, beam_t], [cyl_cx + cyl_w * 0.44, beam_t]]),
                "#d8a354",
                max(1.5, 3.0 * ctx.scale),
                alpha=0.85,
            )
            frame_rgb = cel_frm.composite_onto(frame_rgb)

        frame_rgb = paint_rail_contact_shadow(
            frame_rgb,
            x0=driver_cx - self._wheel_r_vis * 1.15,
            x1=driver_cx + self._wheel_r_vis * 1.15,
            rail_y=effective_rail_y - flange_sink * 0.4,
            thickness_px=max(8.0, 26.0 * ctx.scale),
            wheel_contacts_x=[(driver_cx, self._wheel_r_vis)],
            opacity=0.72,
        )
        frame_rgb = warp_sprite_to_roi(
            frame_rgb,
            self._wheel_macro,
            center_xy=(driver_cx, driver_cy),
            pivot_norm=(0.5, 0.5),
            angle_deg=math.degrees(theta),
        )

        # Solve exact kinematic chain: crankpin -> connecting rod -> sliding crosshead
        p_crank = crank_pin_xy((driver_cx, driver_cy), crank_radius, theta)
        rest_cross_x = 0.555 * ctx.width
        rod_len = max(60.0, rest_cross_x - driver_cx)
        p_crank_end, p_cross = connecting_rod_endpoints(p_crank, crosshead_y, rod_len, direction=1.0)

        # Render brass cutaway cylinder (left of rod draws cleanly into crosshead)
        frame_rgb, piston_rod_end_xy, _ = draw_double_acting_cylinder_cutaway(
            frame_rgb,
            center_xy=(cyl_cx, cyl_cy),
            cyl_w=cyl_w,
            cyl_h=cyl_h,
            crank_angle_rad=theta,
            brass_tex_lin=self._brass_tex,
            scale=ctx.scale,
            draw_index=local_frame,
            extend_piston_rod_left_px=max(12.0, cyl_cx - p_cross[0] - cyl_w * 0.44),
        )

        # Selective narration highlight curves (`12.00-23.00s` / `f0..f264`, clauses break @ f104, f188)
        hl_guide = 1.0 if 10 <= local_frame <= 110 else 0.0
        hl_main_rod = 1.0 if 98 <= local_frame <= 196 else 0.0
        hl_crank = 1.0 if 168 <= local_frame <= 258 else 0.0

        # Draw crisp upper/lower guide bars, sliding crosshead block, full piston rod, crank orbit ring & main connecting rod
        cel_rx0 = max(0, int(math.floor(driver_cx - crank_radius - 32.0 * ctx.scale)))
        cel_ry0 = max(0, int(math.floor(driver_cy - crank_radius - 36.0 * ctx.scale)))
        cel_rx1 = min(ctx.width, int(math.ceil(cyl_cx - cyl_w * 0.36 + 24.0 * ctx.scale)))
        cel_ry1 = min(ctx.height, int(math.ceil(driver_cy + crank_radius + 36.0 * ctx.scale)))
        if cel_rx1 > cel_rx0 and cel_ry1 > cel_ry0:
            cel = LocalizedCel(cel_rx0, cel_ry0, cel_rx1 - cel_rx0, cel_ry1 - cel_ry0, supersample=2)
            rod_t = max(4.0, 12.5 * ctx.scale)
            ink_w = max(1.4, 2.8 * ctx.scale)

            # Subtle circular crankpin orbit arc showing conversion to rotation
            orbit_pts = np.array(
                [
                    [driver_cx + crank_radius * math.cos(a), driver_cy + crank_radius * math.sin(a)]
                    for a in np.linspace(0.0, math.tau, 49)
                ],
                dtype=np.float64,
            )
            cel.stroke_tapered(
                orbit_pts,
                "#ffcf73" if hl_crank > 0.3 else "#b5c2db",
                max(1.5, (3.8 if hl_crank > 0.3 else 2.2) * ctx.scale),
                alpha=0.72 if hl_crank > 0.3 else 0.30,
                pressure_seed=local_frame + 5,
                closed=True,
            )

            # Upper & lower parallel guide bars enclosing crosshead travel zone
            gx0 = rest_cross_x - crank_radius * 1.18
            gx1 = cyl_cx - cyl_w * 0.43
            bar_sep = rod_t * 1.65
            g_lit = "#ffd678" if hl_guide > 0.3 else "#b0a79e"
            g_rim = "#fff2c9" if hl_guide > 0.3 else "#ffe5b8"
            for sign in (-1.0, 1.0):
                draw_steel_rod_cel(
                    cel,
                    (gx0, crosshead_y + sign * bar_sep),
                    (gx1, crosshead_y + sign * bar_sep),
                    rod_t * 0.62,
                    lit_hex=g_lit,
                    shadow_hex="#4d3b22" if hl_guide > 0.3 else "#292c44",
                    rim_hex=g_rim,
                    ink_hex="#201d28",
                    ink_width=ink_w * 0.85,
                    draw_index=local_frame + int(sign + 2),
                )

            # Piston rod linking cutaway piston face -> crosshead block
            draw_steel_rod_cel(
                cel,
                p_cross,
                (max(p_cross[0] + 10.0, cyl_cx - cyl_w * 0.43), crosshead_y),
                rod_t * 0.68,
                lit_hex="#d1c4b4",
                shadow_hex="#333650",
                rim_hex="#ffe8bf",
                ink_hex="#201d28",
                ink_width=ink_w * 0.85,
                draw_index=local_frame + 4,
            )

            # Main connecting rod linking offset crankpin -> sliding crosshead
            m_lit = "#ffd578" if hl_main_rod > 0.3 else "#c7baa8"
            draw_steel_rod_cel(
                cel,
                p_crank_end,
                p_cross,
                rod_t * (1.14 if hl_main_rod > 0.3 else 1.04),
                lit_hex=m_lit,
                shadow_hex="#594024" if hl_main_rod > 0.3 else "#323550",
                rim_hex="#fff4cf" if hl_main_rod > 0.3 else "#ffe7ba",
                ink_hex="#201d28",
                ink_width=ink_w,
                end_boss_radius=rod_t * 0.92,
                draw_index=local_frame + 6,
            )

            # Sliding crosshead block clamped neatly between upper & lower guide bars
            bx, by = p_cross
            bw, bh = rod_t * 1.85, rod_t * 1.38
            block = np.array([[bx - bw, by - bh], [bx + bw, by - bh], [bx + bw, by + bh], [bx - bw, by + bh]], dtype=np.float64)
            cel.fill(block, "#ffd678" if hl_guide > 0.3 else "#b8ab9c", closed=True)
            cel.stroke_tapered(block, "#201d28", ink_w, pressure_seed=local_frame + 9, closed=True)

            # Glowing amber ring on crankpin when highlighted
            if hl_crank > 0.3:
                pin_ring = np.array(
                    [
                        [p_crank_end[0] + 22.0 * ctx.scale * math.cos(a), p_crank_end[1] + 22.0 * ctx.scale * math.sin(a)]
                        for a in np.linspace(0.0, math.tau, 25)
                    ],
                    dtype=np.float64,
                )
                cel.stroke_tapered(pin_ring, "#ffda80", max(2.2, 4.5 * ctx.scale), alpha=0.92, closed=True)

            frame_rgb = cel.composite_onto(frame_rgb)

        _ = piston_rod_end_xy

        # Selective timed callouts synced cleanly to narration segments
        def _win(f0: int, f1: int) -> float:
            if local_frame < f0 or local_frame > f1:
                return 0.0
            a = min(1.0, (local_frame - f0) / 10.0)
            b = min(1.0, (f1 - local_frame) / 10.0)
            return ease_in_out_cubic(min(a, b))

        frame_rgb = draw_callout_tag(
            frame_rgb,
            anchor_xy=(p_cross[0], p_cross[1] - 18.0 * ctx.scale),
            label_xy=(0.64 * ctx.width, 0.34 * ctx.height),
            text="CROSSHEAD & GUIDE BARS",
            scale=ctx.scale,
            highlight=True,
            alpha=_win(10, 110),
        )
        mid_rod_xy = (0.5 * (p_crank_end[0] + p_cross[0]), 0.5 * (p_crank_end[1] + p_cross[1]))
        frame_rgb = draw_callout_tag(
            frame_rgb,
            anchor_xy=mid_rod_xy,
            label_xy=(0.56 * ctx.width, 0.39 * ctx.height),
            text="MAIN CONNECTING ROD",
            scale=ctx.scale,
            highlight=True,
            alpha=_win(98, 196),
        )
        frame_rgb = draw_callout_tag(
            frame_rgb,
            anchor_xy=p_crank_end,
            label_xy=(0.30 * ctx.width, 0.33 * ctx.height),
            text="OFFSET CRANKPIN -> ROTATION",
            scale=ctx.scale,
            highlight=True,
            alpha=_win(168, 258),
        )

        return apply_film_finishing(
            frame_rgb,
            local_frame,
            ctx.film_seed + ctx.shot_seed_offset,
            ctx.scale,
            halation_thresh=0.76,
            halation_amt=0.11,
            grain_amt=0.007,
            vignette_amt=0.17,
        )
