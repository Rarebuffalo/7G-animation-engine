"""Shot 2 (`77-252f` / `3.2-10.5s`): Double-acting brass steam cylinder cutaway & D-slide valve physics."""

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
    draw_steel_rod_cel,
    ease_in_out_cubic,
    load_rgba_asset,
    load_srgb_plate,
)
from renderers.python2d.env_motion import (
    make_seamless_horizontal_tile,
    make_steam_plume_specs,
    pan_seamless_layer,
    render_steam_plume,
)
from ._chronicle_005 import (
    assets_prepared_dir,
    draw_callout_tag,
    draw_double_acting_cylinder_cutaway,
)


class Shot(BaseShot):
    def __init__(self) -> None:
        self._params: dict[str, Any] = {}
        self._bg_bokeh: np.ndarray | None = None
        self._brass_tex: np.ndarray | None = None
        self._loco_smokebox: np.ndarray | None = None
        self._exhaust_specs = ()

    def setup(self, ctx: RenderContext, params: dict[str, Any]) -> None:
        self._params = params
        pdir = assets_prepared_dir()

        self._bg_bokeh = ctx.cache.get_or_build(
            "s02_bg_bokeh",
            lambda: make_seamless_horizontal_tile(
                apply_disc_bokeh(
                    load_srgb_plate(pdir / "macro_valley_dusk.png", (int(round(ctx.width * 1.4)), ctx.height)),
                    radius_px=max(1.5, 4.8 * ctx.scale),
                    chromatic_px=0.9 * ctx.scale,
                ),
                overlap_frac=0.18,
            ),
            compact_f16=False,
        )
        self._brass_tex = ctx.cache.get_or_build(
            "s02_brass_tex",
            lambda: load_srgb_plate(pdir / "brass_gouache_tex.png", (max(128, int(round(720 * ctx.scale))), max(128, int(round(520 * ctx.scale))))),
            compact_f16=False,
        )
        # Background locomotive hull silhouette behind the cutaway brass cylinder chest for spatial context
        loco_w = max(192, int(round(1450 * ctx.scale)))
        loco_h = max(96, int(round(loco_w * (512.0 / 1354.0))))
        self._loco_smokebox = ctx.cache.get_or_build(
            "s02_loco_ctx",
            lambda: load_rgba_asset(pdir / "loco_hull.png", (loco_w, loco_h)),
            compact_f16=True,
        )
        self._exhaust_specs = make_steam_plume_specs(
            ctx.rng,
            count=12,
            tag="005_s02_blastpipe",
            speed_x_range=(-26.0, 26.0),
            rise_y_range=(-145.0, -90.0),
            radius_range=(12.0, 24.0),
        )

    def frame(self, local_frame: int, ctx: RenderContext) -> np.ndarray:
        assert self._bg_bokeh is not None and self._brass_tex is not None and self._loco_smokebox is not None

        t_sec = ctx.time_sec(local_frame)
        u = float(local_frame) / max(1.0, float(ctx.shot_frames - 1))

        # Slow atmospheric bokeh drift behind dark smokebox/boiler context
        bg_view = pan_seamless_layer(self._bg_bokeh, t_sec * 36.0 * ctx.scale, ctx.width, ctx.height, wrap_x=True)
        frame_rgb = bg_view * np.float32(0.76)

        # Position softened smokebox / cylinder-saddle silhouette subtly behind the cutaway diagram
        loco_x0 = int(round(-0.34 * ctx.width))
        loco_y0 = int(round(ctx.height * 0.25))
        frame_rgb = over_premult_roi(frame_rgb, self._loco_smokebox, loco_x0, loco_y0, opacity=0.25)

        # Gentle breathing macro push over 7.3 seconds
        zoom = 1.0 + 0.045 * ease_in_out_cubic(u)
        cyl_w = 640.0 * ctx.scale * zoom
        cyl_h = 465.0 * ctx.scale * zoom
        cyl_cx = 0.50 * ctx.width
        cyl_cy = 0.52 * ctx.height

        cycle_rpm = float(self._params.get("cycle_rpm", 28.0))
        theta = -0.35 + t_sec * (cycle_rpm / 60.0) * math.tau

        frame_rgb, piston_end_xy, blastpipe_xy = draw_double_acting_cylinder_cutaway(
            frame_rgb,
            center_xy=(cyl_cx, cyl_cy),
            cyl_w=cyl_w,
            cyl_h=cyl_h,
            crank_angle_rad=theta,
            brass_tex_lin=self._brass_tex,
            scale=ctx.scale,
            draw_index=local_frame,
            extend_piston_rod_left_px=cyl_w * 0.22,
        )

        # Crisp double-ended horizontal stroke arrow below bore showing straight-line thrust (`<--->`)
        arr_y = cyl_cy + cyl_h * 0.49
        arr_x0, arr_x1 = cyl_cx - cyl_w * 0.28, cyl_cx + cyl_w * 0.28
        a_rx0 = max(0, int(math.floor(arr_x0 - 24 * ctx.scale)))
        a_ry0 = max(0, int(math.floor(arr_y - 20 * ctx.scale)))
        a_rx1 = min(ctx.width, int(math.ceil(arr_x1 + 24 * ctx.scale)))
        a_ry1 = min(ctx.height, int(math.ceil(arr_y + 20 * ctx.scale)))
        if a_rx1 > a_rx0 and a_ry1 > a_ry0:
            cel_arr = LocalizedCel(a_rx0, a_ry0, a_rx1 - a_rx0, a_ry1 - a_ry0, supersample=2)
            draw_steel_rod_cel(
                cel_arr,
                (arr_x0, arr_y),
                (arr_x1, arr_y),
                max(2.0, 4.2 * ctx.scale),
                lit_hex="#ffcf75",
                shadow_hex="#4d3b22",
                rim_hex="#fff4d1",
                ink_hex="#201d28",
                ink_width=max(1.0, 1.8 * ctx.scale),
                draw_index=local_frame,
            )
            ah = 11.0 * ctx.scale
            for tip_x, dir_s in ((arr_x0, 1.0), (arr_x1, -1.0)):
                head = np.array([[tip_x, arr_y], [tip_x + dir_s * ah, arr_y - ah * 0.55], [tip_x + dir_s * ah, arr_y + ah * 0.55]], dtype=np.float64)
                cel_arr.fill(head, "#ffd884", closed=True)
                cel_arr.stroke_tapered(head, "#201d28", max(1.0, 1.8 * ctx.scale), closed=True)
            frame_rgb = cel_arr.composite_onto(frame_rgb)

        # Cool expanded exhaust plume rising out of the central blastpipe cavity synced to exhaust phase
        exhaust_intensity = 0.42 + 0.34 * abs(math.sin(theta))
        frame_rgb = render_steam_plume(
            frame_rgb,
            (blastpipe_xy[0], blastpipe_xy[1] - 4.0 * ctx.scale),
            self._exhaust_specs,
            t_sec,
            ctx.scale,
            cycle_sec=1.15,
            wind_x_px_s=-16.0,
            lit_hex="#d8e3f5",
            mid_hex="#9eb3d6",
            shadow_hex="#475578",
            ink_hex="#262c42",
            opacity=exhaust_intensity,
        )

        # Timed minimal non-crossing mobile callouts keeping bottom 16.5% & right 12% clean
        def _win(f0: int, f1: int) -> float:
            if local_frame < f0 or local_frame > f1:
                return 0.0
            a = min(1.0, (local_frame - f0) / 10.0)
            b = min(1.0, (f1 - local_frame) / 10.0)
            return ease_in_out_cubic(min(a, b))

        v_alpha = _win(18, 128)
        frame_rgb = draw_callout_tag(
            frame_rgb,
            anchor_xy=(cyl_cx - math.sin(theta) * cyl_w * 0.08, cyl_cy - cyl_h * 0.24),
            label_xy=(0.25 * ctx.width, 0.275 * ctx.height),
            text="D-SLIDE VALVE",
            scale=ctx.scale,
            highlight=True,
            alpha=v_alpha,
        )
        s_alpha = _win(46, 152)
        side_x = cyl_cx + (0.22 * cyl_w if math.sin(theta) >= 0.0 else -0.22 * cyl_w)
        frame_rgb = draw_callout_tag(
            frame_rgb,
            anchor_xy=(side_x, cyl_cy + cyl_h * 0.08),
            label_xy=(0.68 * ctx.width, 0.22 * ctx.height),
            text="LIVE STEAM vs EXHAUST",
            scale=ctx.scale,
            highlight=True,
            alpha=s_alpha,
        )
        p_alpha = _win(86, 170)
        piston_x = cyl_cx + (cyl_w * 0.88 * 0.30) * math.cos(theta)
        frame_rgb = draw_callout_tag(
            frame_rgb,
            anchor_xy=(piston_end_xy[0], piston_end_xy[1]),
            label_xy=(0.45 * ctx.width, 0.75 * ctx.height),
            text="STRAIGHT-LINE PISTON THRUST",
            scale=ctx.scale,
            highlight=True,
            alpha=p_alpha,
        )
        _ = piston_x

        return apply_film_finishing(
            frame_rgb,
            local_frame,
            ctx.film_seed + ctx.shot_seed_offset,
            ctx.scale,
            halation_thresh=0.76,
            halation_amt=0.11,
            grain_amt=0.007,
            vignette_amt=0.18,
        )
