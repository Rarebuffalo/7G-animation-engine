"""Shot 1 (`0-77f` / `0.0-3.2s`): Macro hook alongside spinning drivers and moving steel rods."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from core.color import f32
from core.compositor import over_premult_roi
from core.context import RenderContext
from core.shot import Shot as BaseShot
from renderers.python2d import (
    apply_disc_bokeh,
    apply_film_finishing,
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
    tracking_camera_x,
)
from renderers.python2d.spatial import GroundPath2D
from ._chronicle_005 import (
    assets_prepared_dir,
    draw_hook_banner,
    load_train_assets,
    render_locomotive_assembly,
)


class Shot(BaseShot):
    def __init__(self) -> None:
        self._params: dict[str, Any] = {}
        self._bg_tile: np.ndarray | None = None
        self._railbed_tile: np.ndarray | None = None
        self._cloud_l: np.ndarray | None = None
        self._fg_grass_tile: np.ndarray | None = None
        self._train_assets: dict[str, np.ndarray] = {}
        self._steam_specs = ()

    def setup(self, ctx: RenderContext, params: dict[str, Any]) -> None:
        self._params = params
        pdir = assets_prepared_dir()

        bg_w = max(256, int(round(ctx.width * 1.8)))
        bg_h = max(256, int(round(ctx.height * 0.72)))
        self._bg_tile = ctx.cache.get_or_build(
            "s01_macro_bg_tile",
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

        rail_h = max(160, int(round(ctx.height * 0.44)))
        rail_w = max(256, int(round(rail_h * (1376.0 / 323.0))))
        self._railbed_tile = ctx.cache.get_or_build(
            "s01_railbed_tile",
            lambda: make_seamless_horizontal_tile(
                load_srgb_plate(pdir / "track_railbed.png", (rail_w, rail_h)),
                overlap_frac=0.14,
            ),
            compact_f16=False,
        )

        cl_w = max(96, int(round(620 * ctx.scale)))
        cl_h = max(48, int(round(cl_w * 0.62)))
        self._cloud_l = ctx.cache.get_or_build(
            "s01_cloud_l",
            lambda: load_rgba_asset(pdir / "cloud_left.png", (cl_w, cl_h)),
            compact_f16=True,
        )

        grass_w = max(256, int(round(ctx.width * 1.6)))
        grass_h = max(64, int(round(ctx.height * 0.17)))
        self._fg_grass_tile = ctx.cache.get_or_build(
            "s01_fg_grass_tile",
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

        # Macro framing: spotlight cylinder, piston rod, coupling rod, and crimson drivers on near steel railhead
        loco_w = max(256, int(round(1760 * ctx.scale)))
        self._train_assets = load_train_assets(ctx.cache, loco_w, include_coach=False, macro_wheel=True)
        self._steam_specs = make_steam_plume_specs(
            ctx.rng,
            count=14,
            tag="005_s01_cyl_steam",
            speed_x_range=(-290.0, -195.0),
            rise_y_range=(-55.0, -18.0),
            radius_range=(18.0, 34.0),
        )

    def frame(self, local_frame: int, ctx: RenderContext) -> np.ndarray:
        assert self._bg_tile is not None and self._railbed_tile is not None
        assert self._cloud_l is not None and self._fg_grass_tile is not None

        t_sec = ctx.time_sec(local_frame)
        track_spd = float(self._params.get("track_speed_px_s", 540.0)) * ctx.scale
        world_travel_px = track_spd * t_sec
        cam_x = tracking_camera_x(world_travel_px, track_factor=1.0)

        frame_rgb = np.zeros((ctx.height, ctx.width, 3), dtype=f32)
        bg_view = pan_seamless_layer(self._bg_tile, cam_x * 0.16, ctx.width, self._bg_tile.shape[0], wrap_x=True)
        frame_rgb[: bg_view.shape[0]] = bg_view
        frame_rgb[bg_view.shape[0] :] = bg_view[-1:]

        cl_x = (ctx.width * 0.65 - t_sec * track_spd * 0.08) % (ctx.width + self._cloud_l.shape[1]) - self._cloud_l.shape[1] * 0.8
        frame_rgb = over_premult_roi(frame_rgb, self._cloud_l, int(round(cl_x)), int(round(ctx.height * 0.06)), opacity=0.45)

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
        rail_path = GroundPath2D([(0.0, rail_y), (24000.0 * ctx.scale, rail_y)])

        # Slowly pan framing across drivers (#1..#3) -> main rod -> brass cylinder front
        u = float(local_frame) / max(1.0, float(ctx.shot_frames - 1))
        focus_shift = (1.16 + 0.10 * ease_in_out_cubic(u)) * ctx.width
        world_front_s = world_travel_px + focus_shift
        bounce = math.sin(t_sec * 18.0) * (1.1 * ctx.scale)

        frame_rgb, chimney_xy, _ = render_locomotive_assembly(
            frame_rgb,
            self._train_assets,
            rail_path=rail_path,
            world_front_s_px=world_front_s,
            cam_x_px=cam_x,
            t_sec=t_sec,
            scale=ctx.scale,
            draw_index=local_frame,
            with_coach=False,
            suspension_bounce_px=bounce,
            headlamp_intensity=0.62,
            rim_strength=0.28,
            atmosphere_haze=0.025,
            soften_sigma=0.25,
            highlight_coupling=0.42 + 0.25 * math.sin(t_sec * 5.0),
            highlight_main=0.48 + 0.22 * math.cos(t_sec * 5.0),
        )

        # Crisp cylinder-cock live steam wisps sweeping past moving steel rods near railhead
        cyl_cock_xy = (world_front_s - cam_x - 360.0 * ctx.scale, rail_y - 38.0 * ctx.scale)
        frame_rgb = render_steam_plume(
            frame_rgb,
            cyl_cock_xy,
            self._steam_specs,
            t_sec,
            ctx.scale,
            cycle_sec=1.05,
            wind_x_px_s=-260.0,
            lit_hex="#fff0d1",
            mid_hex="#e6d6ca",
            shadow_hex="#686d94",
            opacity=0.68,
        )
        if 0.0 <= chimney_xy[0] <= ctx.width + 120.0 * ctx.scale:
            frame_rgb = render_steam_plume(
                frame_rgb,
                chimney_xy,
                self._steam_specs,
                t_sec + 0.4,
                ctx.scale,
                cycle_sec=1.25,
                wind_x_px_s=-320.0,
                opacity=0.72,
            )

        # Low bokeh foreground meadow blades whipped cleanly under mobile bottom caption band
        fg_h = self._fg_grass_tile.shape[0]
        fg_view = pan_seamless_layer(self._fg_grass_tile, cam_x * 1.48, ctx.width, fg_h, wrap_x=True)
        fg_sway = apply_wind_sway_roi(
            fg_view,
            t_sec,
            amplitude_px=13.0 * ctx.scale,
            gust_speed=3.8,
            wavelength_norm=0.42,
            root_y_norm=0.98,
            wind_dir=-1.0,
        )
        frame_rgb = over_premult_roi(frame_rgb, fg_sway, 0, int(round(ctx.height - fg_h * 0.68)), opacity=0.82)

        # Kinetic upper-third hook banner (`WHY ALL THE METAL RODS?`) avoiding bottom captions
        in_op = ease_in_out_cubic(min(1.0, max(0.0, (local_frame - 2) / 10.0)))
        out_op = ease_in_out_cubic(min(1.0, max(0.0, (ctx.shot_frames - 1 - local_frame) / 8.0)))
        banner_op = min(in_op, out_op)
        title = str(self._params.get("hook_title", "WHY ALL THE METAL RODS?"))
        frame_rgb = draw_hook_banner(
            frame_rgb,
            title=title,
            subtitle="7G CHRONICLE",
            scale=ctx.scale,
            opacity=banner_op,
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
