"""Shot 4 (`468-672f` / `19.5-28.0s`): Side-tracking alongside Akatsuki No. 7 showing coupling-rod traction."""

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
    ease_in_out_cubic,
    load_rgba_asset,
    load_srgb_plate,
)
from renderers.python2d.env_motion import (
    apply_wind_sway_roi,
    horizontal_drift_offset,
    make_seamless_horizontal_tile,
    make_steam_plume_specs,
    pan_seamless_layer,
    render_steam_plume,
    tracking_camera_x,
)
from renderers.python2d.spatial import GroundPath2D
from ._chronicle_005 import (
    LOCO_ANCHORS,
    assets_prepared_dir,
    build_telegraph_pole_tile,
    draw_callout_tag,
    load_train_assets,
    loco_visible_drive_radius,
    render_locomotive_assembly,
)


class Shot(BaseShot):
    def __init__(self) -> None:
        self._params: dict[str, Any] = {}
        self._sky_tile: np.ndarray | None = None
        self._hills_tile: np.ndarray | None = None
        self._poles_tile: np.ndarray | None = None
        self._railbed_tile: np.ndarray | None = None
        self._cloud_l: np.ndarray | None = None
        self._cloud_r: np.ndarray | None = None
        self._fg_grass_tile: np.ndarray | None = None
        self._train_assets: dict[str, np.ndarray] = {}
        self._steam_specs = ()

    def setup(self, ctx: RenderContext, params: dict[str, Any]) -> None:
        self._params = params
        pdir = assets_prepared_dir()

        sky_w = max(256, int(round(ctx.width * 2.2)))
        sky_h = max(128, int(round(ctx.height * 0.46)))
        self._sky_tile = ctx.cache.get_or_build(
            "s04_sky_tile",
            lambda: make_seamless_horizontal_tile(load_srgb_plate(pdir / "track_sky.png", (sky_w, sky_h))),
            compact_f16=False,
        )

        hills_w = max(256, int(round(ctx.width * 2.4)))
        hills_h = max(96, int(round(ctx.height * 0.30)))
        self._hills_tile = ctx.cache.get_or_build(
            "s04_hills_tile",
            lambda: make_seamless_horizontal_tile(load_rgba_asset(pdir / "track_far_hills.png", (hills_w, hills_h))),
            compact_f16=True,
        )

        pole_w = max(256, int(round(ctx.width * 1.1)))
        pole_h = max(64, int(round(ctx.height * 0.20)))
        self._poles_tile = ctx.cache.get_or_build(
            "s04_poles_tile",
            lambda: build_telegraph_pole_tile(pole_w, pole_h, ctx.scale),
            compact_f16=True,
        )

        rail_h = max(128, int(round(ctx.height * 0.40)))
        rail_w = max(256, int(round(rail_h * (1376.0 / 323.0))))
        self._railbed_tile = ctx.cache.get_or_build(
            "s04_rail_tile",
            lambda: make_seamless_horizontal_tile(load_srgb_plate(pdir / "track_railbed.png", (rail_w, rail_h)), overlap_frac=0.14),
            compact_f16=False,
        )

        cl_w = max(96, int(round(540 * ctx.scale)))
        cl_h = max(48, int(round(cl_w * 0.62)))
        self._cloud_l = ctx.cache.get_or_build(
            "s04_cloud_l", lambda: load_rgba_asset(pdir / "cloud_left.png", (cl_w, cl_h)), compact_f16=True
        )
        self._cloud_r = ctx.cache.get_or_build(
            "s04_cloud_r", lambda: load_rgba_asset(pdir / "cloud_right.png", (cl_w, cl_h)), compact_f16=True
        )

        grass_w = max(256, int(round(ctx.width * 1.65)))
        grass_h = max(64, int(round(ctx.height * 0.16)))
        self._fg_grass_tile = ctx.cache.get_or_build(
            "s04_fg_grass_tile",
            lambda: make_seamless_horizontal_tile(
                apply_disc_bokeh(
                    load_rgba_asset(pdir / "fg_meadow_grass.png", (grass_w, grass_h)),
                    radius_px=max(0.8, 2.4 * ctx.scale),
                    chromatic_px=0.5 * ctx.scale,
                ),
                overlap_frac=0.18,
            ),
            compact_f16=True,
        )

        loco_w = max(128, int(round(1080 * ctx.scale)))
        self._train_assets = load_train_assets(ctx.cache, loco_w, include_coach=False, macro_wheel=False)
        self._steam_specs = make_steam_plume_specs(
            ctx.rng,
            count=15,
            tag="005_s04_plume",
            speed_x_range=(-250.0, -175.0),
            rise_y_range=(-140.0, -82.0),
            radius_range=(20.0, 36.0),
        )

    def frame(self, local_frame: int, ctx: RenderContext) -> np.ndarray:
        assert self._sky_tile is not None and self._hills_tile is not None and self._poles_tile is not None
        assert self._railbed_tile is not None and self._cloud_l is not None and self._cloud_r is not None
        assert self._fg_grass_tile is not None

        t_sec = ctx.time_sec(local_frame)
        track_spd = float(self._params.get("track_speed_px_s", 500.0)) * ctx.scale
        world_travel_px = track_spd * t_sec
        cam_x = tracking_camera_x(world_travel_px, track_factor=1.0)

        # 1. Sky + drifting golden-hour clouds
        sky_band = pan_seamless_layer(self._sky_tile, cam_x * 0.04, ctx.width, int(round(ctx.height * 0.46)), wrap_x=True)
        frame_rgb = np.zeros((ctx.height, ctx.width, 3), dtype=f32)
        frame_rgb[: sky_band.shape[0]] = sky_band
        frame_rgb[sky_band.shape[0] :] = sky_band[-1:]

        cl1_x = (ctx.width * 0.78 - horizontal_drift_offset(t_sec, track_spd, parallax=0.11)) % (ctx.width + self._cloud_l.shape[1]) - self._cloud_l.shape[1] * 0.85
        cl2_x = (ctx.width * 1.40 - horizontal_drift_offset(t_sec, track_spd, parallax=0.15)) % (ctx.width + self._cloud_r.shape[1]) - self._cloud_r.shape[1] * 0.85
        frame_rgb = over_premult_roi(frame_rgb, self._cloud_l, int(round(cl1_x)), int(round(ctx.height * 0.13)), opacity=0.80)
        frame_rgb = over_premult_roi(frame_rgb, self._cloud_r, int(round(cl2_x)), int(round(ctx.height * 0.21)), opacity=0.82)

        # 2. Distant hills & telegraph poles
        hills_h = self._hills_tile.shape[0]
        hills_view = pan_seamless_layer(self._hills_tile, cam_x * 0.26, ctx.width, hills_h, wrap_x=True)
        frame_rgb = over_premult_roi(frame_rgb, hills_view, 0, int(round(ctx.height * 0.365)))

        rail_h = self._railbed_tile.shape[0]
        rail_dst_y = ctx.height - rail_h
        poles_h = self._poles_tile.shape[0]
        poles_y = rail_dst_y + int(round(12.0 * ctx.scale)) - poles_h
        poles_view = pan_seamless_layer(self._poles_tile, cam_x * 0.65, ctx.width, poles_h, wrap_x=True)
        frame_rgb = over_premult_roi(frame_rgb, poles_view, 0, poles_y, opacity=0.90)

        # 3. Railbed (`1.00x`)
        rail_view = pan_seamless_layer(self._railbed_tile, cam_x * 1.00, ctx.width, rail_h, wrap_x=True)
        feather = max(4, int(round(6.0 * ctx.scale)))
        w_top = np.linspace(0.0, 1.0, feather, dtype=f32)[:, None, None]
        frame_rgb[rail_dst_y : rail_dst_y + feather] = (
            rail_view[:feather] * w_top + frame_rgb[rail_dst_y : rail_dst_y + feather] * (1.0 - w_top)
        )
        frame_rgb[rail_dst_y + feather :] = rail_view[feather:]

        rail_y = float(rail_dst_y) + float(rail_h) * 0.1510
        rail_path = GroundPath2D([(0.0, rail_y), (24000.0 * ctx.scale, rail_y)])

        # Narration beats (`23.00-32.75s` / `f0..f234`, clause break @ f89 = 26.7s):
        # `f6..f86`: single driver slip risk -> `f80..f234`: coupling rods transfer power & share wheel grip
        in_slip_beat = 6 <= local_frame <= 86
        coupling_blend = ease_in_out_cubic(min(1.0, max(0.0, (local_frame - 80) / 16.0)))

        world_front_s = ctx.width * 0.94 + world_travel_px + (12.0 * math.sin(t_sec * 0.9)) * ctx.scale
        bounce = (math.sin(t_sec * 16.5) * 1.1) * ctx.scale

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
            rim_strength=0.25,
            atmosphere_haze=0.030,
            soften_sigma=0.32,
            highlight_coupling=coupling_blend,
            highlight_main=0.15,
            highlight_driver_idx=1 if in_slip_beat else None,
        )

        # Compute center driver screen position for subtle rail slip micro-sparks (`f18..f64`) & callouts
        lh, lw = self._train_assets["loco_hull"].shape[:2]
        r_drv = loco_visible_drive_radius(lh)
        loco_x0 = (world_front_s - cam_x) - float(lw)
        drv_us = LOCO_ANCHORS["drivers_u"]
        drv2_x = loco_x0 + float(drv_us[1]) * float(lw)  # type: ignore[index]
        drv2_cy = rail_y - r_drv

        if 14 <= local_frame <= 82:
            # Subtle warm contact spark shimmer right on steel railhead beneath center driver #2
            s_rx0 = max(0, int(math.floor(drv2_x - 36.0 * ctx.scale)))
            s_ry0 = max(0, int(math.floor(rail_y - 16.0 * ctx.scale)))
            s_rx1 = min(ctx.width, int(math.ceil(drv2_x + 36.0 * ctx.scale)))
            s_ry1 = min(ctx.height, int(math.ceil(rail_y + 18.0 * ctx.scale)))
            if s_rx1 > s_rx0 and s_ry1 > s_ry0:
                cel = LocalizedCel(s_rx0, s_ry0, s_rx1 - s_rx0, s_ry1 - s_ry0, supersample=2)
                for k in range(4):
                    ang = 2.6 + k * 0.25 + math.sin(local_frame * 0.9 + k) * 0.2
                    sp_len = (10.0 + ((local_frame * 5 + k * 7) % 14)) * ctx.scale
                    cel.stroke_tapered(
                        np.array([[drv2_x, rail_y + 1.0 * ctx.scale], [drv2_x + math.cos(ang) * sp_len, rail_y + math.sin(ang) * sp_len * 0.45]]),
                        "#ffe082",
                        max(1.2, 2.2 * ctx.scale),
                        alpha=0.82,
                        pressure_seed=local_frame + k,
                    )
                frame_rgb = cel.composite_onto(frame_rgb)

        frame_rgb = render_steam_plume(
            frame_rgb,
            chimney_xy,
            self._steam_specs,
            t_sec,
            ctx.scale,
            cycle_sec=1.35,
            wind_x_px_s=-275.0,
            lit_hex="#ffe8c2",
            mid_hex="#e6cec0",
            shadow_hex="#5c6086",
            opacity=0.84,
        )

        # Foreground grass tucked cleanly along very bottom edge so mobile caption zone (`bottom 16.5%`) stays clean
        fg_h = self._fg_grass_tile.shape[0]
        fg_view = pan_seamless_layer(self._fg_grass_tile, cam_x * 1.45, ctx.width, fg_h, wrap_x=True)
        fg_sway = apply_wind_sway_roi(
            fg_view,
            t_sec,
            amplitude_px=12.0 * ctx.scale,
            gust_speed=3.4,
            wavelength_norm=0.42,
            root_y_norm=0.98,
            wind_dir=-1.0,
        )
        frame_rgb = over_premult_roi(frame_rgb, fg_sway, 0, int(round(ctx.height - fg_h * 0.65)), opacity=0.86)

        # Callouts placed cleanly above locomotive boiler in clear sky/hill negative space
        def _win(f0: int, f1: int) -> float:
            if local_frame < f0 or local_frame > f1:
                return 0.0
            a = min(1.0, (local_frame - f0) / 9.0)
            b = min(1.0, (f1 - local_frame) / 9.0)
            return ease_in_out_cubic(min(a, b))

        frame_rgb = draw_callout_tag(
            frame_rgb,
            anchor_xy=(drv2_x, drv2_cy + r_drv * 0.35),
            label_xy=(0.44 * ctx.width, 0.40 * ctx.height),
            text="ONE AXLE = SLIP RISK",
            scale=ctx.scale,
            highlight=True,
            alpha=_win(6, 84),
        )
        frame_rgb = draw_callout_tag(
            frame_rgb,
            anchor_xy=(drv2_x, drv2_cy + r_drv * 0.32),
            label_xy=(0.45 * ctx.width, 0.40 * ctx.height),
            text="COUPLING RODS SHARE RAIL GRIP",
            scale=ctx.scale,
            highlight=True,
            alpha=_win(88, 224),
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
