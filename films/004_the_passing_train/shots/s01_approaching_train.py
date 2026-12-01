"""Shot 1 (`0-72f` / `0-3s`): Wide locked-camera golden-hour valley passage of Akatsuki No. 7."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from core.color import f32
from core.compositor import over_premult_roi
from core.context import RenderContext
from core.shot import Shot as BaseShot
from renderers.python2d import (
    apply_film_finishing,
    ease_in_out_cubic,
    load_rgba_asset,
    load_srgb_plate,
)
from renderers.python2d.env_motion import (
    apply_wind_sway_roi,
    make_steam_plume_specs,
    render_steam_plume,
)
from renderers.python2d.spatial import GroundPath2D
from ._train_rig import assets_prepared_dir, load_train_assets, render_locomotive_assembly


class Shot(BaseShot):
    def __init__(self) -> None:
        self._params: dict[str, Any] = {}
        self._bg_valley: np.ndarray | None = None
        self._fg_hillside: np.ndarray | None = None
        self._cloud_l: np.ndarray | None = None
        self._cloud_r: np.ndarray | None = None
        self._fg_grass: np.ndarray | None = None
        self._train_assets: dict[str, np.ndarray] = {}
        self._steam_specs = ()

    def setup(self, ctx: RenderContext, params: dict[str, Any]) -> None:
        self._params = params
        pdir = assets_prepared_dir()

        self._bg_valley = ctx.cache.get_or_build(
            "s01_bg_valley", lambda: load_srgb_plate(pdir / "bg_wide_valley.png", (ctx.width, ctx.height)), compact_f16=False
        )
        self._fg_hillside = ctx.cache.get_or_build(
            "s01_fg_hillside", lambda: load_rgba_asset(pdir / "fg_wide_hillside.png", (ctx.width, ctx.height)), compact_f16=True
        )
        cl_w = max(64, int(round(360 * ctx.scale)))
        cl_h = max(32, int(round(cl_w * 0.62)))
        self._cloud_l = ctx.cache.get_or_build(
            "s01_cloud_l", lambda: load_rgba_asset(pdir / "cloud_left.png", (cl_w, cl_h)), compact_f16=True
        )
        self._cloud_r = ctx.cache.get_or_build(
            "s01_cloud_r", lambda: load_rgba_asset(pdir / "cloud_right.png", (cl_w, cl_h)), compact_f16=True
        )
        grass_w = max(128, int(round(ctx.width * 1.16)))
        grass_h = max(64, int(round(grass_w * 0.55)))
        self._fg_grass = ctx.cache.get_or_build(
            "s01_fg_grass", lambda: load_rgba_asset(pdir / "fg_meadow_grass.png", (grass_w, grass_h)), compact_f16=True
        )

        # Wide establishing scale: locomotive sits crisp along the viaduct without overpowering the valley
        loco_w = max(96, int(round(520 * ctx.scale)))
        self._train_assets = load_train_assets(ctx.cache, loco_w, include_coach=True)
        self._steam_specs = make_steam_plume_specs(
            ctx.rng,
            count=15,
            tag="s01",
            speed_x_range=(-85.0, -55.0),
            rise_y_range=(-78.0, -45.0),
            radius_range=(10.0, 20.0),
        )

    def frame(self, local_frame: int, ctx: RenderContext) -> np.ndarray:
        assert self._bg_valley is not None and self._fg_hillside is not None
        assert self._cloud_l is not None and self._cloud_r is not None and self._fg_grass is not None

        t_sec = ctx.time_sec(local_frame)
        # Strictly locked camera: zero pan/zoom so environmental life & train carry the shot
        frame_rgb = self._bg_valley.copy()

        # 1. Slow drifting high cumulus clouds in upper golden-indigo sky lanes (locked sky stays static behind)
        cloud_spd = float(self._params.get("cloud_speed_px_s", 14.0)) * ctx.scale
        c1_x = ctx.width * 0.10 + t_sec * cloud_spd
        c2_x = ctx.width * 0.62 + t_sec * (cloud_spd * 0.72)
        frame_rgb = over_premult_roi(frame_rgb, self._cloud_l, int(round(c1_x)), int(round(ctx.height * 0.055)), opacity=0.52)
        frame_rgb = over_premult_roi(frame_rgb, self._cloud_r, int(round(c2_x)), int(round(ctx.height * 0.290)), opacity=0.38)

        # 2. Shared near-rail GroundPath2D (`y = 0.6307 * H`, verified on bg_wide_valley) binding train + coach + wheels
        rail_y = ctx.height * 0.6307
        rail_path = GroundPath2D([(0.0, rail_y), (float(ctx.width), rail_y)])

        travel_dir = float(self._params.get("travel_dir", 1.0))
        x_start = ctx.width * 0.10
        x_end = ctx.width * 1.44
        u = float(local_frame) / max(1.0, float(ctx.shot_frames - 1))
        u_cruise = u * 0.90 + 0.10 * ease_in_out_cubic(u)
        world_front_s = x_start + (x_end - x_start) * u_cruise * (1.0 if travel_dir >= 0 else -1.0)

        bounce = math.sin(t_sec * 28.0) * (0.9 * ctx.scale)
        frame_rgb, chimney_xy = render_locomotive_assembly(
            frame_rgb,
            self._train_assets,
            rail_path=rail_path,
            world_front_s_px=world_front_s,
            cam_x_px=0.0,
            t_sec=t_sec,
            scale=ctx.scale,
            draw_index=local_frame,
            with_coach=True,
            suspension_bounce_px=bounce,
            headlamp_intensity=0.50,
            rim_strength=0.20,
            atmosphere_haze=0.055,
            soften_sigma=0.45,
        )

        # 3. Trailing golden-hour steam plume rising from chimney and drifting leftward in breeze
        frame_rgb = render_steam_plume(
            frame_rgb,
            chimney_xy,
            self._steam_specs,
            t_sec,
            ctx.scale,
            cycle_sec=1.85,
            wind_x_px_s=-95.0,
            lit_hex="#ffe8c4",
            mid_hex="#e6cfc2",
            shadow_hex="#5d6086",
            opacity=0.80,
        )

        # 4. Foreground grassy hillside & full-width localized wind-swaying wildflower reeds (zero box seams)
        frame_rgb = over_premult_roi(frame_rgb, self._fg_hillside, 0, 0)

        wind_amp = float(self._params.get("wind_amp_px", 11.0)) * ctx.scale
        swayed_grass = apply_wind_sway_roi(
            self._fg_grass,
            t_sec,
            amplitude_px=wind_amp,
            gust_speed=2.45,
            wavelength_norm=0.48,
            root_y_norm=0.96,
            wind_dir=1.0,
            phase=0.3,
        )
        gy0 = int(round(ctx.height - swayed_grass.shape[0] * 0.90))
        gx0 = int(round(-0.08 * ctx.width))
        frame_rgb = over_premult_roi(frame_rgb, swayed_grass, gx0, gy0, opacity=0.98)

        return apply_film_finishing(
            frame_rgb,
            local_frame,
            ctx.film_seed + ctx.shot_seed_offset,
            ctx.scale,
            halation_thresh=0.78,
            halation_amt=0.10,
            grain_amt=0.007,
            vignette_amt=0.16,
        )
