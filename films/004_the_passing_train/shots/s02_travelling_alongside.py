"""Shot 2 (`72-144f` / `3-6s`): Closer side-on tracking alongside Akatsuki No. 7 with 5 parallax tiers."""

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
    LocalizedCel,
    apply_disc_bokeh,
    apply_film_finishing,
    draw_steel_rod_cel,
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
from ._train_rig import assets_prepared_dir, load_train_assets, render_locomotive_assembly


def _build_telegraph_pole_tile(tile_w: int, tile_h: int, scale: float) -> np.ndarray:
    """Paint repeating golden-hour weathered timber telegraph poles & drooping wires as linear RGBA."""
    cel = LocalizedCel(0, 0, tile_w, tile_h, supersample=1)
    y_base = float(tile_h)
    y_top = float(tile_h) * 0.16
    x_posts = [tile_w * 0.25, tile_w * 0.75]
    ink_w = max(1.0, 2.0 * scale)

    # Drooping catenary overhead wires across tile seams (continuous periodic curve)
    xs = np.linspace(0.0, float(tile_w), 72)
    for wire_y, alpha_w in ((y_top + 12.0 * scale, 0.78), (y_top + 26.0 * scale, 0.62)):
        # Sag between x=0.25*W and x=0.75*W, matching seamlessly across 0 and W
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
        # Sunlit golden right edge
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
        # Crossarms & ceramic insulators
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


class Shot(BaseShot):
    def __init__(self) -> None:
        self._params: dict[str, Any] = {}
        self._sky_tile: np.ndarray | None = None
        self._hills_tile: np.ndarray | None = None
        self._poles_tile: np.ndarray | None = None
        self._railbed_tile: np.ndarray | None = None
        self._cloud_l: np.ndarray | None = None
        self._cloud_r: np.ndarray | None = None
        self._fg_grass_bokeh_tile: np.ndarray | None = None
        self._train_assets: dict[str, np.ndarray] = {}
        self._steam_specs = ()

    def setup(self, ctx: RenderContext, params: dict[str, Any]) -> None:
        self._params = params
        pdir = assets_prepared_dir()

        # Target sizes proportioned seamlessly to preserve brushwork at both 540x960 & 1080x1920
        sky_w = max(256, int(round(ctx.width * 2.2)))
        sky_h = max(128, int(round(ctx.height * 0.46)))
        self._sky_tile = ctx.cache.get_or_build(
            "s02_sky_tile",
            lambda: make_seamless_horizontal_tile(load_srgb_plate(pdir / "track_sky.png", (sky_w, sky_h))),
            compact_f16=False,
        )

        hills_w = max(256, int(round(ctx.width * 2.4)))
        hills_h = max(96, int(round(ctx.height * 0.30)))
        self._hills_tile = ctx.cache.get_or_build(
            "s02_hills_tile",
            lambda: make_seamless_horizontal_tile(load_rgba_asset(pdir / "track_far_hills.png", (hills_w, hills_h))),
            compact_f16=True,
        )

        pole_w = max(256, int(round(ctx.width * 1.1)))
        pole_h = max(64, int(round(ctx.height * 0.20)))
        self._poles_tile = ctx.cache.get_or_build(
            "s02_poles_tile",
            lambda: _build_telegraph_pole_tile(pole_w, pole_h, ctx.scale),
            compact_f16=True,
        )

        rail_h = max(128, int(round(ctx.height * 0.40)))
        # Keep true source aspect ratio (1376x323) so wooden sleepers & railhead are never vertically stretched
        rail_w = max(256, int(round(rail_h * (1376.0 / 323.0))))
        self._railbed_tile = ctx.cache.get_or_build(
            "s02_rail_tile_v2",
            lambda: make_seamless_horizontal_tile(load_srgb_plate(pdir / "track_railbed.png", (rail_w, rail_h)), overlap_frac=0.14),
            compact_f16=False,
        )

        cl_w = max(96, int(round(560 * ctx.scale)))
        cl_h = max(48, int(round(cl_w * 0.62)))
        self._cloud_l = ctx.cache.get_or_build(
            "s02_cloud_l", lambda: load_rgba_asset(pdir / "cloud_left.png", (cl_w, cl_h)), compact_f16=True
        )
        self._cloud_r = ctx.cache.get_or_build(
            "s02_cloud_r", lambda: load_rgba_asset(pdir / "cloud_right.png", (cl_w, cl_h)), compact_f16=True
        )

        grass_w = max(256, int(round(ctx.width * 1.65)))
        grass_h = max(96, int(round(ctx.height * 0.23)))
        self._fg_grass_bokeh_tile = ctx.cache.get_or_build(
            "s02_fg_grass_tile",
            lambda: make_seamless_horizontal_tile(
                apply_disc_bokeh(
                    load_rgba_asset(pdir / "fg_meadow_grass.png", (grass_w, grass_h)),
                    radius_px=max(0.8, 2.2 * ctx.scale),
                    chromatic_px=0.5 * ctx.scale,
                ),
                overlap_frac=0.18,
            ),
            compact_f16=True,
        )

        # Closer hero framing showing tender -> wheels/rods -> boiler -> headlamp cleanly in 9:16
        loco_w = max(128, int(round(1015 * ctx.scale)))
        self._train_assets = load_train_assets(ctx.cache, loco_w, include_coach=False)
        self._steam_specs = make_steam_plume_specs(
            ctx.rng,
            count=16,
            tag="s02",
            speed_x_range=(-260.0, -180.0),
            rise_y_range=(-145.0, -85.0),
            radius_range=(20.0, 38.0),
        )

    def frame(self, local_frame: int, ctx: RenderContext) -> np.ndarray:
        assert self._sky_tile is not None and self._hills_tile is not None and self._poles_tile is not None
        assert self._railbed_tile is not None and self._cloud_l is not None and self._cloud_r is not None
        assert self._fg_grass_bokeh_tile is not None

        t_sec = ctx.time_sec(local_frame)
        track_spd = float(self._params.get("track_speed_px_s", 540.0)) * ctx.scale
        world_travel_px = track_spd * t_sec
        cam_x = tracking_camera_x(world_travel_px, track_factor=1.0)

        # 1. Far sky & slow-drifting cumulus clouds (0.04x sky / 0.11x clouds)
        sky_band = pan_seamless_layer(self._sky_tile, cam_x * 0.04, ctx.width, int(round(ctx.height * 0.46)), wrap_x=True)
        frame_rgb = np.zeros((ctx.height, ctx.width, 3), dtype=f32)
        frame_rgb[: sky_band.shape[0]] = sky_band
        # Extend warm horizon glow down behind hills seam
        frame_rgb[sky_band.shape[0] :] = sky_band[-1:]

        cl1_x = (ctx.width * 0.80 - horizontal_drift_offset(t_sec, track_spd, parallax=0.11)) % (ctx.width + self._cloud_l.shape[1]) - self._cloud_l.shape[1] * 0.85
        cl2_x = (ctx.width * 1.45 - horizontal_drift_offset(t_sec, track_spd, parallax=0.15)) % (ctx.width + self._cloud_r.shape[1]) - self._cloud_r.shape[1] * 0.85
        frame_rgb = over_premult_roi(frame_rgb, self._cloud_l, int(round(cl1_x)), int(round(ctx.height * 0.14)), opacity=0.82)
        frame_rgb = over_premult_roi(frame_rgb, self._cloud_r, int(round(cl2_x)), int(round(ctx.height * 0.21)), opacity=0.86)

        # 2. Distant sunlit hills & winding valley (`0.26x` track parallax), anchored right behind rail berm
        hills_h = self._hills_tile.shape[0]
        hills_y = int(round(ctx.height * 0.365))
        hills_view = pan_seamless_layer(self._hills_tile, cam_x * 0.26, ctx.width, hills_h, wrap_x=True)
        frame_rgb = over_premult_roi(frame_rgb, hills_view, 0, hills_y)

        # 3. Midground repeating telegraph poles & catenary wires (`0.65x` parallax) planted behind track berm
        rail_h = self._railbed_tile.shape[0]
        rail_dst_y = ctx.height - rail_h
        poles_h = self._poles_tile.shape[0]
        poles_y = rail_dst_y + int(round(12.0 * ctx.scale)) - poles_h
        poles_view = pan_seamless_layer(self._poles_tile, cam_x * 0.65, ctx.width, poles_h, wrap_x=True)
        frame_rgb = over_premult_roi(frame_rgb, poles_view, 0, poles_y, opacity=0.92)

        # 4. Foreground track ballast, sleepers & gleaming steel rail (`1.00x` exact match, softly feathered top edge)
        rail_view = pan_seamless_layer(self._railbed_tile, cam_x * 1.00, ctx.width, rail_h, wrap_x=True)
        feather_rows = max(4, int(round(6.0 * ctx.scale)))
        w_top = np.linspace(0.0, 1.0, feather_rows, dtype=f32)[:, None, None]
        frame_rgb[rail_dst_y : rail_dst_y + feather_rows] = (
            rail_view[:feather_rows] * w_top + frame_rgb[rail_dst_y : rail_dst_y + feather_rows] * (1.0 - w_top)
        )
        frame_rgb[rail_dst_y + feather_rows :] = rail_view[feather_rows:]

        # Verified gleaming near steel railhead sits cleanly at dy = 0.1510 * rail_h (`y = 1268` at 1080p)
        rail_y = float(rail_dst_y) + float(rail_h) * 0.1510
        rail_path = GroundPath2D([(0.0, rail_y), (12000.0 * ctx.scale, rail_y)])

        # 5. Tracking hero locomotive ("Akatsuki No. 7"): unified world arc distance drives BOTH position & wheels
        creep_px = (14.0 * math.sin(t_sec * 0.9)) * ctx.scale
        world_front_s = ctx.width * 0.96 + world_travel_px + creep_px
        joint_pulse = math.sin(t_sec * (math.tau / 0.92)) ** 6
        bounce = (math.sin(t_sec * 16.5) * 1.2 + joint_pulse * 1.9) * ctx.scale

        frame_rgb, chimney_xy = render_locomotive_assembly(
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
            headlamp_intensity=0.66,
            rim_strength=0.24,
            atmosphere_haze=0.032,
            soften_sigma=0.35,
        )

        # 6. Vigorous golden-hour exhaust plume sweeping backward over the cab & dusk sky
        frame_rgb = render_steam_plume(
            frame_rgb,
            chimney_xy,
            self._steam_specs,
            t_sec,
            ctx.scale,
            cycle_sec=1.35,
            wind_x_px_s=-280.0,
            lit_hex="#ffe8c2",
            mid_hex="#e6cec0",
            shadow_hex="#5c6086",
            opacity=0.86,
        )

        # 7. Fast foreground bokeh wildflower meadow blades (`1.45x` parallax) whipping across bottom strip
        fg_h = self._fg_grass_bokeh_tile.shape[0]
        fg_view = pan_seamless_layer(self._fg_grass_bokeh_tile, cam_x * 1.45, ctx.width, fg_h, wrap_x=True)
        fg_swayed = apply_wind_sway_roi(
            fg_view,
            t_sec,
            amplitude_px=float(self._params.get("wind_amp_px", 14.0)) * ctx.scale,
            gust_speed=3.4,
            wavelength_norm=0.42,
            root_y_norm=0.98,
            wind_dir=-1.0,
            phase=0.5,
        )
        frame_rgb = over_premult_roi(frame_rgb, fg_swayed, 0, int(round(ctx.height - fg_h * 0.72)), opacity=0.94)

        return apply_film_finishing(
            frame_rgb,
            local_frame,
            ctx.film_seed + ctx.shot_seed_offset,
            ctx.scale,
            halation_thresh=0.76,
            halation_amt=0.12,
            grain_amt=0.0075,
            vignette_amt=0.18,
        )
