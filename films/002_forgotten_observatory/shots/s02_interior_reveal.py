"""Shot 2: Interior Reveal — 3s (72f) astronomer's workshop + hybrid PNG support."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.color import f32, hex_to_linear
from core.compositor import over_premult
from core.context import RenderContext
from core.shot import Shot as BaseShot
from renderers.python2d import (
    Camera3D,
    LocalizedCel,
    add_lantern_illumination,
    add_volumetric_shaft,
    apply_directional_and_ambient,
    apply_disc_bokeh,
    ease_in_out_cubic,
    load_rgba_asset,
    load_srgb_plate,
    project_contact_shadow,
    render_dust_motes,
)
from style_packs.cel import CEL_NOCTURNAL_WARM_COOL
from shots.observatory_props import (
    add_tabletop_contact_shadow,
    build_workshop_arch_and_shelves_rgba,
    draw_observatory_astrolabe_cel,
    draw_observatory_astrolabe_gouache,
    draw_workshop_clutter_props_cel,
    draw_workshop_lantern_cel,
    draw_workshop_lantern_gouache,
)


def _build_foreground_bokeh_rgba(w: int, h: int, ctx: RenderContext, style: Any) -> np.ndarray:
    cel = LocalizedCel(0, 0, w, h, supersample=1)
    col_poly = np.array([[0.0, 0.0], [w * 0.088, 0.0], [w * 0.068, h * 0.48], [w * 0.084, h], [0.0, h]], dtype=np.float64)
    cel.fill(col_poly, style.palette.shadow_deep, alpha=0.96, closed=True)
    cx = w * 0.138
    for idx in range(11):
        ly = idx * (h * 0.036)
        link_pts = np.array([(cx + (w * 0.013) * math.cos(a), ly + (h * 0.018) * math.sin(a)) for a in np.linspace(0.0, math.tau, 16, endpoint=False)])
        cel.stroke_tapered(link_pts, style.palette.shadow_deep, max(2.2, 7.5 * ctx.scale), closed=True)
    cel.fill(np.array([[w * 0.80, h], [w, h * 0.88], [w, h]], dtype=np.float64), style.palette.shadow_deep, alpha=0.95, closed=True)
    _, _, fg_rgba = cel.to_roi_linear_premult()
    return apply_disc_bokeh(fg_rgba, style.bokeh_radius(ctx), chromatic_px=0.9 * ctx.scale)


class Shot(BaseShot):
    def __init__(self) -> None:
        self._style = CEL_NOCTURNAL_WARM_COOL
        self._params: dict[str, Any] = {}
        self._hybrid_mode: bool = False
        self._hybrid_variant: str = "procedural"  # "procedural" | "legacy_cutout" | "plate" | "multiplane"
        self._bg_plate: np.ndarray | None = None
        self._sky_plate: np.ndarray | None = None
        self._arch_plate: np.ndarray | None = None
        self._timber_tex: np.ndarray | None = None
        self._brass_tex: np.ndarray | None = None
        self._brass_gouache: np.ndarray | None = None
        self._lantern_sprite: np.ndarray | None = None
        self._fg_bokeh: np.ndarray | None = None
        self._dust_specs: tuple[tuple[float, float, float, float, float], ...] = ()

    def setup(self, ctx: RenderContext, params: dict[str, Any]) -> None:
        self._params = params
        self._hybrid_mode = False
        self._hybrid_variant = "procedural"
        self._bg_plate = None
        self._sky_plate = None
        self._arch_plate = None
        self._brass_gouache = None
        self._lantern_sprite = None
        self._fg_bokeh = None

        st = self._style
        sky_w = int(round(ctx.width * 1.12))
        sky_h = int(round(ctx.height * 1.12))
        arch_w = int(round(ctx.width * 1.08))
        arch_h = int(round(ctx.height * 1.08))

        hybrid_rel = params.get("hybrid_dir")
        requested_variant = str(params.get("hybrid_variant", "auto"))
        if hybrid_rel:
            hp = Path(str(hybrid_rel))
            hdir = hp if hp.is_absolute() else (Path(__file__).resolve().parent.parent / hp).resolve()
            plate_p = hdir / "bg_observatory_plate.png"
            sky_p = hdir / "bg_sky_moon.png"
            mid_poly_p = hdir / "mid_observatory_workshop_poly.png"
            mid_legacy_p = hdir / "mid_observatory_workshop.png"
            fg_p = hdir / "fg_silhouette_frame.png"
            brass_g_p = hdir / "brass_gouache_tex.png"
            lantern_g_p = hdir / "lantern_gouache.png"

            if requested_variant == "plate" or (requested_variant == "auto" and plate_p.exists()):
                if plate_p.exists():
                    self._hybrid_mode = True
                    self._hybrid_variant = "plate"
                    self._bg_plate = ctx.cache.get_or_build(
                        "s02_hybrid_bg_plate",
                        lambda: load_srgb_plate(plate_p, (ctx.width, ctx.height)),
                        compact_f16=False,
                    )
            elif requested_variant == "multiplane" or (requested_variant == "auto" and sky_p.exists() and mid_poly_p.exists()):
                if sky_p.exists() and mid_poly_p.exists():
                    self._hybrid_mode = True
                    self._hybrid_variant = "multiplane"
                    self._sky_plate = ctx.cache.get_or_build(
                        "s02_hybrid_sky_poly",
                        lambda: load_srgb_plate(sky_p, (ctx.width, ctx.height)),
                        compact_f16=False,
                    )
                    self._arch_plate = ctx.cache.get_or_build(
                        "s02_hybrid_mid_poly",
                        lambda: load_rgba_asset(mid_poly_p, (ctx.width, ctx.height)),
                        compact_f16=True,
                    )
            elif mid_legacy_p.exists():
                self._hybrid_mode = True
                self._hybrid_variant = "legacy_cutout"
                self._arch_plate = ctx.cache.get_or_build(
                    "s02_hybrid_mid", lambda: load_rgba_asset(mid_legacy_p, (arch_w, arch_h)), compact_f16=True
                )
                if sky_p.exists():
                    self._sky_plate = ctx.cache.get_or_build(
                        "s02_hybrid_sky", lambda: load_srgb_plate(sky_p, (sky_w, sky_h)), compact_f16=False
                    )
                if fg_p.exists():
                    self._fg_bokeh = ctx.cache.get_or_build(
                        "s02_hybrid_fg",
                        lambda: apply_disc_bokeh(load_rgba_asset(fg_p, (ctx.width, ctx.height)), st.bokeh_radius(ctx)),
                        compact_f16=True,
                    )

            if self._hybrid_variant in ("plate", "multiplane") and not params.get("force_procedural_props", False):
                if brass_g_p.exists():
                    self._brass_gouache = ctx.cache.get_or_build(
                        "s02_hybrid_brass_gouache",
                        lambda: load_srgb_plate(brass_g_p),
                        compact_f16=True,
                    )
                if lantern_g_p.exists():
                    self._lantern_sprite = ctx.cache.get_or_build(
                        "s02_hybrid_lantern_sprite",
                        lambda: load_rgba_asset(lantern_g_p),
                        compact_f16=True,
                    )

        if self._hybrid_variant in ("procedural", "legacy_cutout"):
            if self._sky_plate is None:
                horizon_y = float(params.get("horizon_y_norm", 0.58))
                moon_raw = params.get("moon_center", [0.65, 0.25])
                moon_center = (float(moon_raw[0]), float(moon_raw[1]))
                self._sky_plate = ctx.cache.get_or_build(
                    "s02_sky_clouds",
                    lambda: st.paint_sky_clouds(sky_w, sky_h, ctx, seed=ctx.film_seed + 101, horizon_y_norm=horizon_y, moon_center=moon_center),
                    extra_key={"h": horizon_y, "m": moon_center},
                    compact_f16=False,
                )

            if self._arch_plate is None:
                arch_cx = float(params.get("arch_cx_norm", 0.56))
                arch_cy = float(params.get("arch_cy_norm", 0.31))
                arch_rx = float(params.get("arch_rx_norm", 0.27))
                arch_ry = float(params.get("arch_ry_norm", 0.20))
                self._arch_plate = ctx.cache.get_or_build(
                    "s02_workshop_arch_shelves",
                    lambda: build_workshop_arch_and_shelves_rgba(
                        arch_w, arch_h, ctx, st, arch_cx_norm=arch_cx, arch_cy_norm=arch_cy, arch_rx_norm=arch_rx, arch_ry_norm=arch_ry
                    ),
                    extra_key={"cx": arch_cx, "cy": arch_cy, "rx": arch_rx, "ry": arch_ry},
                    compact_f16=True,
                )

            if self._fg_bokeh is None:
                self._fg_bokeh = ctx.cache.get_or_build(
                    "s02_fg_bokeh", lambda: _build_foreground_bokeh_rgba(ctx.width, ctx.height, ctx, st), compact_f16=True
                )

            tw = max(256, int(round(900 * ctx.scale)))
            th = max(256, int(round(760 * ctx.scale)))
            self._timber_tex = ctx.cache.get_or_build(
                "s02_timber_bench", lambda: st.paint_timber(tw, th, ctx, seed=ctx.film_seed + 202, plank_count=7), compact_f16=True
            )

            specs = []
            for i in range(42):
                rng = ctx.rng("dust", object_id=f"s02_mote_{i}")
                specs.append((float(rng.uniform(0.12, 0.92)), float(rng.uniform(0.14, 0.88)), float(rng.uniform(0.03, 0.085)), float(rng.uniform(1.6, 3.8)), float(rng.uniform(0.0, math.tau))))
            self._dust_specs = tuple(specs)

        bw = max(128, int(round(512 * ctx.scale)))
        self._brass_tex = ctx.cache.get_or_build(
            "s02_aged_brass", lambda: st.paint_brass(bw, bw, ctx, seed=ctx.film_seed + 303), compact_f16=True
        )

    def frame(self, local_frame: int, ctx: RenderContext) -> np.ndarray:
        assert self._brass_tex is not None
        st = self._style
        t_cam = ctx.time_sec(local_frame)
        draw_idx = st.draw_index(local_frame, role="prop")
        t_held = ctx.time_sec(draw_idx)
        progress = ease_in_out_cubic(local_frame / max(1.0, float(ctx.shot_frames - 1)))

        if self._hybrid_variant in ("plate", "multiplane"):
            def _crop_plate_zoom(plate: np.ndarray, zoom: float, focus_u: float, focus_v: float) -> tuple[np.ndarray, float, float, int, int]:
                ph, pw = plate.shape[:2]
                cw = max(16, int(round(pw / zoom)))
                ch = max(16, int(round(ph / zoom)))
                ox = max(0, min(pw - cw, int(round((pw - cw) * focus_u))))
                oy = max(0, min(ph - ch, int(round((ph - ch) * focus_v))))
                cropped = cv2.resize(plate[oy : oy + ch, ox : ox + cw], (ctx.width, ctx.height), interpolation=cv2.INTER_LINEAR)
                return cropped, float(ox), float(oy), cw, ch

            focus_u = 0.5 + 0.14 * progress
            focus_v = 0.5 - 0.08 * progress
            fg_zoom = 1.0 + 0.055 * progress

            if self._hybrid_variant == "plate":
                assert self._bg_plate is not None
                frame_rgb, ox, oy, cw, ch = _crop_plate_zoom(self._bg_plate, fg_zoom, focus_u, focus_v)
                pw, ph = self._bg_plate.shape[1], self._bg_plate.shape[0]
            else:
                assert self._sky_plate is not None and self._arch_plate is not None
                bg_zoom = 1.0 + 0.018 * progress
                frame_rgb, _, _, _, _ = _crop_plate_zoom(self._sky_plate, bg_zoom, 0.5 + 0.04 * progress, 0.5 - 0.02 * progress)
                arch_rgba, ox, oy, cw, ch = _crop_plate_zoom(self._arch_plate, fg_zoom, focus_u, focus_v)
                frame_rgb = over_premult(frame_rgb, arch_rgba)
                pw, ph = self._arch_plate.shape[1], self._arch_plate.shape[0]

            scale_x = ctx.width / float(cw)
            scale_y = ctx.height / float(ch)
            astro_u, astro_v = self._params.get("hybrid_astro_uv", [0.675, 0.495])
            lantern_u, lantern_v = self._params.get("hybrid_lantern_uv", [0.145, 0.626])
            astro_r_norm = float(self._params.get("hybrid_astro_r_norm", 0.205))
            lantern_h_norm = float(self._params.get("hybrid_lantern_h_norm", 0.105))

            ax = (float(astro_u) * pw - ox) * scale_x
            ay = (float(astro_v) * ph - oy) * scale_y
            astro_r = astro_r_norm * pw * scale_x
            lx = (float(lantern_u) * pw - ox) * scale_x
            ly = (float(lantern_v) * ph - oy) * scale_y
            lantern_h = lantern_h_norm * ph * scale_y

            flicker = 0.5 + 0.5 * math.sin(t_held * 9.5 + 0.4 * math.cos(t_held * 17.0))
            glow_flicker = 0.94 + 0.08 * math.sin(t_cam * 8.2)
            light_angle_rad = math.atan2(-(ay - ly), -(ax - lx))
            warm_dx = lx - ax
            warm_dy = ly - ay
            warm_n = max(1e-5, math.hypot(warm_dx, warm_dy))
            warm_dir_xy = (warm_dx / warm_n, warm_dy / warm_n)

            if self._brass_gouache is not None:
                astro_rgba, astro_base_y, astro_hw = draw_observatory_astrolabe_gouache(
                    ctx.width, ctx.height, ctx, st, cx=ax, cy=ay, radius_px=astro_r, t_held=t_held,
                    draw_idx=draw_idx, base_rpm=float(self._params["base_rpm"]),
                    gouache_brass_lin=self._brass_gouache, light_angle_rad=light_angle_rad,
                    warm_dir_xy=warm_dir_xy,
                )
            else:
                astro_rgba, _ = draw_observatory_astrolabe_cel(
                    ctx.width, ctx.height, ctx, st, cx=ax, cy=ay, radius_px=astro_r, t_held=t_held,
                    draw_idx=draw_idx, base_rpm=float(self._params["base_rpm"]), brass_tex=self._brass_tex, light_angle_rad=light_angle_rad
                )
                astro_base_y = ay + astro_r * 1.33
                astro_hw = astro_r * 0.78

            if self._lantern_sprite is not None:
                lantern_rgba, lantern_base_y, lantern_hw = draw_workshop_lantern_gouache(
                    ctx.width, ctx.height, self._lantern_sprite, lx=lx, ly=ly, lantern_h=lantern_h, flicker=flicker
                )
            else:
                lantern_rgba, _ = draw_workshop_lantern_cel(
                    ctx.width, ctx.height, ctx, st, lx=lx, ly=ly, lantern_h=lantern_h, draw_idx=draw_idx, flicker=flicker
                )
                lantern_base_y = ly + lantern_h * 0.37
                lantern_hw = lantern_h * 0.34

            # Grounded tabletop-plane contact shadows only (never cast floating drop-shadows onto night sky)
            frame_rgb = add_tabletop_contact_shadow(
                frame_rgb, cx=ax, bottom_y=astro_base_y, half_w=astro_hw * 1.18, depth_ry=astro_r * 0.12,
                shift_x=14.0 * ctx.scale, shift_y=4.0 * ctx.scale, blur_sigma=max(2.0, 7.5 * ctx.scale),
                shadow_hex="#120f20", opacity=0.76,
            )
            frame_rgb = add_tabletop_contact_shadow(
                frame_rgb, cx=ax, bottom_y=astro_base_y, half_w=astro_hw * 0.99, depth_ry=max(3.0, 5.5 * ctx.scale),
                shift_x=1.5 * ctx.scale, shift_y=2.5 * ctx.scale, blur_sigma=max(1.0, 2.5 * ctx.scale),
                shadow_hex="#0c0a16", opacity=0.90,
            )
            frame_rgb = add_tabletop_contact_shadow(
                frame_rgb, cx=lx, bottom_y=lantern_base_y, half_w=lantern_hw * 1.15, depth_ry=lantern_h * 0.11,
                shift_x=-4.0 * ctx.scale, shift_y=-2.0 * ctx.scale, blur_sigma=max(1.8, 6.0 * ctx.scale),
                shadow_hex="#120f20", opacity=0.80,
            )
            frame_rgb = add_tabletop_contact_shadow(
                frame_rgb, cx=lx, bottom_y=lantern_base_y, half_w=lantern_hw * 0.96, depth_ry=max(3.0, 5.5 * ctx.scale),
                shift_x=3.0 * ctx.scale, shift_y=-4.0 * ctx.scale, blur_sigma=max(1.0, 2.6 * ctx.scale),
                shadow_hex="#0c0a16", opacity=0.90,
            )

            frame_rgb = over_premult(frame_rgb, astro_rgba)
            frame_rgb = over_premult(frame_rgb, lantern_rgba)

            lantern_radius = max(70.0, 420.0 * ctx.scale)
            frame_rgb = add_lantern_illumination(
                frame_rgb, lx, ly - lantern_h * 0.05, radius_px=lantern_radius,
                warm_hex=st.palette.accent_warm, intensity=0.45 * glow_flicker, core_hex=st.palette.accent_core
            )
            return st.finish(frame_rgb, local_frame, ctx)

        assert self._sky_plate is not None and self._arch_plate is not None and self._timber_tex is not None and self._fg_bokeh is not None
        eye_start = np.asarray(self._params["eye_start"], dtype=np.float64)
        eye_end = np.asarray(self._params["eye_end"], dtype=np.float64)
        eye = eye_start + (eye_end - eye_start) * progress

        cam = Camera3D.from_fov(
            eye=eye,
            target=self._params["target"],
            fov_vertical_deg=float(self._params["fov_deg"]),
            width=ctx.width,
            height=ctx.height,
            cx_norm=float(self._params["cx_norm"]),
            cy_norm=float(self._params["cy_norm"]),
        )

        def _crop_parallax(plate: np.ndarray, zoom: float) -> np.ndarray:
            ph, pw = plate.shape[:2]
            cw = int(round(ctx.width / zoom))
            ch = int(round(ctx.height / zoom))
            ox = max(0, min(pw - cw, int(round((pw - cw) * (0.5 + 0.07 * progress)))))
            oy = max(0, min(ph - ch, int(round((ph - ch) * (0.5 - 0.04 * progress)))))
            return cv2.resize(plate[oy : oy + ch, ox : ox + cw], (ctx.width, ctx.height), interpolation=cv2.INTER_LINEAR)

        frame_rgb = _crop_parallax(self._sky_plate, 1.0 + 0.02 * progress)
        arch_rgba = _crop_parallax(self._arch_plate, 1.0 + 0.055 * progress)
        frame_rgb = over_premult(frame_rgb, arch_rgba)

        if not self._hybrid_mode:
            bench_rgba = cam.warp_plane(
                self._timber_tex,
                p0=(-1.65, 0.78, 0.72),
                e1=(1.0, 0.0, 0.0),
                e2=(0.0, 1.0, 0.0),
                meters_w=3.3,
                meters_h=2.9,
                fog=(hex_to_linear(st.palette.shadow_deep), 2.8, 0.14),
            )
            bench_lit = apply_directional_and_ambient(
                bench_rgba[..., :3],
                ambient_hex=st.palette.shadow_deep,
                ambient_strength=0.58,
                key_hex=st.palette.key_cool,
                key_dir_xy=(0.6, -0.7),
                key_strength=0.78,
            )
            bench_rgba = np.dstack([bench_lit * bench_rgba[..., 3:4], bench_rgba[..., 3:4]]).astype(f32)
            frame_rgb = over_premult(frame_rgb, bench_rgba)

        astro_xy, _ = cam.project(np.array(self._params["astrolabe_world"], dtype=np.float64))
        astro_r = cam.scale_at(self._params["astrolabe_world"]) * float(self._params.get("astro_scale_factor", 0.41))

        lantern_xy, _ = cam.project(np.array(self._params["lantern_world"], dtype=np.float64))
        lantern_h = cam.scale_at(self._params["lantern_world"]) * float(self._params.get("lantern_scale_factor", 0.28))

        lx, ly = float(lantern_xy[0]), float(lantern_xy[1])
        ax, ay = float(astro_xy[0]), float(astro_xy[1])

        if not self._hybrid_mode:
            clutter_rgba, clutter_alpha = draw_workshop_clutter_props_cel(
                ctx.width, ctx.height, ctx, st, bench_y=ly + lantern_h * 0.25, lantern_x=lx, astro_x=ax, draw_idx=draw_idx
            )
            frame_rgb = project_contact_shadow(frame_rgb, clutter_alpha, shift_x=6.0 * ctx.scale, shift_y=10.0 * ctx.scale, blur_sigma=max(1.5, 4.0 * ctx.scale), shadow_hex=st.palette.shadow_deep, opacity=0.72)
            frame_rgb = over_premult(frame_rgb, clutter_rgba)

        flicker = 0.5 + 0.5 * math.sin(t_held * 9.5 + 0.4 * math.cos(t_held * 17.0))
        glow_flicker = 0.94 + 0.08 * math.sin(t_cam * 8.2)
        light_angle_rad = math.atan2(-(ay - ly), -(ax - lx))

        astro_rgba, astro_alpha = draw_observatory_astrolabe_cel(
            ctx.width, ctx.height, ctx, st, cx=ax, cy=ay, radius_px=astro_r, t_held=t_held,
            draw_idx=draw_idx, base_rpm=float(self._params["base_rpm"]), brass_tex=self._brass_tex, light_angle_rad=light_angle_rad
        )
        lantern_rgba, lantern_alpha = draw_workshop_lantern_cel(
            ctx.width, ctx.height, ctx, st, lx=lx, ly=ly, lantern_h=lantern_h, draw_idx=draw_idx, flicker=flicker
        )

        frame_rgb = project_contact_shadow(frame_rgb, astro_alpha, shift_x=4.0 * ctx.scale, shift_y=12.0 * ctx.scale, blur_sigma=max(1.5, 4.5 * ctx.scale), shadow_hex=st.palette.shadow_deep, opacity=0.80)
        frame_rgb = project_contact_shadow(frame_rgb, astro_alpha, shift_x=24.0 * ctx.scale, shift_y=34.0 * ctx.scale, blur_sigma=max(2.5, 10.0 * ctx.scale), shadow_hex=st.palette.shadow_deep, opacity=0.52)
        frame_rgb = project_contact_shadow(frame_rgb, lantern_alpha, shift_x=-4.0 * ctx.scale, shift_y=14.0 * ctx.scale, blur_sigma=max(1.5, 5.0 * ctx.scale), shadow_hex=st.palette.shadow_deep, opacity=0.72)

        frame_rgb = over_premult(frame_rgb, astro_rgba)
        frame_rgb = over_premult(frame_rgb, lantern_rgba)

        lantern_radius = max(80.0, 520.0 * ctx.scale)
        frame_rgb = add_lantern_illumination(
            frame_rgb, lx, ly - lantern_h * 0.05, radius_px=lantern_radius,
            warm_hex=st.palette.accent_warm, intensity=0.72 * glow_flicker, core_hex=st.palette.accent_core
        )
        beam_quad = [(ctx.width * 0.50, ctx.height * 0.14), (ctx.width * 0.80, ctx.height * 0.14), (ctx.width * 0.66, ctx.height * 0.84), (ctx.width * 0.24, ctx.height * 0.84)]
        frame_rgb = add_volumetric_shaft(frame_rgb, beam_quad, color_hex=st.palette.key_cool, intensity=0.14, soft_px=max(8.0, 30.0 * ctx.scale), seed=ctx.film_seed + 7)
        frame_rgb = render_dust_motes(frame_rgb, self._dust_specs, t_cam, ctx.scale, lantern_xy=(lx, ly), lantern_radius=lantern_radius * 0.9, warm_hex=st.palette.accent_core, cool_hex=st.palette.key_cool)

        fg_shift = -16.0 * ctx.scale * progress
        M_fg = np.float32([[1.0, 0.0, fg_shift], [0.0, 1.0, 0.0]])
        fg_moved = cv2.warpAffine(self._fg_bokeh, M_fg, (ctx.width, ctx.height), borderMode=cv2.BORDER_CONSTANT)
        frame_rgb = over_premult(frame_rgb, fg_moved)
        return st.finish(frame_rgb, local_frame, ctx)
