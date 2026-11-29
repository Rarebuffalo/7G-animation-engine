"""Shot 4: The Discovery — 5s (120f) brass iris petals part to reveal the etched celestial map."""

from __future__ import annotations

import math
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
    add_surface_rim_highlight,
    add_volumetric_shaft,
    apply_directional_and_ambient,
    apply_disc_bokeh,
    coupled_angle,
    draw_cel_gear,
    draw_curved_bracket_cel,
    draw_engraved_ring_cel,
    ease_in_out_cubic,
    project_contact_shadow,
    render_dust_motes,
)
from style_packs.cel import CEL_NOCTURNAL_WARM_COOL
from shots.observatory_props import build_workshop_arch_and_shelves_rgba


def _draw_celestial_star_map_cel(
    cel: LocalizedCel,
    cx: float,
    cy: float,
    map_r: float,
    ink_hex: str,
    ink_w: float,
    draw_idx: int,
) -> None:
    """Paint recessed antique vellum & inlaid brass celestial star map revealed inside the iris."""
    n_seg = 56
    ang = np.linspace(0.0, math.tau, n_seg, endpoint=False)
    disc = np.column_stack([cx + map_r * np.cos(ang), cy + map_r * np.sin(ang)])
    cel.fill(disc, "#e8dab8", closed=True)

    # Recessed soft vignette shade along outer circumference under brass bezel rim
    inner_glow = np.column_stack([cx + map_r * 0.72 * np.cos(ang), cy + map_r * 0.72 * np.sin(ang)])
    cel.fill(inner_glow, "#fff2cf", alpha=0.72, closed=True)

    # Inlaid concentric antique gold celestial coordinate & ecliptic circles
    for r_mul, w_mul in ((0.92, 0.75), (0.68, 0.55), (0.42, 0.50)):
        rr = map_r * r_mul
        ring = np.column_stack([cx + rr * np.cos(ang), cy + rr * np.sin(ang)])
        cel.stroke_tapered(ring, "#7a5328", max(1.0, ink_w * w_mul), alpha=0.80, pressure_seed=int(rr), closed=True)

    # Off-center ecliptic orbit ellipse
    ecx, ecy = cx + map_r * 0.09, cy - map_r * 0.08
    ecl = np.column_stack([ecx + map_r * 0.54 * np.cos(ang), ecy + map_r * 0.44 * np.sin(ang)])
    cel.stroke_tapered(ecl, "#9e6b2b", max(1.0, ink_w * 0.65), alpha=0.85, pressure_seed=23, closed=True)

    # Cardinal meridian lines & crisp constellation star chart dots/lines
    for deg in (0, 45, 90, 135):
        ra = math.radians(deg)
        cel.stroke_tapered(
            np.array([[cx - map_r * 0.92 * math.cos(ra), cy - map_r * 0.92 * math.sin(ra)], [cx + map_r * 0.92 * math.cos(ra), cy + map_r * 0.92 * math.sin(ra)]]),
            "#7a5328",
            max(0.8, ink_w * 0.40),
            alpha=0.50,
            pressure_seed=deg + 3,
        )

    constellations = [
        [(-0.42, -0.24), (-0.28, -0.44), (-0.06, -0.36), (0.0, 0.0)],
        [(0.22, -0.34), (0.48, -0.18), (0.56, 0.06), (0.34, 0.24)],
        [(-0.48, 0.16), (-0.24, 0.34), (-0.08, 0.48), (0.14, 0.42)],
    ]
    for c_idx, chain in enumerate(constellations):
        pts = np.array([(cx + ux * map_r, cy + uy * map_r) for ux, uy in chain], dtype=np.float64)
        cel.stroke_tapered(pts, "#4c3224", max(1.0, ink_w * 0.48), alpha=0.78, pressure_seed=c_idx + 17)
        for sx, sy in pts:
            sr = max(1.8, map_r * 0.022)
            dot = np.array([(sx + sr * math.cos(a), sy + sr * math.sin(a)) for a in np.linspace(0.0, math.tau, 10, endpoint=False)])
            cel.fill(dot, "#c98b32", closed=True)
            cel.stroke_tapered(dot, ink_hex, max(0.8, ink_w * 0.35), pressure_seed=int(sx), closed=True)

    # Zenith Polaris star emblem at center
    pr = max(3.5, map_r * 0.055)
    star = []
    for k in range(8):
        a = k * (math.pi * 0.25)
        rr = pr * (1.25 if k % 2 == 0 else 0.45)
        star.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    cel.fill(np.asarray(star), "#ffd875", closed=True)
    cel.stroke_tapered(np.asarray(star), ink_hex, max(1.0, ink_w * 0.48), pressure_seed=draw_idx + 5, closed=True)


class Shot(BaseShot):
    def __init__(self) -> None:
        self._style = CEL_NOCTURNAL_WARM_COOL
        self._params: dict[str, Any] = {}
        self._sky_plate: np.ndarray | None = None
        self._arch_plate: np.ndarray | None = None
        self._timber_tex: np.ndarray | None = None
        self._brass_tex: np.ndarray | None = None
        self._dust_specs: tuple[tuple[float, float, float, float, float], ...] = ()

    def setup(self, ctx: RenderContext, params: dict[str, Any]) -> None:
        self._params = params
        st = self._style
        ow = int(round(ctx.width * 1.10))
        oh = int(round(ctx.height * 1.10))
        self._sky_plate = ctx.cache.get_or_build(
            "s04_sky_clouds", lambda: st.paint_sky_clouds(ow, oh, ctx, seed=ctx.film_seed + 101, horizon_y_norm=0.58, moon_center=(0.65, 0.24)), compact_f16=False
        )
        self._arch_plate = ctx.cache.get_or_build(
            "s04_arch_shelves", lambda: build_workshop_arch_and_shelves_rgba(ow, oh, ctx, st, arch_cx_norm=0.54, arch_cy_norm=0.28, arch_rx_norm=0.29, arch_ry_norm=0.20), compact_f16=True
        )
        tw = max(256, int(round(900 * ctx.scale)))
        th = max(256, int(round(760 * ctx.scale)))
        self._timber_tex = ctx.cache.get_or_build(
            "s04_timber_bench", lambda: st.paint_timber(tw, th, ctx, seed=ctx.film_seed + 202, plank_count=7), compact_f16=True
        )
        bw = max(256, int(round(640 * ctx.scale)))
        self._brass_tex = ctx.cache.get_or_build(
            "s04_aged_brass", lambda: st.paint_brass(bw, bw, ctx, seed=ctx.film_seed + 303), compact_f16=True
        )
        specs = []
        for i in range(44):
            rng = ctx.rng("dust", object_id=f"s04_mote_{i}")
            specs.append((float(rng.uniform(0.10, 0.90)), float(rng.uniform(0.12, 0.90)), float(rng.uniform(0.025, 0.07)), float(rng.uniform(1.8, 4.2)), float(rng.uniform(0.0, math.tau))))
        self._dust_specs = tuple(specs)

    def frame(self, local_frame: int, ctx: RenderContext) -> np.ndarray:
        assert self._sky_plate is not None and self._arch_plate is not None and self._timber_tex is not None and self._brass_tex is not None
        st = self._style
        t_cam = ctx.time_sec(local_frame)
        draw_idx = st.draw_index(local_frame, role="prop")
        t_held = ctx.time_sec(draw_idx)

        progress = ease_in_out_cubic(local_frame / max(1.0, float(ctx.shot_frames - 1)))
        t_norm_held = draw_idx / max(1.0, float(ctx.shot_frames - 1))
        p_start = float(self._params.get("petal_open_start", 0.14))
        p_end = float(self._params.get("petal_open_end", 0.85))
        iris_open = ease_in_out_cubic(min(1.0, max(0.0, (t_norm_held - p_start) / max(1e-4, p_end - p_start))))

        z0 = float(self._params.get("zoom_start", 1.0))
        z1 = float(self._params.get("zoom_end", 1.10))
        zoom = z0 + (z1 - z0) * progress

        s = ctx.scale
        w, h = ctx.width, ctx.height

        def _crop_bg(plate: np.ndarray, z_mul: float) -> np.ndarray:
            ph, pw = plate.shape[:2]
            cw = int(round(w / z_mul))
            ch = int(round(h / z_mul))
            ox = max(0, min(pw - cw, int(round((pw - cw) * 0.50))))
            oy = max(0, min(ph - ch, int(round((ph - ch) * (0.52 - 0.04 * progress)))))
            return cv2.resize(plate[oy : oy + ch, ox : ox + cw], (w, h), interpolation=cv2.INTER_LINEAR)

        bg = over_premult(_crop_bg(self._sky_plate, 1.0 + 0.02 * progress), _crop_bg(self._arch_plate, 1.0 + 0.05 * progress))
        # Grounded perspective oak workbench anchoring the astrolabe cradle plinth
        cam = Camera3D.from_fov(
            eye=(-0.10, -0.10 + 0.35 * progress, 1.32 - 0.05 * progress),
            target=(0.04, 3.00, 1.14),
            fov_vertical_deg=38.0,
            width=w,
            height=h,
            cx_norm=0.52,
            cy_norm=0.50,
        )
        bench_rgba = cam.warp_plane(
            self._timber_tex, p0=(-1.65, 0.78, 0.68), e1=(1.0, 0.0, 0.0), e2=(0.0, 1.0, 0.0),
            meters_w=3.3, meters_h=2.9, fog=(hex_to_linear(st.palette.shadow_deep), 2.8, 0.14),
        )
        bench_lit = apply_directional_and_ambient(bench_rgba[..., :3], ambient_hex=st.palette.shadow_deep, ambient_strength=0.55, key_hex=st.palette.key_cool, key_dir_xy=(0.6, -0.7), key_strength=0.75)
        bench_rgba = np.dstack([bench_lit * bench_rgba[..., 3:4], bench_rgba[..., 3:4]]).astype(f32)
        bg = over_premult(bg, bench_rgba)
        # Subtle rack-focus soften on workshop background so hero celestial map pops crisply
        frame_rgb = cv2.GaussianBlur(bg.astype(f32), (0, 0), max(1.2, 3.8 * s)).astype(f32)

        cx, cy = w * 0.52, h * 0.52
        radius_px = 345.0 * s * zoom
        ink_w = st.ink_width(ctx, 0.96)
        boil = st.boil_amp(ctx)
        rpm = float(self._params.get("base_rpm", 10.0))
        light_angle = -math.pi * 0.72

        base_y = cy + radius_px * 1.14
        pad_c = int(math.ceil(radius_px * 0.20)) + 20
        cx0 = max(0, int(math.floor(cx - radius_px * 1.12 - pad_c)))
        cy0 = max(0, int(math.floor(cy - radius_px * 1.05 - pad_c)))
        cx1 = min(w, int(math.ceil(cx + radius_px * 1.12 + pad_c)))
        cy1 = min(h, int(math.ceil(base_y + radius_px * 0.24 + pad_c)))
        cel = LocalizedCel(cx0, cy0, max(16, cx1 - cx0), max(16, cy1 - cy0), supersample=st.ink.supersample)

        # 0. Grounded outer meridian cradle arms & bronze pedestal base framing the astrolabe (continuity from Shots 2 & 3)
        for sgn, so in ((-1.0, 0), (1.0, 2)):
            draw_curved_bracket_cel(
                cel,
                [(cx + sgn * radius_px * 0.44, base_y), (cx + sgn * radius_px * 0.92, cy + radius_px * 0.66), (cx + sgn * radius_px * 1.06, cy + radius_px * 0.02)],
                thickness=max(8.0, radius_px * 0.11),
                lit_hex=st.materials.metal_lit, shadow_hex=st.materials.metal_shadow,
                ink_hex=st.ink.ink_hex, ink_width=ink_w, draw_index=draw_idx + so, boil_amp=boil,
            )
        plinth = np.array([[cx - radius_px * 0.78, base_y + radius_px * 0.20], [cx - radius_px * 0.68, base_y], [cx + radius_px * 0.68, base_y], [cx + radius_px * 0.78, base_y + radius_px * 0.20]], dtype=np.float64)
        cel.fill(plinth, st.materials.metal_shadow, closed=True)
        cel.stroke_tapered(plinth, st.ink.ink_hex, ink_w * 1.05, pressure_seed=draw_idx + 1, closed=True)
        for sgn, so in ((-1.0, 11), (1.0, 13)):
            bx, by = cx + sgn * radius_px * 1.02, cy + radius_px * 0.02
            br = max(5.0, radius_px * 0.082)
            boss = np.array([(bx + br * math.cos(a), by + br * math.sin(a)) for a in np.linspace(0.0, math.tau, 14, endpoint=False)])
            cel.fill(boss, st.materials.metal_lit if sgn < 0 else st.materials.metal_shadow, closed=True)
            cel.stroke_tapered(boss, st.ink.ink_hex, ink_w * 0.85, pressure_seed=draw_idx + so, closed=True)

        # 1. Outer toothed drive gear rim (behind recessed interior celestial map)
        draw_cel_gear(
            cel, cx, cy, outer_r=radius_px * 0.96, inner_r=radius_px * 0.65, teeth=24,
            angle_rad=coupled_angle(t_held, rpm, ratio=0.65 * (1.0 - 0.55 * progress)),
            lit_hex=st.materials.metal_lit, shadow_hex=st.materials.metal_shadow, rim_hex=st.materials.metal_rim,
            ink_hex=st.ink.ink_hex, ink_width=ink_w * 0.95, spokes=0, light_angle_rad=light_angle,
            draw_index=draw_idx, boil_amp=boil,
        )

        # 2. Recessed illuminated celestial star-chart vellum map (inside inner_r = 0.68 * radius_px)
        _draw_celestial_star_map_cel(cel, cx, cy, radius_px * 0.68, st.ink.ink_hex, ink_w, draw_idx)

        # 3. Six curved brass iris shutter leaves sliding tangentially INSIDE outer_r=0.80*R bezel track (never poking past gear teeth!)
        n_petals = 6
        piv_r = radius_px * 0.69
        cel.ctx.save()
        cel.ctx.arc(cx, cy, radius_px * 0.78, 0.0, math.tau)
        cel.ctx.clip()
        sweep_angle = 0.98 * iris_open
        for k in range(n_petals):
            base_a = k * (math.tau / n_petals) + 0.15
            px = cx + piv_r * math.cos(base_a)
            py = cy + piv_r * math.sin(base_a)
            ang_blade = base_a + math.pi * 0.76 - sweep_angle
            nx, ny = math.cos(ang_blade), math.sin(ang_blade)
            tx, ty = -ny, nx
            blade_len = radius_px * 0.68
            leaf = np.array(
                [
                    [px, py],
                    [px + nx * blade_len * 0.50 + tx * radius_px * 0.22, py + ny * blade_len * 0.50 + ty * radius_px * 0.22],
                    [px + nx * blade_len, py + ny * blade_len],
                    [px + nx * blade_len * 0.45 - tx * radius_px * 0.14, py + ny * blade_len * 0.45 - ty * radius_px * 0.14],
                ],
                dtype=np.float64,
            )
            cel.fill(leaf, st.materials.metal_lit if k % 2 == 0 else "#b58134", closed=True)
            cel.shade_clipped(
                leaf,
                np.array([[px, py], [px + nx * blade_len, py + ny * blade_len], [px + nx * blade_len - tx * radius_px * 0.24, py + ny * blade_len - ty * radius_px * 0.24]]),
                st.materials.metal_shadow,
                alpha=0.58,
            )
            cel.stroke_tapered(leaf, st.ink.ink_hex, ink_w * 0.75, pressure_seed=draw_idx + k, closed=True)
        cel.ctx.restore()

        # 4. Hollow engraved meridian shroud ring + fixed outer cradle bezel
        draw_engraved_ring_cel(
            cel, cx, cy, outer_r=radius_px * 1.03, inner_r=radius_px * 0.93,
            angle_rad=0.10,
            lit_hex=st.materials.metal_lit, shadow_hex=st.materials.metal_shadow, rim_hex=st.materials.metal_rim,
            ink_hex=st.ink.ink_hex, ink_width=ink_w * 0.90, tick_count=48, rivet_count=12,
            light_angle_rad=light_angle, draw_index=draw_idx, boil_amp=boil,
        )
        draw_engraved_ring_cel(
            cel, cx, cy, outer_r=radius_px * 0.84, inner_r=radius_px * 0.66,
            angle_rad=coupled_angle(t_held, rpm, ratio=-0.8 * (1.0 - 0.65 * progress), phase_rad=0.25),
            lit_hex=st.materials.metal_rim, shadow_hex=st.materials.metal_lit, rim_hex="#fff4cc",
            ink_hex=st.ink.ink_hex, ink_width=ink_w * 0.90, tick_count=36, rivet_count=6,
            light_angle_rad=light_angle, draw_index=draw_idx, boil_amp=boil,
        )

        # 4. Faceted golden alidade pointer gliding smoothly to align vertical zenith (-pi/2) over Polaris
        a_align = -math.pi * 0.5 - 0.95 * (1.0 - ease_in_out_cubic(min(1.0, progress / 0.88)))
        nx, ny = math.cos(a_align), math.sin(a_align)
        tx, ty = -ny, nx
        tip = np.array([cx + nx * radius_px * 0.65, cy + ny * radius_px * 0.65])
        tail = np.array([cx - nx * radius_px * 0.44, cy - ny * radius_px * 0.44])
        c_a = np.array([cx + tx * radius_px * 0.045, cy + ty * radius_px * 0.045])
        c_b = np.array([cx - tx * radius_px * 0.045, cy - ty * radius_px * 0.045])
        cel.fill(np.array([tip, c_a, tail]), "#fff4c6", closed=True)
        cel.fill(np.array([tip, tail, c_b]), st.materials.metal_lit, closed=True)
        cel.stroke_tapered(np.array([tip, c_a, tail, c_b]), st.ink.ink_hex, ink_w * 0.72, pressure_seed=draw_idx + 91, closed=True)

        mrx0, mry0, mech_roi = cel.to_roi_linear_premult()
        mh_r, mw_r = mech_roi.shape[:2]
        brass_full = cv2.resize(self._brass_tex, (w, h), interpolation=cv2.INTER_LINEAR)
        brass_mod = np.clip(0.84 + 0.30 * (brass_full / max(0.05, float(brass_full.mean()))), 0.74, 1.24)[
            mry0 : mry0 + mh_r, mrx0 : mrx0 + mw_r
        ]
        # Preserve crisp vellum parchment brightness inside revealed interior map while texturing outer brass
        yy, xx = np.mgrid[mry0 : mry0 + mh_r, mrx0 : mrx0 + mw_r].astype(f32)
        in_map = (np.hypot(xx - cx, yy - cy) < radius_px * 0.66)[..., None]
        mech_roi[..., :3] = np.where(in_map, mech_roi[..., :3], mech_roi[..., :3] * brass_mod)
        mech_roi[..., :3] = add_surface_rim_highlight(
            mech_roi[..., :3], mech_roi[..., 3], dir_xy=(0.70, -0.70), rim_hex=st.palette.key_cool,
            width_px=max(1.5, 3.2 * s), strength=0.32
        ) * mech_roi[..., 3:4]

        mech_rgba = np.zeros((h, w, 4), dtype=f32)
        mech_rgba[mry0 : mry0 + mh_r, mrx0 : mrx0 + mw_r] = mech_roi
        frame_rgb = project_contact_shadow(frame_rgb, mech_rgba[..., 3], shift_x=14.0 * s, shift_y=20.0 * s, blur_sigma=max(3.0, 10.0 * s), shadow_hex=st.palette.shadow_deep, opacity=0.68)
        frame_rgb = over_premult(frame_rgb, mech_rgba)

        # Restrained parchment amber luminescence ramping gently as the iris opens (zero neon blowout)
        map_glow = 0.42 * iris_open
        if map_glow > 0.01:
            frame_rgb = add_lantern_illumination(
                frame_rgb, cx, cy, radius_px=radius_px * 1.15,
                warm_hex="#ffd080", intensity=map_glow, core_hex="#fff4d4"
            )

        frame_rgb = render_dust_motes(frame_rgb, self._dust_specs, t_cam, s, lantern_xy=(cx, cy), lantern_radius=radius_px * 1.3, warm_hex=st.palette.accent_core, cool_hex=st.palette.key_cool)
        return st.finish(frame_rgb, local_frame, ctx)
