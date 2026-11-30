"""Shot 3: Mechanical Awakening — 4s (96f) macro gear train, escapement pawl & machined brass."""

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
    HeldPoseCache,
    LocalizedCel,
    add_lantern_illumination,
    add_surface_rim_highlight,
    apply_directional_and_ambient,
    apply_disc_bokeh,
    boil_points,
    catmull_rom_spline,
    coupled_angle,
    draw_cel_gear,
    draw_curved_bracket_cel,
    draw_engraved_ring_cel,
    ease_in_out_cubic,
    project_contact_shadow,
    render_dust_motes,
)
from style_packs.cel import CEL_NOCTURNAL_WARM_COOL


def _build_macro_backdrop_rgb(w: int, h: int, ctx: RenderContext, style: Any) -> np.ndarray:
    """Paint softly defocused stone & blue moonlit arch depth behind the macro gear train."""
    stone = style.paint_stone(w, h, ctx, seed=ctx.film_seed + 311)
    lit = apply_directional_and_ambient(
        stone,
        ambient_hex=style.palette.shadow_deep,
        ambient_strength=0.28,
        key_hex=style.palette.key_cool,
        key_dir_xy=(0.7, -0.6),
        key_strength=0.45,
    )
    # Soft blue moonlight window gradient peeking across upper right
    yn, xn = np.mgrid[0:h, 0:w].astype(f32)
    xn /= max(1, w - 1)
    yn /= max(1, h - 1)
    arch_glow = np.clip(1.0 - np.hypot((xn - 0.72) * 1.1, (yn - 0.22) * 0.85) / 0.65, 0.0, 1.0) ** 2.0
    bg = lit + hex_to_linear("#3b4a82")[None, None, :] * (arch_glow[..., None] * 0.55)
    return cv2.GaussianBlur(bg.astype(f32), (0, 0), max(4.0, 18.0 * ctx.scale)).astype(f32)


class Shot(BaseShot):
    def __init__(self) -> None:
        self._style = CEL_NOCTURNAL_WARM_COOL
        self._params: dict[str, Any] = {}
        self._bg_plate: np.ndarray | None = None
        self._brass_tex: np.ndarray | None = None
        self._bg_mod: np.ndarray | None = None
        self._brass_mod: np.ndarray | None = None
        self._pose_cache = HeldPoseCache(maxsize=2)
        self._dust_specs: tuple[tuple[float, float, float, float, float], ...] = ()

    def setup(self, ctx: RenderContext, params: dict[str, Any]) -> None:
        self._params = params
        self._pose_cache.clear()
        # Bypass pose cache when camera zooms/pans every frame (0% expected reuse, saves ~48 MiB)
        self._pose_cache.enabled = (
            float(params.get("zoom_end", 1.12)) == 1.0
            and float(params.get("drift_x_px", 28.0)) == 0.0
            and float(params.get("drift_y_px", -18.0)) == 0.0
        )
        st = self._style
        bw = max(256, int(round(768 * ctx.scale)))
        self._bg_plate = ctx.cache.get_or_build(
            "s03_macro_bg", lambda: _build_macro_backdrop_rgb(ctx.width, ctx.height, ctx, st), compact_f16=False
        )
        self._brass_tex = ctx.cache.get_or_build(
            "s03_macro_brass", lambda: st.paint_brass(bw, bw, ctx, seed=ctx.film_seed + 333), compact_f16=True
        )
        brass_bg_full = cv2.resize(self._brass_tex, (ctx.width, ctx.height), interpolation=cv2.INTER_LINEAR)
        brass_mean = max(0.05, float(brass_bg_full.mean()))
        brass_norm = brass_bg_full / brass_mean
        self._bg_mod = np.clip(0.75 + 0.45 * brass_norm, 0.62, 1.30).astype(f32)
        self._brass_mod = np.clip(0.74 + 0.48 * brass_norm, 0.62, 1.35).astype(f32)
        specs = []
        for i in range(28):
            rng = ctx.rng("dust", object_id=f"s03_mote_{i}")
            specs.append((float(rng.uniform(0.08, 0.92)), float(rng.uniform(0.10, 0.92)), float(rng.uniform(0.02, 0.06)), float(rng.uniform(2.2, 5.2)), float(rng.uniform(0.0, math.tau))))
        self._dust_specs = tuple(specs)

    def frame(self, local_frame: int, ctx: RenderContext) -> np.ndarray:
        assert (
            self._bg_plate is not None
            and self._brass_tex is not None
            and self._bg_mod is not None
            and self._brass_mod is not None
        )
        st = self._style
        t_cam = ctx.time_sec(local_frame)
        draw_idx = st.draw_index(local_frame, role="prop")
        t_held = ctx.time_sec(draw_idx)

        progress = ease_in_out_cubic(local_frame / max(1.0, float(ctx.shot_frames - 1)))
        # Mechanism begins from settled stillness, clicks free via escapement ramp around t=0.12
        awaken = ease_in_out_cubic(min(1.0, max(0.0, (t_held - 0.35) / 1.4)))
        eff_t = max(0.0, t_held - 0.35) * (0.25 + 0.75 * awaken)

        s = ctx.scale
        w, h = ctx.width, ctx.height
        zoom = 1.0 + (float(self._params.get("zoom_end", 1.12)) - 1.0) * progress
        dx_cam = float(self._params.get("drift_x_px", 28.0)) * s * progress
        dy_cam = float(self._params.get("drift_y_px", -18.0)) * s * progress

        ink_w = st.ink_width(ctx, 1.05)
        boil = st.boil_amp(ctx)
        rpm = float(self._params.get("base_rpm", 14.0))
        light_angle = -math.pi * 0.78  # Warm lantern raking from bottom-left

        # Layer 1: Grounded astrolabe cradle casing localized tightly to geometry ROI
        cx_main = w * 0.64 + dx_cam
        cy_main = h * 0.59 + dy_cam
        r_main = 415.0 * s * zoom
        cx_mid = cx_main - r_main * 0.86
        cy_mid = cy_main - r_main * 0.44
        r_mid = r_main * 0.54
        cx_top = cx_mid + r_main * 0.42
        cy_top = cy_mid - r_main * 0.58
        r_top = r_main * 0.32

        px0 = 0
        py0 = max(0, int(math.floor(min(h * 0.16, cy_top - r_top * 1.65) - 24 * s)))
        px1 = w
        py1 = h
        back_key = ("s03_back", draw_idx, round(zoom, 8), round(dx_cam, 6), round(dy_cam, 6), w, h)
        bg_mod = self._bg_mod

        def _render_back_roi() -> tuple[int, int, np.ndarray]:
            plate_cel = LocalizedCel(px0, py0, max(16, px1 - px0), max(16, py1 - py0), supersample=st.ink.supersample)

            # Arched heavy dark-bronze chassis housing extending solidly across frame into cradle base
            housing_poly = np.array(
                [
                    [w * 0.04 + dx_cam * 0.5, h],
                    [w * 0.08 + dx_cam * 0.5, h * 0.36],
                    [w * 0.44 + dx_cam * 0.7, h * 0.18],
                    [w * 0.96 + dx_cam * 0.8, h * 0.24],
                    [w, h],
                ],
                dtype=np.float64,
            )
            plate_cel.fill(catmull_rom_spline(housing_poly, closed=True, samples_per_seg=4), "#211a26", closed=True)
            # Beveled bronze cradle frame arc hugging the upper mechanism housing
            outer_cradle = np.array([(cx_main + r_main * 1.24 * math.cos(a), cy_main + r_main * 1.24 * math.sin(a)) for a in np.linspace(0.0, math.tau, 56, endpoint=False)])
            plate_cel.fill(outer_cradle, "#2e242e", closed=True)
            recess_bay = np.array([(cx_main + r_main * 1.06 * math.cos(a), cy_main + r_main * 1.06 * math.sin(a)) for a in np.linspace(0.0, math.tau, 48, endpoint=False)])
            plate_cel.fill(recess_bay, "#191321", closed=True)
            for ring_r in (r_main * 1.24, r_main * 1.06, r_main * 0.74, r_main * 0.52):
                pts_r = np.array([(cx_main + ring_r * math.cos(a), cy_main + ring_r * math.sin(a)) for a in np.linspace(0.0, math.tau, 44, endpoint=False)])
                plate_cel.stroke_tapered(pts_r, "#4e3932", ink_w * 0.72, alpha=0.68, pressure_seed=int(ring_r), closed=True)

            # Riveted mounting plate bay behind intermediate 16T & 12T gears
            bay_sub = np.array(
                [
                    [cx_mid - r_mid * 1.22, cy_mid + r_mid * 0.95],
                    [cx_mid - r_mid * 1.15, cy_mid - r_mid * 0.85],
                    [cx_top - r_top * 1.25, cy_top - r_top * 1.35],
                    [cx_top + r_top * 1.25, cy_top - r_top * 1.20],
                    [cx_main + r_main * 0.3, cy_main],
                    [cx_mid, cy_main + r_mid * 1.1],
                ],
                dtype=np.float64,
            )
            plate_cel.fill(catmull_rom_spline(bay_sub, closed=True, samples_per_seg=4), "#221a28", closed=True)
            plate_cel.stroke_tapered(catmull_rom_spline(bay_sub, closed=True, samples_per_seg=4), st.ink.ink_hex, ink_w * 1.05, pressure_seed=draw_idx + 2, closed=True)
            # Stepped structural flange ribs & hexagonal bronze bolts anchoring housing to bench
            rib_a = np.array([[w * 0.14, h * 0.56], [cx_mid - r_mid * 0.9, cy_mid], [w * 0.24, h * 0.95], [w * 0.10, h * 0.96]], dtype=np.float64)
            plate_cel.fill(rib_a, "#362930", closed=True)
            plate_cel.stroke_tapered(rib_a, st.ink.ink_hex, ink_w * 0.90, pressure_seed=draw_idx + 12, closed=True)
            for bx_b, by_b in ((cx_mid - r_mid * 0.95, cy_mid - r_mid * 0.55), (cx_top - r_top * 0.95, cy_top - r_top * 0.95), (w * 0.20, h * 0.72), (w * 0.86, h * 0.30)):
                br_b = 11.0 * s * zoom
                bolt = np.array([(bx_b + br_b * math.cos(a), by_b + br_b * math.sin(a)) for a in np.linspace(0.0, math.tau, 7, endpoint=False)])
                plate_cel.fill(bolt, st.materials.metal_lit, closed=True)
                plate_cel.stroke_tapered(bolt, st.ink.ink_hex, ink_w * 0.65, pressure_seed=int(bx_b), closed=True)
            rx0, ry0, b_roi = plate_cel.to_roi_linear_premult()
            bh_p, bw_p = b_roi.shape[:2]
            b_roi[..., :3] *= bg_mod[ry0 : ry0 + bh_p, rx0 : rx0 + bw_p]
            return rx0, ry0, b_roi

        prx0, pry0, back_roi = self._pose_cache.get_or_render(back_key, _render_back_roi)
        bh_p, bw_p = back_roi.shape[:2]
        back_rgba = np.zeros((h, w, 4), dtype=f32)
        back_rgba[pry0 : pry0 + bh_p, prx0 : prx0 + bw_p] = back_roi

        # Layer 2: Intermeshing gear train bounded to tight supersampled ROI
        pad_g = int(math.ceil(24 * s * zoom)) + 20
        gx0 = max(0, int(math.floor(cx_mid - r_mid - pad_g)))
        gy0 = max(0, int(math.floor(cy_top - r_top * 1.4 - 60 * s - pad_g)))
        gx1 = min(w, int(math.ceil(cx_main + r_main * 1.06 + pad_g)))
        gy1 = min(h, int(math.ceil(cy_main + r_main * 1.06 + pad_g)))
        gear_key = ("s03_gear", draw_idx, round(zoom, 8), round(dx_cam, 6), round(dy_cam, 6), w, h)
        brass_mod = self._brass_mod

        def _render_gear_roi() -> tuple[int, int, np.ndarray]:
            gear_cel = LocalizedCel(gx0, gy0, max(16, gx1 - gx0), max(16, gy1 - gy0), supersample=st.ink.supersample)

            # Intermediate driven gear (center-left, 16T meshing cleanly against 28T main gear)
            draw_cel_gear(
                gear_cel, cx_mid, cy_mid, outer_r=r_mid, inner_r=r_mid * 0.28, teeth=16,
                angle_rad=coupled_angle(eff_t, rpm, ratio=-(28.0 / 16.0), phase_rad=0.22),
                lit_hex=st.materials.metal_lit, shadow_hex=st.materials.metal_shadow, rim_hex=st.materials.metal_rim,
                ink_hex=st.ink.ink_hex, ink_width=ink_w * 0.95, spokes=5, light_angle_rad=light_angle,
                draw_index=draw_idx, boil_amp=boil,
            )

            # Upper escapement ratchet pinion (12T) + curved rocking anchor pawl
            a_12t = coupled_angle(eff_t, rpm, ratio=28.0 / 12.0, phase_rad=0.10)
            draw_cel_gear(
                gear_cel, cx_top, cy_top, outer_r=r_top, inner_r=r_top * 0.30, teeth=12,
                angle_rad=a_12t,
                lit_hex=st.materials.metal_rim, shadow_hex=st.materials.metal_shadow, rim_hex="#fff4cc",
                ink_hex=st.ink.ink_hex, ink_width=ink_w * 0.88, spokes=4, light_angle_rad=light_angle,
                draw_index=draw_idx, boil_amp=boil,
            )

            # Escapement anchor pawl anchored on pivot boss, rocking deeply into 12T tooth pockets (on twos)
            pawl_piv_x, pawl_piv_y = cx_top - r_top * 1.24, cy_top - r_top * 0.62
            theta_contact = math.atan2(-0.78, -0.36)
            tooth_u = ((theta_contact - a_12t) / (math.tau / 12.0)) % 1.0
            # Ride out smoothly over tooth tips (u in 0.22..0.64), drop deep inside root_r=0.85*r_top pockets
            tooth_lift = max(0.0, math.sin(max(0.0, min(1.0, (tooth_u - 0.16) / 0.54)) * math.pi)) if 0.16 <= tooth_u <= 0.70 else 0.0
            contact_r = r_top * (0.81 + 0.13 * tooth_lift * awaken)
            pawl_end_x = cx_top + contact_r * math.cos(theta_contact)
            pawl_end_y = cy_top + contact_r * math.sin(theta_contact)
            draw_curved_bracket_cel(
                gear_cel,
                [(pawl_piv_x - 38 * s * zoom, pawl_piv_y - 34 * s * zoom), (pawl_piv_x, pawl_piv_y), (pawl_end_x, pawl_end_y)],
                thickness=max(7.0, 21.0 * s * zoom),
                lit_hex=st.materials.metal_rim, shadow_hex=st.materials.metal_shadow,
                ink_hex=st.ink.ink_hex, ink_width=ink_w * 0.92, draw_index=draw_idx + 9, boil_amp=boil,
            )
            piv_r = 12.5 * s * zoom
            piv_cap = np.array([(pawl_piv_x + piv_r * math.cos(a), pawl_piv_y + piv_r * math.sin(a)) for a in np.linspace(0.0, math.tau, 16, endpoint=False)])
            gear_cel.fill(piv_cap, st.materials.metal_lit, closed=True)
            gear_cel.stroke_tapered(piv_cap, st.ink.ink_hex, ink_w * 0.78, pressure_seed=draw_idx + 31, closed=True)

            # Main hero 28T astrolabe spur gear + outer graduated vernier bezel
            draw_cel_gear(
                gear_cel, cx_main, cy_main, outer_r=r_main * 0.88, inner_r=r_main * 0.24, teeth=28,
                angle_rad=coupled_angle(eff_t, rpm, ratio=1.0),
                lit_hex=st.materials.metal_lit, shadow_hex=st.materials.metal_shadow, rim_hex=st.materials.metal_rim,
                ink_hex=st.ink.ink_hex, ink_width=ink_w, spokes=6, light_angle_rad=light_angle,
                draw_index=draw_idx, boil_amp=boil,
            )
            draw_engraved_ring_cel(
                gear_cel, cx_main, cy_main, outer_r=r_main * 1.04, inner_r=r_main * 0.89,
                angle_rad=coupled_angle(eff_t, rpm, ratio=-0.4, phase_rad=0.5),
                lit_hex=st.materials.metal_rim, shadow_hex=st.materials.metal_lit, rim_hex="#fff5cf",
                ink_hex=st.ink.ink_hex, ink_width=ink_w * 0.92, tick_count=48, rivet_count=12,
                light_angle_rad=light_angle, draw_index=draw_idx, boil_amp=boil,
            )

            # Machined diagonal bridge strap bolted over center axle bosses
            draw_curved_bracket_cel(
                gear_cel,
                [(cx_mid, cy_mid), ((cx_mid + cx_main) * 0.52, (cy_mid + cy_main) * 0.48), (cx_main, cy_main)],
                thickness=max(14.0, 46.0 * s * zoom),
                lit_hex=st.materials.metal_lit, shadow_hex=st.materials.metal_shadow,
                ink_hex=st.ink.ink_hex, ink_width=ink_w * 1.05, draw_index=draw_idx + 17, boil_amp=boil,
            )
            for bx, by, br in ((cx_mid, cy_mid, 24.0 * s * zoom), (cx_main, cy_main, 38.0 * s * zoom)):
                cap = np.array([(bx + br * math.cos(a), by + br * math.sin(a)) for a in np.linspace(0.0, math.tau, 20, endpoint=False)])
                gear_cel.fill(cap, st.materials.metal_rim, closed=True)
                gear_cel.stroke_tapered(cap, st.ink.ink_hex, ink_w * 0.9, pressure_seed=int(bx), closed=True)

            rx0, ry0, g_roi = gear_cel.to_roi_linear_premult()
            gh_r, gw_r = g_roi.shape[:2]
            g_roi[..., :3] *= brass_mod[ry0 : ry0 + gh_r, rx0 : rx0 + gw_r]
            g_roi[..., :3] = add_surface_rim_highlight(
                g_roi[..., :3], g_roi[..., 3], dir_xy=(0.75, -0.65),
                rim_hex=st.palette.key_cool, width_px=max(1.5, 3.5 * s), strength=0.40
            ) * g_roi[..., 3:4]
            return rx0, ry0, g_roi

        grx0, gry0, gear_roi = self._pose_cache.get_or_render(gear_key, _render_gear_roi)
        gh_r, gw_r = gear_roi.shape[:2]
        gear_rgba = np.zeros((h, w, 4), dtype=f32)
        gear_rgba[gry0 : gry0 + gh_r, grx0 : grx0 + gw_r] = gear_roi

        # Composite backdrop -> chassis shadow & backplate -> gear train cast shadow -> gears
        frame_rgb = over_premult(self._bg_plate, back_rgba)
        frame_rgb = project_contact_shadow(frame_rgb, gear_rgba[..., 3], shift_x=12.0 * s, shift_y=16.0 * s, blur_sigma=max(2.0, 7.5 * s), shadow_hex=st.palette.shadow_deep, opacity=0.72)
        frame_rgb = over_premult(frame_rgb, gear_rgba)

        # Warm raking lantern glaze from lower-left housing edge (subtle surface light, no floating orb)
        lx, ly = -w * 0.08, h * 0.88
        flicker = 0.94 + 0.06 * math.sin(t_cam * 8.0)
        frame_rgb = add_lantern_illumination(frame_rgb, lx, ly, radius_px=max(160.0, 680.0 * s), warm_hex=st.palette.accent_warm, intensity=0.52 * flicker, core_hex=st.palette.accent_core)
        frame_rgb = render_dust_motes(frame_rgb, self._dust_specs, t_cam, s, lantern_xy=(w * 0.14, h * 0.82), lantern_radius=550.0 * s, warm_hex=st.palette.accent_core, cool_hex=st.palette.key_cool)

        # Out-of-focus foreground bronze cradle strut localized to padded bottom-left corner ROI
        fg_y0 = max(0, int(h * 0.70) - int(math.ceil(28 * s)))
        fg_w1 = min(w, int(w * 0.36) + int(math.ceil(28 * s)))
        fg_cel = LocalizedCel(0, fg_y0, max(16, fg_w1), max(16, h - fg_y0), supersample=1)
        fg_cel.fill(np.array([[0, h * 0.74], [w * 0.24, h * 0.88], [w * 0.30, h], [0, h]], dtype=np.float64), st.palette.shadow_deep, alpha=0.95, closed=True)
        frx0, fry0, fg_roi = fg_cel.to_roi_linear_premult()
        fg_full = np.zeros((h, w, 4), dtype=f32)
        fg_full[fry0 : fry0 + fg_roi.shape[0], frx0 : frx0 + fg_roi.shape[1]] = apply_disc_bokeh(
            fg_roi, st.bokeh_radius(ctx) * 1.2, chromatic_px=0.9 * s
        )
        frame_rgb = over_premult(frame_rgb, fg_full)

        return st.finish(frame_rgb, local_frame, ctx)
