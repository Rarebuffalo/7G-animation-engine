"""Shot 1: Exterior Observatory — 3s (72f) cliffside stone rotunda above moonlit clouds."""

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
    LocalizedCel,
    add_lantern_illumination,
    add_surface_rim_highlight,
    apply_directional_and_ambient,
    apply_disc_bokeh,
    catmull_rom_spline,
    ease_in_out_cubic,
    fbm_multiscale,
)
from style_packs.cel import CEL_NOCTURNAL_WARM_COOL


def _build_mountains_rgba(w: int, h: int, ctx: RenderContext, style: Any) -> np.ndarray:
    """Paint atmospheric distant alpine ridges without dark outlines (Japanese anime depth)."""
    y, x = np.mgrid[0:h, 0:w].astype(f32)
    xn = x / max(1.0, float(w))
    cel = LocalizedCel(0, 0, w, h, supersample=1)

    # Far pale indigo alpine ridge (~58%-68% height)
    ridge1 = np.zeros(w, dtype=np.float64)
    for i in range(w):
        u = i / max(1.0, float(w - 1))
        ridge1[i] = h * (0.61 - 0.06 * math.sin(u * 4.2 + 0.6) - 0.03 * math.sin(u * 11.5 + 1.4))
    poly1 = np.vstack([np.column_stack([np.arange(w), ridge1]), [[w - 1, h], [0, h]]])
    cel.fill(poly1, "#2a3460", alpha=0.88, closed=True)

    # Mid-distance slate ridge (~65%-74% height)
    ridge2 = np.zeros(w, dtype=np.float64)
    for i in range(w):
        u = i / max(1.0, float(w - 1))
        ridge2[i] = h * (0.66 - 0.05 * math.cos(u * 3.8 - 0.4) - 0.025 * math.sin(u * 14.0 + 0.3))
    poly2 = np.vstack([np.column_stack([np.arange(w), ridge2]), [[w - 1, h], [0, h]]])
    cel.fill(poly2, "#1f2547", alpha=0.94, closed=True)

    _, _, rgba = cel.to_roi_linear_premult()
    # Soft atmospheric misty fade toward lower cloud valley
    mist = np.clip((y / h - 0.56) / 0.18, 0.0, 1.0)
    c_mist = hex_to_linear("#4b5891")[None, None, :]
    rgba[..., :3] = rgba[..., :3] * (1.0 - mist[..., None] * 0.42) + (c_mist * rgba[..., 3:4]) * (mist[..., None] * 0.42)
    return rgba.astype(f32)


def _build_observatory_cliff_rgba(w: int, h: int, ctx: RenderContext, style: Any) -> np.ndarray:
    """Paint layered granite cliff crags (distinct from built stone tower), ribbed dome & organic pines."""
    s = ctx.scale
    stone_rgb = style.paint_stone(w, h, ctx, seed=ctx.film_seed + 111)
    stone_lit = apply_directional_and_ambient(
        stone_rgb,
        ambient_hex=style.palette.shadow_deep,
        ambient_strength=0.38,
        key_hex=style.palette.key_cool,
        key_dir_xy=(0.72, -0.62),
        key_strength=0.80,
    )

    y_grid, x_grid = np.mgrid[0:h, 0:w].astype(f32)
    tx, ty = w * 0.56, h * 0.54
    tw_r = w * 0.145
    th_h = h * 0.14
    dome_ry = tw_r * 1.06
    dome_top_y = ty - th_h * 0.15

    # Separate Tower Mask vs Rocky Cliff Mask so cliff uses organic granite crags, NOT brick masonry!
    tower_mask_cel = LocalizedCel(0, 0, w, h, supersample=1)
    tower_mask_cel.fill(
        np.array([[tx - tw_r, ty - th_h * 0.15], [tx + tw_r, ty - th_h * 0.15], [tx + tw_r * 1.12, ty + th_h], [tx - tw_r * 1.12, ty + th_h]], dtype=np.float64),
        "#ffffff", closed=True,
    )
    dome_pts = np.vstack(
        [
            [(tx + tw_r * 1.04 * math.cos(a), dome_top_y - dome_ry * math.sin(a)) for a in np.linspace(0.0, math.pi, 28)],
            [[tx - tw_r * 1.06, dome_top_y + 12 * s], [tx + tw_r * 1.06, dome_top_y + 12 * s]],
        ]
    )
    tower_mask_cel.fill(dome_pts, "#ffffff", closed=True)
    _, _, tower_m = tower_mask_cel.to_roi_linear_premult()
    tower_alpha = np.clip(tower_m[..., 3], 0.0, 1.0)

    # Layered faceted gouache cliff crags (planar rock facets lit from upper-right moon, zero camo tie-dye!)
    crag_det = LocalizedCel(0, 0, w, h, supersample=1)
    # Jagged natural rocky cliff silhouette (replacing straight trapezoidal line)
    jagged_cliff = np.array(
        [
            [0.0, h * 0.90],
            [w * 0.11, h * 0.83],
            [w * 0.19, h * 0.80],
            [w * 0.25, h * 0.74],
            [w * 0.33, h * 0.70],
            [w * 0.38, h * 0.65],
            [w * 0.74, h * 0.66],
            [w * 0.81, h * 0.72],
            [w * 0.90, h * 0.77],
            [w, h * 0.85],
            [w, h],
            [0.0, h],
        ],
        dtype=np.float64,
    )
    crag_det.fill(jagged_cliff, "#1b203b", closed=True)
    # Lit planar rock ledges facing upper-right moonlight
    lit_planes = [
        [(w * 0.39, h * 0.66), (w * 0.73, h * 0.66), (w * 0.84, h * 0.76), (w * 0.62, h * 0.78), (w * 0.48, h * 0.73)],
        [(w * 0.56, h * 0.76), (w * 0.88, h * 0.77), (w, h * 0.87), (w * 0.70, h * 0.89)],
        [(w * 0.24, h * 0.75), (w * 0.42, h * 0.71), (w * 0.50, h * 0.81), (w * 0.30, h * 0.85)],
        [(w * 0.42, h * 0.84), (w * 0.72, h * 0.85), (w * 0.82, h * 0.96), (w * 0.48, h * 0.96)],
        [(w * 0.08, h * 0.85), (w * 0.28, h * 0.82), (w * 0.36, h * 0.92), (w * 0.12, h * 0.95)],
    ]
    for idx_p, poly_pts in enumerate(lit_planes):
        col_f = "#3b4673" if idx_p < 2 else "#2b3357"
        crag_det.fill(np.asarray(poly_pts, dtype=np.float64), col_f, alpha=0.88, closed=True)
        # Subtle moonlit top rock ridge catchlight
        crag_det.stroke_tapered(np.asarray(poly_pts[:2], dtype=np.float64), "#7888bd", max(1.5, 3.0 * s), alpha=0.45, pressure_seed=idx_p + 5)

    # Dark fractured shadow crag faces on lower-left slopes
    shadow_planes = [
        [(w * 0.12, h * 0.84), (w * 0.26, h * 0.76), (w * 0.38, h * 0.88), (w * 0.18, h * 0.96)],
        [(w * 0.44, h * 0.74), (w * 0.58, h * 0.78), (w * 0.62, h * 0.92), (w * 0.38, h * 0.90)],
    ]
    for sp_pts in shadow_planes:
        crag_det.fill(np.asarray(sp_pts, dtype=np.float64), "#13162b", alpha=0.85, closed=True)

    _, _, cliff_premult = crag_det.to_roi_linear_premult()
    cliff_alpha = np.clip(cliff_premult[..., 3], 0.0, 1.0)
    # Soft atmospheric texture variation inside flat rock planes so brushwork breathes
    rock_tex = fbm_multiscale(h, w, (42.0 * s, 14.0 * s), seed=ctx.film_seed + 131)
    cliff_premult[..., :3] = cliff_premult[..., :3] * (0.86 + 0.26 * rock_tex[..., None])
    cliff_premult[..., :3] = add_surface_rim_highlight(
        cliff_premult[..., :3], cliff_alpha, dir_xy=(0.75, -0.60), rim_hex=style.palette.key_cool, width_px=max(1.5, 4.5 * s), strength=0.62
    ) * cliff_alpha[..., None]

    # Cylindrical shade wrap on stone tower masonry
    cyl_u = np.clip((x_grid - tx) / max(1.0, tw_r * 1.15), -1.0, 1.0)
    cyl_shade = 0.66 + 0.50 * cyl_u
    tower_col = np.clip(stone_lit * cyl_shade[..., None], 0.0, 1.2)
    tower_premult = np.dstack([tower_col * tower_alpha[..., None], tower_alpha]).astype(f32)
    tower_premult[..., :3] = add_surface_rim_highlight(
        tower_premult[..., :3], tower_alpha, dir_xy=(0.75, -0.62), rim_hex=style.palette.key_cool, width_px=max(1.5, 4.2 * s), strength=0.64
    ) * tower_alpha[..., None]

    base_premult = over_premult(cliff_premult, tower_premult)

    # Architectural dome slit, copper ribs, cornice, buttresses, and irregular organic wind-swept pines
    det = LocalizedCel(0, 0, w, h, supersample=style.ink.supersample)
    # Curved ribbed dome joints
    for frac in (-0.55, -0.18, 0.16):
        rib_pts = [(tx + tw_r * 1.02 * frac * math.cos(a), dome_top_y - dome_ry * 0.98 * math.sin(a)) for a in np.linspace(0.05, math.pi * 0.48, 12)]
        det.stroke_tapered(catmull_rom_spline(rib_pts), "#242a47", max(1.0, 2.2 * s), alpha=0.68, pressure_seed=int(frac * 100))

    slit = np.array([[tx + tw_r * 0.18, dome_top_y - dome_ry * 0.94], [tx + tw_r * 0.44, dome_top_y - dome_ry * 0.85], [tx + tw_r * 0.56, dome_top_y - dome_ry * 0.08], [tx + tw_r * 0.24, dome_top_y - dome_ry * 0.08]], dtype=np.float64)
    det.fill(slit, "#15152c", closed=True)
    det.stroke_tapered(np.array([[tx + tw_r * 0.34, dome_top_y - dome_ry * 0.42], [tx + tw_r * 0.58, dome_top_y - dome_ry * 0.78]]), style.materials.metal_lit, max(2.5, 5.5 * s), alpha=0.88, pressure_seed=17)

    cornice = np.array([[tx - tw_r * 1.12, dome_top_y - 4.0 * s], [tx + tw_r * 1.12, dome_top_y - 4.0 * s], [tx + tw_r * 1.08, dome_top_y + 12.0 * s], [tx - tw_r * 1.08, dome_top_y + 12.0 * s]], dtype=np.float64)
    det.fill(cornice, "#384166", closed=True)
    det.stroke_tapered(np.array([[tx - tw_r * 1.12, dome_top_y - 4.0 * s], [tx + tw_r * 1.12, dome_top_y - 4.0 * s]]), style.palette.key_cool, max(1.2, 2.2 * s), alpha=0.72, pressure_seed=21)

    for bx in (tx - tw_r * 0.68, tx + tw_r * 0.62):
        det.fill(np.array([[bx, dome_top_y + 12 * s], [bx + 18 * s, dome_top_y + 12 * s], [bx + 22 * s, ty + th_h], [bx - 4 * s, ty + th_h]]), "#222745", alpha=0.72, closed=True)

    # Asymmetric organic alpine cypress/pine clumps hugging the cliff slopes (natural silhouettes, not triangle icons)
    rng_p = np.random.default_rng(ctx.film_seed + 199)
    for px, py, ph in ((w * 0.14, h * 0.82, 138 * s), (w * 0.24, h * 0.74, 172 * s), (w * 0.83, h * 0.74, 132 * s)):
        lean = float(rng_p.uniform(-10.0, 12.0)) * s
        det.stroke_tapered(np.array([[px, py + 8 * s], [px + lean, py - ph * 0.90]]), "#12162b", max(2.5, 6.0 * s), taper_end=0.2, pressure_seed=int(px))
        for tier in range(5):
            frac = 0.28 + tier * 0.15
            cy_b = py - ph * frac
            cx_b = px + lean * frac + float(rng_p.uniform(-8.0, 8.0)) * s
            rx_b = ph * (0.28 - tier * 0.038)
            ry_b = ph * 0.11
            clump = [(cx_b + rx_b * math.cos(a) * (1.0 + 0.22 * math.sin(a * 3.0 + tier)), cy_b + ry_b * math.sin(a)) for a in np.linspace(0.0, math.tau, 14, endpoint=False)]
            det.fill(catmull_rom_spline(clump, closed=True, samples_per_seg=3), "#141933", alpha=0.95, closed=True)

    _, _, det_rgba = det.to_roi_linear_premult()
    return over_premult(base_premult, det_rgba).astype(f32)


def _build_fg_pine_bokeh_rgba(w: int, h: int, ctx: RenderContext, style: Any) -> np.ndarray:
    """Out-of-focus foreground cliff pine boughs framing bottom corners."""
    cel = LocalizedCel(0, 0, w, h, supersample=1)
    s = ctx.scale
    # Left overhanging pine bough silhouette
    bough_l = np.array([[0, h * 0.76], [w * 0.20, h * 0.84], [w * 0.08, h * 0.90], [w * 0.26, h * 0.98], [0, h]], dtype=np.float64)
    bough_r = np.array([[w, h * 0.84], [w * 0.84, h * 0.91], [w, h]], dtype=np.float64)
    cel.fill(bough_l, style.palette.shadow_deep, alpha=0.96, closed=True)
    cel.fill(bough_r, style.palette.shadow_deep, alpha=0.94, closed=True)
    _, _, fg_rgba = cel.to_roi_linear_premult()
    return apply_disc_bokeh(fg_rgba, style.bokeh_radius(ctx) * 1.15, chromatic_px=0.8 * s)


class Shot(BaseShot):
    def __init__(self) -> None:
        self._style = CEL_NOCTURNAL_WARM_COOL
        self._params: dict[str, Any] = {}
        self._sky_plate: np.ndarray | None = None
        self._mtn_plate: np.ndarray | None = None
        self._cliff_plate: np.ndarray | None = None
        self._fg_bokeh: np.ndarray | None = None

    def setup(self, ctx: RenderContext, params: dict[str, Any]) -> None:
        self._params = params
        st = self._style
        ow = int(round(ctx.width * 1.12))
        oh = int(round(ctx.height * 1.12))

        moon_raw = params.get("moon_center", [0.68, 0.21])
        moon_center = (float(moon_raw[0]), float(moon_raw[1]))
        horizon_y = float(params.get("horizon_y_norm", 0.66))

        self._sky_plate = ctx.cache.get_or_build(
            "s01_sky_clouds",
            lambda: st.paint_sky_clouds(ow, oh, ctx, seed=ctx.film_seed + 101, horizon_y_norm=horizon_y, moon_center=moon_center),
            extra_key={"h": horizon_y, "m": moon_center},
            compact_f16=False,
        )
        self._mtn_plate = ctx.cache.get_or_build(
            "s01_mountains",
            lambda: _build_mountains_rgba(ow, oh, ctx, st),
            compact_f16=True,
        )
        self._cliff_plate = ctx.cache.get_or_build(
            "s01_cliff_dome",
            lambda: _build_observatory_cliff_rgba(ow, oh, ctx, st),
            compact_f16=True,
        )
        self._fg_bokeh = ctx.cache.get_or_build(
            "s01_fg_pine",
            lambda: _build_fg_pine_bokeh_rgba(ctx.width, ctx.height, ctx, st),
            compact_f16=True,
        )

    def frame(self, local_frame: int, ctx: RenderContext) -> np.ndarray:
        assert self._sky_plate is not None and self._mtn_plate is not None and self._cliff_plate is not None and self._fg_bokeh is not None
        st = self._style
        progress = ease_in_out_cubic(local_frame / max(1.0, float(ctx.shot_frames - 1)))
        draw_idx = st.draw_index(local_frame, role="prop")
        t_held = ctx.time_sec(draw_idx)

        def _crop_layer(plate: np.ndarray, zoom: float, lift_frac: float) -> np.ndarray:
            ph, pw = plate.shape[:2]
            cw = int(round(ctx.width / zoom))
            ch = int(round(ctx.height / zoom))
            ox = max(0, min(pw - cw, int(round((pw - cw) * (0.50 + 0.06 * progress)))))
            oy = max(0, min(ph - ch, int(round((ph - ch) * (0.56 - lift_frac * progress)))))
            return cv2.resize(plate[oy : oy + ch, ox : ox + cw], (ctx.width, ctx.height), interpolation=cv2.INTER_LINEAR)

        z0 = float(self._params.get("zoom_start", 1.0))
        z1 = float(self._params.get("zoom_end", 1.085))
        base_zoom = z0 + (z1 - z0) * progress

        sky = _crop_layer(self._sky_plate, 1.0 + (base_zoom - 1.0) * 0.35, 0.04)
        mtn = _crop_layer(self._mtn_plate, 1.0 + (base_zoom - 1.0) * 0.65, 0.08)
        cliff = _crop_layer(self._cliff_plate, base_zoom, 0.14)

        frame_rgb = over_premult(sky, mtn)
        frame_rgb = over_premult(frame_rgb, cliff)

        # Warm glowing gothic lancet window on tower facade (ties lighting continuity to Shot 2 workshop)
        s = ctx.scale
        # Track approximate projected lancet coordinate under cliff zoom/crop
        ph, pw = self._cliff_plate.shape[:2]
        cw = int(round(ctx.width / base_zoom))
        ch = int(round(ctx.height / base_zoom))
        ox = max(0, min(pw - cw, int(round((pw - cw) * (0.50 + 0.06 * progress)))))
        oy = max(0, min(ph - ch, int(round((ph - ch) * (0.56 - 0.14 * progress)))))
        win_px = (pw * 0.555 - ox) * (ctx.width / float(cw))
        win_py = (ph * 0.595 - oy) * (ctx.height / float(ch))

        flicker = 0.90 + 0.12 * math.sin(t_held * 8.4 + 0.3 * math.cos(t_held * 14.0))
        win_cel = LocalizedCel(int(win_px - 36 * s), int(win_py - 56 * s), max(32, int(72 * s)), max(48, int(112 * s)), supersample=2)
        ww, wh = 13.0 * s * base_zoom, 34.0 * s * base_zoom
        lancet = np.array(
            [
                [win_px, win_py - wh * 0.62],
                [win_px + ww * 0.68, win_py - wh * 0.15],
                [win_px + ww * 0.68, win_py + wh * 0.45],
                [win_px - ww * 0.68, win_py + wh * 0.45],
                [win_px - ww * 0.68, win_py - wh * 0.15],
            ],
            dtype=np.float64,
        )
        win_cel.fill(lancet, st.palette.accent_core, alpha=0.92, closed=True)
        win_cel.stroke_tapered(lancet, st.ink.ink_hex, st.ink_width(ctx, 0.72), pressure_seed=15, closed=True)
        frame_rgb = win_cel.composite_onto(frame_rgb)

        # Gentle localized amber bounce on the outer lancet stone sill + subtle mist glow
        frame_rgb = add_lantern_illumination(
            frame_rgb,
            win_px,
            win_py + wh * 0.15,
            radius_px=max(24.0, 95.0 * s * base_zoom),
            warm_hex=st.palette.accent_warm,
            intensity=0.45 * flicker,
            core_hex=st.palette.accent_core,
        )

        # Foreground cliff pine bough silhouette slightly drifting out-of-phase
        fg_shift_x = -12.0 * s * progress
        M_fg = np.float32([[1.0, 0.0, fg_shift_x], [0.0, 1.0, 0.0]])
        fg_moved = cv2.warpAffine(self._fg_bokeh, M_fg, (ctx.width, ctx.height), borderMode=cv2.BORDER_CONSTANT)
        frame_rgb = over_premult(frame_rgb, fg_moved)

        return st.finish(frame_rgb, local_frame, ctx)
