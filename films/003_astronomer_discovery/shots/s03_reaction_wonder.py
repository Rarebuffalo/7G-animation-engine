"""Shot 3: Reaction & Wonder (3.5–5.0s / 36f) — close-up golden catchlights and curiosity settle."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from core.color import hex_to_linear
from core.compositor import over_premult
from core.context import RenderContext
from core.shot import Shot as BaseShot
from renderers.python2d import ease_in_out_cubic, load_rgba_asset, load_srgb_plate
from renderers.python2d.rig import warp_sprite_to_roi
from style_packs.cel import CEL_NOCTURNAL_WARM_COOL

from shots._common import (
    apply_warm_side_glow_and_dust,
    assets_prepared_dir,
    crop_zoom_plate,
    grade_character_layer_rgba,
    make_dust_specs,
    paint_character_wall_shadow,
)


class Shot(BaseShot):
    def __init__(self) -> None:
        self._style = CEL_NOCTURNAL_WARM_COOL
        self._params: dict[str, Any] = {}
        self._bg_plate: np.ndarray | None = None
        self._pose_closeup: np.ndarray | None = None
        self._dust_specs: tuple[tuple[float, float, float, float, float], ...] = ()

    def setup(self, ctx: RenderContext, params: dict[str, Any]) -> None:
        self._params = params
        pdir = assets_prepared_dir()
        self._bg_plate = ctx.cache.get_or_build(
            "s03_bg_reaction",
            lambda: load_srgb_plate(pdir / "bg_workshop_reaction.png", (ctx.width, ctx.height)),
            compact_f16=False,
        )
        cu_sz = (max(64, int(round(780 * ctx.scale))), max(64, int(round(1080 * ctx.scale))))
        self._pose_closeup = ctx.cache.get_or_build(
            "s03_pose_reaction_cu",
            lambda: load_rgba_asset(pdir / "pose_04_reaction_closeup.png", cu_sz),
            compact_f16=True,
        )
        self._dust_specs = make_dust_specs(ctx, count=26, tag="s03")

    def frame(self, local_frame: int, ctx: RenderContext) -> np.ndarray:
        assert self._bg_plate is not None and self._pose_closeup is not None
        st = self._style
        t_cam = ctx.time_sec(local_frame)
        progress = ease_in_out_cubic(local_frame / max(1.0, float(ctx.shot_frames - 1)))

        zoom_start = float(self._params.get("zoom_start", 1.0))
        zoom_end = float(self._params.get("zoom_end", 1.055))
        zoom = zoom_start + (zoom_end - zoom_start) * progress
        frame_rgb, ox, oy, cw, ch = crop_zoom_plate(
            self._bg_plate, ctx.width, ctx.height, zoom, focus_u=0.58, focus_v=0.38
        )

        # Gentle wonder lean-in & soft settle on twos
        draw_f = st.draw_index(local_frame, role="prop")
        lean_t = ease_in_out_cubic(min(1.0, draw_f / 20.0))
        breath = math.sin(ctx.time_sec(draw_f) * math.tau * 0.55)
        lean_x = (14.0 * lean_t) * ctx.scale
        lean_y = (-10.0 * math.sin(lean_t * math.pi * 0.65) + 3.0 * breath) * ctx.scale
        tilt_deg = 1.6 * lean_t + 0.5 * breath

        cam_sx = ctx.width / float(cw)
        cam_sy = ctx.height / float(ch)
        # Frame tightly enough that shoulders extend cleanly below bottom edge (no floating vignette cut!)
        char_scale = 0.5 * (cam_sx + cam_sy) * (1.46 + 0.035 * lean_t)
        cx = (ctx.width * 0.49 - ox) * cam_sx + lean_x
        cy = (ctx.height * 0.992 - oy) * cam_sy + lean_y

        frame_rgb = paint_character_wall_shadow(
            frame_rgb, cx=cx - 28.0 * ctx.scale, cy=cy - 540.0 * ctx.scale,
            rx=400.0 * ctx.scale, ry=540.0 * ctx.scale, opacity=0.38,
        )

        blank_b = np.zeros((ctx.height, ctx.width, 3), dtype=np.float32)
        white_b = np.ones((ctx.height, ctx.width, 3), dtype=np.float32)
        rgb_b = warp_sprite_to_roi(
            blank_b, self._pose_closeup, center_xy=(cx, cy), pivot_norm=(0.50, 0.92),
            scale_xy=(char_scale, char_scale), angle_deg=tilt_deg,
        )
        rgb_w = warp_sprite_to_roi(
            white_b, self._pose_closeup, center_xy=(cx, cy), pivot_norm=(0.50, 0.92),
            scale_xy=(char_scale, char_scale), angle_deg=tilt_deg,
        )
        char_alpha = np.clip(1.0 - (rgb_w[..., 0] - rgb_b[..., 0]), 0.0, 1.0)
        char_rgba = np.dstack([rgb_b, char_alpha]).astype(np.float32)

        glow_pulse = 0.88 + 0.14 * math.sin(t_cam * 5.2 + 0.4)
        char_rgba = grade_character_layer_rgba(
            char_rgba,
            scale=ctx.scale,
            cool_rim_strength=0.14,
            warm_rim_strength=0.36 * glow_pulse,
            warm_wash_strength=0.45 * glow_pulse,
        )

        frame_rgb = over_premult(frame_rgb, char_rgba)

        # Warm golden eye-reflection bloom centered on the bright catchlights of both eyes
        if local_frame >= 8:
            catch_gain = 0.42 * glow_pulse * min(1.0, (local_frame - 8) / 8.0)
            c_gold = hex_to_linear("#ffeaad")
            for ex_norm, ey_norm in ((0.495, 0.378), (0.648, 0.365)):
                ex = int(round((ctx.width * ex_norm - ox) * cam_sx + lean_x))
                ey = int(round((ctx.height * ey_norm - oy) * cam_sy + lean_y))
                r = max(2, int(round(5.0 * ctx.scale)))
                y0, y1 = max(0, ey - r), min(ctx.height, ey + r + 1)
                x0, x1 = max(0, ex - r), min(ctx.width, ex + r + 1)
                if y1 > y0 and x1 > x0:
                    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
                    d = np.hypot(xx - ex, yy - ey) / float(r)
                    spot = np.clip(1.0 - d, 0.0, 1.0) ** 2.2
                    frame_rgb[y0:y1, x0:x1] = np.clip(
                        frame_rgb[y0:y1, x0:x1] + c_gold[None, None, :] * (spot[..., None] * catch_gain * 0.22),
                        0.0,
                        1.0,
                    )

        frame_rgb = apply_warm_side_glow_and_dust(
            frame_rgb, ctx, st, self._dust_specs, t_cam,
            left_candle_intensity=0.0,
            right_golden_intensity=0.68 * glow_pulse,
        )
        return st.finish(frame_rgb, local_frame, ctx)
