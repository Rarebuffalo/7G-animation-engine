"""Shot 1: Concentration (0–1.5s / 36f) — astronomer studying manuscript with breathing & blink."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from core.compositor import over_premult
from core.context import RenderContext
from core.shot import Shot as BaseShot
from renderers.python2d import ease_in_out_cubic, load_rgba_asset, load_srgb_plate
from renderers.python2d.rig import RigDrawing, RigNode, render_rig_to_frame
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
        self._fg_desk: np.ndarray | None = None
        self._torso_study: np.ndarray | None = None
        self._scarf_study: np.ndarray | None = None
        self._head_study: np.ndarray | None = None
        self._head_blink: np.ndarray | None = None
        self._dust_specs: tuple[tuple[float, float, float, float, float], ...] = ()

    def setup(self, ctx: RenderContext, params: dict[str, Any]) -> None:
        self._params = params
        pdir = assets_prepared_dir()
        self._bg_plate = ctx.cache.get_or_build(
            "s01_bg_study", lambda: load_srgb_plate(pdir / "bg_workshop_study.png", (ctx.width, ctx.height)), compact_f16=False
        )
        self._fg_desk = ctx.cache.get_or_build(
            "s01_fg_desk", lambda: load_rgba_asset(pdir / "fg_study_desk.png", (ctx.width, ctx.height)), compact_f16=True
        )
        char_sz = (max(64, int(round(920 * ctx.scale))), max(64, int(round(920 * ctx.scale))))
        self._torso_study = ctx.cache.get_or_build(
            "s01_torso_study", lambda: load_rgba_asset(pdir / "rig_torso_study.png", char_sz), compact_f16=True
        )
        self._scarf_study = ctx.cache.get_or_build(
            "s01_scarf_study", lambda: load_rgba_asset(pdir / "rig_scarf_study.png", char_sz), compact_f16=True
        )
        self._head_study = ctx.cache.get_or_build(
            "s01_head_study", lambda: load_rgba_asset(pdir / "rig_head_study.png", char_sz), compact_f16=True
        )
        self._head_blink = ctx.cache.get_or_build(
            "s01_head_blink", lambda: load_rgba_asset(pdir / "rig_head_blink.png", char_sz), compact_f16=True
        )
        self._dust_specs = make_dust_specs(ctx, count=22, tag="s01")

    def frame(self, local_frame: int, ctx: RenderContext) -> np.ndarray:
        assert self._bg_plate is not None and self._fg_desk is not None
        assert self._torso_study is not None and self._scarf_study is not None
        assert self._head_study is not None and self._head_blink is not None

        st = self._style
        t_cam = ctx.time_sec(local_frame)
        progress = ease_in_out_cubic(local_frame / max(1.0, float(ctx.shot_frames - 1)))

        zoom_start = float(self._params.get("zoom_start", 1.0))
        zoom_end = float(self._params.get("zoom_end", 1.03))
        zoom = zoom_start + (zoom_end - zoom_start) * progress

        frame_rgb, ox, oy, cw, ch = crop_zoom_plate(
            self._bg_plate, ctx.width, ctx.height, zoom, focus_u=0.44, focus_v=0.42
        )
        fg_desk, _, _, _, _ = crop_zoom_plate(
            self._fg_desk, ctx.width, ctx.height, zoom, focus_u=0.44, focus_v=0.42
        )

        # Ground character softly onto stone wall behind desk
        char_cx = (ctx.width * 0.50 - ox) * (ctx.width / cw)
        char_cy = (ctx.height * 0.45 - oy) * (ctx.height / ch)
        frame_rgb = paint_character_wall_shadow(
            frame_rgb, cx=char_cx + 18.0 * ctx.scale, cy=char_cy + 12.0 * ctx.scale,
            rx=260.0 * ctx.scale, ry=340.0 * ctx.scale, opacity=0.38,
        )

        # Exposed on threes for subtle calm breathing; eyes blink on exact frame cue
        breath_idx = st.draw_index(local_frame, role="ambient")
        t_breath = ctx.time_sec(breath_idx)
        breath = math.sin(t_breath * math.tau * 0.65)
        t_lag = ctx.time_sec(max(0, breath_idx - 3))
        scarf_lag = math.sin(t_lag * math.tau * 0.65)

        blink_start = int(self._params.get("blink_start_frame", 15))
        blink_dur = int(self._params.get("blink_duration_frames", 4))
        is_blink = blink_start <= local_frame < (blink_start + blink_dur)

        # Head nod slightly as eyes study manuscript lines
        head_nod_deg = 0.65 * math.sin(t_breath * math.tau * 0.42 + 0.5)
        sx = (ctx.width / cw) * 1.04
        sy = (ctx.height / ch) * 1.04
        root_x = (ctx.width * 0.50 - ox) * (ctx.width / cw)
        root_y = (ctx.height * 0.688 - oy) * (ctx.height / ch)

        nodes = [
            RigNode(
                name="torso",
                parent=None,
                pos_offset_px=(0.0, -2.4 * ctx.scale * breath),
                scale_xy=(1.0 + 0.004 * breath, 1.0 + 0.006 * breath),
                z_order=10,
                drawing_id="study",
                drawings={"study": RigDrawing(self._torso_study, pivot_norm=(0.50, 0.88))},
            ),
            RigNode(
                name="head",
                parent="torso",
                anchor_in_parent_norm=(0.490, 0.475),
                pos_offset_px=(0.0, 0.8 * ctx.scale * breath),
                angle_deg=head_nod_deg,
                z_order=20,
                drawing_id="blink" if is_blink else "study",
                drawings={
                    "study": RigDrawing(self._head_study, pivot_norm=(0.490, 0.475)),
                    "blink": RigDrawing(self._head_blink, pivot_norm=(0.490, 0.475)),
                },
            ),
            RigNode(
                name="scarf_tail",
                parent="torso",
                anchor_in_parent_norm=(0.615, 0.620),
                angle_deg=1.35 * scarf_lag,
                z_order=30,
                drawing_id="study",
                drawings={"study": RigDrawing(self._scarf_study, pivot_norm=(0.615, 0.620))},
            ),
        ]

        char_canvas = np.zeros((ctx.height, ctx.width, 4), dtype=np.float32)
        # Render rig onto transparent linear-premult buffer for clean atmospheric rim grading
        char_rgb_tmp = render_rig_to_frame(
            np.zeros((ctx.height, ctx.width, 3), dtype=np.float32),
            nodes,
            root_pos_px=(root_x, root_y),
            root_scale=0.5 * (sx + sy),
        )
        # Recover exact composite alpha via white-background probe or direct alpha render:
        # Even cleaner: render alpha mask once or composite directly onto frame_rgb and rim-grade!
        # Let's render onto char_canvas RGB+A cleanly using white-minus-black difference on tight rig:
        char_white = render_rig_to_frame(
            np.ones((ctx.height, ctx.width, 3), dtype=np.float32),
            nodes,
            root_pos_px=(root_x, root_y),
            root_scale=0.5 * (sx + sy),
        )
        char_alpha = np.clip(1.0 - (char_white[..., 0] - char_rgb_tmp[..., 0]), 0.0, 1.0)
        char_canvas = np.dstack([char_rgb_tmp, char_alpha]).astype(np.float32)
        char_canvas = grade_character_layer_rgba(char_canvas, scale=ctx.scale, cool_rim_strength=0.22, warm_rim_strength=0.04)

        frame_rgb = over_premult(frame_rgb, char_canvas)
        frame_rgb = over_premult(frame_rgb, fg_desk)
        candle_pulse = 0.24 + 0.03 * math.sin(t_cam * 8.4)
        frame_rgb = apply_warm_side_glow_and_dust(
            frame_rgb, ctx, st, self._dust_specs, t_cam,
            left_candle_intensity=candle_pulse, right_golden_intensity=0.0,
        )
        return st.finish(frame_rgb, local_frame, ctx)
