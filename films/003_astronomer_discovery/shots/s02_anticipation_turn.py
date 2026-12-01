"""Shot 2: Anticipation & Turn (1.5–3.5s / 48f) — Xsheet pose-to-pose + FK secondary motion."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from core.compositor import over_premult
from core.context import RenderContext
from core.shot import Shot as BaseShot
from renderers.python2d import ease_in_out_cubic, load_rgba_asset, load_srgb_plate
from renderers.python2d.rig import (
    RigDrawing,
    RigNode,
    exposure_schedule_from_xsheet,
    render_rig_to_frame,
    select_pose_by_frame,
    warp_sprite_to_roi,
)
from style_packs.cel import CEL_NOCTURNAL_WARM_COOL

from shots._common import (
    apply_warm_side_glow_and_dust,
    assets_prepared_dir,
    crop_zoom_plate,
    grade_character_layer_rgba,
    make_dust_specs,
    paint_character_wall_shadow,
)

_DEFAULT_SCHEDULE: tuple[tuple[int, str], ...] = (
    (0, "study"),
    (5, "anticipation"),
    (10, "alert_up"),
    (16, "turn_front"),
    (21, "turn_mid"),
    (26, "turn_wonder"),
)
_LEGACY_V025_SCHEDULE: tuple[tuple[int, str], ...] = (
    (0, "study"),
    (6, "anticipation"),
    (16, "turn_mid"),
    (24, "turn_wonder"),
)


def _load_s02_xsheet_schedule() -> tuple[tuple[int, str], ...]:
    ss_path = Path(__file__).resolve().parent.parent / "docs" / "shot_sheet.json"
    if not ss_path.exists():
        return _DEFAULT_SCHEDULE
    try:
        data = json.loads(ss_path.read_text(encoding="utf-8"))
        for row in data.get("shots", []):
            if row.get("id") == "s02_anticipation_turn" and row.get("exposure_sheet"):
                return exposure_schedule_from_xsheet(row["exposure_sheet"], key="drawing")
    except (OSError, ValueError, json.JSONDecodeError):
        pass
    return _DEFAULT_SCHEDULE


class Shot(BaseShot):
    def __init__(self) -> None:
        self._style = CEL_NOCTURNAL_WARM_COOL
        self._params: dict[str, Any] = {}
        self._bg_plate: np.ndarray | None = None
        self._fg_desk: np.ndarray | None = None
        self._poses: dict[str, np.ndarray] = {}
        self._rig_parts: dict[str, np.ndarray] = {}
        self._schedule: tuple[tuple[int, str], ...] = _DEFAULT_SCHEDULE
        self._dust_specs: tuple[tuple[float, float, float, float, float], ...] = ()

    def setup(self, ctx: RenderContext, params: dict[str, Any]) -> None:
        self._params = params
        pdir = assets_prepared_dir()
        self._bg_plate = ctx.cache.get_or_build(
            "s02_bg_study", lambda: load_srgb_plate(pdir / "bg_workshop_study.png", (ctx.width, ctx.height)), compact_f16=False
        )
        self._fg_desk = ctx.cache.get_or_build(
            "s02_fg_desk", lambda: load_rgba_asset(pdir / "fg_study_desk.png", (ctx.width, ctx.height)), compact_f16=True
        )
        sz_920 = (max(64, int(round(920 * ctx.scale))), max(64, int(round(920 * ctx.scale))))
        sz_mid = (max(64, int(round(580 * ctx.scale))), max(64, int(round(920 * ctx.scale))))

        self._poses = {
            "study": ctx.cache.get_or_build("s02_pose_study", lambda: load_rgba_asset(pdir / "pose_01_study.png", sz_920), compact_f16=True),
            "anticipation": ctx.cache.get_or_build("s02_pose_ant", lambda: load_rgba_asset(pdir / "pose_01_anticipation.png", sz_920), compact_f16=True),
            "alert_up": ctx.cache.get_or_build("s02_pose_alert_up", lambda: load_rgba_asset(pdir / "pose_01b_alert_up.png", sz_920), compact_f16=True),
            "turn_front": ctx.cache.get_or_build("s02_pose_turn_front", lambda: load_rgba_asset(pdir / "pose_02a_turn_front.png", sz_920), compact_f16=True),
            "turn_mid": ctx.cache.get_or_build("s02_pose_mid", lambda: load_rgba_asset(pdir / "pose_02_turn_mid.png", sz_mid), compact_f16=True),
            "turn_wonder": ctx.cache.get_or_build("s02_pose_wonder", lambda: load_rgba_asset(pdir / "pose_03_turn_wonder.png", sz_920), compact_f16=True),
        }
        self._rig_parts = {
            "torso_study": ctx.cache.get_or_build("s02_rig_ts", lambda: load_rgba_asset(pdir / "rig_torso_study.png", sz_920), compact_f16=True),
            "scarf_study": ctx.cache.get_or_build("s02_rig_ss", lambda: load_rgba_asset(pdir / "rig_scarf_study.png", sz_920), compact_f16=True),
            "head_study": ctx.cache.get_or_build("s02_rig_hs", lambda: load_rgba_asset(pdir / "rig_head_study.png", sz_920), compact_f16=True),
            "head_ant": ctx.cache.get_or_build("s02_rig_ha", lambda: load_rgba_asset(pdir / "rig_head_anticipation.png", sz_920), compact_f16=True),
            "head_alert_up": ctx.cache.get_or_build("s02_rig_hau", lambda: load_rgba_asset(pdir / "rig_head_alert_up.png", sz_920), compact_f16=True),
            "torso_turn": ctx.cache.get_or_build("s02_rig_tt", lambda: load_rgba_asset(pdir / "rig_torso_turn.png", sz_920), compact_f16=True),
            "scarf_turn": ctx.cache.get_or_build("s02_rig_st", lambda: load_rgba_asset(pdir / "rig_scarf_turn.png", sz_920), compact_f16=True),
            "head_wonder": ctx.cache.get_or_build("s02_rig_hw", lambda: load_rgba_asset(pdir / "rig_head_wonder.png", sz_920), compact_f16=True),
        }
        self._schedule = _LEGACY_V025_SCHEDULE if params.get("legacy_v025_schedule") else _load_s02_xsheet_schedule()
        self._dust_specs = make_dust_specs(ctx, count=28, tag="s02")

    def frame(self, local_frame: int, ctx: RenderContext) -> np.ndarray:
        assert self._bg_plate is not None and self._fg_desk is not None
        st = self._style
        t_cam = ctx.time_sec(local_frame)
        progress = ease_in_out_cubic(local_frame / max(1.0, float(ctx.shot_frames - 1)))

        # Restrained camera push so character acting carries the shot
        zoom_start = float(self._params.get("zoom_start", 1.0))
        zoom_end = float(self._params.get("zoom_end", 1.04))
        zoom = zoom_start + (zoom_end - zoom_start) * progress
        focus_u = 0.45 + 0.11 * progress
        focus_v = 0.42 - 0.03 * progress

        frame_rgb, ox, oy, cw, ch = crop_zoom_plate(
            self._bg_plate, ctx.width, ctx.height, zoom, focus_u=focus_u, focus_v=focus_v
        )
        fg_desk, _, _, _, _ = crop_zoom_plate(
            self._fg_desk, ctx.width, ctx.height, zoom, focus_u=focus_u, focus_v=focus_v
        )

        # Warm golden glow rising from off-screen right starting around f8
        glow_start = float(self._params.get("golden_glow_start_frame", 8))
        glow_t = ease_in_out_cubic(np.clip((local_frame - glow_start) / 28.0, 0.0, 1.0))
        glow_flicker = 0.94 + 0.08 * math.sin(t_cam * 6.5)
        right_glow = float(glow_t * 0.62 * glow_flicker)

        # Exposure timing: hold on twos, except the 12-frame turn breakdown (f14..f26) on ones for clean arcs
        if 14 <= local_frame <= 26:
            draw_f = local_frame
        else:
            draw_f = st.draw_index(local_frame, role="prop")

        legacy_mode = bool(self._params.get("legacy_v025_schedule", False))
        # Motion arc: f0-4 calm -> f5-15 eye-lead & down-left recoil -> f16-25 curved turn arc -> f26-47 settle
        if draw_f < 5:
            dx_px, dy_px, torso_deg = 0.0, 0.0, 0.0
        elif draw_f < 16:
            u = ease_in_out_cubic((draw_f - 5) / 10.0)
            dx_px = -7.5 * ctx.scale * math.sin(u * math.pi * 0.85)
            dy_px = 9.5 * ctx.scale * math.sin(u * math.pi * 0.85)
            torso_deg = -1.9 * math.sin(u * math.pi * 0.85)
        elif draw_f < 26:
            u = ease_in_out_cubic((draw_f - 16) / 9.0)
            dx_px = (-5.5 + 16.5 * u) * ctx.scale
            dy_px = (-6.5 * math.sin(u * math.pi)) * ctx.scale
            torso_deg = -1.2 + 3.4 * u
        else:
            u = ease_in_out_cubic(min(1.0, (draw_f - 26) / 14.0))
            overshoot = math.sin(u * math.pi) * (1.0 - u)
            dx_px = (11.0 - 3.5 * u) * ctx.scale
            dy_px = (-2.6 * overshoot + 1.6 * math.sin(t_cam * 2.4)) * ctx.scale
            torso_deg = 1.8 * (1.0 - u) + 1.2 * overshoot

        pose_id = select_pose_by_frame(draw_f, self._schedule)
        technique = str(self._params.get("technique", "hybrid_rig_sub"))

        cam_sx = ctx.width / float(cw)
        cam_sy = ctx.height / float(ch)
        root_scale = 0.5 * (cam_sx + cam_sy) * 1.04
        root_x = (ctx.width * 0.50 - ox) * cam_sx + dx_px
        root_y = (ctx.height * 0.688 - oy) * cam_sy + dy_px

        frame_rgb = paint_character_wall_shadow(
            frame_rgb, cx=root_x + 14.0 * ctx.scale, cy=root_y - 240.0 * ctx.scale,
            rx=260.0 * ctx.scale, ry=340.0 * ctx.scale, opacity=0.38,
        )

        blank_b = np.zeros((ctx.height, ctx.width, 3), dtype=np.float32)
        white_b = np.ones((ctx.height, ctx.width, 3), dtype=np.float32)

        def _pose_scale_and_pivot(pid: str) -> tuple[float, tuple[float, float], float]:
            if pid == "turn_front":
                return (0.91, (0.490, 0.895), -2.0 * ctx.scale)
            if pid == "turn_mid":
                if legacy_mode:
                    return (0.86, (0.50, 0.90), 18.0 * ctx.scale)
                return (0.91, (0.564, 0.895), 26.0 * ctx.scale)
            if pid == "alert_up":
                return (0.985, (0.50, 0.90), 0.0)
            return (1.0, (0.50, 0.90), 0.0)

        if technique == "pose_sub":
            sprite = self._poses[pose_id]
            s_mul, piv, y_off = _pose_scale_and_pivot(pose_id)
            rgb_b = warp_sprite_to_roi(
                blank_b, sprite, center_xy=(root_x, root_y + y_off), pivot_norm=piv,
                scale_xy=(root_scale * s_mul, root_scale * s_mul), angle_deg=torso_deg,
            )
            rgb_w = warp_sprite_to_roi(
                white_b, sprite, center_xy=(root_x, root_y + y_off), pivot_norm=piv,
                scale_xy=(root_scale * s_mul, root_scale * s_mul), angle_deg=torso_deg,
            )
        else:
            scarf_lag_deg = -3.8 * math.sin(np.clip((draw_f - 15) / 14.0, 0.0, 1.0) * math.pi) if draw_f >= 15 else 0.9 * math.sin(draw_f * 0.22)
            head_lead_deg = 2.2 * math.sin(np.clip((draw_f - 14) / 12.0, 0.0, 1.0) * math.pi)

            if pose_id in ("turn_front", "turn_mid"):
                sprite = self._poses[pose_id]
                s_mul, piv, y_off = _pose_scale_and_pivot(pose_id)
                rgb_b = warp_sprite_to_roi(
                    blank_b, sprite, center_xy=(root_x, root_y + y_off), pivot_norm=piv,
                    scale_xy=(root_scale * s_mul, root_scale * s_mul), angle_deg=torso_deg + head_lead_deg * 0.45,
                )
                rgb_w = warp_sprite_to_roi(
                    white_b, sprite, center_xy=(root_x, root_y + y_off), pivot_norm=piv,
                    scale_xy=(root_scale * s_mul, root_scale * s_mul), angle_deg=torso_deg + head_lead_deg * 0.45,
                )
            else:
                if pose_id in ("study", "anticipation", "alert_up"):
                    torso_drw = RigDrawing(self._rig_parts["torso_study"], pivot_norm=(0.50, 0.88))
                    scarf_drw = RigDrawing(self._rig_parts["scarf_study"], pivot_norm=(0.615, 0.620))
                    neck_anchor = (0.490, 0.475)
                    scarf_anchor = (0.615, 0.620)
                    head_drw_id = pose_id
                else:
                    torso_drw = RigDrawing(self._rig_parts["torso_turn"], pivot_norm=(0.50, 0.88))
                    scarf_drw = RigDrawing(self._rig_parts["scarf_turn"], pivot_norm=(0.628, 0.610))
                    neck_anchor = (0.515, 0.475)
                    scarf_anchor = (0.628, 0.610)
                    head_drw_id = "turn_wonder"

                head_map = {
                    "study": RigDrawing(self._rig_parts["head_study"], pivot_norm=(0.490, 0.475)),
                    "anticipation": RigDrawing(self._rig_parts["head_ant"], pivot_norm=(0.490, 0.475)),
                    "alert_up": RigDrawing(self._rig_parts["head_alert_up"], pivot_norm=(0.490, 0.475)),
                    "turn_wonder": RigDrawing(self._rig_parts["head_wonder"], pivot_norm=(0.515, 0.475)),
                }

                nodes = [
                    RigNode(
                        name="torso",
                        parent=None,
                        angle_deg=torso_deg,
                        z_order=10,
                        drawing_id="active",
                        drawings={"active": torso_drw},
                    ),
                    RigNode(
                        name="head",
                        parent="torso",
                        anchor_in_parent_norm=neck_anchor,
                        angle_deg=head_lead_deg,
                        z_order=20,
                        drawing_id=head_drw_id,
                        drawings=head_map,
                    ),
                    RigNode(
                        name="scarf_tail",
                        parent="torso",
                        anchor_in_parent_norm=scarf_anchor,
                        angle_deg=scarf_lag_deg,
                        z_order=30,
                        drawing_id="active",
                        drawings={"active": scarf_drw},
                    ),
                ]
                rgb_b = render_rig_to_frame(blank_b, nodes, root_pos_px=(root_x, root_y - 12.0 * ctx.scale), root_scale=root_scale)
                rgb_w = render_rig_to_frame(white_b, nodes, root_pos_px=(root_x, root_y - 12.0 * ctx.scale), root_scale=root_scale)

        char_alpha = np.clip(1.0 - (rgb_w[..., 0] - rgb_b[..., 0]), 0.0, 1.0)
        char_rgba = np.dstack([rgb_b, char_alpha]).astype(np.float32)
        char_rgba = grade_character_layer_rgba(
            char_rgba,
            scale=ctx.scale,
            cool_rim_strength=0.20,
            warm_rim_strength=float(glow_t * 0.44),
            warm_wash_strength=float(glow_t * 0.42),
        )

        frame_rgb = over_premult(frame_rgb, char_rgba)
        frame_rgb = over_premult(frame_rgb, fg_desk)
        frame_rgb = apply_warm_side_glow_and_dust(
            frame_rgb, ctx, st, self._dust_specs, t_cam,
            left_candle_intensity=0.20 * (1.0 - 0.35 * glow_t),
            right_golden_intensity=right_glow,
        )
        return st.finish(frame_rgb, local_frame, ctx)
