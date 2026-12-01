"""Lightweight 2D cut-out FK hierarchy, drawing substitution, and bounded ROI compositing."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import cv2
import numpy as np

from core.compositor import over_premult_roi


@dataclass(frozen=True)
class RigDrawing:
    """One prepared linear-premultiplied RGBA sprite variant with embedded pivot."""

    rgba: np.ndarray  # (H, W, 4) float32 linear premultiplied
    pivot_norm: tuple[float, float] = (0.5, 0.5)
    z_bias: int = 0


@dataclass
class RigNode:
    """Single node in a lightweight 2D parent-child FK hierarchy."""

    name: str
    parent: str | None = None
    pivot_norm: tuple[float, float] = (0.5, 0.5)
    anchor_in_parent_norm: tuple[float, float] = (0.5, 0.5)
    pos_offset_px: tuple[float, float] = (0.0, 0.0)
    angle_deg: float = 0.0
    scale_xy: tuple[float, float] = (1.0, 1.0)
    z_order: int = 0
    drawing_id: str | None = None
    drawings: dict[str, RigDrawing] = field(default_factory=dict)
    visible: bool = True


def _affine_2d(tx: float, ty: float, angle_deg: float, sx: float, sy: float) -> np.ndarray:
    """Build 3x3 homogeneous 2D affine matrix (T * R * S)."""
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array(
        [
            [c * sx, -s * sy, tx],
            [s * sx, c * sy, ty],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def evaluate_rig_transforms(
    nodes: Sequence[RigNode],
    root_pos_px: tuple[float, float] = (0.0, 0.0),
    root_scale: float = 1.0,
) -> dict[str, np.ndarray]:
    """Evaluate 3x3 world affine transforms in topological parent->child order."""
    by_name: dict[str, RigNode] = {n.name: n for n in nodes}
    world: dict[str, np.ndarray] = {}

    def _resolve_drawing(node: RigNode) -> RigDrawing | None:
        if node.drawing_id is None:
            return None
        return node.drawings.get(node.drawing_id)

    def _eval(name: str) -> np.ndarray:
        if name in world:
            return world[name]
        node = by_name[name]
        drw = _resolve_drawing(node)
        if node.parent is None:
            M_parent = _affine_2d(root_pos_px[0], root_pos_px[1], 0.0, root_scale, root_scale)
            ax, ay = 0.0, 0.0
        else:
            p_node = by_name[node.parent]
            M_parent = _eval(node.parent)
            p_drw = _resolve_drawing(p_node)
            if p_drw is not None:
                ph, pw = p_drw.rgba.shape[:2]
                p_piv = p_drw.pivot_norm
                ax = (node.anchor_in_parent_norm[0] - p_piv[0]) * pw
                ay = (node.anchor_in_parent_norm[1] - p_piv[1]) * ph
            else:
                ax, ay = 0.0, 0.0

        M_local = _affine_2d(
            ax + node.pos_offset_px[0],
            ay + node.pos_offset_px[1],
            node.angle_deg,
            node.scale_xy[0],
            node.scale_xy[1],
        )
        M_world = M_parent @ M_local
        # Guard against unused drawing pivot check
        _ = drw
        world[name] = M_world
        return M_world

    for node in nodes:
        _eval(node.name)
    return world


def render_rig_to_frame(
    canvas_rgb: np.ndarray,
    nodes: Sequence[RigNode],
    *,
    root_pos_px: tuple[float, float] = (0.0, 0.0),
    root_scale: float = 1.0,
) -> np.ndarray:
    """Composite visible FK RigNodes back-to-front using bounded ROI warps."""
    h, w = canvas_rgb.shape[:2]
    world_mats = evaluate_rig_transforms(nodes, root_pos_px=root_pos_px, root_scale=root_scale)

    ordered: list[tuple[int, int, RigNode, RigDrawing]] = []
    for idx, node in enumerate(nodes):
        if not node.visible or node.drawing_id is None:
            continue
        drw = node.drawings.get(node.drawing_id)
        if drw is None:
            continue
        ordered.append((node.z_order + drw.z_bias, idx, node, drw))
    ordered.sort(key=lambda item: (item[0], item[1]))

    out = canvas_rgb
    for _, _, node, drw in ordered:
        sh, sw = drw.rgba.shape[:2]
        px = drw.pivot_norm[0] * sw
        py = drw.pivot_norm[1] * sh
        # Shift source sprite so its embedded pivot sits at local (0, 0)
        M_pivot = np.array([[1.0, 0.0, -px], [0.0, 1.0, -py], [0.0, 0.0, 1.0]], dtype=np.float64)
        M_full = world_mats[node.name] @ M_pivot

        corners = np.array([[0.0, 0.0, 1.0], [sw, 0.0, 1.0], [sw, sh, 1.0], [0.0, sh, 1.0]], dtype=np.float64).T
        dst_pts = (M_full @ corners)[:2, :]
        x0 = max(0, int(math.floor(dst_pts[0].min())) - 2)
        y0 = max(0, int(math.floor(dst_pts[1].min())) - 2)
        x1 = min(w, int(math.ceil(dst_pts[0].max())) + 2)
        y1 = min(h, int(math.ceil(dst_pts[1].max())) + 2)
        if x1 <= x0 or y1 <= y0:
            continue

        rw, rh = x1 - x0, y1 - y0
        M_roi = M_full[:2, :].copy()
        M_roi[0, 2] -= float(x0)
        M_roi[1, 2] -= float(y0)
        warped = cv2.warpAffine(
            drw.rgba,
            M_roi.astype(np.float32),
            (rw, rh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0.0, 0.0, 0.0, 0.0),
        )
        out = over_premult_roi(out, warped, x0, y0)
    return out


def select_pose_by_frame(local_frame: int, schedule: Sequence[tuple[int, str]]) -> str:
    """Return active drawing/pose ID from an ascending `(start_frame, pose_id)` exposure table."""
    if not schedule:
        raise ValueError("Pose schedule cannot be empty")
    chosen = schedule[0][1]
    for start_f, pose_id in schedule:
        if local_frame >= start_f:
            chosen = pose_id
        else:
            break
    return chosen


def exposure_schedule_from_xsheet(
    xsheet_rows: Sequence[Mapping[str, object]],
    *,
    key: str = "drawing",
) -> tuple[tuple[int, str], ...]:
    """Convert declarative Xsheet rows (`{frames: [start, end], drawing: id}`) into a sorted pose schedule."""
    pairs: list[tuple[int, str]] = []
    for row in xsheet_rows:
        span = row.get("frames")
        val = row.get(key)
        if not isinstance(span, (list, tuple)) or len(span) < 1 or not isinstance(val, str):
            raise ValueError(f"Invalid Xsheet row {row!r}; expected 'frames' and {key!r}")
        pairs.append((int(span[0]), val))
    pairs.sort(key=lambda item: item[0])
    return tuple(pairs)


def warp_sprite_to_roi(
    canvas_rgb: np.ndarray,
    sprite_rgba: np.ndarray,
    *,
    center_xy: tuple[float, float],
    pivot_norm: tuple[float, float] = (0.5, 0.5),
    scale_xy: tuple[float, float] = (1.0, 1.0),
    angle_deg: float = 0.0,
) -> np.ndarray:
    """Composite a single linear-premultiplied RGBA pose sprite into a bounded ROI."""
    node = RigNode(
        name="pose",
        drawing_id="active",
        pos_offset_px=center_xy,
        angle_deg=angle_deg,
        scale_xy=scale_xy,
        drawings={"active": RigDrawing(rgba=sprite_rgba, pivot_norm=pivot_norm)},
    )
    return render_rig_to_frame(canvas_rgb, [node])
