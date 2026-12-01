"""Minimal deterministic spatial path, surface-contact anchor, and follower attachment helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from renderers.python2d.mech import wheel_angle_from_distance


@dataclass(frozen=True)
class PathSample:
    """Evaluated world position and tangent along a 2D ground or railway path."""

    world_x: float
    world_y: float
    tangent_rad: float
    arc_s: float


class GroundPath2D:
    """Piecewise-linear arc-length parameterized ground/rail path in pixel coordinates."""

    def __init__(self, points_xy: Sequence[tuple[float, float]]) -> None:
        if len(points_xy) < 2:
            raise ValueError("GroundPath2D requires at least 2 points")
        self.points: tuple[tuple[float, float], ...] = tuple((float(x), float(y)) for x, y in points_xy)
        cum = [0.0]
        for (x0, y0), (x1, y1) in zip(self.points[:-1], self.points[1:]):
            cum.append(cum[-1] + math.hypot(x1 - x0, y1 - y0))
        if cum[-1] <= 1e-6:
            raise ValueError("GroundPath2D total length must be > 0")
        self.cum_s: tuple[float, ...] = tuple(cum)
        self.total_length: float = cum[-1]

    def sample_at_s(self, arc_s: float) -> PathSample:
        """Evaluate `(world_x, world_y, tangent_rad)` cleanly along arc distance `arc_s` (allows extrapolation)."""
        s = float(arc_s)
        if s <= 0.0 or len(self.points) == 2:
            x0, y0 = self.points[0]
            x1, y1 = self.points[1]
            dx, dy = x1 - x0, y1 - y0
            seg = max(1e-6, math.hypot(dx, dy))
            u = s / seg
            return PathSample(x0 + dx * u, y0 + dy * u, math.atan2(dy, dx), s)
        if s >= self.total_length:
            x0, y0 = self.points[-2]
            x1, y1 = self.points[-1]
            dx, dy = x1 - x0, y1 - y0
            seg = max(1e-6, math.hypot(dx, dy))
            u = (s - self.cum_s[-2]) / seg
            return PathSample(x0 + dx * u, y0 + dy * u, math.atan2(dy, dx), s)
        for i in range(len(self.points) - 1):
            s0, s1 = self.cum_s[i], self.cum_s[i + 1]
            if s0 <= s <= s1:
                x0, y0 = self.points[i]
                x1, y1 = self.points[i + 1]
                dx, dy = x1 - x0, y1 - y0
                u = (s - s0) / max(1e-6, s1 - s0)
                return PathSample(x0 + dx * u, y0 + dy * u, math.atan2(dy, dx), s)
        x0, y0 = self.points[-1]
        return PathSample(x0, y0, 0.0, s)

    def sample_at_x(self, world_x: float) -> PathSample:
        """Evaluate height and arc distance along a monotonic X ground/rail path."""
        x = float(world_x)
        if x <= self.points[0][0] or len(self.points) == 2:
            x0, y0 = self.points[0]
            x1, y1 = self.points[1]
            dx, dy = x1 - x0, y1 - y0
            u = (x - x0) / (dx if abs(dx) > 1e-6 else 1e-6)
            return PathSample(x, y0 + dy * u, math.atan2(dy, dx), math.hypot(dx, dy) * u)
        if x >= self.points[-1][0]:
            x0, y0 = self.points[-2]
            x1, y1 = self.points[-1]
            dx, dy = x1 - x0, y1 - y0
            u = (x - x0) / (dx if abs(dx) > 1e-6 else 1e-6)
            return PathSample(x, y0 + dy * u, math.atan2(dy, dx), self.cum_s[-2] + math.hypot(dx, dy) * u)
        for i in range(len(self.points) - 1):
            x0, y0 = self.points[i]
            x1, y1 = self.points[i + 1]
            if x0 <= x <= x1:
                dx, dy = x1 - x0, y1 - y0
                u = (x - x0) / max(1e-6, dx)
                return PathSample(x, y0 + dy * u, math.atan2(dy, dx), self.cum_s[i] + math.hypot(dx, dy) * u)
        return self.sample_at_s(self.total_length)


@dataclass(frozen=True)
class SurfaceContactAnchor:
    """Binds a sprite or wheel tread bottom onto a path surface height with optional flange sink."""

    local_u: float
    local_v_center: float
    visible_radius_px: float
    contact_sink_px: float = 0.0

    def contact_y_offset_from_origin(self, sprite_h: float) -> float:
        """Return vertical distance from sprite top (`y=0`) to actual visible bottom contact pixel."""
        return float(self.local_v_center) * float(sprite_h) + float(self.visible_radius_px) - float(self.contact_sink_px)


@dataclass(frozen=True)
class AttachedFollower:
    """Rigidly couples a trailing vehicle/prop behind a leader along the same GroundPath2D."""

    coupling_gap_px: float

    def follower_arc_s(self, leader_rear_arc_s: float) -> float:
        return float(leader_rear_arc_s) - float(self.coupling_gap_px)


@dataclass(frozen=True)
class GroundedVehiclePose:
    """Resolved screen-space coordinates and slip-free wheel angle bound to a GroundPath2D."""

    screen_front_x: float
    screen_rail_y: float
    world_arc_s: float
    tangent_rad: float
    wheel_angle_rad: float


def project_world_to_screen(world_x: float, world_y: float, cam_xy: tuple[float, float] = (0.0, 0.0)) -> tuple[float, float]:
    """Project 2D world coordinates onto screen coordinates for locked (`(0,0)`) or tracking cameras."""
    return (float(world_x) - float(cam_xy[0]), float(world_y) - float(cam_xy[1]))


def solve_grounded_vehicle(
    path: GroundPath2D,
    world_front_s_px: float,
    *,
    cam_x_px: float = 0.0,
    cam_y_px: float = 0.0,
    wheel_visible_radius_px: float,
    contact_sink_px: float = 0.0,
    initial_wheel_rad: float = 0.0,
) -> GroundedVehiclePose:
    """Bind vehicle front anchor to `path`, project cleanly to screen space, and derive wheel rotation."""
    sample = path.sample_at_s(world_front_s_px)
    sx, sy = project_world_to_screen(sample.world_x, sample.world_y + float(contact_sink_px), (cam_x_px, cam_y_px))
    theta = wheel_angle_from_distance(world_front_s_px, wheel_visible_radius_px, initial_rad=initial_wheel_rad)
    return GroundedVehiclePose(
        screen_front_x=sx,
        screen_rail_y=sy,
        world_arc_s=float(world_front_s_px),
        tangent_rad=sample.tangent_rad,
        wheel_angle_rad=theta,
    )
