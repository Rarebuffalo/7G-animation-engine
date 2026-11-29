"""Minimal V0.1 resolution-independent 2D primitives for mechanical and particle layers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import cairo
import numpy as np

from core.color import f32, hex_to_linear, hex_to_srgb
from core.context import RenderContext


@dataclass(frozen=True)
class ParticleSpec:
    x_norm: float
    y_norm: float
    speed_norm: float
    radius_px_base: float
    alpha: float
    phase: float


def sample_particle_specs(ctx: RenderContext, count: int, namespace: str = "particles") -> tuple[ParticleSpec, ...]:
    """Generate persistent particle identities using stateless SHA-256 object streams."""
    specs: list[ParticleSpec] = []
    for i in range(count):
        rng = ctx.rng(namespace, object_id=f"p_{i}")
        specs.append(
            ParticleSpec(
                x_norm=float(rng.uniform(0.05, 0.95)),
                y_norm=float(rng.uniform(0.0, 1.0)),
                speed_norm=float(rng.uniform(0.12, 0.34)),
                radius_px_base=float(rng.uniform(2.5, 6.5)),
                alpha=float(rng.uniform(0.35, 0.9)),
                phase=float(rng.uniform(0.0, math.tau)),
            )
        )
    return tuple(specs)


def build_gradient_grid_plate(
    width: int,
    height: int,
    scale: float,
    *,
    top_hex: str,
    bottom_hex: str,
    glow_hex: str,
    grid_hex: str,
    glow_center: tuple[float, float] = (0.5, 0.45),
) -> np.ndarray:
    """Build a linear-RGB float32 static background plate with radial glow and calibration grid."""
    y_norm = np.linspace(0.0, 1.0, height, dtype=f32)[:, None, None]
    x_norm = np.linspace(0.0, 1.0, width, dtype=f32)[None, :, None]

    c_top = hex_to_linear(top_hex)[None, None, :]
    c_bot = hex_to_linear(bottom_hex)[None, None, :]
    c_glow = hex_to_linear(glow_hex)[None, None, :]
    c_grid = hex_to_linear(grid_hex)

    base = c_top * (1.0 - y_norm) + c_bot * y_norm

    gx, gy = glow_center
    aspect = height / float(width)
    dx = x_norm - gx
    dy = (y_norm - gy) * aspect
    dist = np.sqrt(dx * dx + dy * dy)
    radial = np.clip(1.0 - dist / 0.85, 0.0, 1.0) ** 2.2
    base = base + c_glow * (radial * 0.42)

    # Resolution-scaled technical drafting grid
    step = max(8, int(round(90.0 * scale)))
    yy = np.arange(height, dtype=np.int32)[:, None]
    xx = np.arange(width, dtype=np.int32)[None, :]
    grid_mask = ((xx % step) == 0) | ((yy % step) == 0)
    base[grid_mask] = base[grid_mask] * 0.86 + c_grid * 0.14

    return np.clip(base, 0.0, 1.0).astype(f32)


def draw_mechanical_gear(
    ctx: cairo.Context,
    cx: float,
    cy: float,
    outer_r: float,
    inner_r: float,
    teeth: int,
    angle_rad: float,
    *,
    fill_hex: str,
    rim_hex: str,
    stroke_hex: str,
    line_w: float,
    spokes: int = 6,
) -> None:
    """Draw a crisp involute-style mechanical gear with spokes centered at (cx, cy)."""
    ctx.save()
    ctx.translate(cx, cy)
    ctx.rotate(angle_rad)

    root_r = outer_r * 0.86
    step = math.tau / float(teeth)

    # Outer gear silhouette
    for i in range(teeth):
        a0 = i * step
        a1 = a0 + step * 0.18
        a2 = a0 + step * 0.32
        a3 = a0 + step * 0.56
        a4 = a0 + step * 0.70
        pts = [
            (root_r * math.cos(a0), root_r * math.sin(a0)),
            (root_r * math.cos(a1), root_r * math.sin(a1)),
            (outer_r * math.cos(a2), outer_r * math.sin(a2)),
            (outer_r * math.cos(a3), outer_r * math.sin(a3)),
            (root_r * math.cos(a4), root_r * math.sin(a4)),
        ]
        if i == 0:
            ctx.move_to(*pts[0])
        else:
            ctx.line_to(*pts[0])
        for px, py in pts[1:]:
            ctx.line_to(px, py)
    ctx.close_path()

    # Subtractive spoke windows via EVEN_ODD fill rule
    ctx.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
    ring_outer = root_r * 0.78
    ring_inner = inner_r * 1.45
    if spokes > 0 and ring_outer > ring_inner * 1.15:
        spoke_step = math.tau / float(spokes)
        gap = spoke_step * 0.62
        for s in range(spokes):
            sa0 = s * spoke_step + (spoke_step - gap) * 0.5
            sa1 = sa0 + gap
            ctx.new_sub_path()
            ctx.arc(0.0, 0.0, ring_outer, sa0, sa1)
            ctx.arc_negative(0.0, 0.0, ring_inner, sa1, sa0)
            ctx.close_path()

    # Center bore cutout
    ctx.new_sub_path()
    ctx.arc(0.0, 0.0, inner_r * 0.45, 0.0, math.tau)
    ctx.close_path()

    fr, fg, fb = [float(v) for v in hex_to_srgb(fill_hex)]
    rr, rg, rb = [float(v) for v in hex_to_srgb(rim_hex)]
    sr, sg, sb = [float(v) for v in hex_to_srgb(stroke_hex)]

    grad = cairo.LinearGradient(-outer_r, -outer_r, outer_r, outer_r)
    grad.add_color_stop_rgb(0.0, rr, rg, rb)
    grad.add_color_stop_rgb(1.0, fr, fg, fb)
    ctx.set_source(grad)
    ctx.fill_preserve()

    ctx.set_source_rgb(sr, sg, sb)
    ctx.set_line_width(max(1.0, line_w))
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.stroke()

    # Inner hub ring accent
    ctx.set_source_rgb(rr, rg, rb)
    ctx.set_line_width(max(1.0, line_w * 0.75))
    ctx.arc(0.0, 0.0, inner_r * 1.15, 0.0, math.tau)
    ctx.stroke()

    ctx.restore()


def draw_seeded_particles(
    ctx: cairo.Context,
    particles: Sequence[ParticleSpec],
    time_sec: float,
    width: int,
    height: int,
    scale: float,
    *,
    color_hex: str,
    direction_y: float = -1.0,
) -> None:
    """Draw deterministic drifting particles smoothly scaled to output resolution."""
    pr, pg, pb = [float(v) for v in hex_to_srgb(color_hex)]
    for p in particles:
        y = ((p.y_norm + direction_y * p.speed_norm * time_sec) % 1.0) * height
        x = (p.x_norm * width) + math.sin(time_sec * 1.8 + p.phase) * (18.0 * scale)
        r = max(1.0, p.radius_px_base * scale)
        pulse = 0.65 + 0.35 * math.sin(time_sec * 3.1 + p.phase)
        alpha = p.alpha * pulse

        glow = cairo.RadialGradient(x, y, 0.0, x, y, r * 2.4)
        glow.add_color_stop_rgba(0.0, pr, pg, pb, alpha)
        glow.add_color_stop_rgba(0.45, pr, pg, pb, alpha * 0.45)
        glow.add_color_stop_rgba(1.0, pr, pg, pb, 0.0)
        ctx.set_source(glow)
        ctx.arc(x, y, r * 2.4, 0.0, math.tau)
        ctx.fill()
