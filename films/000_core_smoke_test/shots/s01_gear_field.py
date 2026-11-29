"""Shot 1 (frames 0..59): Cached slate-blue background, rotating brass gear, drifting particles."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from core.compositor import composite_layers
from core.context import RenderContext
from core.shot import Shot
from renderers.python2d import (
    CairoLayer,
    ParticleSpec,
    build_gradient_grid_plate,
    draw_mechanical_gear,
    draw_seeded_particles,
    sample_particle_specs,
)


class Shot(Shot):
    def __init__(self) -> None:
        self._bg_plate: np.ndarray | None = None
        self._particles: tuple[ParticleSpec, ...] = ()
        self._params: dict[str, Any] = {}

    def setup(self, ctx: RenderContext, params: dict[str, Any]) -> None:
        self._params = params
        self._bg_plate = ctx.cache.get_or_build(
            "bg_plate",
            lambda: build_gradient_grid_plate(
                ctx.width,
                ctx.height,
                ctx.scale,
                top_hex=params["top_hex"],
                bottom_hex=params["bottom_hex"],
                glow_hex=params["glow_hex"],
                grid_hex=params["grid_hex"],
                glow_center=(0.5, 0.44),
            ),
            extra_key={
                "top": params["top_hex"],
                "bot": params["bottom_hex"],
                "glow": params["glow_hex"],
                "grid": params["grid_hex"],
            },
        )
        self._particles = sample_particle_specs(ctx, int(params["particle_count"]), namespace="particles")

    def frame(self, local_frame: int, ctx: RenderContext) -> np.ndarray:
        assert self._bg_plate is not None
        t = ctx.time_sec(local_frame)
        cx = ctx.width * 0.5
        cy = ctx.height * 0.44

        # Layer 1: Rotating mechanical primary gear + meshing secondary pinion
        gear_layer = CairoLayer(ctx.width, ctx.height)
        rpm = float(self._params["rpm"])
        angle = t * (rpm / 60.0) * math.tau

        draw_mechanical_gear(
            gear_layer.ctx,
            cx,
            cy,
            outer_r=260.0 * ctx.scale,
            inner_r=64.0 * ctx.scale,
            teeth=16,
            angle_rad=angle,
            fill_hex=self._params["gear_fill"],
            rim_hex=self._params["gear_rim"],
            stroke_hex="#0c0e14",
            line_w=5.0 * ctx.scale,
            spokes=6,
        )
        draw_mechanical_gear(
            gear_layer.ctx,
            cx + 250.0 * ctx.scale,
            cy + 250.0 * ctx.scale,
            outer_r=115.0 * ctx.scale,
            inner_r=30.0 * ctx.scale,
            teeth=8,
            angle_rad=-angle * 2.0 + 0.25,
            fill_hex="#3c5a7a",
            rim_hex="#9acbff",
            stroke_hex="#0c0e14",
            line_w=4.0 * ctx.scale,
            spokes=4,
        )

        # Layer 2: Deterministic seeded drifting particles
        particle_layer = CairoLayer(ctx.width, ctx.height)
        draw_seeded_particles(
            particle_layer.ctx,
            self._particles,
            t,
            ctx.width,
            ctx.height,
            ctx.scale,
            color_hex=self._params["particle_hex"],
            direction_y=-1.0,
        )

        return composite_layers(
            self._bg_plate,
            [
                gear_layer.to_linear_premult_rgba(),
                particle_layer.to_linear_premult_rgba(),
            ],
        )
