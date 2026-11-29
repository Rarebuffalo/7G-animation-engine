"""Shot 2 (frames 60..119): Warm amber cached plate, counter-rotating dual gears, rising embers."""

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
                glow_center=(0.5, 0.50),
            ),
            extra_key={
                "top": params["top_hex"],
                "bot": params["bottom_hex"],
                "glow": params["glow_hex"],
                "grid": params["grid_hex"],
            },
        )
        self._particles = sample_particle_specs(ctx, int(params["particle_count"]), namespace="embers")

    def frame(self, local_frame: int, ctx: RenderContext) -> np.ndarray:
        assert self._bg_plate is not None
        t = ctx.time_sec(local_frame)
        cx = ctx.width * 0.5
        cy = ctx.height * 0.48

        gear_layer = CairoLayer(ctx.width, ctx.height)
        rpm = float(self._params["rpm"])
        angle = t * (rpm / 60.0) * math.tau

        # Outer dark-copper ring gear
        draw_mechanical_gear(
            gear_layer.ctx,
            cx,
            cy,
            outer_r=300.0 * ctx.scale,
            inner_r=82.0 * ctx.scale,
            teeth=20,
            angle_rad=angle,
            fill_hex=self._params["gear_fill"],
            rim_hex=self._params["gear_rim"],
            stroke_hex="#120908",
            line_w=5.0 * ctx.scale,
            spokes=8,
        )
        # Inner counter-rotating bright brass core gear
        draw_mechanical_gear(
            gear_layer.ctx,
            cx,
            cy,
            outer_r=138.0 * ctx.scale,
            inner_r=36.0 * ctx.scale,
            teeth=10,
            angle_rad=-angle * 1.6,
            fill_hex="#d49635",
            rim_hex="#ffe29a",
            stroke_hex="#120908",
            line_w=4.5 * ctx.scale,
            spokes=5,
        )

        # Rising glowing embers
        ember_layer = CairoLayer(ctx.width, ctx.height)
        draw_seeded_particles(
            ember_layer.ctx,
            self._particles,
            t,
            ctx.width,
            ctx.height,
            ctx.scale,
            color_hex=self._params["particle_hex"],
            direction_y=-1.4,
        )

        return composite_layers(
            self._bg_plate,
            [
                gear_layer.to_linear_premult_rgba(),
                ember_layer.to_linear_premult_rgba(),
            ],
        )
