"""Python 2D rendering backend (PyCairo + OpenCV + NumPy) for V0.1."""

from renderers.python2d.backend import BACKEND_VERSION, CairoLayer, configure_native_threads
from renderers.python2d.primitives import (
    ParticleSpec,
    build_gradient_grid_plate,
    draw_mechanical_gear,
    draw_seeded_particles,
    sample_particle_specs,
)

__all__ = [
    "BACKEND_VERSION",
    "CairoLayer",
    "ParticleSpec",
    "build_gradient_grid_plate",
    "configure_native_threads",
    "draw_mechanical_gear",
    "draw_seeded_particles",
    "sample_particle_specs",
]
