"""Python 2D rendering backend (PyCairo + OpenCV + NumPy) for V0.1 & V0.2."""

from renderers.python2d.backend import BACKEND_VERSION, CairoLayer, configure_native_threads
from renderers.python2d.camera import Camera3D, NEAR_PLANE, voronoi_blocks
from renderers.python2d.ink import LocalizedCel, boil_points, catmull_rom_spline
from renderers.python2d.lighting import (
    add_lantern_illumination,
    add_surface_rim_highlight,
    add_volumetric_shaft,
    apply_directional_and_ambient,
    apply_disc_bokeh,
    apply_film_finishing,
    disc_aperture_kernel,
    project_contact_shadow,
    render_dust_motes,
)
from renderers.python2d.mech import (
    connecting_rod_endpoints,
    coupled_angle,
    crank_pin_xy,
    draw_cel_gear,
    draw_curved_bracket_cel,
    draw_engraved_ring_cel,
    draw_steel_rod_cel,
    gear_outline_points,
    wheel_angle_from_distance,
)
from renderers.python2d.paint import (
    fbm_multiscale,
    gouache_brush_pass,
    paint_aged_brass,
    paint_aged_timber,
    paint_night_clouds,
    paint_weathered_stone,
)
from renderers.python2d.pose_cache import HeldPoseCache
from renderers.python2d.primitives import (
    ParticleSpec,
    build_gradient_grid_plate,
    draw_mechanical_gear,
    draw_seeded_particles,
    sample_particle_specs,
)
from renderers.python2d.timing import (
    cycle_index,
    cycle_phase,
    ease_in_out_cubic,
    ease_out_cubic,
    keyed_scalar,
    quantize_exposure,
    smoothstep,
)

__all__ = [
    "BACKEND_VERSION",
    "CairoLayer",
    "Camera3D",
    "HeldPoseCache",
    "LocalizedCel",
    "NEAR_PLANE",
    "ParticleSpec",
    "add_lantern_illumination",
    "add_surface_rim_highlight",
    "add_volumetric_shaft",
    "apply_directional_and_ambient",
    "apply_disc_bokeh",
    "apply_film_finishing",
    "boil_points",
    "build_gradient_grid_plate",
    "catmull_rom_spline",
    "configure_native_threads",
    "connecting_rod_endpoints",
    "coupled_angle",
    "crank_pin_xy",
    "cycle_index",
    "cycle_phase",
    "disc_aperture_kernel",
    "draw_cel_gear",
    "draw_curved_bracket_cel",
    "draw_engraved_ring_cel",
    "draw_mechanical_gear",
    "draw_seeded_particles",
    "draw_steel_rod_cel",
    "ease_in_out_cubic",
    "ease_out_cubic",
    "fbm_multiscale",
    "gear_outline_points",
    "gouache_brush_pass",
    "keyed_scalar",
    "load_rgba_asset",
    "load_srgb_plate",
    "paint_aged_brass",
    "paint_aged_timber",
    "paint_night_clouds",
    "paint_weathered_stone",
    "project_contact_shadow",
    "quantize_exposure",
    "render_dust_motes",
    "resize_premult_rgba",
    "sample_particle_specs",
    "smoothstep",
    "voronoi_blocks",
    "wheel_angle_from_distance",
]

_LAZY_ASSET_ATTRS = frozenset({"load_rgba_asset", "load_srgb_plate", "resize_premult_rgba"})


def __getattr__(name: str):
    if name in _LAZY_ASSET_ATTRS:
        from renderers.python2d import assets as _assets

        return getattr(_assets, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
