"""Core production infrastructure for 7G Animation Engine (backend-independent)."""

from core.color import (
    cairo_argb32_to_linear_premult_rgba,
    hex_to_linear,
    hex_to_srgb,
    linear_to_srgb,
    srgb_rgba_u8_to_linear_premult_rgba,
    srgb_to_linear,
)
from core.compositor import composite_layers, linear_rgb_to_srgb_u8, over_premult
from core.config import (
    CANONICAL_FPS,
    QUALITY_PROFILES,
    FilmConfig,
    FilmConfigError,
    QualityProfile,
    ShotConfig,
    load_film_config,
)
from core.context import RenderContext
from core.shot import FrameContractError, Shot, validate_frame_output
from core.timeline import ShotSpan, Timeline, TimelineError

__all__ = [
    "CANONICAL_FPS",
    "FilmConfig",
    "FilmConfigError",
    "FrameContractError",
    "QUALITY_PROFILES",
    "QualityProfile",
    "RenderContext",
    "Shot",
    "ShotConfig",
    "ShotSpan",
    "Timeline",
    "TimelineError",
    "cairo_argb32_to_linear_premult_rgba",
    "composite_layers",
    "hex_to_linear",
    "hex_to_srgb",
    "linear_rgb_to_srgb_u8",
    "linear_to_srgb",
    "load_film_config",
    "over_premult",
    "srgb_rgba_u8_to_linear_premult_rgba",
    "srgb_to_linear",
    "validate_frame_output",
]
