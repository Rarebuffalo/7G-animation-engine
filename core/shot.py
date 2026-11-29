"""Shot protocol and explicit FrameOutput contract validation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from core.context import RenderContext


class FrameContractError(ValueError):
    """Raised when a Shot produces an array violating the FrameOutput contract."""


class Shot(ABC):
    """Abstract base class for independent, deterministic shot modules."""

    @abstractmethod
    def setup(self, ctx: RenderContext, params: dict[str, Any]) -> None:
        """Prepare deterministic cached plates and immutable shot assets."""

    @abstractmethod
    def frame(self, local_frame: int, ctx: RenderContext) -> np.ndarray:
        """Pure function returning linear-RGB float32 array of shape (H, W, 3)."""


def validate_frame_output(frame: Any, ctx: RenderContext) -> np.ndarray:
    """Validate that a rendered frame obeys the V0.1 linear-RGB float32 output contract."""
    if not isinstance(frame, np.ndarray):
        raise FrameContractError(f"Shot.frame() must return np.ndarray, got {type(frame).__name__}")
    expected_shape = (ctx.height, ctx.width, 3)
    if frame.shape != expected_shape:
        raise FrameContractError(f"Expected frame shape {expected_shape}, got {frame.shape}")
    if frame.dtype != np.float32:
        raise FrameContractError(f"Expected frame dtype float32, got {frame.dtype}")
    if not np.all(np.isfinite(frame)):
        raise FrameContractError("Frame output contains NaN or Inf values")
    return frame
