"""PyCairo surface adapter and native thread configuration for python2d backend."""

from __future__ import annotations

import cairo
import cv2
import numpy as np

from core.color import cairo_argb32_to_linear_premult_rgba, hex_to_srgb

BACKEND_VERSION = "0.1.0"


def configure_native_threads(num_threads: int = 1) -> None:
    """Limit OpenCV internal threading to avoid oversubscription."""
    cv2.setNumThreads(max(1, num_threads))


class CairoLayer:
    """Thin PyCairo ARGB32 drawing surface that exports linear premultiplied RGBA float32."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
        self.ctx = cairo.Context(self.surface)
        self.ctx.set_antialias(cairo.ANTIALIAS_BEST)

    def set_srgb_hex(self, hex_color: str, alpha: float = 1.0) -> None:
        r, g, b = [float(v) for v in hex_to_srgb(hex_color)]
        self.ctx.set_source_rgba(r, g, b, float(alpha))

    def to_linear_premult_rgba(self) -> np.ndarray:
        self.surface.flush()
        buf = np.frombuffer(self.surface.get_data(), dtype=np.uint8)
        bgra = buf.reshape((self.height, self.width, 4))
        return cairo_argb32_to_linear_premult_rgba(bgra)
