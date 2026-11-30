"""Bounded LRU held-pose cel cache for separating mechanical holds (`on twos`/`on threes`) from compositing."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Hashable

import numpy as np


class HeldPoseCache:
    """In-memory bounded LRU cache storing immutable localized cel ROIs `(rx0, ry0, roi_rgba)`.

    Key callers strictly include the quantized exposure index (`draw_idx`) plus all
    geometry, scale, ink, and lighting parameters affecting the rasterized layer.
    """

    def __init__(self, maxsize: int = 8, *, enabled: bool = True) -> None:
        if maxsize < 1:
            raise ValueError(f"maxsize must be >= 1, got {maxsize}")
        self.maxsize = int(maxsize)
        self.enabled = bool(enabled)
        self._items: OrderedDict[Hashable, tuple[int, int, np.ndarray]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._items)

    def clear(self) -> None:
        self._items.clear()

    def get_or_render(
        self,
        key: Hashable,
        builder: Callable[[], tuple[int, int, np.ndarray]],
    ) -> tuple[int, int, np.ndarray]:
        if not self.enabled:
            self.misses += 1
            return builder()

        cached = self._items.get(key)
        if cached is not None:
            self.hits += 1
            self._items.move_to_end(key)
            return cached

        self.misses += 1
        rx0, ry0, roi = builder()
        roi_ro = np.ascontiguousarray(roi)
        roi_ro.setflags(write=False)
        entry = (int(rx0), int(ry0), roi_ro)
        self._items[key] = entry
        if len(self._items) > self.maxsize:
            self._items.popitem(last=False)
        return entry
