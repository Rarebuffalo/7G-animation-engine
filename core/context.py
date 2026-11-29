"""Immutable RenderContext with stateless SHA-256 deterministic random-stream derivation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from core.cache import PlateCache


@dataclass(frozen=True)
class RenderContext:
    """Immutable per-shot execution context passed to setup() and frame()."""

    film_id: str
    shot_id: str
    shot_frames: int
    film_seed: int
    shot_seed_offset: int
    width: int
    height: int
    fps: int
    quality: str
    scale: float
    shot_fingerprint: str
    cache: PlateCache

    def rng(
        self,
        namespace: str,
        frame: int | None = None,
        object_id: str | int | None = None,
    ) -> np.random.Generator:
        """Derive an independent, order-invariant numpy Generator via SHA-256."""
        parts = [
            str(self.film_seed),
            str(self.shot_seed_offset),
            self.film_id,
            self.shot_id,
            namespace,
            "" if frame is None else str(frame),
            "" if object_id is None else str(object_id),
        ]
        digest = hashlib.sha256("\0".join(parts).encode("utf-8")).digest()
        seed_int = int.from_bytes(digest, "big")
        return np.random.default_rng(np.random.SeedSequence(seed_int))

    def time_sec(self, local_frame: int) -> float:
        return local_frame / float(self.fps)
