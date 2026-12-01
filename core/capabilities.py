"""Lightweight selective capability registry with strict lazy module loading.

Pure stdlib module with zero native graphics imports (`cairo`, `cv2`, `PIL`, `numpy`)
so unused capabilities impose zero import or memory overhead during renders.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class CapabilitySpec:
    """Metadata describing an optional engine rendering or asset capability."""

    name: str
    module: str
    description: str


CAPABILITY_REGISTRY: dict[str, CapabilitySpec] = {
    "procedural_2d": CapabilitySpec(
        name="procedural_2d",
        module="renderers.python2d.backend",
        description="Core PyCairo/NumPy/OpenCV procedural 2D cel & atmospheric pipeline.",
    ),
    "perspective_plane_3d": CapabilitySpec(
        name="perspective_plane_3d",
        module="renderers.python2d.camera",
        description="Metric 3D pinhole Camera3D plane homography projection & depth fog.",
    ),
    "held_pose_cache": CapabilitySpec(
        name="held_pose_cache",
        module="renderers.python2d.pose_cache",
        description="Bounded LRU localized cel ROI cache separating mechanical holds from compositing.",
    ),
    "hybrid_assets": CapabilitySpec(
        name="hybrid_assets",
        module="renderers.python2d.asset_prep",
        description="Immutable raw->prepared hybrid asset normalization, ICC/sRGB & matte prep.",
    ),
    "cutout_rig_2d": CapabilitySpec(
        name="cutout_rig_2d",
        module="renderers.python2d.rig",
        description="Lightweight 2D parent-child FK hierarchy, drawing substitutions & pose sequencing.",
    ),
    "env_motion": CapabilitySpec(
        name="env_motion",
        module="renderers.python2d.env_motion",
        description="Deterministic multiplane parallax, localized ROI wind sway, and drifting steam plumes.",
    ),
}


def validate_capabilities(capabilities: Iterable[str], *, context: str = "manifest") -> tuple[str, ...]:
    """Validate declared capability names without importing their underlying modules."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in capabilities:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"{context} capabilities must be non-empty strings, got {raw!r}")
        name = raw.strip()
        if name not in CAPABILITY_REGISTRY:
            raise ValueError(
                f"Unknown capability {name!r} in {context}; registered: {sorted(CAPABILITY_REGISTRY)}"
            )
        if name not in seen:
            seen.add(name)
            out.append(name)
    return tuple(out)


def resolve_capability(name: str):
    """Lazily import and return the backing module for a validated capability."""
    spec = CAPABILITY_REGISTRY.get(name)
    if spec is None:
        raise ValueError(f"Unknown capability {name!r}; registered: {sorted(CAPABILITY_REGISTRY)}")
    return importlib.import_module(spec.module)
