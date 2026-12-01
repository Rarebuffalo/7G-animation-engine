"""Film manifest loading, validation, and canonical 24 FPS quality profiles."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.capabilities import validate_capabilities

CANONICAL_FPS = 24


class FilmConfigError(ValueError):
    """Raised when a film.json manifest fails schema or semantic validation."""


@dataclass(frozen=True)
class QualityProfile:
    """Immutable output profile sharing canonical 24 FPS timeline semantics."""

    name: str
    width: int
    height: int
    fps: int = CANONICAL_FPS
    crf: str = "16"
    preset: str = "slow"

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0 or self.width % 2 != 0 or self.height % 2 != 0:
            raise FilmConfigError(
                f"Profile {self.name!r} dimensions must be positive even integers, got {self.width}x{self.height}"
            )
        if self.fps != CANONICAL_FPS:
            raise FilmConfigError(
                f"V0.1 requires canonical {CANONICAL_FPS} FPS across all profiles, got {self.fps}"
            )

    @property
    def scale(self) -> float:
        return self.width / 1080.0


QUALITY_PROFILES: dict[str, QualityProfile] = {
    "draft": QualityProfile(name="draft", width=360, height=640, fps=CANONICAL_FPS, crf="22", preset="veryfast"),
    "preview": QualityProfile(name="preview", width=540, height=960, fps=CANONICAL_FPS, crf="19", preset="medium"),
    "production": QualityProfile(name="production", width=1080, height=1920, fps=CANONICAL_FPS, crf="16", preset="slow"),
}


@dataclass(frozen=True)
class ShotConfig:
    """Validated declarative shot configuration."""

    id: str
    module: str
    frames: int
    seed_offset: int = 0
    params: dict[str, Any] = field(default_factory=dict)
    assets: tuple[str, ...] = ()
    capabilities: tuple[str, ...] = ()
    dependencies: tuple[str, ...] = ()


@dataclass(frozen=True)
class FilmConfig:
    """Validated declarative film manifest."""

    id: str
    title: str
    seed: int
    fps: int
    base_resolution: tuple[int, int]
    shots: tuple[ShotConfig, ...]
    film_dir: Path
    manifest_path: Path
    capabilities: tuple[str, ...] = ()
    raw: dict[str, Any] = field(default_factory=dict)

    def resolve_profile(self, quality: str) -> QualityProfile:
        if quality not in QUALITY_PROFILES:
            raise FilmConfigError(f"Unknown quality profile {quality!r}; expected one of {sorted(QUALITY_PROFILES)}")
        base = QUALITY_PROFILES[quality]
        bw, bh = self.base_resolution
        if (bw, bh) == (1080, 1920):
            return base
        # Preserve aspect ratio when base_resolution differs from 1080x1920
        factor = base.width / 1080.0
        w = max(2, int(round(bw * factor)) & ~1)
        h = max(2, int(round(bh * factor)) & ~1)
        return QualityProfile(
            name=base.name,
            width=w,
            height=h,
            fps=base.fps,
            crf=base.crf,
            preset=base.preset,
        )


def _require_int(obj: dict[str, Any], key: str, *, min_value: int | None = None) -> int:
    if key not in obj:
        raise FilmConfigError(f"Missing required integer field {key!r}")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise FilmConfigError(f"Field {key!r} must be an integer, got {type(val).__name__}")
    if min_value is not None and val < min_value:
        raise FilmConfigError(f"Field {key!r} must be >= {min_value}, got {val}")
    return val


def _require_str(obj: dict[str, Any], key: str) -> str:
    if key not in obj:
        raise FilmConfigError(f"Missing required string field {key!r}")
    val = obj[key]
    if not isinstance(val, str) or not val.strip():
        raise FilmConfigError(f"Field {key!r} must be a non-empty string")
    return val.strip()


def validate_film_dict(data: Any, film_dir: Path, manifest_path: Path) -> FilmConfig:
    if not isinstance(data, dict):
        raise FilmConfigError("film.json root must be a JSON object")

    film_id = _require_str(data, "id")
    title = _require_str(data, "title")
    seed = _require_int(data, "seed")
    fps = _require_int(data, "fps", min_value=1)
    if fps != CANONICAL_FPS:
        raise FilmConfigError(f"V0.1 requires canonical fps={CANONICAL_FPS}, got {fps}")

    res = data.get("base_resolution")
    if not isinstance(res, list) or len(res) != 2:
        raise FilmConfigError("base_resolution must be a 2-element list [width, height]")
    rw, rh = res
    if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 or v % 2 != 0 for v in (rw, rh)):
        raise FilmConfigError(f"base_resolution dimensions must be positive even integers, got {res!r}")

    raw_shots = data.get("shots")
    if not isinstance(raw_shots, list) or len(raw_shots) == 0:
        raise FilmConfigError("shots must be a non-empty list")

    film_caps_raw = data.get("capabilities", [])
    if not isinstance(film_caps_raw, list):
        raise FilmConfigError("film.capabilities must be a list of strings")
    try:
        film_caps = validate_capabilities(film_caps_raw, context="film")
    except ValueError as exc:
        raise FilmConfigError(str(exc)) from exc

    shots: list[ShotConfig] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_shots):
        if not isinstance(item, dict):
            raise FilmConfigError(f"shots[{idx}] must be an object")
        sid = _require_str(item, "id")
        if sid in seen_ids:
            raise FilmConfigError(f"Duplicate shot id {sid!r}")
        seen_ids.add(sid)

        module = _require_str(item, "module")
        frames = _require_int(item, "frames", min_value=1)
        seed_offset = _require_int(item, "seed_offset") if "seed_offset" in item else idx

        params = item.get("params", {})
        if not isinstance(params, dict):
            raise FilmConfigError(f"shots[{idx}].params must be an object")

        assets_raw = item.get("assets", [])
        if not isinstance(assets_raw, list) or not all(isinstance(a, str) and a.strip() for a in assets_raw):
            raise FilmConfigError(f"shots[{idx}].assets must be a list of non-empty path strings")

        shot_caps_raw = item.get("capabilities", [])
        if not isinstance(shot_caps_raw, list):
            raise FilmConfigError(f"shots[{idx}].capabilities must be a list of strings")
        try:
            shot_caps = validate_capabilities(shot_caps_raw, context=f"shots[{idx}]")
        except ValueError as exc:
            raise FilmConfigError(str(exc)) from exc

        deps_raw = item.get("dependencies", [])
        if not isinstance(deps_raw, list) or not all(isinstance(d, str) and d.strip() for d in deps_raw):
            raise FilmConfigError(f"shots[{idx}].dependencies must be a list of non-empty path strings")

        shots.append(
            ShotConfig(
                id=sid,
                module=module,
                frames=frames,
                seed_offset=seed_offset,
                params=params,
                assets=tuple(a.strip() for a in assets_raw),
                capabilities=shot_caps,
                dependencies=tuple(d.strip() for d in deps_raw),
            )
        )

    return FilmConfig(
        id=film_id,
        title=title,
        seed=seed,
        fps=fps,
        base_resolution=(rw, rh),
        shots=tuple(shots),
        film_dir=film_dir.resolve(),
        manifest_path=manifest_path.resolve(),
        capabilities=film_caps,
        raw=data,
    )


def load_film_config(film_path_or_dir: str | Path) -> FilmConfig:
    target = Path(film_path_or_dir)
    if target.is_dir():
        manifest_path = target / "film.json"
        film_dir = target
    else:
        manifest_path = target
        film_dir = target.parent

    if not manifest_path.exists():
        raise FilmConfigError(f"Film manifest not found: {manifest_path}")

    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FilmConfigError(f"Invalid JSON in {manifest_path}: {exc}") from exc

    return validate_film_dict(data, film_dir=film_dir, manifest_path=manifest_path)
