"""Two-tier atomic caching (plate/asset cache and completed-shot video cache)."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

from core.config import FilmConfig, QualityProfile, ShotConfig


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_json(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return _sha256_bytes(canonical)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_shared_engine_fingerprint(repo_root: Path) -> str:
    """Conservative shared-source fingerprint across core/, renderers/, and lockfile."""
    h = hashlib.sha256()
    tracked_roots = [repo_root / "core", repo_root / "renderers"]
    tracked_files: list[Path] = []
    for root in tracked_roots:
        if root.exists():
            tracked_files.extend(sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts))
    for extra in (repo_root / "pyproject.toml", repo_root / "uv.lock"):
        if extra.exists():
            tracked_files.append(extra)

    for p in sorted(set(tracked_files)):
        rel = p.relative_to(repo_root).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(_sha256_file(p).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def resolve_shot_source_path(film_dir: Path, module_name: str) -> Path:
    rel = Path(*module_name.split(".")).with_suffix(".py")
    return film_dir / rel


def compute_shot_fingerprint(
    film: FilmConfig,
    shot: ShotConfig,
    profile: QualityProfile,
    shared_engine_hash: str,
) -> str:
    """Compute shot fingerprint covering film, shot config, profile, source, shared engine, and assets."""
    shot_src = resolve_shot_source_path(film.film_dir, shot.module)
    if not shot_src.exists():
        raise FileNotFoundError(f"Shot source file not found: {shot_src}")

    asset_hashes: dict[str, str] = {}
    for asset_rel in sorted(shot.assets):
        asset_path = (film.film_dir / asset_rel).resolve()
        if not asset_path.exists():
            raise FileNotFoundError(f"Referenced asset not found for shot {shot.id!r}: {asset_path}")
        asset_hashes[asset_rel] = _sha256_file(asset_path)

    payload = {
        "film_id": film.id,
        "film_seed": film.seed,
        "shot_id": shot.id,
        "shot_module": shot.module,
        "shot_frames": shot.frames,
        "shot_seed_offset": shot.seed_offset,
        "shot_params": shot.params,
        "profile": {
            "name": profile.name,
            "width": profile.width,
            "height": profile.height,
            "fps": profile.fps,
        },
        "shot_source_hash": _sha256_file(shot_src),
        "shared_engine_hash": shared_engine_hash,
        "asset_hashes": asset_hashes,
    }
    return _sha256_json(payload)


def compute_encoding_fingerprint(profile: QualityProfile) -> str:
    """Fingerprint of encoding and color pipeline settings for completed-shot video caching."""
    return _sha256_json(
        {
            "codec": "libx264",
            "crf": profile.crf,
            "preset": profile.preset,
            "pix_fmt": "yuv420p",
            "fps": profile.fps,
            "width": profile.width,
            "height": profile.height,
            "color_pipeline": "linear_rgb->srgb_rgb24->zscale(iec61966-2-1->bt709_tv)",
        }
    )


@contextmanager
def _file_lock(lock_path: Path) -> Iterator[None]:
    """Advisory file lock serializing concurrent cache writers on the same artifact."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _atomic_write_bytes(target: Path, writer_fn: Callable[[Path], None]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        writer_fn(tmp_path)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(target: Path, data: dict[str, Any]) -> None:
    payload = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8")

    def _write(tmp: Path) -> None:
        with tmp.open("wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())

    _atomic_write_bytes(target, _write)


def atomic_save_npy(target: Path, array: np.ndarray) -> None:
    def _write(tmp: Path) -> None:
        with tmp.open("wb") as fh:
            np.save(fh, array, allow_pickle=False)
            fh.flush()
            os.fsync(fh.fileno())

    _atomic_write_bytes(target, _write)


class PlateCache:
    """Content-addressed atomic plate/asset cache scoped to a shot and profile."""

    def __init__(self, cache_root: Path, shot_id: str, shot_fingerprint: str, enabled: bool = True) -> None:
        self.cache_dir = cache_root / "plates" / shot_id
        self.shot_id = shot_id
        self.shot_fingerprint = shot_fingerprint
        self.enabled = enabled
        self.hits = 0
        self.misses = 0

    def _paths(self, name: str, key_digest: str) -> tuple[Path, Path]:
        stem = f"{name}_{key_digest[:16]}"
        return self.cache_dir / f"{stem}.npy", self.cache_dir / f"{stem}.meta.json"

    def get_or_build(
        self,
        name: str,
        builder_fn: Callable[[], np.ndarray],
        *,
        extra_key: Any = None,
        compact_f16: bool = False,
    ) -> np.ndarray:
        key_digest = _sha256_json(
            {
                "name": name,
                "shot_fingerprint": self.shot_fingerprint,
                "extra_key": extra_key,
                "compact_f16": compact_f16,
            }
        )
        npy_path, meta_path = self._paths(name, key_digest)
        lock_path = self.cache_dir / f".{name}_{key_digest[:16]}.lock"

        def _try_load() -> np.ndarray | None:
            if not (self.enabled and npy_path.exists() and meta_path.exists()):
                return None
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("status") == "complete" and meta.get("key_digest") == key_digest:
                    arr = np.load(npy_path, allow_pickle=False)
                    if list(arr.shape) == meta.get("shape") and str(arr.dtype) == meta.get("dtype"):
                        return arr.astype(np.float32) if compact_f16 and arr.dtype == np.float16 else arr
            except (OSError, ValueError, json.JSONDecodeError):
                return None
            return None

        cached = _try_load()
        if cached is not None:
            self.hits += 1
            return cached

        with _file_lock(lock_path):
            # Re-check after acquiring lock in case another process/thread completed it
            cached = _try_load()
            if cached is not None:
                self.hits += 1
                return cached

            self.misses += 1
            arr = np.asarray(builder_fn())
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Plate {name!r} for shot {self.shot_id!r} contains non-finite values")

            if self.enabled:
                to_store = arr.astype(np.float16) if compact_f16 and arr.dtype == np.float32 else arr
                atomic_save_npy(npy_path, to_store)
                atomic_write_json(
                    meta_path,
                    {
                        "status": "complete",
                        "shot_id": self.shot_id,
                        "name": name,
                        "key_digest": key_digest,
                        "shot_fingerprint": self.shot_fingerprint,
                        "shape": list(to_store.shape),
                        "dtype": str(to_store.dtype),
                    },
                )
                return to_store.astype(np.float32) if compact_f16 and to_store.dtype == np.float16 else to_store
            return arr.astype(np.float32) if compact_f16 and arr.dtype == np.float32 else arr


@dataclass(frozen=True)
class ShotCacheEntry:
    mkv_path: Path
    meta_path: Path
    cache_key: str


class ShotCache:
    """Completed-shot MKV cache with atomic promotion and ffprobe frame verification."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir

    def entry(self, shot_id: str, shot_fingerprint: str, encoding_fingerprint: str) -> ShotCacheEntry:
        cache_key = _sha256_json(
            {
                "shot_fingerprint": shot_fingerprint,
                "encoding_fingerprint": encoding_fingerprint,
            }
        )
        return ShotCacheEntry(
            mkv_path=self.out_dir / f"{shot_id}.mkv",
            meta_path=self.out_dir / f"{shot_id}.meta.json",
            cache_key=cache_key,
        )

    def is_valid(
        self,
        entry: ShotCacheEntry,
        expected_frames: int,
        probe_frame_count_fn: Callable[[Path], int],
    ) -> bool:
        if not entry.mkv_path.exists() or not entry.meta_path.exists():
            return False
        try:
            meta = json.loads(entry.meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if meta.get("status") != "complete" or meta.get("cache_key") != entry.cache_key:
            return False
        if meta.get("expected_frames") != expected_frames:
            return False
        try:
            actual_frames = probe_frame_count_fn(entry.mkv_path)
        except Exception:
            return False
        return actual_frames == expected_frames

    def promote(
        self,
        entry: ShotCacheEntry,
        tmp_mkv: Path,
        expected_frames: int,
        shot_fingerprint: str,
        encoding_fingerprint: str,
        profile: QualityProfile,
    ) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self.out_dir / f".{entry.mkv_path.stem}.lock"
        with _file_lock(lock_path):
            os.replace(tmp_mkv, entry.mkv_path)
            atomic_write_json(
                entry.meta_path,
                {
                    "status": "complete",
                    "cache_key": entry.cache_key,
                    "shot_fingerprint": shot_fingerprint,
                    "encoding_fingerprint": encoding_fingerprint,
                    "expected_frames": expected_frames,
                    "profile": profile.name,
                    "width": profile.width,
                    "height": profile.height,
                    "fps": profile.fps,
                },
            )


def inspect_film_cache(film_dir: Path) -> dict[str, Any]:
    """Summarize plate caches and completed-shot caches inside a film directory."""
    plates_root = film_dir / "cache" / "plates"
    out_root = film_dir / "out"

    plate_entries: list[dict[str, Any]] = []
    if plates_root.exists():
        for meta_file in sorted(plates_root.rglob("*.meta.json")):
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                npy_file = meta_file.with_name(meta_file.name.replace(".meta.json", ".npy"))
                plate_entries.append(
                    {
                        "shot_id": meta.get("shot_id"),
                        "name": meta.get("name"),
                        "shape": meta.get("shape"),
                        "bytes": npy_file.stat().st_size if npy_file.exists() else 0,
                        "valid": meta.get("status") == "complete" and npy_file.exists(),
                    }
                )
            except (OSError, json.JSONDecodeError):
                plate_entries.append({"meta_file": str(meta_file), "valid": False})

    shot_entries: list[dict[str, Any]] = []
    if out_root.exists():
        for meta_file in sorted(out_root.glob("*.meta.json")):
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                shot_id = meta_file.name.removesuffix(".meta.json")
                mkv_file = out_root / f"{shot_id}.mkv"
                shot_entries.append(
                    {
                        "shot_id": shot_id,
                        "profile": meta.get("profile"),
                        "frames": meta.get("expected_frames"),
                        "bytes": mkv_file.stat().st_size if mkv_file.exists() else 0,
                        "valid": meta.get("status") == "complete" and mkv_file.exists(),
                    }
                )
            except (OSError, json.JSONDecodeError):
                shot_entries.append({"meta_file": str(meta_file), "valid": False})

    return {"plates": plate_entries, "shots": shot_entries}


def clear_film_cache(film_dir: Path, shot_id: str | None = None) -> int:
    """Remove plate and shot caches (optionally scoped to one shot_id). Returns removed file count."""
    removed = 0
    targets: list[Path] = []
    plates_root = film_dir / "cache" / "plates"
    out_root = film_dir / "out"

    if shot_id:
        shot_plate_dir = plates_root / shot_id
        if shot_plate_dir.exists():
            targets.extend(p for p in shot_plate_dir.rglob("*") if p.is_file() and not p.name.endswith(".lock"))
        for ext in (".mkv", ".meta.json"):
            p = out_root / f"{shot_id}{ext}"
            if p.exists():
                targets.append(p)
    else:
        if plates_root.exists():
            targets.extend(p for p in plates_root.rglob("*") if p.is_file() and not p.name.endswith(".lock"))
        if out_root.exists():
            targets.extend(p for p in out_root.iterdir() if p.is_file() and not p.name.endswith(".lock"))

    for f in targets:
        f.unlink(missing_ok=True)
        removed += 1
    return removed
