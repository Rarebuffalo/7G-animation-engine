"""Unit tests for stateless SHA-256 RNG streams and two-tier atomic cache invalidation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from core.cache import (
    PlateCache,
    ShotCache,
    clear_film_cache,
    compute_encoding_fingerprint,
    compute_shared_engine_fingerprint,
    compute_shot_fingerprint,
    inspect_film_cache,
)
from core.config import load_film_config
from core.context import RenderContext


def _dummy_ctx(tmp_path: Path, *, shot_id: str = "s1", seed: int = 100) -> RenderContext:
    pc = PlateCache(tmp_path / "cache", shot_id, "fp_dummy")
    return RenderContext(
        film_id="f1",
        shot_id=shot_id,
        shot_frames=60,
        film_seed=seed,
        shot_seed_offset=0,
        width=360,
        height=640,
        fps=24,
        quality="draft",
        scale=360 / 1080.0,
        shot_fingerprint="fp_dummy",
        cache=pc,
    )


def test_stateless_rng_independent_of_call_order(tmp_path: Path) -> None:
    ctx = _dummy_ctx(tmp_path)
    # Call out of order vs in order
    val_f50_first = ctx.rng("particles", frame=50, object_id="p1").random()
    _ = ctx.rng("particles", frame=12, object_id="p9").integers(0, 100, size=10)
    val_f50_second = ctx.rng("particles", frame=50, object_id="p1").random()
    assert val_f50_first == val_f50_second

    # Different object_ids or frames produce distinct streams
    val_p2 = ctx.rng("particles", frame=50, object_id="p2").random()
    assert val_f50_first != val_p2


def test_plate_cache_reuse_invalidation_and_incomplete_write(tmp_path: Path) -> None:
    calls = 0

    def build() -> np.ndarray:
        nonlocal calls
        calls += 1
        return np.ones((8, 8, 3), dtype=np.float32) * 0.25

    pc1 = PlateCache(tmp_path / "cache", "s1", "fp_v1")
    a1 = pc1.get_or_build("bg", build)
    assert calls == 1 and pc1.misses == 1 and pc1.hits == 0

    # Reuse on unchanged fingerprint
    pc2 = PlateCache(tmp_path / "cache", "s1", "fp_v1")
    a2 = pc2.get_or_build("bg", build)
    assert calls == 1 and pc2.hits == 1
    assert np.array_equal(a1, a2)

    # Simulate interrupted/corrupted cache entry: corrupt .meta.json -> must rebuild
    meta_files = list((tmp_path / "cache" / "plates" / "s1").glob("*.meta.json"))
    assert len(meta_files) == 1
    meta_files[0].write_text('{"status": "incomplete"}', encoding="utf-8")

    pc3 = PlateCache(tmp_path / "cache", "s1", "fp_v1")
    _ = pc3.get_or_build("bg", build)
    assert calls == 2 and pc3.misses == 1

    # Fingerprint change invalidates cleanly
    pc4 = PlateCache(tmp_path / "cache", "s1", "fp_v2")
    _ = pc4.get_or_build("bg", build)
    assert calls == 3


def test_shot_fingerprint_isolation_between_shots(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    shared_hash = compute_shared_engine_fingerprint(repo_root)

    film_dir = tmp_path / "film"
    (film_dir / "shots").mkdir(parents=True)
    s1_py = film_dir / "shots" / "s1.py"
    s2_py = film_dir / "shots" / "s2.py"
    s1_py.write_text("X = 1\n", encoding="utf-8")
    s2_py.write_text("X = 2\n", encoding="utf-8")
    asset = film_dir / "palette.json"
    asset.write_text('{"c": "#112233"}', encoding="utf-8")

    (film_dir / "film.json").write_text(
        json.dumps(
            {
                "id": "iso_film",
                "title": "Isolation",
                "seed": 11,
                "fps": 24,
                "base_resolution": [1080, 1920],
                "shots": [
                    {"id": "s1", "module": "shots.s1", "frames": 24, "assets": ["palette.json"]},
                    {"id": "s2", "module": "shots.s2", "frames": 24},
                ],
            }
        ),
        encoding="utf-8",
    )
    film = load_film_config(film_dir)
    prof = film.resolve_profile("draft")

    fp1_before = compute_shot_fingerprint(film, film.shots[0], prof, shared_hash)
    fp2_before = compute_shot_fingerprint(film, film.shots[1], prof, shared_hash)

    # Edit s1 source + referenced asset -> s1 invalidates, s2 stays identical
    s1_py.write_text("X = 999\n", encoding="utf-8")
    asset.write_text('{"c": "#abcdef"}', encoding="utf-8")

    fp1_after = compute_shot_fingerprint(film, film.shots[0], prof, shared_hash)
    fp2_after = compute_shot_fingerprint(film, film.shots[1], prof, shared_hash)

    assert fp1_before != fp1_after
    assert fp2_before == fp2_after

    # Inspect & clear cache utilities
    pc1 = PlateCache(film_dir / "cache", "s1", fp1_after)
    pc1.get_or_build("plate", lambda: np.zeros((4, 4, 3), dtype=np.float32))
    info = inspect_film_cache(film_dir)
    assert len(info["plates"]) == 1 and info["plates"][0]["valid"] is True
    removed = clear_film_cache(film_dir, shot_id="s1")
    assert removed == 2


def test_shot_cache_rejects_incomplete_render(tmp_path: Path) -> None:
    film_dir = tmp_path / "film"
    (film_dir / "shots").mkdir(parents=True)
    (film_dir / "shots" / "s1.py").write_text("pass\n", encoding="utf-8")
    (film_dir / "film.json").write_text(
        json.dumps(
            {
                "id": "sc_film",
                "title": "SC",
                "seed": 1,
                "fps": 24,
                "base_resolution": [1080, 1920],
                "shots": [{"id": "s1", "module": "shots.s1", "frames": 10}],
            }
        ),
        encoding="utf-8",
    )
    film = load_film_config(film_dir)
    prof = film.resolve_profile("draft")
    sc = ShotCache(film_dir / "out")
    entry = sc.entry("s1", "fp_a", compute_encoding_fingerprint(prof))

    # Missing meta or wrong frame count -> invalid
    (film_dir / "out").mkdir(parents=True)
    entry.mkv_path.write_bytes(b"partial_bytes")
    assert not sc.is_valid(entry, 10, lambda _p: 10)

    # Frame count mismatch (interrupted encode) -> invalid
    entry.meta_path.write_text(
        json.dumps({"status": "complete", "cache_key": entry.cache_key, "expected_frames": 10}),
        encoding="utf-8",
    )
    assert not sc.is_valid(entry, 10, lambda _p: 4)
    assert sc.is_valid(entry, 10, lambda _p: 10)
