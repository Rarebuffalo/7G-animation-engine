"""Unit tests for film manifest validation and canonical 24 FPS timeline mapping."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.config import CANONICAL_FPS, FilmConfigError, load_film_config
from core.timeline import Timeline, TimelineError


def _write_manifest(tmp_path: Path, payload: dict) -> Path:
    film_dir = tmp_path / "sample_film"
    (film_dir / "shots").mkdir(parents=True, exist_ok=True)
    (film_dir / "shots" / "s1.py").write_text("# dummy\n", encoding="utf-8")
    (film_dir / "shots" / "s2.py").write_text("# dummy\n", encoding="utf-8")
    m = film_dir / "film.json"
    m.write_text(json.dumps(payload), encoding="utf-8")
    return film_dir


def test_manifest_rejects_invalid_configs(tmp_path: Path) -> None:
    base = {
        "id": "demo",
        "title": "Demo",
        "seed": 42,
        "fps": 24,
        "base_resolution": [1080, 1920],
        "shots": [
            {"id": "s1", "module": "shots.s1", "frames": 60},
            {"id": "s2", "module": "shots.s2", "frames": 60},
        ],
    }

    # Odd dimensions rejected (yuv420p safety)
    bad_dim = {**base, "base_resolution": [1081, 1920]}
    with pytest.raises(FilmConfigError):
        load_film_config(_write_manifest(tmp_path / "odd", bad_dim))

    # Non-positive dimensions rejected
    zero_dim = {**base, "base_resolution": [0, 1920]}
    with pytest.raises(FilmConfigError):
        load_film_config(_write_manifest(tmp_path / "zero", zero_dim))

    # Non-positive frame counts rejected
    bad_frames = {**base, "shots": [{"id": "s1", "module": "shots.s1", "frames": 0}]}
    with pytest.raises(FilmConfigError):
        load_film_config(_write_manifest(tmp_path / "frames0", bad_frames))

    # Duplicate shot IDs rejected
    dup_ids = {
        **base,
        "shots": [
            {"id": "s1", "module": "shots.s1", "frames": 60},
            {"id": "s1", "module": "shots.s2", "frames": 60},
        ],
    }
    with pytest.raises(FilmConfigError):
        load_film_config(_write_manifest(tmp_path / "dup", dup_ids))

    # Malformed JSON rejected
    bad_dir = tmp_path / "bad_json"
    bad_dir.mkdir()
    (bad_dir / "film.json").write_text("{not valid json", encoding="utf-8")
    with pytest.raises(FilmConfigError):
        load_film_config(bad_dir)

    # Non-24 FPS rejected in V0.1
    bad_fps = {**base, "fps": 12}
    with pytest.raises(FilmConfigError):
        load_film_config(_write_manifest(tmp_path / "fps12", bad_fps))


def test_timeline_boundaries_and_profiles_preserve_duration(tmp_path: Path) -> None:
    payload = {
        "id": "demo",
        "title": "Demo",
        "seed": 7,
        "fps": 24,
        "base_resolution": [1080, 1920],
        "shots": [
            {"id": "s1", "module": "shots.s1", "frames": 60},
            {"id": "s2", "module": "shots.s2", "frames": 60},
        ],
    }
    film = load_film_config(_write_manifest(tmp_path, payload))
    tl = Timeline(film)

    assert tl.total_frames == 120
    assert tl.duration_sec == pytest.approx(5.0)

    sp0, lf0 = tl.resolve_frame(0)
    assert sp0.shot_id == "s1" and lf0 == 0
    sp59, lf59 = tl.resolve_frame(59)
    assert sp59.shot_id == "s1" and lf59 == 59
    sp60, lf60 = tl.resolve_frame(60)
    assert sp60.shot_id == "s2" and lf60 == 0
    sp119, lf119 = tl.resolve_frame(119)
    assert sp119.shot_id == "s2" and lf119 == 59

    with pytest.raises(TimelineError):
        tl.resolve_frame(-1)
    with pytest.raises(TimelineError):
        tl.resolve_frame(120)

    # All quality profiles share canonical 24 FPS and 5.0s duration
    for q, dims in (("draft", (360, 640)), ("preview", (540, 960)), ("production", (1080, 1920))):
        prof = film.resolve_profile(q)
        assert (prof.width, prof.height) == dims
        assert prof.fps == CANONICAL_FPS
        assert tl.total_frames / prof.fps == pytest.approx(5.0)
