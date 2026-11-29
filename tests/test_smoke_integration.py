"""Integration tests covering V0.1 rendering, determinism, caching, FFmpeg errors, and FFprobe."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from core.cache import clear_film_cache, inspect_film_cache
from core.config import load_film_config
from core.exporter import (
    FFmpegError,
    assemble_film,
    probe_video,
    render_shot,
    render_single_frame,
)
from core.qa import save_contact_sheet, save_crop_png, save_still_png

REPO_ROOT = Path(__file__).resolve().parent.parent
SMOKE_FILM = REPO_ROOT / "films" / "000_core_smoke_test"


def _copy_smoke_film(tmp_path: Path) -> Path:
    dst = tmp_path / "000_core_smoke_test"
    shutil.copytree(
        SMOKE_FILM,
        dst,
        ignore=shutil.ignore_patterns("cache", "out", "dist", "qa", "__pycache__"),
    )
    return dst


def test_random_order_and_single_frame_determinism(tmp_path: Path) -> None:
    film_dir = _copy_smoke_film(tmp_path)
    film = load_film_config(film_dir)

    # Render frames in shuffled order vs sequential order
    order_a = [115, 0, 60, 27, 89, 59]
    order_b = [0, 27, 59, 60, 89, 115]

    out_a = {f: render_single_frame(film, "draft", f, REPO_ROOT)[0] for f in order_a}
    clear_film_cache(film_dir)
    out_b = {f: render_single_frame(film, "draft", f, REPO_ROOT)[0] for f in order_b}

    for f in order_a:
        assert np.array_equal(out_a[f], out_b[f]), f"Frame {f} differed across execution orders"

    # Also test QA still / 1:1 crop / contact sheet generation
    still_path = save_still_png(out_a[27], film_dir / "qa" / "f27.png")
    crop_path = save_crop_png(out_a[27], 80, 120, 120, 120, film_dir / "qa" / "f27_crop.png")
    sheet_path = save_contact_sheet([out_a[0], out_a[60]], ["s01", "s02"], film_dir / "qa" / "sheet.png")
    assert still_path.exists() and crop_path.exists() and sheet_path.exists()


def test_independent_shot_render_cache_reuse_and_selective_invalidation(tmp_path: Path) -> None:
    film_dir = _copy_smoke_film(tmp_path)
    film = load_film_config(film_dir)
    prof = film.resolve_profile("draft")

    # 1. Cold render of s01 and s02
    r1 = render_shot(film, film.shots[0], prof, REPO_ROOT, workers=1)
    r2 = render_shot(film, film.shots[1], prof, REPO_ROOT, workers=1)
    assert not r1.cached and not r2.cached
    assert r1.frames == 60 and r2.frames == 60

    # 2. Warm render reuses cached shots
    r1_warm = render_shot(film, film.shots[0], prof, REPO_ROOT, workers=1)
    r2_warm = render_shot(film, film.shots[1], prof, REPO_ROOT, workers=1)
    assert r1_warm.cached and r2_warm.cached

    # 3. Editing s01 source invalidates ONLY s01, keeping s02 cached
    s1_path = film_dir / "shots" / "s01_gear_field.py"
    s1_path.write_text(s1_path.read_text(encoding="utf-8") + "\n# harmless edit\n", encoding="utf-8")

    r1_after = render_shot(film, film.shots[0], prof, REPO_ROOT, workers=1)
    r2_after = render_shot(film, film.shots[1], prof, REPO_ROOT, workers=1)
    assert not r1_after.cached
    assert r2_after.cached

    status = inspect_film_cache(film_dir)
    assert len(status["shots"]) == 2


def test_ffmpeg_failure_is_reported_clearly(tmp_path: Path) -> None:
    film_dir = _copy_smoke_film(tmp_path)
    film = load_film_config(film_dir)
    prof = film.resolve_profile("draft")

    # Script mimicking a failing ffmpeg writing diagnostic stderr and exiting 2
    bad_ff = tmp_path / "bad_ffmpeg.sh"
    bad_ff.write_text("#!/bin/sh\necho 'simulated encoder error' >&2\nexit 2\n", encoding="utf-8")
    bad_ff.chmod(0o755)

    with pytest.raises(FFmpegError) as exc_info:
        render_shot(film, film.shots[0], prof, REPO_ROOT, ffmpeg_bin=str(bad_ff))
    assert exc_info.value.returncode == 2
    assert "simulated encoder error" in str(exc_info.value)
    # Interrupted / failed render must leave no cached MKV or valid .meta.json
    assert not (film_dir / "out" / "s01_gear_field.mkv").exists()
    assert not (film_dir / "out" / "s01_gear_field.meta.json").exists()


def test_end_to_end_draft_assembly_and_ffprobe_verification(tmp_path: Path) -> None:
    film_dir = _copy_smoke_film(tmp_path)
    film = load_film_config(film_dir)
    prof = film.resolve_profile("draft")

    mp4_path, results, probe = assemble_film(film, prof, REPO_ROOT, workers=2)
    assert mp4_path.exists()
    assert len(results) == 2
    assert probe.width == 360
    assert probe.height == 640
    assert probe.codec_name == "h264"
    assert probe.pix_fmt == "yuv420p"
    assert probe.r_frame_rate == "24/1"
    assert probe.nb_frames == 120
    assert probe.duration_sec == pytest.approx(5.0, abs=0.05)
    assert probe.color_space == "bt709"
    assert probe.color_primaries == "bt709"
    assert probe.color_transfer == "bt709"
    assert probe.color_range == "tv"

    # Re-probe directly to confirm
    assert probe_video(mp4_path).nb_frames == 120
