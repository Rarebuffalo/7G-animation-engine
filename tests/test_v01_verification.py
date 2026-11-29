"""Verification tests for V0.1 fixes: zscale BT.709 transfer accuracy, PSS telemetry, locking, and MP determinism."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np
import pytest

from core.cache import PlateCache, ShotCache, compute_encoding_fingerprint
from core.color import srgb_to_linear
from core.config import QualityProfile, load_film_config
from core.exporter import (
    FFmpegError,
    _ffmpeg_encode_cmd,
    assemble_film,
    build_render_context,
    instantiate_shot,
    probe_video,
    render_shot,
    render_single_frame,
)
from core.shot import validate_frame_output
from core.telemetry import ProcessTreeMonitor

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


def test_ffmpeg_srgb_to_bt709_transfer_and_metadata_separately(tmp_path: Path) -> None:
    # Build 64x64 test frame: grayscale ramp + pure RGB + mid-gray patches
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    ramp_vals = [0, 32, 64, 128, 192, 255]
    for i, v in enumerate(ramp_vals):
        img[:32, i * 10 : (i + 1) * 10] = [v, v, v]
    img[32:, :16] = [255, 0, 0]
    img[32:, 16:32] = [0, 255, 0]
    img[32:, 32:48] = [0, 0, 255]
    img[32:, 48:] = [128, 128, 128]

    mp4 = tmp_path / "color_verify.mp4"
    cmd = _ffmpeg_encode_cmd(64, 64, 24, "1", "ultrafast", mp4, faststart=True)
    subprocess.run(cmd, input=img.tobytes(), check=True)

    # 1. Verify stream metadata separately
    probe = probe_video(mp4)
    assert probe.pix_fmt == "yuv420p"
    assert probe.color_range == "tv"
    assert probe.color_space == "bt709"
    assert probe.color_transfer == "bt709"
    assert probe.color_primaries == "bt709"
    assert probe.nb_decoded_frames == 1

    # 2. Verify actual decoded pixel values after inverse BT.709 -> sRGB conversion
    dec = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(mp4),
            "-vf",
            "zscale=tin=709:min=709:pin=709:rin=tv:t=iec61966-2-1:m=gbr:p=709:r=full",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gbrp",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    gbr = np.frombuffer(dec.stdout, dtype=np.uint8).reshape(3, 64, 64)
    decoded = np.stack([gbr[2], gbr[0], gbr[1]], axis=-1)

    for i, expected in enumerate(ramp_vals):
        got = decoded[16, i * 10 + 5]
        assert np.all(np.abs(got.astype(int) - expected) <= 2), f"Ramp {expected} -> {got.tolist()}"

    assert np.all(np.abs(decoded[48, 8].astype(int) - np.array([255, 0, 0])) <= 2)
    assert np.all(np.abs(decoded[48, 24].astype(int) - np.array([0, 255, 0])) <= 2)
    assert np.all(np.abs(decoded[48, 40].astype(int) - np.array([0, 0, 255])) <= 2)
    assert np.all(np.abs(decoded[48, 56].astype(int) - np.array([128, 128, 128])) <= 2)


def test_deterministic_multiprocessing_and_order_parity(tmp_path: Path) -> None:
    film_dir = _copy_smoke_film(tmp_path)
    film = load_film_config(film_dir)
    prof = film.resolve_profile("draft")
    shot_cfg = film.shots[0]

    # Sequential in-process reference for 6 frames
    ctx = build_render_context(film, shot_cfg, prof, REPO_ROOT, use_cache=True)
    shot = instantiate_shot(film, shot_cfg)
    shot.setup(ctx, shot_cfg.params)
    seq_frames = [validate_frame_output(shot.frame(f, ctx), ctx) for f in (0, 7, 15, 29, 44, 59)]

    # Shuffled single-frame execution
    for f, expected in zip((59, 0, 44, 7, 29, 15), [seq_frames[i] for i in (5, 0, 4, 1, 3, 2)]):
        fr, _, _, _ = render_single_frame(film, "draft", f, REPO_ROOT, use_cache=True)
        assert np.array_equal(fr, expected)

    # Compare encoded shot outputs across workers=1, workers=2, workers=4 (must yield identical decoded frames)
    decoded_by_workers = {}
    for w in (1, 2, 4):
        res = render_shot(film, shot_cfg, prof, REPO_ROOT, workers=w, force=True)
        assert res.peak_pss_mb > 0.0 and res.peak_rss_mb >= res.peak_pss_mb
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(res.mkv_path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True,
            check=True,
        ).stdout
        decoded_by_workers[w] = raw
    assert decoded_by_workers[1] == decoded_by_workers[2] == decoded_by_workers[4]


def test_concurrent_plate_cache_and_compact_f16(tmp_path: Path) -> None:
    builds = 0
    lock = threading.Lock()

    def build_plate() -> np.ndarray:
        nonlocal builds
        with lock:
            builds += 1
        return np.linspace(0.0, 1.0, 128 * 128 * 3, dtype=np.float32).reshape(128, 128, 3)

    results: list[np.ndarray] = []

    def worker() -> None:
        pc = PlateCache(tmp_path / "cache", "s01", "fp_conc")
        arr = pc.get_or_build("shared", build_plate, compact_f16=True)
        results.append(arr)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert builds == 1
    assert len(results) == 6
    expected = build_plate()
    for arr in results:
        assert arr.dtype == np.float32
        assert np.array_equal(arr, results[0])
        assert np.allclose(arr, expected, atol=5e-4)


def test_encoding_fingerprint_invalidation_and_stream_compat_guard(tmp_path: Path) -> None:
    film_dir = _copy_smoke_film(tmp_path)
    film = load_film_config(film_dir)
    prof_draft = film.resolve_profile("draft")
    prof_preview = film.resolve_profile("preview")

    assert compute_encoding_fingerprint(prof_draft) != compute_encoding_fingerprint(prof_preview)

    # Render s01 in draft and s02 in preview -> assemble_film in draft must detect mismatch if forced/tampered
    r1 = render_shot(film, film.shots[0], prof_draft, REPO_ROOT, workers=1)
    assert not r1.cached
    # Alter encoding params -> ShotCache must not accept old entry
    custom_prof = QualityProfile(name="draft", width=360, height=640, fps=24, crf="14", preset="veryfast")
    r1_new = render_shot(film, film.shots[0], custom_prof, REPO_ROOT, workers=1)
    assert not r1_new.cached

    # Confirm ProcessTreeMonitor works directly
    with ProcessTreeMonitor() as mon:
        _ = srgb_to_linear(np.ones((128, 128, 3), dtype=np.float32) * 0.5)
    sample = mon.result()
    assert sample.peak_pss_mb > 0.0 and sample.max_processes >= 1

    # Confirm stream mismatch detection during assembly when an incompatible MKV is substituted
    mp4, _, probe = assemble_film(film, prof_draft, REPO_ROOT, workers=1)
    assert probe.nb_decoded_frames == 120
    # Replace s02.mkv with preview-resolution MKV while keeping s01 at draft without re-rendering
    render_shot(film, film.shots[1], prof_preview, REPO_ROOT, workers=1, force=True)
    # Tamper s02.meta.json cache_key so assemble tries to concat draft s01 + preview s02
    entry_s2 = ShotCache(film_dir / "out").entry(
        film.shots[1].id,
        build_render_context(film, film.shots[1], prof_draft, REPO_ROOT).shot_fingerprint,
        compute_encoding_fingerprint(prof_draft),
    )
    entry_s2.meta_path.write_text(
        json.dumps(
            {
                "status": "complete",
                "cache_key": entry_s2.cache_key,
                "expected_frames": 60,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FFmpegError, match="Stream mismatch"):
        assemble_film(film, prof_draft, REPO_ROOT, workers=1)
