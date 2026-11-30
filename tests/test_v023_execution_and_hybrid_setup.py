"""Tests for V0.2.3 laptop execution profile, safe cancellation/resumption, taste templates, and single-plate Shot 2 hybrid setup."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from core.cache import PlateCache
from core.context import RenderContext
from core.execution import (
    EXECUTION_PROFILES,
    CancellationController,
    RenderCancelledError,
    resolve_execution_profile,
)
from core.exporter import assemble_film, instantiate_shot, render_shot
from core.telemetry import sample_system_memory_mb
from tools.common import REPO_ROOT, resolve_film


def test_laptop_execution_profile_and_system_memory_sampling() -> None:
    prof = resolve_execution_profile("laptop")
    assert prof.workers == 1
    assert prof.memory_target_mb == 2560.0
    assert prof.pose_cache_max_entries == 2
    assert "laptop_burst" in EXECUTION_PROFILES and EXECUTION_PROFILES["laptop_burst"].workers == 2

    sys_mem = sample_system_memory_mb()
    assert sys_mem.mem_total_mb > 0.0
    assert sys_mem.mem_available_mb > 0.0
    assert sys_mem.swap_used_mb >= 0.0


def test_safe_cancellation_cleans_tmp_and_resumes_completed_shots(tmp_path: Path) -> None:
    # Copy lightweight 000_core_smoke_test film dir into tmp_path so out/ stays isolated
    import shutil

    src_film = REPO_ROOT / "films" / "000_core_smoke_test"
    tmp_film_dir = tmp_path / "000_smoke_cancel"
    shutil.copytree(src_film / "shots", tmp_film_dir / "shots")
    mf = json.loads((src_film / "film.json").read_text(encoding="utf-8"))
    for s in mf["shots"]:
        s["frames"] = 4  # Fast smoke duration for cancellation & resumption test
    (tmp_film_dir / "film.json").write_text(json.dumps(mf), encoding="utf-8")

    film = resolve_film(str(tmp_film_dir))
    prof = film.resolve_profile("draft")
    exec_prof = resolve_execution_profile("laptop")

    # Render shot 1 cleanly
    res1 = render_shot(film, film.shots[0], prof, REPO_ROOT, exec_profile=exec_prof)
    assert res1.cached is False and res1.mkv_path.exists()
    assert res1.min_system_avail_mb > 0.0

    # Cancel before shot 2 finishes -> raises RenderCancelledError cleanly with zero leftover .tmp files
    ctrl = CancellationController()
    ctrl.cancel()
    import pytest

    with pytest.raises(RenderCancelledError):
        assemble_film(film, prof, REPO_ROOT, exec_profile=exec_prof, cancel_token=ctrl)

    leftover_tmps = list((tmp_film_dir / "out").glob("*.tmp*"))
    assert leftover_tmps == []

    # Resumption without cancellation skips shot 1 (cached=True) and completes assembly
    mp4_path, results, probe = assemble_film(film, prof, REPO_ROOT, exec_profile=exec_prof)
    assert results[0].cached is True
    assert results[1].cached is False
    assert probe.nb_decoded_frames == 8 and mp4_path.exists()


def test_s02_single_plate_hybrid_fallback_uses_procedural_sky(tmp_path: Path) -> None:
    hdir = tmp_path / "prepared_single"
    hdir.mkdir()
    mid = np.zeros((160, 90, 4), dtype=np.uint8)
    mid[75:, :, :3] = [90, 72, 58]
    mid[75:, :, 3] = 255
    Image.fromarray(mid, mode="RGBA").save(hdir / "mid_observatory_workshop.png")

    film = resolve_film("002_forgotten_observatory")
    sc = film.shots[1]
    shot = instantiate_shot(film, sc)
    params = copy.deepcopy(sc.params)
    params["hybrid_dir"] = str(hdir)

    ctx = RenderContext(
        film.id, sc.id, sc.frames, film.seed, sc.seed_offset, 360, 640, 24, "draft", 360.0 / 1080.0,
        "single_plate_fp", PlateCache(tmp_path / "cache", sc.id, "single_plate_fp"),
    )
    shot.setup(ctx, params)
    assert getattr(shot, "_hybrid_mode", False) is True
    frame = shot.frame(20, ctx)
    assert frame.shape == (640, 360, 3) and frame.dtype == np.float32 and np.all(np.isfinite(frame))


def test_taste_template_and_observatory_prep_specs_valid_and_awaiting_raw() -> None:
    template = json.loads((REPO_ROOT / "workflows" / "7g-taste" / "art_direction_template.json").read_text(encoding="utf-8"))
    assert template["schema_version"] == "7g-taste/v0.1"
    assert set(template["dials"]) >= {
        "realism", "environmental_detail", "animation_intensity",
        "ink_outline_strength", "painted_texture_richness", "lighting_contrast",
    }

    prep_specs = json.loads((REPO_ROOT / "films" / "002_forgotten_observatory" / "assets" / "prep_specs.json").read_text(encoding="utf-8"))
    assert len(prep_specs["assets"]) == 1
    assert prep_specs["assets"][0]["id"] == "mid_observatory_workshop"
    assert prep_specs["assets"][0]["matte_mode"] == "arch"

    # When no user Gemini raw/prepared image exists, compare_s02_hybrid exits cleanly with code 2 (asset checkpoint)
    mid_prepared = REPO_ROOT / "films" / "002_forgotten_observatory" / "assets" / "prepared" / "mid_observatory_workshop.png"
    if not mid_prepared.exists():
        proc = subprocess.run([sys.executable, "tools/compare_s02_hybrid.py"], capture_output=True, text=True)
        assert proc.returncode == 2
        assert "MISSING_HYBRID_ASSET" in proc.stdout


def test_pose_cache_bypass_for_non_reusable_workloads(tmp_path: Path) -> None:
    from renderers.python2d import HeldPoseCache

    cache = HeldPoseCache(maxsize=2, enabled=False)
    a = cache.get_or_render(("k", 0), lambda: (0, 0, np.ones((4, 4, 4), dtype=np.float32)))
    b = cache.get_or_render(("k", 0), lambda: (0, 0, np.ones((4, 4, 4), dtype=np.float32)))
    assert len(cache) == 0
    assert cache.hits == 0 and cache.misses == 2
    assert a[2] is not b[2]

    # Shot 3 with active camera push/drift disables pose caching cleanly to avoid unused RAM retention
    film = resolve_film("002_forgotten_observatory")
    sc3 = film.shots[2]
    shot3 = instantiate_shot(film, sc3)
    ctx = RenderContext(
        film.id, sc3.id, sc3.frames, film.seed, sc3.seed_offset, 360, 640, 24, "draft", 360.0 / 1080.0,
        "s03_bypass_fp", PlateCache(tmp_path / "cache", sc3.id, "s03_bypass_fp"),
    )
    shot3.setup(ctx, sc3.params)
    assert shot3._pose_cache.enabled is False
    shot3.frame(48, ctx)
    shot3.frame(49, ctx)
    assert len(shot3._pose_cache) == 0

