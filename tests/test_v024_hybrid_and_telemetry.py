"""Tests for V0.2.4 hybrid Shot 2 modes, polygon_extend prep, telemetry, and 7G Taste art direction."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from core.cache import PlateCache
from core.context import RenderContext
from core.exporter import instantiate_shot
from core.telemetry import sample_cpu_temp_c
from renderers.python2d.asset_prep import AssetPrepSpec, extend_polygon_background_rgb, prepare_asset
from tools.common import REPO_ROOT, resolve_film


def test_sample_cpu_temp_c_returns_none_or_plausible_celsius() -> None:
    temp = sample_cpu_temp_c()
    assert temp is None or (isinstance(temp, float) and 5.0 <= temp <= 130.0)


def test_polygon_extend_preserves_interior_and_fills_exterior(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    prep_dir = tmp_path / "prepared"
    raw_dir.mkdir()
    img = np.zeros((120, 80, 3), dtype=np.uint8)
    img[:, :] = [200, 40, 40]  # outer wall color that should be replaced
    img[20:90, 20:60] = [35, 72, 130]  # interior sky color
    from PIL import Image

    Image.fromarray(img, mode="RGB").save(raw_dir / "src.png")
    poly = ((0.25, 0.167), (0.75, 0.167), (0.75, 0.75), (0.25, 0.75))

    ext = extend_polygon_background_rgb(img, polygons=(poly,), erode_px=2)
    assert ext.shape == img.shape
    # Exterior top-left corner should now be sky blue rather than outer wall red
    assert int(ext[5, 5, 2]) > int(ext[5, 5, 0])

    spec = AssetPrepSpec(
        id="sky_ext",
        raw_relpath="src.png",
        kind="plate",
        matte_mode="polygon_extend",
        polygons=(poly,),
        decontaminate_radius=2,
        target_size=(80, 120),
        validate_alpha=False,
    )
    entry = prepare_asset(spec, raw_root=raw_dir, prepared_root=prep_dir)
    assert entry["matte_mode"] == "polygon_extend"
    assert (prep_dir / "sky_ext.png").exists()


def test_s02_hybrid_approach_a_and_b_render_deterministically(tmp_path: Path) -> None:
    film = resolve_film("002_forgotten_observatory")
    prep_dir = film.film_dir / "assets" / "prepared"
    assert (prep_dir / "bg_observatory_plate.png").exists()
    assert (prep_dir / "bg_sky_moon.png").exists()
    assert (prep_dir / "mid_observatory_workshop_poly.png").exists()

    sc = film.shots[1]
    for variant in ("plate", "multiplane"):
        params = copy.deepcopy(sc.params)
        params["hybrid_dir"] = str(prep_dir)
        params["hybrid_variant"] = variant

        ctx = RenderContext(
            film.id, sc.id, sc.frames, film.seed, sc.seed_offset,
            360, 640, 24, "draft", 360.0 / 1080.0,
            f"v024_{variant}_fp", PlateCache(tmp_path / variant, sc.id, f"v024_{variant}_fp"),
        )
        shot_a = instantiate_shot(film, sc)
        shot_a.setup(ctx, params)
        assert getattr(shot_a, "_hybrid_variant") == variant
        f0 = shot_a.frame(0, ctx)
        f24 = shot_a.frame(24, ctx)

        shot_b = instantiate_shot(film, sc)
        shot_b.setup(ctx, params)
        f24_repeat = shot_b.frame(24, ctx)

        assert f0.shape == (640, 360, 3) and f0.dtype == np.float32
        assert np.all(np.isfinite(f0)) and np.all(np.isfinite(f24))
        assert np.allclose(f24, f24_repeat, atol=1e-6)
        assert float(np.mean(np.abs(f24 - f0))) > 1e-4


def test_observatory_art_direction_and_v024_docs_present() -> None:
    ad = json.loads((REPO_ROOT / "films" / "002_forgotten_observatory" / "art_direction.json").read_text(encoding="utf-8"))
    assert ad["schema_version"] == "7g-taste/v0.1"
    assert ad["dials"]["painted_texture_richness"] >= 8
    assert (REPO_ROOT / "docs" / "research" / "CHARACTER_ASSET_GENERATION_PLAN_V024.md").exists()
