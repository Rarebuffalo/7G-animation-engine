"""Verification tests for V0.2.1 Forgotten Observatory shots, hybrid asset loader, and delivery export."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
from PIL import Image

from core.cache import PlateCache
from core.context import RenderContext
from core.exporter import export_delivery_mp4, instantiate_shot, render_single_frame
from core.timeline import Timeline
from renderers.python2d.assets import load_rgba_asset, load_srgb_plate
from tools.common import REPO_ROOT, resolve_film


def test_forgotten_observatory_timeline_and_four_shot_draft_smoke() -> None:
    film = resolve_film("002_forgotten_observatory")
    tl = Timeline(film)
    assert tl.total_frames == 360
    assert tl.duration_sec == 15.0
    assert [sp.shot_id for sp in tl.spans] == [
        "s01_exterior_observatory",
        "s02_interior_reveal",
        "s03_mechanical_awakening",
        "s04_the_discovery",
    ]
    assert [sp.frames for sp in tl.spans] == [72, 72, 96, 120]

    for sp in tl.spans:
        gf = sp.start_frame + sp.frames // 2
        f1, _, sid, _ = render_single_frame(film, "draft", gf, REPO_ROOT, use_cache=True)
        f2, _, _, _ = render_single_frame(film, "draft", gf, REPO_ROOT, use_cache=True)
        assert sid == sp.shot_id
        assert f1.shape == (640, 360, 3) and f1.dtype == np.float32
        assert np.all(np.isfinite(f1))
        assert np.array_equal(f1, f2)


def test_hybrid_local_asset_loader_and_s02_hybrid_integration(tmp_path: Path) -> None:
    hdir = tmp_path / "hybrid_probe"
    hdir.mkdir(parents=True, exist_ok=True)
    bg = np.full((128, 72, 3), 120, dtype=np.uint8)
    bg[:, :, 2] = 210
    Image.fromarray(bg, mode="RGB").save(hdir / "bg_sky_moon.png")

    mid = np.zeros((128, 72, 4), dtype=np.uint8)
    mid[70:, :, :3] = [80, 60, 50]
    mid[70:, :, 3] = 255
    Image.fromarray(mid, mode="RGBA").save(hdir / "mid_observatory_workshop.png")

    fg = np.zeros((128, 72, 4), dtype=np.uint8)
    fg[:, :8, :3] = [20, 20, 40]
    fg[:, :8, 3] = 200
    Image.fromarray(fg, mode="RGBA").save(hdir / "fg_silhouette_frame.png")

    bg_lin = load_srgb_plate(hdir / "bg_sky_moon.png", (72, 128))
    assert bg_lin.shape == (128, 72, 3) and bg_lin.dtype == np.float32
    assert float(bg_lin[0, 0, 2]) > float(bg_lin[0, 0, 0])

    fg_lin = load_rgba_asset(hdir / "fg_silhouette_frame.png")
    assert fg_lin.shape == (128, 72, 4) and fg_lin.dtype == np.float32
    assert np.all(fg_lin[..., :3] <= fg_lin[..., 3:4] + 1e-5)
    assert float(fg_lin[0, 20, 3]) == 0.0

    # Exercise s02_interior_reveal Shot cleanly in hybrid mode using temp PNG layers
    film = resolve_film("002_forgotten_observatory")
    s02_cfg = film.shots[1]
    shot = instantiate_shot(film, s02_cfg)
    params = copy.deepcopy(s02_cfg.params)
    params["hybrid_dir"] = str(hdir)

    ctx = RenderContext(
        film_id=film.id,
        shot_id=s02_cfg.id,
        shot_frames=s02_cfg.frames,
        film_seed=film.seed,
        shot_seed_offset=s02_cfg.seed_offset,
        width=360,
        height=640,
        fps=24,
        quality="draft",
        scale=360.0 / 1080.0,
        shot_fingerprint="hybrid_test_fp",
        cache=PlateCache(tmp_path / "cache", s02_cfg.id, "hybrid_test_fp"),
    )
    shot.setup(ctx, params)
    assert getattr(shot, "_hybrid_mode", False) is True
    out = shot.frame(12, ctx)
    assert out.shape == (640, 360, 3) and out.dtype == np.float32 and np.all(np.isfinite(out))


def test_delivery_mp4_export_preserves_bt709_and_frames(tmp_path: Path) -> None:
    import subprocess

    mini_master = tmp_path / "mini_master.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=0x446699:s=180x320:r=24:d=0.5",
            "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
            "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            str(mini_master),
        ],
        check=True,
    )
    out_deliv = tmp_path / "001_delivery.mp4"
    deliv_path, probe = export_delivery_mp4(mini_master, out_deliv, crf="24", preset="veryfast")
    assert deliv_path.exists()
    assert probe.nb_decoded_frames == 12
    assert probe.color_space == "bt709" and probe.color_transfer == "bt709" and probe.color_primaries == "bt709"


def test_bidirectional_multi_film_switching() -> None:
    """Verify in-process sequential film switching works in all directions across 000 <-> 002 <-> 001."""
    sequence = [
        ("000_core_smoke_test", 0),
        ("002_forgotten_observatory", 0),
        ("001_midnight_astrolabe", 0),
        ("002_forgotten_observatory", 144),
        ("000_core_smoke_test", 12),
    ]
    for fid, gf in sequence:
        film = resolve_film(fid)
        fr, _, _, _ = render_single_frame(film, "draft", gf, REPO_ROOT, use_cache=True)
        assert fr.shape == (640, 360, 3) and np.all(np.isfinite(fr))
