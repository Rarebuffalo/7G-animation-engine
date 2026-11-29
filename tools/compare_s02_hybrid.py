"""Compare procedural Shot 2 (`002_forgotten_observatory`) vs local Gemini hybrid Shot 2.

Usage:
  uv run python tools/compare_s02_hybrid.py
"""

from __future__ import annotations

import copy
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.cache import PlateCache, compute_shared_engine_fingerprint, compute_shot_fingerprint
from core.compositor import linear_rgb_to_srgb_u8
from core.context import RenderContext
from core.exporter import _ffmpeg_encode_cmd, instantiate_shot, probe_video
from core.qa import save_still_png
from core.telemetry import ProcessTreeMonitor
from tools.common import REPO_ROOT, resolve_film


def _render_variant(label: str, hybrid_dir: Path | None, out_dir: Path, hero_frame: int = 36) -> dict:
    film = resolve_film("002_forgotten_observatory")
    sc_base = film.shots[1]
    params = copy.deepcopy(sc_base.params)
    if hybrid_dir is not None:
        params["hybrid_dir"] = str(hybrid_dir)

    prod_prof = film.resolve_profile("production")
    draft_prof = film.resolve_profile("draft")
    sh = compute_shared_engine_fingerprint(REPO_ROOT)

    # 1. Production hero frame (cold + warm setup/frame timings & PSS/RSS)
    with tempfile.TemporaryDirectory(prefix=f"s02_{label}_") as td:
        fp = compute_shot_fingerprint(film, sc_base, prod_prof, sh)
        pc = PlateCache(Path(td), sc_base.id, fp, enabled=True)
        ctx = RenderContext(
            film.id, sc_base.id, sc_base.frames, film.seed, sc_base.seed_offset,
            prod_prof.width, prod_prof.height, prod_prof.fps, prod_prof.name, prod_prof.scale, fp, pc,
        )
        shot_cold = instantiate_shot(film, sc_base)
        with ProcessTreeMonitor(os.getpid()) as mon:
            tc0 = time.perf_counter()
            shot_cold.setup(ctx, params)
            cold_setup_s = time.perf_counter() - tc0
            tf0 = time.perf_counter()
            hero_rgb = shot_cold.frame(hero_frame, ctx)
            cold_frame_s = time.perf_counter() - tf0

            shot_warm = instantiate_shot(film, sc_base)
            tw0 = time.perf_counter()
            shot_warm.setup(ctx, params)
            warm_setup_s = time.perf_counter() - tw0
            tf1 = time.perf_counter()
            _ = shot_warm.frame(hero_frame, ctx)
            warm_frame_s = time.perf_counter() - tf1
        mem = mon.result()

    hero_path = out_dir / f"s02_{label}_hero.png"
    save_still_png(hero_rgb, hero_path)

    # 2. Complete 3-second (72f) draft MP4 (360x640 @ 24fps)
    draft_mp4 = out_dir / f"s02_{label}_draft.mp4"
    with tempfile.TemporaryDirectory(prefix=f"s02_draft_{label}_") as td_d:
        fp_d = compute_shot_fingerprint(film, sc_base, draft_prof, sh)
        pc_d = PlateCache(Path(td_d), sc_base.id, fp_d, enabled=True)
        ctx_d = RenderContext(
            film.id, sc_base.id, sc_base.frames, film.seed, sc_base.seed_offset,
            draft_prof.width, draft_prof.height, draft_prof.fps, draft_prof.name, draft_prof.scale, fp_d, pc_d,
        )
        shot_d = instantiate_shot(film, sc_base)
        shot_d.setup(ctx_d, params)
        cmd = _ffmpeg_encode_cmd(draft_prof.width, draft_prof.height, draft_prof.fps, "22", "veryfast", draft_mp4, faststart=True)
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        for f in range(sc_base.frames):
            proc.stdin.write(linear_rgb_to_srgb_u8(shot_d.frame(f, ctx_d)).tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else "ffmpeg failed")
    probe = probe_video(draft_mp4)

    return {
        "label": label,
        "hero_path": str(hero_path),
        "draft_mp4": str(draft_mp4),
        "draft_frames": probe.nb_decoded_frames,
        "cold_setup_sec": round(cold_setup_s, 3),
        "warm_setup_sec": round(warm_setup_s, 3),
        "cold_frame_sec": round(cold_frame_s, 3),
        "warm_frame_sec": round(warm_frame_s, 3),
        "peak_pss_mb": mem.peak_pss_mb,
        "peak_rss_mb": mem.peak_rss_mb,
    }


def main() -> None:
    film_dir = resolve_film("002_forgotten_observatory").film_dir
    prep_dir = film_dir / "assets" / "prepared"
    mid_png = prep_dir / "mid_observatory_workshop.png"
    if not mid_png.exists():
        print(f"MISSING_HYBRID_ASSET: Expected prepared cutout at {mid_png}")
        print("See films/002_forgotten_observatory/HYBRID_ASSET_INSTRUCTIONS.md to generate and prepare the plate.")
        sys.exit(2)

    rev_cmp = film_dir / "review" / "hybrid_comparison"
    rev_cmp.mkdir(parents=True, exist_ok=True)

    res_proc = _render_variant("procedural", None, rev_cmp)
    res_hyb = _render_variant("hybrid", prep_dir, rev_cmp)

    # Side-by-side 1080x1920 comparison sheet (half-scale 540x960 panels)
    with Image.open(res_proc["hero_path"]) as ip, Image.open(res_hyb["hero_path"]) as ih:
        sheet = Image.new("RGB", (1080, 960))
        sheet.paste(ip.resize((540, 960), Image.Resampling.LANCZOS), (0, 0))
        sheet.paste(ih.resize((540, 960), Image.Resampling.LANCZOS), (540, 0))
        sheet.save(rev_cmp / "s02_procedural_vs_hybrid_sheet.png")

    print("PROCEDURAL:", res_proc)
    print("HYBRID    :", res_hyb)
    print("SHEET     :", rev_cmp / "s02_procedural_vs_hybrid_sheet.png")


if __name__ == "__main__":
    main()
