"""Compare procedural Shot 2 (`002_forgotten_observatory`) vs hybrid Shot 2 (Approach A & Approach B).

Usage:
  uv run python tools/compare_s02_hybrid.py
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.cache import PlateCache, compute_shared_engine_fingerprint, compute_shot_fingerprint
from core.compositor import linear_rgb_to_srgb_u8
from core.context import RenderContext
from core.execution import apply_cooperative_niceness, resolve_execution_profile
from core.exporter import _ffmpeg_encode_cmd, instantiate_shot, probe_video
from core.qa import save_contact_sheet, save_crop_png, save_still_png
from core.telemetry import ProcessTreeMonitor, sample_cpu_temp_c
from renderers.python2d.asset_prep import AssetPrepSpec, prepare_asset_batch
from tools.common import REPO_ROOT, resolve_film


def _measure_asset_prep(film_dir: Path, spec_path: Path) -> dict:
    raw_dir = film_dir / "assets" / "raw"
    prep_dir = film_dir / "assets" / "prepared"
    if not spec_path.exists():
        return {"prep_sec": 0.0, "assets_prepared": 0}
    spec_data = json.loads(spec_path.read_text(encoding="utf-8"))
    raw_items = spec_data["assets"] if isinstance(spec_data, dict) else spec_data

    def _to_spec(item: dict) -> AssetPrepSpec:
        target = item.get("target_size")
        overscan = item.get("overscan_px", [0, 0, 0, 0])
        chroma_h = item.get("chroma_hue_range", [42, 82])
        polys = tuple(tuple(tuple(float(v) for v in pt) for pt in poly) for poly in item.get("polygons", []))
        arch_raw = item.get("arch")
        arch = tuple(float(v) for v in arch_raw) if arch_raw is not None else None
        pivot_raw = item.get("pivot", [0.5, 0.5])
        return AssetPrepSpec(
            id=str(item["id"]),
            raw_relpath=str(item["raw_relpath"]),
            kind=str(item.get("kind", "cutout")),
            target_size=(int(target[0]), int(target[1])) if target is not None else None,
            overscan_px=(int(overscan[0]), int(overscan[1]), int(overscan[2]), int(overscan[3])),
            overscan_mode=str(item.get("overscan_mode", "transparent")),
            matte_mode=str(item.get("matte_mode", "existing_alpha")),
            chroma_hue_range=(int(chroma_h[0]), int(chroma_h[1])),
            chroma_sat_min=int(item.get("chroma_sat_min", 45)),
            chroma_val_min=int(item.get("chroma_val_min", 35)),
            softness_px=float(item.get("softness_px", 1.5)),
            decontaminate=bool(item.get("decontaminate", True)),
            decontaminate_radius=int(item.get("decontaminate_radius", 4)),
            polygons=polys,
            arch=arch,  # type: ignore[arg-type]
            invert_mask=bool(item.get("invert_mask", False)),
            pivot=(float(pivot_raw[0]), float(pivot_raw[1])),
            z_order=int(item.get("z_order", 0)),
            validate_alpha=bool(item.get("validate_alpha", True)),
        )

    specs = [_to_spec(it) for it in raw_items]
    with tempfile.TemporaryDirectory(prefix="s02_prep_bench_") as td:
        t0 = time.perf_counter()
        mf = prepare_asset_batch(
            "002_forgotten_observatory",
            specs,
            raw_root=raw_dir,
            prepared_root=Path(td) / "prepared",
            manifest_path=Path(td) / "asset_manifest.json",
            force=True,
        )
        prep_sec = time.perf_counter() - t0
    return {"prep_sec": round(prep_sec, 3), "assets_prepared": len(mf["assets"])}


def _render_variant(
    label: str,
    hybrid_dir: Path | None,
    out_dir: Path,
    *,
    hybrid_variant: str = "auto",
    hero_frame: int = 36,
    render_draft_mp4: bool = True,
) -> dict:
    film = resolve_film("002_forgotten_observatory")
    sc_base = film.shots[1]
    params = copy.deepcopy(sc_base.params)
    if hybrid_dir is not None:
        params["hybrid_dir"] = str(hybrid_dir)
        params["hybrid_variant"] = hybrid_variant

    prod_prof = film.resolve_profile("production")
    draft_prof = film.resolve_profile("draft")
    sh = compute_shared_engine_fingerprint(REPO_ROOT)

    temp_before = sample_cpu_temp_c()

    # 1. Production hero frame (cold + warm setup/frame timings & PSS/RSS)
    with tempfile.TemporaryDirectory(prefix=f"s02_{label}_") as td:
        fp = compute_shot_fingerprint(film, sc_base, prod_prof, sh) + f"_{label}"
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

    temp_after_hero = sample_cpu_temp_c()

    hero_path = out_dir / f"s02_{label}_hero.png"
    save_still_png(hero_rgb, hero_path)

    # Save 1:1 actual-pixel crops at production resolution (astrolabe + lantern)
    astro_crop_path = out_dir / f"s02_{label}_crop_astrolabe.png"
    lantern_crop_path = out_dir / f"s02_{label}_crop_lantern.png"
    save_crop_png(hero_rgb, 440, 660, 560, 620, astro_crop_path)
    save_crop_png(hero_rgb, 20, 960, 320, 360, lantern_crop_path)

    # 2. Complete 3-second (72f) draft MP4 (360x640 @ 24fps) + motion strip frames
    draft_mp4 = out_dir / f"s02_{label}_draft.mp4"
    draft_render_s = 0.0
    draft_frames = 0
    draft_peak_pss_mb = 0.0
    motion_frames: list = []
    motion_indices = (0, 12, 24, 36, 48, 60, 71)
    if render_draft_mp4:
        with tempfile.TemporaryDirectory(prefix=f"s02_draft_{label}_") as td_d:
            fp_d = compute_shot_fingerprint(film, sc_base, draft_prof, sh) + f"_{label}_draft"
            pc_d = PlateCache(Path(td_d), sc_base.id, fp_d, enabled=True)
            ctx_d = RenderContext(
                film.id, sc_base.id, sc_base.frames, film.seed, sc_base.seed_offset,
                draft_prof.width, draft_prof.height, draft_prof.fps, draft_prof.name, draft_prof.scale, fp_d, pc_d,
            )
            shot_d = instantiate_shot(film, sc_base)
            with ProcessTreeMonitor(os.getpid()) as mon_d:
                td0 = time.perf_counter()
                shot_d.setup(ctx_d, params)
                cmd = _ffmpeg_encode_cmd(draft_prof.width, draft_prof.height, draft_prof.fps, "22", "veryfast", draft_mp4, faststart=True)
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
                assert proc.stdin is not None
                for f in range(sc_base.frames):
                    lin_f = shot_d.frame(f, ctx_d)
                    if f in motion_indices:
                        motion_frames.append(lin_f)
                    proc.stdin.write(linear_rgb_to_srgb_u8(lin_f).tobytes())
                proc.stdin.close()
                if proc.wait() != 0:
                    raise RuntimeError(proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else "ffmpeg failed")
                draft_render_s = time.perf_counter() - td0
            draft_mem = mon_d.result()
            draft_peak_pss_mb = draft_mem.peak_pss_mb
        probe = probe_video(draft_mp4)
        draft_frames = probe.nb_decoded_frames

    temp_after_draft = sample_cpu_temp_c()

    if motion_frames:
        save_contact_sheet(
            motion_frames,
            [f"{label} f{idx:02d}" for idx in motion_indices],
            out_dir / f"s02_{label}_motion_strip.png",
        )

    return {
        "label": label,
        "hero_path": str(hero_path),
        "astro_crop_path": str(astro_crop_path),
        "lantern_crop_path": str(lantern_crop_path),
        "draft_mp4": str(draft_mp4),
        "draft_frames": draft_frames,
        "cold_setup_sec": round(cold_setup_s, 3),
        "warm_setup_sec": round(warm_setup_s, 3),
        "cold_frame_sec": round(cold_frame_s, 3),
        "warm_frame_sec": round(warm_frame_s, 3),
        "draft_72f_render_sec": round(draft_render_s, 3),
        "peak_pss_mb": mem.peak_pss_mb,
        "peak_rss_mb": mem.peak_rss_mb,
        "draft_peak_pss_mb": draft_peak_pss_mb,
        "min_system_avail_mb": mem.min_system_avail_mb,
        "cpu_temp_before_c": temp_before,
        "cpu_temp_after_hero_c": temp_after_hero,
        "cpu_temp_after_draft_c": temp_after_draft,
    }


def _build_crop_comparison_sheet(res_proc: dict, res_hyb: dict, out_path: Path) -> None:
    """Build 1:1 actual-pixel crop comparison sheet (top: astrolabe, bottom: lantern)."""
    with (
        Image.open(res_proc["astro_crop_path"]) as pa,
        Image.open(res_hyb["astro_crop_path"]) as ha,
        Image.open(res_proc["lantern_crop_path"]) as pl,
        Image.open(res_hyb["lantern_crop_path"]) as hl,
    ):
        w = pa.width + ha.width + 24
        h = pa.height + pl.height + 64
        canvas = Image.new("RGB", (w, h), (16, 17, 30))
        canvas.paste(pa, (8, 28))
        canvas.paste(ha, (pa.width + 16, 28))
        canvas.paste(pl, (8, pa.height + 52))
        canvas.paste(hl, (pa.width + 16, pa.height + 52))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 8), "Procedural Astrolabe (1:1)", fill=(220, 224, 240))
        draw.text((pa.width + 20, 8), "Hybrid Gouache Astrolabe (1:1)", fill=(245, 220, 165))
        draw.text((12, pa.height + 32), "Procedural Lantern (1:1)", fill=(220, 224, 240))
        draw.text((pa.width + 20, pa.height + 32), "Hybrid Gouache Lantern (1:1)", fill=(245, 220, 165))
        canvas.save(out_path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare procedural Shot 2 vs hybrid Shot 2")
    ap.add_argument("--prepared-dir", default=None, help="Override prepared assets directory")
    ap.add_argument("--out-dir", default=None, help="Override comparison output directory")
    args = ap.parse_args()

    exec_prof = resolve_execution_profile("laptop")
    apply_cooperative_niceness(exec_prof.default_nice)

    film_dir = resolve_film("002_forgotten_observatory").film_dir
    prep_dir = Path(args.prepared_dir) if args.prepared_dir else (film_dir / "assets" / "prepared")
    plate_png = prep_dir / "bg_observatory_plate.png"
    legacy_mid = prep_dir / "mid_observatory_workshop.png"
    if not plate_png.exists() and not legacy_mid.exists():
        print(f"MISSING_HYBRID_ASSET: Expected prepared asset at {plate_png} or {legacy_mid}")
        print("See films/002_forgotten_observatory/HYBRID_ASSET_INSTRUCTIONS.md to generate and prepare the plate.")
        sys.exit(2)

    rev_cmp = Path(args.out_dir) if args.out_dir else (film_dir / "review" / "hybrid_comparison")
    rev_cmp.mkdir(parents=True, exist_ok=True)

    spec_v024 = film_dir / "assets" / "prep_specs_v024.json"
    prep_stats = _measure_asset_prep(film_dir, spec_v024)

    res_proc = _render_variant("procedural", None, rev_cmp)
    res_hyb_a = _render_variant("hybrid_approach_a", prep_dir, rev_cmp, hybrid_variant="plate")

    results: dict = {
        "exec_profile": exec_prof.name,
        "asset_prep": prep_stats,
        "procedural": res_proc,
        "hybrid_approach_a_plate": res_hyb_a,
    }

    if (prep_dir / "bg_sky_moon.png").exists() and (prep_dir / "mid_observatory_workshop_poly.png").exists():
        res_hyb_b = _render_variant("hybrid_approach_b", prep_dir, rev_cmp, hybrid_variant="multiplane")
        results["hybrid_approach_b_multiplane"] = res_hyb_b

    # Canonical winning hybrid outputs: Approach B (2-layer multiplane) when available, else Approach A
    win_res = results.get("hybrid_approach_b_multiplane", res_hyb_a)
    selected_label = "hybrid_approach_b_multiplane" if "hybrid_approach_b_multiplane" in results else "hybrid_approach_a_plate"
    results["selected_hybrid_approach"] = selected_label

    # Copy canonical s02_hybrid_hero.png, s02_hybrid_draft.mp4, s02_hybrid_motion_strip.png
    Path(rev_cmp / "s02_hybrid_hero.png").write_bytes(Path(win_res["hero_path"]).read_bytes())
    Path(rev_cmp / "s02_hybrid_draft.mp4").write_bytes(Path(win_res["draft_mp4"]).read_bytes())
    win_strip = rev_cmp / f"s02_{win_res['label']}_motion_strip.png"
    if win_strip.exists():
        Path(rev_cmp / "s02_hybrid_motion_strip.png").write_bytes(win_strip.read_bytes())

    # Side-by-side comparison sheet (Procedural vs Winning Hybrid)
    with Image.open(res_proc["hero_path"]) as ip, Image.open(rev_cmp / "s02_hybrid_hero.png") as ih:
        sheet = Image.new("RGB", (1080, 960))
        sheet.paste(ip.resize((540, 960), Image.Resampling.LANCZOS), (0, 0))
        sheet.paste(ih.resize((540, 960), Image.Resampling.LANCZOS), (540, 0))
        sheet.save(rev_cmp / "s02_procedural_vs_hybrid_sheet.png")

    # 1:1 actual-pixel crop comparison sheet
    _build_crop_comparison_sheet(res_proc, win_res, rev_cmp / "s02_actual_pixel_crops.png")

    # Combined motion contact sheet (row 1: procedural, row 2: hybrid)
    with (
        Image.open(rev_cmp / "s02_procedural_motion_strip.png") as mp,
        Image.open(rev_cmp / "s02_hybrid_motion_strip.png") as mh,
    ):
        mw = max(mp.width, mh.width)
        combined = Image.new("RGB", (mw, mp.height + mh.height), (16, 17, 30))
        combined.paste(mp, (0, 0))
        combined.paste(mh, (0, mp.height))
        combined.save(rev_cmp / "s02_motion_contact_sheet.png")

    metrics_path = rev_cmp / "comparison_metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print("PREP      :", prep_stats)
    print("PROCEDURAL:", res_proc)
    print("APPROACH_A:", res_hyb_a)
    if "hybrid_approach_b_multiplane" in results:
        print("APPROACH_B:", results["hybrid_approach_b_multiplane"])
    print("SELECTED  :", selected_label)
    print("METRICS   :", metrics_path)


if __name__ == "__main__":
    main()
