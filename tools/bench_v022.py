"""Reproducible multi-frame benchmark and pixel-diff harness for V0.2.2 optimizations.

Usage:
  uv run python tools/bench_v022.py --save-baseline docs/benchmarks/baseline_frames --out docs/benchmarks/v022_baseline.json
  uv run python tools/bench_v022.py --compare-baseline docs/benchmarks/baseline_frames --out docs/benchmarks/v022_opt_a.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.cache import PlateCache, compute_shared_engine_fingerprint, compute_shot_fingerprint
from core.compositor import linear_rgb_to_srgb_u8
from core.context import RenderContext
from core.exporter import instantiate_shot
from core.qa import save_still_png
from core.telemetry import ProcessTreeMonitor
from tools.common import REPO_ROOT, resolve_film

WORKLOADS: list[tuple[str, int, list[int]]] = [
    ("001_midnight_astrolabe", 0, [12, 60, 108]),
    ("002_forgotten_observatory", 0, [10, 36, 62]),
    ("002_forgotten_observatory", 1, [10, 36, 62]),
    ("002_forgotten_observatory", 2, [16, 48, 49, 80]),
    ("002_forgotten_observatory", 3, [18, 60, 102]),
]


def _dir_size_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def run_benchmark(
    save_dir: Path | None = None,
    compare_dir: Path | None = None,
    diff_dir: Path | None = None,
) -> dict:
    from PIL import Image

    shared_hash = compute_shared_engine_fingerprint(REPO_ROOT)
    rows: list[dict] = []

    for film_id, shot_idx, frames in WORKLOADS:
        film = resolve_film(film_id)
        shot_cfg = film.shots[shot_idx]
        prof = film.resolve_profile("production")
        shot_fp = compute_shot_fingerprint(film, shot_cfg, prof, shared_hash)

        with tempfile.TemporaryDirectory(prefix=f"b022_{film_id}_{shot_cfg.id}_") as td:
            cache_root = Path(td) / "cache"

            # 1. Cold setup
            shot_c = instantiate_shot(film, shot_cfg)
            pc_c = PlateCache(cache_root=cache_root, shot_id=shot_cfg.id, shot_fingerprint=shot_fp, enabled=True)
            ctx_c = RenderContext(
                film_id=film.id, shot_id=shot_cfg.id, shot_frames=shot_cfg.frames,
                film_seed=film.seed, shot_seed_offset=shot_cfg.seed_offset,
                width=prof.width, height=prof.height, fps=prof.fps,
                quality=prof.name, scale=prof.scale, shot_fingerprint=shot_fp, cache=pc_c,
            )
            with ProcessTreeMonitor(os.getpid()) as mon_c:
                t0 = time.perf_counter()
                shot_c.setup(ctx_c, shot_cfg.params)
                cold_setup_s = time.perf_counter() - t0
                _ = shot_c.frame(frames[0], ctx_c)
            mem_c = mon_c.result()

            # 2. Warm setup + repeated multi-frame renders (2 passes over representative frame list)
            warm_setup_times: list[float] = []
            warm_frame_times: list[float] = []
            saved_outputs: dict[int, np.ndarray] = {}

            with ProcessTreeMonitor(os.getpid()) as mon_w:
                for rep in range(2):
                    shot_w = instantiate_shot(film, shot_cfg)
                    pc_w = PlateCache(cache_root=cache_root, shot_id=shot_cfg.id, shot_fingerprint=shot_fp, enabled=True)
                    ctx_w = RenderContext(
                        film_id=film.id, shot_id=shot_cfg.id, shot_frames=shot_cfg.frames,
                        film_seed=film.seed, shot_seed_offset=shot_cfg.seed_offset,
                        width=prof.width, height=prof.height, fps=prof.fps,
                        quality=prof.name, scale=prof.scale, shot_fingerprint=shot_fp, cache=pc_w,
                    )
                    ts0 = time.perf_counter()
                    shot_w.setup(ctx_w, shot_cfg.params)
                    warm_setup_times.append(time.perf_counter() - ts0)

                    for lf in frames:
                        tf0 = time.perf_counter()
                        lin = shot_w.frame(lf, ctx_w)
                        _ = linear_rgb_to_srgb_u8(lin)
                        warm_frame_times.append(time.perf_counter() - tf0)
                        if rep == 0:
                            saved_outputs[lf] = lin
            mem_w = mon_w.result()
            cache_bytes = _dir_size_bytes(cache_root)

        # Optional baseline save / pre-encoding float32 + sRGB comparison
        diff_stats: list[dict] = []
        for lf, lin in saved_outputs.items():
            tag = f"{film_id}__{shot_cfg.id}__f{lf:04d}"
            if save_dir is not None:
                save_dir.mkdir(parents=True, exist_ok=True)
                np.save(save_dir / f"{tag}.npy", lin.astype(np.float32))
                save_still_png(lin, save_dir / f"{tag}.png")

            if compare_dir is not None:
                ref_path = compare_dir / f"{tag}.npy"
                if ref_path.exists():
                    ref_lin = np.load(ref_path)
                    abs_d = np.abs(lin.astype(np.float32) - ref_lin.astype(np.float32))
                    u8_cur = linear_rgb_to_srgb_u8(lin)
                    u8_ref = linear_rgb_to_srgb_u8(ref_lin)
                    u8_diff = np.abs(u8_cur.astype(np.int16) - u8_ref.astype(np.int16))
                    changed_u8 = int(np.any(u8_diff > 0, axis=2).sum())
                    total_px = u8_cur.shape[0] * u8_cur.shape[1]
                    max_f32 = float(abs_d.max())
                    max_u8 = int(u8_diff.max())
                    if diff_dir is not None and max_u8 > 0:
                        diff_dir.mkdir(parents=True, exist_ok=True)
                        amp = np.clip(u8_diff * 24, 0, 255).astype(np.uint8)
                        Image.fromarray(amp, mode="RGB").save(diff_dir / f"{tag}_diff24x.png")
                    diff_stats.append({
                        "frame": lf,
                        "max_f32_abs_diff": round(max_f32, 7),
                        "mean_f32_abs_diff": round(float(abs_d.mean()), 8),
                        "rmse_f32": round(float(np.sqrt(np.mean(abs_d ** 2))), 8),
                        "max_srgb_u8_diff": max_u8,
                        "changed_u8_pixels": changed_u8,
                        "changed_u8_pct": round(100.0 * changed_u8 / max(1, total_px), 4),
                    })

        row = {
            "film_id": film_id,
            "shot_id": shot_cfg.id,
            "frames": frames,
            "cold_setup_sec": round(cold_setup_s, 4),
            "warm_setup_median_sec": round(statistics.median(warm_setup_times), 4),
            "warm_frame_median_sec": round(statistics.median(warm_frame_times), 4),
            "warm_frame_min_sec": round(min(warm_frame_times), 4),
            "warm_frame_max_sec": round(max(warm_frame_times), 4),
            "warm_frame_stdev_sec": round(statistics.stdev(warm_frame_times), 4) if len(warm_frame_times) > 1 else 0.0,
            "cold_peak_pss_mb": mem_c.peak_pss_mb,
            "warm_peak_pss_mb": mem_w.peak_pss_mb,
            "warm_peak_rss_mb": mem_w.peak_rss_mb,
            "cache_bytes": cache_bytes,
            "diff_vs_baseline": diff_stats,
        }
        rows.append(row)
        print(
            f"{film_id}/{shot_cfg.id}: cold_setup={row['cold_setup_sec']:.2f}s warm_setup={row['warm_setup_median_sec']:.3f}s "
            f"warm_frame_med={row['warm_frame_median_sec']:.3f}s (±{row['warm_frame_stdev_sec']:.3f}s) "
            f"pss={row['warm_peak_pss_mb']:.1f} MiB",
            flush=True,
        )
        if diff_stats:
            mx_f = max(d["max_f32_abs_diff"] for d in diff_stats)
            mx_u = max(d["max_srgb_u8_diff"] for d in diff_stats)
            pct = max(d["changed_u8_pct"] for d in diff_stats)
            print(f"   diff vs baseline: max_f32={mx_f:.3e}, max_u8={mx_u}, changed_u8={pct:.3f}%", flush=True)

    return {"workloads": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark V0.2.2 production frames and pixel diffs")
    ap.add_argument("--save-baseline", default=None, help="Directory to write baseline .npy/.png pre-encode frames")
    ap.add_argument("--compare-baseline", default=None, help="Directory of baseline .npy frames to diff against")
    ap.add_argument("--diff-dir", default=None, help="Optional directory to save 24x amplified sRGB diff PNGs")
    ap.add_argument("--out", required=True, help="Output JSON summary path")
    args = ap.parse_args()

    out_data = run_benchmark(
        save_dir=Path(args.save_baseline) if args.save_baseline else None,
        compare_dir=Path(args.compare_baseline) if args.compare_baseline else None,
        diff_dir=Path(args.diff_dir) if args.diff_dir else None,
    )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"Saved benchmark -> {out_p}")


if __name__ == "__main__":
    main()
