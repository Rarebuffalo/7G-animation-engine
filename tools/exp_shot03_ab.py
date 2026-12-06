"""Controlled A/B Benchmark & Visual QA harness for Film 005 Shot 03 (`s03_linear_to_rotation`)."""

from __future__ import annotations

import argparse
import contextlib
import functools
import importlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.cache import PlateCache, compute_shared_engine_fingerprint, compute_shot_fingerprint
from core.compositor import linear_rgb_to_srgb_u8
from core.context import RenderContext
from core.execution import apply_cooperative_niceness, resolve_execution_profile
from core.exporter import instantiate_shot, probe_video
from core.qa import save_contact_sheet, save_still_png
from core.telemetry import ProcessTreeMonitor, sample_cpu_temp_c, sample_system_memory_mb
from tools.common import REPO_ROOT, resolve_film

WINDOW_START = 72
WINDOW_LEN = 96
CRF = "19"
PRESET = "medium"


class _StageTracker:
    """Exclusive hierarchical wall-clock accumulator avoiding any double-counting."""

    def __init__(self) -> None:
        self.totals: dict[str, float] = {
            "scene_init_sec": 0.0,
            "asset_loading_sec": 0.0,
            "geometry_calc_sec": 0.0,
            "frame_synthesis_sec": 0.0,
            "rasterization_compositing_sec": 0.0,
            "lighting_effects_sec": 0.0,
            "resize_color_convert_sec": 0.0,
            "pipe_wait_backpressure_sec": 0.0,
            "ffmpeg_encode_sec": 0.0,
        }
        self._stack: list[tuple[str, float, float]] = []

    @contextlib.contextmanager
    def stage(self, name: str):
        t0 = time.perf_counter()
        self._stack.append((name, t0, 0.0))
        try:
            yield
        finally:
            t1 = time.perf_counter()
            s_name, start_t, child_sec = self._stack.pop()
            self_sec = max(0.0, (t1 - start_t) - child_sec)
            self.totals[s_name] = self.totals.get(s_name, 0.0) + self_sec
            if self._stack:
                p_name, p_t0, p_child = self._stack[-1]
                self._stack[-1] = (p_name, p_t0, p_child + (t1 - start_t))


def _wrap_timed(tracker: _StageTracker, stage_name: str, obj: object, attr: str) -> tuple[object, str, object]:
    orig = getattr(obj, attr)

    @functools.wraps(orig)
    def wrapped(*args, **kwargs):
        with tracker.stage(stage_name):
            return orig(*args, **kwargs)

    setattr(obj, attr, wrapped)
    return (obj, attr, orig)


def _install_instrumentation(tracker: _StageTracker, shot_mod: object, variant: str) -> list[tuple[object, str, object]]:
    import core.compositor as cc
    import renderers.python2d as p2d
    import renderers.python2d.env_motion as em
    import renderers.python2d.rig as rig

    patches: list[tuple[object, str, object]] = []
    # Asset loading (`load_srgb_plate`, `load_rgba_asset`)
    for m in (p2d, shot_mod):
        for fn in ("load_srgb_plate", "load_rgba_asset"):
            if hasattr(m, fn):
                patches.append(_wrap_timed(tracker, "asset_loading_sec", m, fn))

    # Frame synthesis (`pan_seamless_layer`, `warp_sprite_to_roi`, `apply_disc_bokeh`, `make_seamless_horizontal_tile`, `_scale_composite_premult`)
    for m, fn in (
        (em, "pan_seamless_layer"),
        (shot_mod, "pan_seamless_layer"),
        (em, "make_seamless_horizontal_tile"),
        (shot_mod, "make_seamless_horizontal_tile"),
        (p2d, "apply_disc_bokeh"),
        (shot_mod, "apply_disc_bokeh"),
        (rig, "warp_sprite_to_roi"),
        (shot_mod, "warp_sprite_to_roi"),
        (shot_mod, "_scale_composite_premult"),
        (shot_mod, "paint_rail_contact_shadow"),
        (shot_mod, "_draw_wheel_well_backing"),
        (shot_mod, "_harmonize_sprite_atmosphere"),
    ):
        if hasattr(m, fn):
            patches.append(_wrap_timed(tracker, "frame_synthesis_sec", m, fn))

    # Rasterization & compositing (`LocalizedCel`, `over_premult_roi`, cutaway & callouts)
    patches.append(_wrap_timed(tracker, "rasterization_compositing_sec", p2d.LocalizedCel, "composite_onto"))
    patches.append(_wrap_timed(tracker, "rasterization_compositing_sec", p2d.LocalizedCel, "to_roi_linear_premult"))
    for m in (cc, shot_mod):
        if hasattr(m, "over_premult_roi"):
            patches.append(_wrap_timed(tracker, "rasterization_compositing_sec", m, "over_premult_roi"))
    for fn in ("draw_double_acting_cylinder_cutaway", "_draw_embedded_painterly_cutaway", "draw_callout_tag", "draw_steel_rod_cel"):
        if hasattr(shot_mod, fn):
            patches.append(_wrap_timed(tracker, "rasterization_compositing_sec", shot_mod, fn))

    # Lighting & effects (`render_steam_plume`, `apply_wind_sway_roi`, `apply_film_finishing`)
    for m, fn in (
        (em, "render_steam_plume"),
        (shot_mod, "render_steam_plume"),
        (em, "apply_wind_sway_roi"),
        (shot_mod, "apply_wind_sway_roi"),
        (p2d, "apply_film_finishing"),
        (shot_mod, "apply_film_finishing"),
    ):
        if hasattr(m, fn):
            patches.append(_wrap_timed(tracker, "lighting_effects_sec", m, fn))

    _ = variant
    return patches


def _build_ffmpeg_cmd(width: int, height: int, fps: int, out_mp4: Path) -> list[str]:
    return [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-vf",
        (
            "format=gbrp,"
            "zscale=tin=iec61966-2-1:min=gbr:pin=709:rin=full:"
            "t=709:m=709:p=709:r=tv:f=lanczos:d=ordered,"
            "format=yuv420p,setsar=1"
        ),
        "-c:v",
        "libx264",
        "-preset",
        PRESET,
        "-crf",
        CRF,
        "-threads",
        "2",
        "-profile:v",
        "high",
        "-level",
        "4.2",
        "-g",
        str(fps * 2),
        "-x264-params",
        "aq-mode=3:colorprim=bt709:transfer=bt709:colormatrix=bt709",
        "-color_range",
        "tv",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]


def _run_worker(variant: str, mode: str, cache_dir: Path, out_mp4: Path, save_qa_dir: Path | None) -> dict:
    exec_prof = resolve_execution_profile("laptop")
    apply_cooperative_niceness(exec_prof.default_nice)
    cv2.setNumThreads(1)

    film = resolve_film("005_why_steam_trains_have_rods")
    sc = film.shots[2]  # s03_linear_to_rotation
    prof = film.resolve_profile("preview")  # 540x960 @ 24fps
    sh = compute_shared_engine_fingerprint(REPO_ROOT)

    if mode == "cold" and cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    tracker = _StageTracker()
    temp_before = sample_cpu_temp_c()
    mem_before = sample_system_memory_mb()
    t_wall0 = time.perf_counter()

    with ProcessTreeMonitor(os.getpid()) as mon:
        with tracker.stage("scene_init_sec"):
            fp = compute_shot_fingerprint(film, sc, prof, sh) + f"_exp_{variant}"
            pc = PlateCache(cache_dir, sc.id, fp, enabled=True)
            ctx = RenderContext(
                film.id, sc.id, sc.frames, film.seed, sc.seed_offset,
                prof.width, prof.height, prof.fps, prof.name, prof.scale, fp, pc,
            )
            if variant == "baseline":
                shot = instantiate_shot(film, sc)
                shot_mod = sys.modules[shot.__class__.__module__]
            else:
                import tools.exp_shot03_revised as rev_mod
                shot_mod = rev_mod
                shot = rev_mod.Shot()
            patches = _install_instrumentation(tracker, shot_mod, variant)

        try:
            with tracker.stage("asset_loading_sec"):
                params = dict(sc.params)
                params["window_start"] = WINDOW_START
                params["window_len"] = WINDOW_LEN
                shot.setup(ctx, params)

            cmd = _build_ffmpeg_cmd(prof.width, prof.height, prof.fps, out_mp4)
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            assert proc.stdin is not None

            frame_times_ms: list[float] = []
            temp_mid: float | None = None
            captured: dict[int, np.ndarray] = {}
            wanted_frames = {0, 14, 40, 64, 86}

            for i in range(WINDOW_LEN):
                tf0 = time.perf_counter()
                with tracker.stage("geometry_calc_sec"):
                    lin = shot.frame(WINDOW_START + i, ctx)
                if save_qa_dir is not None and i in wanted_frames:
                    captured[i] = lin.copy()
                with tracker.stage("resize_color_convert_sec"):
                    srgb = linear_rgb_to_srgb_u8(lin)
                    raw_bytes = srgb.tobytes()
                with tracker.stage("pipe_wait_backpressure_sec"):
                    proc.stdin.write(raw_bytes)
                frame_times_ms.append((time.perf_counter() - tf0) * 1000.0)
                if i == WINDOW_LEN // 2:
                    temp_mid = sample_cpu_temp_c()

            with tracker.stage("ffmpeg_encode_sec"):
                proc.stdin.close()
                stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                rc = proc.wait()
                if rc != 0:
                    raise RuntimeError(f"FFmpeg encode failed ({rc}): {stderr}")
        finally:
            for obj, attr, orig in reversed(patches):
                setattr(obj, attr, orig)

    wall_sec = time.perf_counter() - t_wall0
    mem_res = mon.result()
    temp_after = sample_cpu_temp_c()
    mem_after = sample_system_memory_mb()
    pv = probe_video(out_mp4)

    if save_qa_dir is not None:
        comp_dir = save_qa_dir / "comparison_frames"
        comp_dir.mkdir(parents=True, exist_ok=True)
        for i, lin_img in captured.items():
            save_still_png(lin_img, comp_dir / f"f{WINDOW_START + i:03d}_{variant}.png")

    stage_sum = sum(tracker.totals.values())
    s_sorted = sorted(frame_times_ms)
    p95_idx = min(len(s_sorted) - 1, int(round(0.95 * (len(s_sorted) - 1))))

    return {
        "variant": variant,
        "cache_mode": mode,
        "frames": WINDOW_LEN,
        "window": [WINDOW_START, WINDOW_START + WINDOW_LEN],
        "resolution": [prof.width, prof.height],
        "fps": prof.fps,
        "stages_sec": {k: round(v, 4) for k, v in tracker.totals.items()},
        "stages_sum_sec": round(stage_sum, 4),
        "total_wall_sec": round(wall_sec, 4),
        "median_frame_ms": round(statistics.median(frame_times_ms), 2),
        "p95_frame_ms": round(s_sorted[p95_idx], 2),
        "peak_pss_mb": mem_res.peak_pss_mb,
        "peak_rss_mb": mem_res.peak_rss_mb,
        "min_avail_ram_mb": mem_res.min_system_avail_mb,
        "avail_ram_before_mb": mem_before.mem_available_mb,
        "avail_ram_after_mb": mem_after.mem_available_mb,
        "peak_swap_used_mb": mem_res.peak_swap_used_mb,
        "cpu_temp_c": {"before": temp_before, "mid": temp_mid, "after": temp_after},
        "output_mp4": str(out_mp4),
        "output_size_bytes": out_mp4.stat().st_size,
        "decoded_frames": pv.nb_decoded_frames,
        "duration_sec": round(pv.duration_sec, 3),
    }


def _build_visual_qa_sheets(qa_dir: Path) -> None:
    comp_dir = qa_dir / "comparison_frames"
    pairs = [(WINDOW_START + i, lbl) for i, lbl in ((14, "Beat1 PISTON"), (40, "Beat2 CONN ROD"), (64, "Beat3 CRANKPIN"), (86, "Beat4 WHEEL ROLL"))]

    base_imgs: list[np.ndarray] = []
    rev_imgs: list[np.ndarray] = []
    labels: list[str] = []
    for gf, lbl in pairs:
        with Image.open(comp_dir / f"f{gf:03d}_baseline.png") as ib:
            base_imgs.append(np.array(ib, dtype=np.uint8))
        with Image.open(comp_dir / f"f{gf:03d}_revised.png") as ir:
            rev_imgs.append(np.array(ir, dtype=np.uint8))
        labels.append(f"A: Baseline f{gf}")

    rev_labels = [f"B: Revised ({lbl})" for _, lbl in pairs]
    # Compose side-by-side 2x4 grid (`top row = Baseline A`, `bottom row = Revised B`)
    pw, ph = 540, 960
    pad = 16
    hdr = 34
    cw = len(pairs) * pw + (len(pairs) + 1) * pad
    ch = 2 * (ph + hdr) + 3 * pad
    sheet = Image.new("RGB", (cw, ch), (24, 25, 36))
    draw = ImageDraw.Draw(sheet)
    for row_idx, (imgs, lbls) in enumerate(((base_imgs, labels), (rev_imgs, rev_labels))):
        y0 = pad + row_idx * (ph + hdr + pad)
        for col_idx, (arr, txt) in enumerate(zip(imgs, lbls)):
            x0 = pad + col_idx * (pw + pad)
            draw.text((x0 + 6, y0 + 6), txt, fill=(255, 224, 152))
            sheet.paste(Image.fromarray(arr), (x0, y0 + hdr))
    sheet.save(qa_dir / "contact_sheet.png")

    # 1:1 Mechanical Connection Crops (`320x220` crisp 1:1 pixel slices from 540x960 Revised B)
    crop_specs = [
        ("1. Beat 1: Piston & Crosshead (1:1)", comp_dir / f"f{WINDOW_START + 14:03d}_revised.png", (170, 520, 490, 740)),
        ("2. Beat 2: Main Rod & Crosshead (1:1)", comp_dir / f"f{WINDOW_START + 40:03d}_revised.png", (110, 520, 430, 740)),
        ("3. Beat 3: Offset Crankpin & Hub (1:1)", comp_dir / f"f{WINDOW_START + 64:03d}_revised.png", (110, 520, 430, 740)),
        ("4. Beat 4: Wheel Flange on Rail (1:1)", comp_dir / f"f{WINDOW_START + 86:03d}_revised.png", (110, 490, 430, 710)),
    ]
    c_canv = Image.new("RGB", (340 * 2 + 30, 260 * 2 + 40), (20, 22, 34))
    cdraw = ImageDraw.Draw(c_canv)
    for idx, (title, path, box) in enumerate(crop_specs):
        col, row = idx % 2, idx // 2
        x0, y0 = 10 + col * 350, 10 + row * 265
        with Image.open(path) as im:
            c_canv.paste(im.crop(box), (x0, y0 + 24))
        cdraw.text((x0 + 4, y0 + 4), title, fill=(255, 224, 152))
    c_canv.save(qa_dir / "mechanical_1to1_crops.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["baseline", "revised"], default=None)
    ap.add_argument("--mode", choices=["cold", "warm"], default="warm")
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--out-mp4", type=Path, default=None)
    ap.add_argument("--save-qa-dir", type=Path, default=None)
    ap.add_argument("--runs", type=int, default=3, help="Runs per variant (1 cold + N-1 warm).")
    args = ap.parse_args()

    if args.worker is not None:
        assert args.cache_dir is not None and args.out_mp4 is not None
        res = _run_worker(args.worker, args.mode, args.cache_dir, args.out_mp4, args.save_qa_dir)
        print(json.dumps(res))
        return

    film = resolve_film("005_why_steam_trains_have_rods")
    qa_dir = film.film_dir / "review" / "shot03_ab"
    qa_dir.mkdir(parents=True, exist_ok=True)
    cache_root = qa_dir / "_ab_cache"

    runs_out: list[dict] = []
    # Run alternating cold + warm trials in fresh subprocesses so OS RSS/PSS & PlateCache isolation hold strictly!
    n_runs = max(1, int(args.runs))
    for variant in ("baseline", "revised"):
        v_cache = cache_root / variant
        v_mp4 = qa_dir / f"{variant}.mp4"
        for run_idx in range(n_runs):
            mode = "cold" if run_idx == 0 else "warm"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                variant,
                "--mode",
                mode,
                "--cache-dir",
                str(v_cache),
                "--out-mp4",
                str(v_mp4),
            ]
            if run_idx == 0:
                cmd.extend(["--save-qa-dir", str(qa_dir)])
            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = "1"
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
            data = json.loads(proc.stdout.strip().splitlines()[-1])
            data["run_index"] = run_idx + 1
            runs_out.append(data)
            # Brief 3-second thermal cool-down between isolated runs
            time.sleep(3.0)

    _build_visual_qa_sheets(qa_dir)
    if cache_root.exists():
        shutil.rmtree(cache_root)

    def _summarize(var: str) -> dict:
        vr = [r for r in runs_out if r["variant"] == var]
        warm = [r for r in vr if r["cache_mode"] == "warm"]
        cold = [r for r in vr if r["cache_mode"] == "cold"][0]
        return {
            "runs": len(vr),
            "cold_wall_sec": cold["total_wall_sec"],
            "warm_wall_median_sec": round(statistics.median([r["total_wall_sec"] for r in warm]), 4) if warm else cold["total_wall_sec"],
            "warm_median_frame_ms": round(statistics.median([r["median_frame_ms"] for r in warm]), 2) if warm else cold["median_frame_ms"],
            "warm_p95_frame_ms": round(statistics.median([r["p95_frame_ms"] for r in warm]), 2) if warm else cold["p95_frame_ms"],
            "peak_pss_mb_max": max(r["peak_pss_mb"] for r in vr),
            "peak_rss_mb_max": max(r["peak_rss_mb"] for r in vr),
            "output_size_bytes": cold["output_size_bytes"],
        }

    summary = {
        "experiment": "01_film005_shot03_visual_ab",
        "window_frames": [WINDOW_START, WINDOW_START + WINDOW_LEN],
        "duration_sec": 4.0,
        "fps": 24,
        "resolution": [540, 960],
        "encoder": {"codec": "libx264", "crf": CRF, "preset": PRESET, "threads": 2},
        "baseline_summary": _summarize("baseline"),
        "revised_summary": _summarize("revised"),
        "runs": runs_out,
    }
    (qa_dir / "benchmark.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
