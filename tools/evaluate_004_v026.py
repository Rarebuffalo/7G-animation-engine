"""Render V0.2.6 Film 004 evaluation deliverables (heroes, identity sheet, locked-camera test, 540x960 preview)."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.audio import mux_wav_into_mp4, synthesize_soundtrack_wav
from core.cache import PlateCache, compute_shared_engine_fingerprint, compute_shot_fingerprint
from core.context import RenderContext
from core.execution import apply_cooperative_niceness, resolve_execution_profile
from core.exporter import assemble_film, instantiate_shot, probe_video, render_shot, render_single_frame
from core.qa import save_contact_sheet, save_still_png
from core.telemetry import ProcessTreeMonitor, sample_cpu_temp_c
from core.timeline import Timeline
from tools.common import REPO_ROOT, resolve_film
import importlib.util


def _load_soundtrack_cues(film_dir: Path):
    spec = importlib.util.spec_from_file_location("film004_soundtrack", film_dir / "shots" / "_soundtrack.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_film_004_cues(loco_w_1080p=1015.0, track_speed_px_s=540.0)


def _render_shot_frames(film, shot_idx: int, frame_indices: list[int], profile_name: str, tag: str) -> list:
    sc = film.shots[shot_idx]
    prof = film.resolve_profile(profile_name)
    sh = compute_shared_engine_fingerprint(REPO_ROOT)
    params = copy.deepcopy(sc.params)
    out = []
    with tempfile.TemporaryDirectory(prefix=f"004_{tag}_") as td:
        fp = compute_shot_fingerprint(film, sc, prof, sh) + f"_{tag}"
        pc = PlateCache(Path(td), sc.id, fp, enabled=True)
        ctx = RenderContext(
            film.id, sc.id, sc.frames, film.seed, sc.seed_offset,
            prof.width, prof.height, prof.fps, prof.name, prof.scale, fp, pc,
        )
        shot = instantiate_shot(film, sc)
        shot.setup(ctx, params)
        for lf in frame_indices:
            out.append(shot.frame(lf, ctx))
    return out


def _build_locomotive_identity_sheet(film_dir: Path, heroes_dir: Path, out_path: Path) -> None:
    """Compare raw/prepared Akatsuki No. 7 reference beside Shot 1 wide crop, Shot 2 tracking crop, and 1:1 wheel-rod detail."""
    prep = film_dir / "assets" / "prepared"
    sheet = Image.new("RGB", (1320, 760), (22, 23, 38))
    draw = ImageDraw.Draw(sheet)

    def _paste_fit(img: Image.Image, box: tuple[int, int, int, int], label: str) -> None:
        x0, y0, x1, y1 = box
        fit = img.convert("RGB")
        fit.thumbnail((x1 - x0 - 16, y1 - y0 - 34), Image.Resampling.LANCZOS)
        sheet.paste(fit, (x0 + (x1 - x0 - fit.width) // 2, y0 + 26 + (y1 - y0 - 34 - fit.height) // 2))
        draw.text((x0 + 10, y0 + 6), label, fill=(246, 224, 178))

    with Image.open(prep / "loco_body_full.png") as im_ref:
        bg_ref = Image.new("RGBA", im_ref.size, (34, 38, 60, 255))
        bg_ref.alpha_composite(im_ref.convert("RGBA"))
        _paste_fit(bg_ref, (10, 10, 650, 360), "1. Master Identity Ref (loco_body_full.png)")

    with Image.open(prep / "coach_carriage.png") as im_coach:
        bg_c = Image.new("RGBA", im_coach.size, (34, 38, 60, 255))
        bg_c.alpha_composite(im_coach.convert("RGBA"))
        _paste_fit(bg_c, (660, 10, 1310, 360), "2. Coupled Vintage Coach & Spoked Wheel Identity")

    with Image.open(heroes_dir / "s01_hero_f36.png") as s1:
        # 1:1 / tight crop over train crossing embankment
        crop1 = s1.crop((60, 800, 1020, 1320))
        _paste_fit(crop1, (10, 370, 650, 750), "3. Shot 1 Passage (1080p Valley Crop)")

    with Image.open(heroes_dir / "s02_hero_f36.png") as s2:
        # 1:1 close inspection of wheels, crankpins, rods & boiler
        crop2 = s2.crop((180, 960, 960, 1360))
        _paste_fit(crop2, (660, 370, 1310, 750), "4. Shot 2 Side-Tracking 1:1 Detail (Wheels & Rods)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def run_heroes_and_locked_test(film, review_dir: Path, exec_prof) -> dict:
    heroes_dir = review_dir / "heroes"
    heroes_dir.mkdir(parents=True, exist_ok=True)

    tl = Timeline(film)
    hero_picks = [
        (0, 36, "s01_hero_f36.png"),
        (1, 36, "s02_hero_f36.png"),
    ]
    t0 = time.perf_counter()
    temp0 = sample_cpu_temp_c()
    for shot_idx, lf, fname in hero_picks:
        gf = tl.shot_span(film.shots[shot_idx].id).start_frame + lf
        lin_rgb, _, _, _ = render_single_frame(film, "production", gf, REPO_ROOT, use_cache=True)
        save_still_png(lin_rgb, heroes_dir / fname)
    hero_sec = time.perf_counter() - t0
    temp1 = sample_cpu_temp_c()

    # Locomotive identity sheet + 1:1 rod/wheel inspection
    _build_locomotive_identity_sheet(film.film_dir, heroes_dir, review_dir / "locomotive_identity_sheet.png")

    # Save exact 1:1 wheel-rod crop from s02_hero_f36.png for zero-ambiguity QA
    with Image.open(heroes_dir / "s02_hero_f36.png") as s2:
        s2.crop((240, 1050, 960, 1320)).save(review_dir / "s02_wheels_rods_1to1_crop.png")

    # Locked-camera Shot 1 motion contact sheet (f0, f12, f24, f36, f48, f60, f71)
    locked_frames = [0, 12, 24, 36, 48, 60, 71]
    locked_imgs = _render_shot_frames(film, 0, locked_frames, "draft", "s01_locked")
    save_contact_sheet(
        locked_imgs,
        [f"s01 locked f{f:02d}" for f in locked_frames],
        review_dir / "s01_locked_camera_sheet.png",
        cols=7,
    )

    # Render standalone locked-camera 540x960 test clip (`s01_approaching_train`, 72 frames / 3.0s)
    prev_prof = film.resolve_profile("preview")
    t_lock = time.perf_counter()
    with ProcessTreeMonitor(os.getpid()) as mon_lock:
        res_s01 = render_shot(film, film.shots[0], prev_prof, REPO_ROOT, exec_profile=exec_prof, use_cache=True)
    lock_sec = time.perf_counter() - t_lock
    lock_mem = mon_lock.result()

    import subprocess
    locked_mp4 = review_dir / "s01_locked_camera_test.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(res_s01.mkv_path), "-c:v", "copy", "-movflags", "+faststart", str(locked_mp4)],
        check=True,
    )
    lock_probe = probe_video(locked_mp4)

    return {
        "hero_1080p_render_sec": round(hero_sec, 3),
        "hero_cpu_temp_before_c": temp0,
        "hero_cpu_temp_after_c": temp1,
        "locked_camera_test": {
            "mp4": str(locked_mp4),
            "frames": lock_probe.nb_decoded_frames,
            "duration_sec": round(lock_probe.duration_sec, 3),
            "render_sec": round(lock_sec, 3),
            "peak_pss_mb": lock_mem.peak_pss_mb,
            "cached": res_s01.cached,
        },
    }


def run_full_preview(film, review_dir: Path, exec_prof, partial_metrics: dict) -> dict:
    # Motion contact sheet across active wheel/rod rotation in Shot 2 (`f12..f35`, 12 stepped consecutive 2f slices)
    s02_frames = list(range(12, 36, 2))
    s02_imgs = _render_shot_frames(film, 1, s02_frames, "draft", "s02_motion")
    save_contact_sheet(
        s02_imgs,
        [f"s02 f{f:02d}" for f in s02_frames],
        review_dir / "s02_motion_contact_sheet.png",
        cols=6,
    )

    # Synthesize 6.0s synchronized audio master
    cues = _load_soundtrack_cues(film.film_dir)
    wav_path = film.film_dir / "dist" / "004_the_passing_train_soundtrack.wav"
    synthesize_soundtrack_wav(6.0, cues, wav_path, seed=film.seed)

    prev_prof = film.resolve_profile("preview")
    temp0 = sample_cpu_temp_c()
    t0 = time.perf_counter()
    with ProcessTreeMonitor(os.getpid()) as mon_prev:
        silent_mp4, shot_res, probe_silent = assemble_film(
            film, prev_prof, REPO_ROOT, exec_profile=exec_prof, use_cache=True
        )
    assemble_sec = time.perf_counter() - t0
    mem = mon_prev.result()
    temp1 = sample_cpu_temp_c()

    sound_mp4 = review_dir / "004_the_passing_train_preview_sound.mp4"
    mux_wav_into_mp4(silent_mp4, wav_path, sound_mp4)
    probe_sound = probe_video(sound_mp4)
    dist_sound = film.film_dir / "dist" / "004_the_passing_train_preview_sound.mp4"
    dist_sound.write_bytes(sound_mp4.read_bytes())

    metrics = {
        "exec_profile": exec_prof.name,
        **partial_metrics,
        "preview_540x960": {
            "silent_mp4": str(silent_mp4),
            "sound_mp4": str(sound_mp4),
            "wav_master": str(wav_path),
            "audio_cue_count": len(cues),
            "assemble_sec": round(assemble_sec, 3),
            "decoded_frames_silent": probe_silent.nb_decoded_frames,
            "decoded_frames_sound": probe_sound.nb_decoded_frames,
            "duration_sec": round(probe_sound.duration_sec, 3),
            "peak_pss_mb": mem.peak_pss_mb,
            "peak_rss_mb": mem.peak_rss_mb,
            "min_system_avail_mb": mem.min_system_avail_mb,
            "cpu_temp_before_c": temp0,
            "cpu_temp_after_c": temp1,
            "shots": [
                {
                    "shot_id": r.shot_id,
                    "frames": r.frames,
                    "cached": r.cached,
                    "elapsed_sec": r.elapsed_sec,
                    "peak_pss_mb": r.peak_pss_mb,
                }
                for r in shot_res
            ],
        },
    }
    (review_dir / "v026_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["heroes", "preview", "all"], default="all")
    args = ap.parse_args()

    exec_prof = resolve_execution_profile("laptop")
    apply_cooperative_niceness(exec_prof.default_nice)

    film = resolve_film("004_the_passing_train")
    review_dir = film.film_dir / "review" / "v026"
    review_dir.mkdir(parents=True, exist_ok=True)

    partial = run_heroes_and_locked_test(film, review_dir, exec_prof)
    if args.stage == "heroes":
        (review_dir / "v026_metrics.json").write_text(json.dumps({"exec_profile": exec_prof.name, **partial}, indent=2) + "\n")
        print(json.dumps(partial, indent=2))
        return

    full_metrics = run_full_preview(film, review_dir, exec_prof, partial)
    print(json.dumps(full_metrics, indent=2))


if __name__ == "__main__":
    main()
