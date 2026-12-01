"""Render V0.2.6.1 spatial-consistency review deliverables (before/after wheel contact, diag overlays, heroes, locked test, 540x960 preview)."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.audio import mux_wav_into_mp4, synthesize_soundtrack_wav
from core.cache import PlateCache, compute_shared_engine_fingerprint, compute_shot_fingerprint
from core.compositor import linear_rgb_to_srgb_u8
from core.context import RenderContext
from core.execution import apply_cooperative_niceness, resolve_execution_profile
from core.exporter import assemble_film, instantiate_shot, probe_video, render_shot, render_single_frame
from core.qa import save_contact_sheet, save_still_png
from core.telemetry import ProcessTreeMonitor, sample_cpu_temp_c
from core.timeline import Timeline
from tools.common import REPO_ROOT, resolve_film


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
    with tempfile.TemporaryDirectory(prefix=f"004_v261_{tag}_") as td:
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


def _render_after_diagnostics(film, diag_dir: Path) -> None:
    """Render clean post-correction diagnostic overlays across start/mid/end frames of both shots."""
    from renderers.python2d import ease_in_out_cubic

    rig_spec = importlib.util.spec_from_file_location("train_rig_mod", film.film_dir / "shots" / "_train_rig.py")
    assert rig_spec is not None and rig_spec.loader is not None
    rig_mod = importlib.util.module_from_spec(rig_spec)
    rig_spec.loader.exec_module(rig_mod)

    prof = film.resolve_profile("production")
    for shot_idx, frames in ((0, [10, 36, 58]), (1, [8, 36, 62])):
        sc = film.shots[shot_idx]
        imgs = _render_shot_frames(film, shot_idx, frames, "production", f"after_diag_{shot_idx}")
        crops = []
        for lf, lin in zip(frames, imgs):
            pil = Image.fromarray(linear_rgb_to_srgb_u8(lin))
            draw = ImageDraw.Draw(pil)
            loco_w = int(round((520 if shot_idx == 0 else 1015) * prof.scale))
            loco_h = int(round(loco_w * (512.0 / 1354.0)))
            r_vis = rig_mod.loco_visible_drive_radius(loco_h)
            flange_sink = 1.6 * prof.scale

            if shot_idx == 0:
                rail_y = prof.height * 0.6307
                u = float(lf) / max(1.0, float(sc.frames - 1))
                u_c = u * 0.90 + 0.10 * ease_in_out_cubic(u)
                front_x = prof.width * (0.10 + (1.44 - 0.10) * u_c)
                box = (0, int(rail_y - 210), prof.width, int(rail_y + 130))
            else:
                rail_h = int(round(prof.height * 0.40))
                rail_y = float(prof.height - rail_h) + float(rail_h) * 0.1510
                t_sec = lf / 24.0
                front_x = prof.width * 0.96 + (14.0 * math.sin(t_sec * 0.9)) * prof.scale
                box = (0, int(rail_y - 280), prof.width, int(rail_y + 180))

            eff_rail = rail_y + flange_sink
            loco_x0 = front_x - loco_w
            # Cyan line: exact near railhead top surface; yellow: contact anchor (`rail_y + flange_sink`)
            draw.line([(0, rail_y), (prof.width, rail_y)], fill=(0, 235, 255), width=2)
            for dx_d in range(0, prof.width, 20):
                draw.line([(dx_d, eff_rail), (min(prof.width, dx_d + 10), eff_rail)], fill=(255, 230, 60), width=1)
            # Draw locomotive path trajectory arrow
            draw.line([(40, rail_y - 140), (prof.width - 40, rail_y - 140)], fill=(140, 220, 255), width=1)

            for du in rig_mod.LOCO_ANCHORS["drivers_u"]:
                wx = loco_x0 + float(du) * loco_w
                wy = eff_rail - r_vis
                draw.ellipse([wx - 5, wy - 5, wx + 5, wy + 5], fill=(60, 255, 90))
                draw.line([(wx, wy), (wx, eff_rail)], fill=(255, 80, 80), width=2)
                draw.ellipse([wx - 4, eff_rail - 4, wx + 4, eff_rail + 4], fill=(255, 60, 60))

            draw.text(
                (18, box[1] + 10),
                f"AFTER {sc.id} f{lf:02d} | near_rail_y={rail_y:.1f} | tread_y={eff_rail:.1f} | r_vis={r_vis:.1f}",
                fill=(255, 255, 255),
            )
            crops.append(pil.crop(box))

        out = Image.new("RGB", (prof.width, sum(c.height for c in crops) + 12), (18, 19, 30))
        cy = 0
        for c in crops:
            out.paste(c, (0, cy))
            cy += c.height + 6
        out.save(diag_dir / f"{sc.id}_diag_after.png")


def _build_before_after_crops(film_dir: Path, heroes_dir: Path, out_path: Path) -> None:
    v026_heroes = film_dir / "review" / "v026" / "heroes"
    panels = [
        ("1. Shot 1 BEFORE (V0.2.6 - far rail / hover)", v026_heroes / "s01_hero_f36.png", (60, 1020, 1020, 1300)),
        ("2. Shot 1 AFTER (V0.2.6.1 - near railhead + ground AO)", heroes_dir / "s01_hero_f36.png", (60, 1050, 1020, 1330)),
        ("3. Shot 2 BEFORE (V0.2.6 - 43px above near rail + stub)", v026_heroes / "s02_hero_f36.png", (180, 1050, 1020, 1360)),
        ("4. Shot 2 AFTER (V0.2.6.1 - seated on near rail, stub removed)", heroes_dir / "s02_hero_f36.png", (180, 1085, 1020, 1395)),
    ]
    pw, ph = 960, 310
    canvas = Image.new("RGB", (pw * 2 + 30, ph * 2 + 84), (20, 22, 34))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, path, box) in enumerate(panels):
        col, row = idx % 2, idx // 2
        x0, y0 = 10 + col * (pw + 10), 10 + row * (ph + 36)
        with Image.open(path) as im:
            crop = im.crop(box).resize((pw, ph), Image.Resampling.LANCZOS)
            canvas.paste(crop, (x0, y0 + 24))
        draw.text((x0 + 6, y0 + 4), label, fill=(246, 226, 178))
    canvas.save(out_path)


def run_heroes_and_diagnostics(film, review_dir: Path, exec_prof) -> dict:
    heroes_dir = review_dir / "heroes"
    diag_dir = review_dir / "diagnostics"
    heroes_dir.mkdir(parents=True, exist_ok=True)
    diag_dir.mkdir(parents=True, exist_ok=True)

    tl = Timeline(film)
    t0 = time.perf_counter()
    temp0 = sample_cpu_temp_c()
    for shot_idx, lf, fname in ((0, 36, "s01_hero_f36.png"), (1, 36, "s02_hero_f36.png")):
        gf = tl.shot_span(film.shots[shot_idx].id).start_frame + lf
        lin, _, _, _ = render_single_frame(film, "production", gf, REPO_ROOT, use_cache=True)
        save_still_png(lin, heroes_dir / fname)
    hero_sec = time.perf_counter() - t0
    temp1 = sample_cpu_temp_c()

    with Image.open(heroes_dir / "s02_hero_f36.png") as s2:
        s2.crop((220, 1080, 980, 1370)).save(review_dir / "s02_wheels_rods_after_1to1.png")

    _build_before_after_crops(film.film_dir, heroes_dir, review_dir / "before_after_wheel_contact.png")
    _render_after_diagnostics(film, diag_dir)

    locked_frames = [0, 12, 24, 36, 48, 60, 71]
    locked_imgs = _render_shot_frames(film, 0, locked_frames, "draft", "s01_locked")
    save_contact_sheet(
        locked_imgs,
        [f"s01 locked f{f:02d}" for f in locked_frames],
        review_dir / "s01_locked_camera_sheet.png",
        cols=7,
    )

    prev_prof = film.resolve_profile("preview")
    t_lock = time.perf_counter()
    with ProcessTreeMonitor(os.getpid()) as mon_lock:
        res_s01 = render_shot(film, film.shots[0], prev_prof, REPO_ROOT, exec_profile=exec_prof, use_cache=True)
    lock_sec = time.perf_counter() - t_lock
    lock_mem = mon_lock.result()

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


def run_preview(film, review_dir: Path, exec_prof, partial: dict) -> dict:
    s02_frames = list(range(12, 36, 2))
    s02_imgs = _render_shot_frames(film, 1, s02_frames, "draft", "s02_motion")
    save_contact_sheet(
        s02_imgs,
        [f"s02 f{f:02d}" for f in s02_frames],
        review_dir / "s02_motion_contact_sheet.png",
        cols=6,
    )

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
    (film.film_dir / "dist" / "004_the_passing_train_preview_sound.mp4").write_bytes(sound_mp4.read_bytes())

    metrics = {
        "exec_profile": exec_prof.name,
        **partial,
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
    (review_dir / "v026_1_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["heroes", "preview", "all"], default="all")
    args = ap.parse_args()

    exec_prof = resolve_execution_profile("laptop")
    apply_cooperative_niceness(exec_prof.default_nice)

    film = resolve_film("004_the_passing_train")
    review_dir = film.film_dir / "review" / "v026_1"
    review_dir.mkdir(parents=True, exist_ok=True)

    partial = run_heroes_and_diagnostics(film, review_dir, exec_prof)
    if args.stage == "heroes":
        (review_dir / "v026_1_metrics.json").write_text(json.dumps({"exec_profile": exec_prof.name, **partial}, indent=2) + "\n")
        print(json.dumps(partial, indent=2))
        return

    full = run_preview(film, review_dir, exec_prof, partial)
    print(json.dumps(full, indent=2))


if __name__ == "__main__":
    main()
