"""Render V0.2.5.1 refined character review package (540x960 preview + sound, consecutive strip, orig vs refined, 1080p heroes)."""

from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.audio import AudioCue, mux_wav_into_mp4, synthesize_soundtrack_wav
from core.cache import PlateCache, compute_shared_engine_fingerprint, compute_shot_fingerprint
from core.context import RenderContext
from core.execution import apply_cooperative_niceness, resolve_execution_profile
from core.exporter import assemble_film, instantiate_shot, probe_video, render_single_frame
from core.qa import save_contact_sheet, save_still_png
from core.telemetry import ProcessTreeMonitor, sample_cpu_temp_c
from tools.common import REPO_ROOT, resolve_film


def _build_updated_pose_sheet(film_dir: Path, out_path: Path) -> None:
    prep = film_dir / "assets" / "prepared"
    items = [
        ("1. Study (01)", prep / "pose_01_study.png"),
        ("2. Blink (01)", prep / "pose_01_blink.png"),
        ("3. Gaze Flick (Ant)", prep / "pose_01_anticipation.png"),
        ("4. Alert Lift (01b)", prep / "pose_01b_alert_up.png"),
        ("5. Front Breakdown (02a)", prep / "pose_02a_turn_front.png"),
        ("6. Turn 3/4-R (02)", prep / "pose_02_turn_mid.png"),
        ("7. Turn Wonder (03)", prep / "pose_03_turn_wonder.png"),
        ("8. Close-Up (04)", prep / "pose_04_reaction_closeup.png"),
    ]
    cw, ch = 260, 340
    sheet = Image.new("RGB", (cw * 4, ch * 2 + 24), (24, 25, 40))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, p) in enumerate(items):
        c, r = idx % 4, idx // 4
        x0, y0 = c * cw, r * ch + 6
        with Image.open(p) as im:
            rgba = im.convert("RGBA")
            rgba.thumbnail((cw - 16, ch - 36), Image.Resampling.LANCZOS)
            bg = Image.new("RGBA", (cw - 16, ch - 36), (36, 38, 58, 255))
            bg.alpha_composite(rgba, ((bg.width - rgba.width) // 2, (bg.height - rgba.height) // 2))
            sheet.paste(bg.convert("RGB"), (x0 + 8, y0 + 22))
        draw.text((x0 + 12, y0 + 4), label, fill=(240, 226, 188))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def _render_s02_strip(film, frame_indices: list[int], *, legacy: bool, label_prefix: str) -> list:
    sc = film.shots[1]
    prof = film.resolve_profile("draft")
    sh = compute_shared_engine_fingerprint(REPO_ROOT)
    params = copy.deepcopy(sc.params)
    if legacy:
        params["legacy_v025_schedule"] = True
    frames = []
    with tempfile.TemporaryDirectory(prefix=f"s02_cmp_{label_prefix}_") as td:
        fp = compute_shot_fingerprint(film, sc, prof, sh) + f"_{label_prefix}"
        pc = PlateCache(Path(td), sc.id, fp, enabled=True)
        ctx = RenderContext(
            film.id, sc.id, sc.frames, film.seed, sc.seed_offset,
            prof.width, prof.height, prof.fps, prof.name, prof.scale, fp, pc,
        )
        shot = instantiate_shot(film, sc)
        shot.setup(ctx, params)
        for lf in frame_indices:
            frames.append(shot.frame(lf, ctx))
    return frames


def main() -> None:
    exec_prof = resolve_execution_profile("laptop")
    apply_cooperative_niceness(exec_prof.default_nice)

    film = resolve_film("003_astronomer_discovery")
    film_dir = film.film_dir
    pkg_dir = film_dir / "review" / "v025_1"
    heroes_dir = pkg_dir / "heroes"
    heroes_dir.mkdir(parents=True, exist_ok=True)

    # 1. Updated pose sheet
    _build_updated_pose_sheet(film_dir, pkg_dir / "character_pose_sheet.png")

    # 2. Original V0.2.5 vs Refined V0.2.5.1 head-turn comparison
    cmp_frames = [8, 12, 16, 18, 21, 24, 28]
    orig_imgs = _render_s02_strip(film, cmp_frames, legacy=True, label_prefix="v025_orig")
    ref_imgs = _render_s02_strip(film, cmp_frames, legacy=False, label_prefix="v025_1_ref")
    orig_strip_p = pkg_dir / "_tmp_orig.png"
    ref_strip_p = pkg_dir / "_tmp_ref.png"
    save_contact_sheet(orig_imgs, [f"V0.2.5 f{f:02d}" for f in cmp_frames], orig_strip_p, cols=len(cmp_frames))
    save_contact_sheet(ref_imgs, [f"V0.2.5.1 f{f:02d}" for f in cmp_frames], ref_strip_p, cols=len(cmp_frames))
    with Image.open(orig_strip_p) as io, Image.open(ref_strip_p) as ir:
        comb = Image.new("RGB", (max(io.width, ir.width), io.height + ir.height), (16, 17, 30))
        comb.paste(io, (0, 0))
        comb.paste(ir, (0, io.height))
        comb.save(pkg_dir / "head_turn_original_vs_refined.png")
    orig_strip_p.unlink(missing_ok=True)
    ref_strip_p.unlink(missing_ok=True)

    # 3. Consecutive-frame motion contact sheet across active turn window (f04..f27, 24 consecutive frames)
    consec_frames = list(range(4, 28))
    consec_imgs = _render_s02_strip(film, consec_frames, legacy=False, label_prefix="consec")
    save_contact_sheet(
        consec_imgs,
        [f"s02 f{f:02d}" for f in consec_frames],
        pkg_dir / "consecutive_motion_contact_sheet.png",
        cols=6,
    )

    # 4. Representative 1080x1920 hero frames across all 3 shots + key head-turn phases
    hero_picks = [
        (0, 10, "s01_f10_study.png"),
        (1, 8, "s02_f08_eye_flick.png"),
        (1, 13, "s02_f13_alert_up.png"),
        (1, 18, "s02_f18_front_breakdown.png"),
        (1, 23, "s02_f23_turn_mid.png"),
        (1, 36, "s02_f36_turn_wonder.png"),
        (2, 24, "s03_f24_reaction_closeup.png"),
    ]
    from core.timeline import Timeline

    tl = Timeline(film)
    t_hero_start = time.perf_counter()
    hero_temp_before = sample_cpu_temp_c()
    for shot_idx, lf, fname in hero_picks:
        span = tl.shot_span(film.shots[shot_idx].id)
        gf = span.start_frame + lf
        lin_rgb, _, _, _ = render_single_frame(film, "production", gf, REPO_ROOT, use_cache=True)
        save_still_png(lin_rgb, heroes_dir / fname)
    hero_render_sec = time.perf_counter() - t_hero_start
    hero_temp_after = sample_cpu_temp_c()

    # 5. Synthesize synchronized 5.0s soundtrack (click at 1.42s motivates gaze flick at 1.71s)
    cues = [
        AudioCue(kind="room_ambience", start_sec=0.0, duration_sec=5.0, gain=0.042),
        AudioCue(kind="mech_click", start_sec=1.42, duration_sec=0.14, gain=0.46, freq_hz=2650.0),
        AudioCue(kind="mech_click", start_sec=1.58, duration_sec=0.10, gain=0.20, freq_hz=3100.0),
        AudioCue(kind="celestial_chime", start_sec=2.15, duration_sec=2.75, gain=0.14, freq_hz=329.63),
    ]
    wav_path = film_dir / "dist" / "003_astronomer_discovery_soundtrack.wav"
    synthesize_soundtrack_wav(5.0, cues, wav_path, seed=film.seed)

    # 6. Render updated 540x960 preview MP4 + 360x640 draft MP4 under laptop profile
    prev_prof = film.resolve_profile("preview")
    temp_prev_before = sample_cpu_temp_c()
    t0 = time.perf_counter()
    with ProcessTreeMonitor(os.getpid()) as mon_prev:
        prev_silent_mp4, prev_shots, prev_probe = assemble_film(
            film, prev_prof, REPO_ROOT, exec_profile=exec_prof, use_cache=True
        )
    prev_sec = time.perf_counter() - t0
    prev_mem = mon_prev.result()
    temp_prev_after = sample_cpu_temp_c()

    prev_sound_mp4 = pkg_dir / "003_astronomer_discovery_preview_sound.mp4"
    mux_wav_into_mp4(prev_silent_mp4, wav_path, prev_sound_mp4)
    prev_sound_probe = probe_video(prev_sound_mp4)

    # Also update canonical dist/003_astronomer_discovery_preview_sound.mp4
    dist_prev_sound = film_dir / "dist" / "003_astronomer_discovery_preview_sound.mp4"
    dist_prev_sound.write_bytes(prev_sound_mp4.read_bytes())

    metrics = {
        "exec_profile": exec_prof.name,
        "hero_1080p_count": len(hero_picks),
        "hero_1080p_render_sec": round(hero_render_sec, 3),
        "hero_cpu_temp_before_c": hero_temp_before,
        "hero_cpu_temp_after_c": hero_temp_after,
        "preview_540x960": {
            "silent_mp4": str(prev_silent_mp4),
            "sound_mp4": str(prev_sound_mp4),
            "assemble_sec": round(prev_sec, 3),
            "decoded_frames_silent": prev_probe.nb_decoded_frames,
            "decoded_frames_sound": prev_sound_probe.nb_decoded_frames,
            "duration_sec": round(prev_sound_probe.duration_sec, 3),
            "peak_pss_mb": prev_mem.peak_pss_mb,
            "peak_rss_mb": prev_mem.peak_rss_mb,
            "min_system_avail_mb": prev_mem.min_system_avail_mb,
            "cpu_temp_before_c": temp_prev_before,
            "cpu_temp_after_c": temp_prev_after,
            "shots": [
                {
                    "shot_id": r.shot_id,
                    "frames": r.frames,
                    "cached": r.cached,
                    "elapsed_sec": r.elapsed_sec,
                    "peak_pss_mb": r.peak_pss_mb,
                }
                for r in prev_shots
            ],
        },
    }
    (pkg_dir / "v025_1_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
