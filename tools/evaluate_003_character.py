"""Evaluate Approach A (pose_sub) vs Approach B (hybrid_rig_sub) and export Film 003 (5s @ 24fps + audio)."""

from __future__ import annotations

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

from core.audio import AudioCue, mux_wav_into_mp4, synthesize_soundtrack_wav
from core.cache import PlateCache, compute_shared_engine_fingerprint, compute_shot_fingerprint
from core.compositor import linear_rgb_to_srgb_u8
from core.context import RenderContext
from core.execution import apply_cooperative_niceness, resolve_execution_profile
from core.exporter import _ffmpeg_encode_cmd, assemble_film, instantiate_shot, probe_video
from core.qa import save_contact_sheet
from core.telemetry import ProcessTreeMonitor, sample_cpu_temp_c
from tools.common import REPO_ROOT, resolve_film


def _build_consistency_and_storyboard(film_dir: Path) -> None:
    prep = film_dir / "assets" / "prepared"
    rev = film_dir / "review"
    rev.mkdir(parents=True, exist_ok=True)

    # 1. Character consistency sheet
    items = [
        ("Study (01)", prep / "pose_01_study.png"),
        ("Blink (01)", prep / "pose_01_blink.png"),
        ("Eyes Flick (Ant)", prep / "pose_01_anticipation.png"),
        ("Turn Mid (02)", prep / "pose_02_turn_mid.png"),
        ("Turn Wonder (03)", prep / "pose_03_turn_wonder.png"),
        ("Close-Up (04)", prep / "pose_04_reaction_closeup.png"),
    ]
    cell_w, cell_h = 300, 380
    sheet = Image.new("RGB", (cell_w * 3, cell_h * 2 + 40), (24, 24, 38))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, path) in enumerate(items):
        col = idx % 3
        row = idx // 3
        x0, y0 = col * cell_w, row * cell_h + 10
        with Image.open(path) as im:
            rgba = im.convert("RGBA")
            rgba.thumbnail((cell_w - 20, cell_h - 40), Image.Resampling.LANCZOS)
            bg = Image.new("RGBA", (cell_w - 20, cell_h - 40), (36, 38, 58, 255))
            px = (bg.width - rgba.width) // 2
            py = (bg.height - rgba.height) // 2
            bg.alpha_composite(rgba, (px, py))
            sheet.paste(bg.convert("RGB"), (x0 + 10, y0 + 24))
        draw.text((x0 + 14, y0 + 4), label, fill=(235, 224, 195))
    sheet.save(rev / "character_consistency_sheet.png")

    # 2. Storyboard from hero stills
    hero_dir = rev / "hero"
    sb_items = [
        ("Shot 1 (0.0-1.5s): Concentration & Blink", hero_dir / "s01_hero.png"),
        ("Shot 2 (1.5-3.5s): Eye-Lead & Turn Arc", hero_dir / "s02_mid_hero.png"),
        ("Shot 2b: Golden Light Arrival", hero_dir / "s02_turn_hero.png"),
        ("Shot 3 (3.5-5.0s): Reaction & Wonder", hero_dir / "s03_hero.png"),
    ]
    pw, ph = 270, 480
    sb = Image.new("RGB", (pw * len(sb_items), ph + 36), (18, 19, 32))
    sdraw = ImageDraw.Draw(sb)
    for i, (cap, hp) in enumerate(sb_items):
        if hp.exists():
            with Image.open(hp) as him:
                sb.paste(him.resize((pw, ph), Image.Resampling.LANCZOS), (i * pw, 28))
        sdraw.text((i * pw + 8, 8), cap, fill=(240, 226, 188))
    sb.save(rev / "storyboard.png")


def _compare_s02_techniques(film, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    sc = film.shots[1]
    draft_prof = film.resolve_profile("draft")
    sh = compute_shared_engine_fingerprint(REPO_ROOT)
    sample_indices = (2, 10, 18, 22, 30, 42)
    stats: dict[str, dict] = {}
    strips: dict[str, Path] = {}

    for tech in ("pose_sub", "hybrid_rig_sub"):
        params = copy.deepcopy(sc.params)
        params["technique"] = tech
        mp4_path = out_dir / f"s02_{tech}_draft.mp4"
        t_before = sample_cpu_temp_c()
        sampled_frames = []
        with tempfile.TemporaryDirectory(prefix=f"f003_{tech}_") as td:
            fp = compute_shot_fingerprint(film, sc, draft_prof, sh) + f"_{tech}"
            pc = PlateCache(Path(td), sc.id, fp, enabled=True)
            ctx = RenderContext(
                film.id, sc.id, sc.frames, film.seed, sc.seed_offset,
                draft_prof.width, draft_prof.height, draft_prof.fps, draft_prof.name, draft_prof.scale, fp, pc,
            )
            shot = instantiate_shot(film, sc)
            with ProcessTreeMonitor(os.getpid()) as mon:
                t0 = time.perf_counter()
                shot.setup(ctx, params)
                setup_s = time.perf_counter() - t0
                t1 = time.perf_counter()
                cmd = _ffmpeg_encode_cmd(draft_prof.width, draft_prof.height, draft_prof.fps, "22", "veryfast", mp4_path, faststart=True)
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
                assert proc.stdin is not None
                for f in range(sc.frames):
                    rgb = shot.frame(f, ctx)
                    if f in sample_indices:
                        sampled_frames.append(rgb)
                    proc.stdin.write(linear_rgb_to_srgb_u8(rgb).tobytes())
                proc.stdin.close()
                if proc.wait() != 0:
                    raise RuntimeError(proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else "ffmpeg failed")
                render_s = time.perf_counter() - t1
            mem = mon.result()
        t_after = sample_cpu_temp_c()
        probe = probe_video(mp4_path)
        strip_p = out_dir / f"s02_{tech}_strip.png"
        save_contact_sheet(sampled_frames, [f"{tech} f{idx:02d}" for idx in sample_indices], strip_p)
        strips[tech] = strip_p
        stats[tech] = {
            "setup_sec": round(setup_s, 3),
            "render_48f_sec": round(render_s, 3),
            "decoded_frames": probe.nb_decoded_frames,
            "peak_pss_mb": mem.peak_pss_mb,
            "peak_rss_mb": mem.peak_rss_mb,
            "cpu_temp_before_c": t_before,
            "cpu_temp_after_c": t_after,
            "mp4_path": str(mp4_path),
        }

    with Image.open(strips["pose_sub"]) as s_a, Image.open(strips["hybrid_rig_sub"]) as s_b:
        cmp_sheet = Image.new("RGB", (max(s_a.width, s_b.width), s_a.height + s_b.height), (16, 17, 30))
        cmp_sheet.paste(s_a, (0, 0))
        cmp_sheet.paste(s_b, (0, s_a.height))
        cmp_sheet.save(out_dir / "s02_technique_comparison_sheet.png")
    return stats


def _build_full_motion_sheet(film, out_path: Path) -> None:
    prof = film.resolve_profile("draft")
    sh = compute_shared_engine_fingerprint(REPO_ROOT)
    # Sample 4 frames per shot (12 panels across 5.0s)
    picks = [
        (0, [2, 16, 24, 34]),
        (1, [4, 11, 19, 34]),
        (2, [4, 14, 24, 34]),
    ]
    frames = []
    labels = []
    with tempfile.TemporaryDirectory(prefix="f003_sheet_") as td:
        for s_idx, f_list in picks:
            sc = film.shots[s_idx]
            fp = compute_shot_fingerprint(film, sc, prof, sh)
            pc = PlateCache(Path(td), sc.id, fp, enabled=True)
            ctx = RenderContext(
                film.id, sc.id, sc.frames, film.seed, sc.seed_offset,
                prof.width, prof.height, prof.fps, prof.name, prof.scale, fp, pc,
            )
            shot = instantiate_shot(film, sc)
            shot.setup(ctx, sc.params)
            for lf in f_list:
                frames.append(shot.frame(lf, ctx))
                labels.append(f"{sc.id[:3]} f{lf:02d}")
    save_contact_sheet(frames, labels, out_path, cols=4)


def main() -> None:
    exec_prof = resolve_execution_profile("laptop")
    apply_cooperative_niceness(exec_prof.default_nice)

    film = resolve_film("003_astronomer_discovery")
    film_dir = film.film_dir

    _build_consistency_and_storyboard(film_dir)
    tech_stats = _compare_s02_techniques(film, film_dir / "review" / "comparison")

    # Assemble full 5-second (120f) silent draft MP4 via core/exporter.py under laptop execution profile
    draft_prof = film.resolve_profile("draft")
    t_before = sample_cpu_temp_c()
    t0 = time.perf_counter()
    silent_mp4, shot_results, silent_probe = assemble_film(
        film, draft_prof, REPO_ROOT, exec_profile=exec_prof, use_cache=True
    )
    assemble_sec = time.perf_counter() - t0
    t_after = sample_cpu_temp_c()

    # Synthesize deterministic 5.0s soundtrack WAV and mux into sound-enabled MP4 (preserving silent MP4!)
    cues = [
        AudioCue(kind="room_ambience", start_sec=0.0, duration_sec=5.0, gain=0.045),
        AudioCue(kind="mech_click", start_sec=1.42, duration_sec=0.14, gain=0.48, freq_hz=2650.0),
        AudioCue(kind="mech_click", start_sec=1.68, duration_sec=0.12, gain=0.22, freq_hz=3100.0),
        AudioCue(kind="celestial_chime", start_sec=2.30, duration_sec=2.60, gain=0.14, freq_hz=329.63),
    ]
    wav_path = film_dir / "dist" / "003_astronomer_discovery_soundtrack.wav"
    synthesize_soundtrack_wav(5.0, cues, wav_path, seed=film.seed)
    sound_mp4 = film_dir / "dist" / "003_astronomer_discovery_draft_sound.mp4"
    mux_wav_into_mp4(silent_mp4, wav_path, sound_mp4)
    sound_probe = probe_video(sound_mp4)

    _build_full_motion_sheet(film, film_dir / "review" / "sheets" / "motion_contact_sheet.png")

    report = {
        "exec_profile": exec_prof.name,
        "technique_comparison_s02": tech_stats,
        "full_5s_draft": {
            "silent_mp4": str(silent_mp4),
            "sound_mp4": str(sound_mp4),
            "wav_path": str(wav_path),
            "assemble_sec": round(assemble_sec, 3),
            "decoded_frames_silent": silent_probe.nb_decoded_frames,
            "decoded_frames_sound": sound_probe.nb_decoded_frames,
            "duration_sec": round(sound_probe.duration_sec, 3),
            "cpu_temp_before_c": t_before,
            "cpu_temp_after_c": t_after,
            "shots": [
                {
                    "shot_id": r.shot_id,
                    "frames": r.frames,
                    "cached": r.cached,
                    "elapsed_sec": r.elapsed_sec,
                    "peak_pss_mb": r.peak_pss_mb,
                    "peak_rss_mb": r.peak_rss_mb,
                    "min_system_avail_mb": r.min_system_avail_mb,
                }
                for r in shot_results
            ],
        },
    }
    metrics_path = film_dir / "review" / "comparison" / "v025_metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("DONE:", metrics_path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
