"""Evaluate 7G V0.3 Chronicle Pilot (`005_why_steam_trains_have_rods`) across heroes & laptop preview."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.audio import mux_wav_into_mp4
from core.cache import PlateCache, compute_shared_engine_fingerprint, compute_shot_fingerprint
from core.compositor import linear_rgb_to_srgb_u8
from core.context import RenderContext
from core.execution import apply_cooperative_niceness, resolve_execution_profile
from core.exporter import assemble_film, instantiate_shot, probe_video, render_single_frame
from core.narration import export_srt, load_narration_manifest
from core.qa import save_contact_sheet, save_still_png
from core.telemetry import ProcessTreeMonitor, sample_cpu_temp_c
from core.timeline import Timeline
from renderers.python2d.captions import burn_captions_onto_mp4, render_caption_card_srgb_rgba
from tools.common import REPO_ROOT, resolve_film


def _load_soundtrack_builder(film_dir: Path):
    spec = importlib.util.spec_from_file_location("film005_soundtrack", film_dir / "shots" / "_soundtrack.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_film_005_audio_masters


def _render_shot_frames(film, shot_idx: int, frame_indices: list[int], profile_name: str, tag: str) -> list[np.ndarray]:
    sc = film.shots[shot_idx]
    prof = film.resolve_profile(profile_name)
    sh = compute_shared_engine_fingerprint(REPO_ROOT)
    params = copy.deepcopy(sc.params)
    out: list[np.ndarray] = []
    with tempfile.TemporaryDirectory(prefix=f"005_v03_{tag}_") as td:
        fp = compute_shot_fingerprint(film, sc, prof, sh) + f"_{tag}"
        pc = PlateCache(Path(td), sc.id, fp, enabled=True)
        ctx = RenderContext(
            film.id,
            sc.id,
            sc.frames,
            film.seed,
            sc.seed_offset,
            prof.width,
            prof.height,
            prof.fps,
            prof.name,
            prof.scale,
            fp,
            pc,
        )
        shot = instantiate_shot(film, sc)
        shot.setup(ctx, params)
        for lf in frame_indices:
            out.append(shot.frame(lf, ctx))
    return out


def run_heroes(film, review_dir: Path) -> dict:
    heroes_dir = review_dir / "heroes"
    diag_dir = review_dir / "diagnostics"
    heroes_dir.mkdir(parents=True, exist_ok=True)
    diag_dir.mkdir(parents=True, exist_ok=True)

    hero_specs = [
        (0, 36, "s01_hero_f36.png"),
        (1, 72, "s02_hero_f72.png"),
        (2, 108, "s03_hero_f108.png"),
        (3, 120, "s04_hero_f120.png"),
        (4, 96, "s05_hero_f96.png"),
    ]
    tl = Timeline(film)
    temp0 = sample_cpu_temp_c()
    t0 = time.perf_counter()
    for shot_idx, lf, fname in hero_specs:
        gf = tl.shot_span(film.shots[shot_idx].id).start_frame + lf
        lin, _, _, _ = render_single_frame(film, "production", gf, REPO_ROOT, use_cache=True)
        save_still_png(lin, heroes_dir / fname)
    hero_sec = time.perf_counter() - t0
    temp1 = sample_cpu_temp_c()

    # Also capture Shot 4 slip-risk early beat (`f36`) to inspect both visual states before preview
    gf_s4_slip = tl.shot_span(film.shots[3].id).start_frame + 36
    lin_s4_slip, _, _, _ = render_single_frame(film, "production", gf_s4_slip, REPO_ROOT, use_cache=True)
    save_still_png(lin_s4_slip, diag_dir / "s04_slip_f36.png")

    # Timed animatic contact sheet across all 5 shots (`draft` 270x480 for crisp fast inspection)
    animatic_imgs: list[np.ndarray] = []
    animatic_labels: list[str] = []
    for shot_idx, lfs in ((0, [10, 48]), (1, [24, 96]), (2, [24, 130]), (3, [36, 130]), (4, [48, 140])):
        imgs = _render_shot_frames(film, shot_idx, lfs, "draft", f"anim_{shot_idx}")
        for lf, im in zip(lfs, imgs):
            animatic_imgs.append(im)
            animatic_labels.append(f"S{shot_idx + 1} f{lf:03d}")
    save_contact_sheet(animatic_imgs, animatic_labels, review_dir / "timed_animatic_5shot_sheet.png", cols=5)

    # Mechanical phase verification strip for Shot 2 (28 RPM -> 51.4f/rev) & Shot 3 (24 RPM -> 60f/rev)
    s2_phases = [0, 13, 26, 39]
    s3_phases = [0, 15, 30, 45]
    s2_imgs = _render_shot_frames(film, 1, s2_phases, "draft", "s2_phase")
    s3_imgs = _render_shot_frames(film, 2, s3_phases, "draft", "s3_phase")
    save_contact_sheet(
        s2_imgs + s3_imgs,
        [f"S2 0deg (f{s2_phases[0]})", f"S2 90deg (f{s2_phases[1]})", f"S2 180deg (f{s2_phases[2]})", f"S2 270deg (f{s2_phases[3]})"]
        + [f"S3 0deg (f{s3_phases[0]})", f"S3 90deg (f{s3_phases[1]})", f"S3 180deg (f{s3_phases[2]})", f"S3 270deg (f{s3_phases[3]})"],
        diag_dir / "s02_s03_mechanical_phases.png",
        cols=4,
    )

    return {
        "hero_1080p_count": len(hero_specs),
        "hero_1080p_render_sec": round(hero_sec, 3),
        "hero_cpu_temp_before_c": temp0,
        "hero_cpu_temp_after_c": temp1,
        "heroes_dir": str(heroes_dir),
    }


def run_preview(film, review_dir: Path, exec_prof, partial: dict) -> dict:
    dist_dir = film.film_dir / "dist"
    diag_dir = review_dir / "diagnostics"
    dist_dir.mkdir(parents=True, exist_ok=True)
    diag_dir.mkdir(parents=True, exist_ok=True)

    # 1. Consecutive frame motion inspection strip across Shot 3 & Shot 4
    s3_motion = _render_shot_frames(film, 2, [40, 46, 52, 58], "draft", "s3_mot")
    s4_motion = _render_shot_frames(film, 3, [68, 76, 84, 92], "draft", "s4_mot")
    save_contact_sheet(
        s3_motion + s4_motion,
        [f"S3 f{f}" for f in (40, 46, 52, 58)] + [f"S4 f{f}" for f in (68, 76, 84, 92)],
        review_dir / "s03_s04_motion_strip.png",
        cols=4,
    )

    # 2. Clean 540x960 visual master (NO captions, NO forced narration audio)
    prev_prof = film.resolve_profile("preview")
    temp0 = sample_cpu_temp_c()
    t0 = time.perf_counter()
    with ProcessTreeMonitor(os.getpid()) as mon:
        clean_silent_mp4, shot_res, probe_clean = assemble_film(
            film, prev_prof, REPO_ROOT, exec_profile=exec_prof, use_cache=True
        )
    assemble_sec = time.perf_counter() - t0
    mem = mon.result()
    temp1 = sample_cpu_temp_c()

    visual_master_review = review_dir / "005_why_steam_trains_have_rods_visual_master.mp4"
    visual_master_dist = dist_dir / "005_why_steam_trains_have_rods_visual_master.mp4"
    visual_master_bytes = clean_silent_mp4.read_bytes()
    visual_master_review.write_bytes(visual_master_bytes)
    visual_master_dist.write_bytes(visual_master_bytes)

    # 3. Soundtrack WAV synthesis (optional external narration WAV auto-detected if provided)
    ext_narration = film.film_dir / "audio" / "narration_en.wav"
    audio_info = _load_soundtrack_builder(film.film_dir)(
        film.film_dir,
        seed=film.seed,
        external_narration_wav=ext_narration if ext_narration.exists() else None,
    )
    soundtrack_wav = Path(audio_info["out_wav"])

    # Clean visual + narrated mixed MP4 (without burned-in English captions for clean localization playback)
    sfx_master_mp4 = review_dir / "005_why_steam_trains_have_rods_narrated_preview.mp4"
    mux_wav_into_mp4(visual_master_review, soundtrack_wav, sfx_master_mp4)
    probe_narrated_clean = probe_video(sfx_master_mp4)

    # Copy separate WAVs & SRT together under review_dir for self-contained review
    rev_aud = review_dir / "audio"
    rev_aud.mkdir(parents=True, exist_ok=True)
    if ext_narration.exists():
        (rev_aud / "narration_en.wav").write_bytes(ext_narration.read_bytes())
    (rev_aud / "005_sfx_master.wav").write_bytes(Path(audio_info["sfx_wav"]).read_bytes())
    (rev_aud / "005_soundtrack_en.wav").write_bytes(soundtrack_wav.read_bytes())

    # 4. Localization-ready English phrase captions + burned-in preview MP4 (keeping visual_master clean)
    en_manifest = load_narration_manifest(film.film_dir / "captions" / "narration_en.json", language="en", use_caption_cues=True)
    hi_manifest = load_narration_manifest(film.film_dir / "captions" / "narration_en.json", language="hi")
    export_srt(en_manifest, film.film_dir / "captions" / "en.srt")
    export_srt(en_manifest, review_dir / "en.srt")

    captioned_review = review_dir / "005_why_steam_trains_have_rods_preview_en_captioned.mp4"
    captioned_dist = dist_dir / "005_why_steam_trains_have_rods_preview_en_captioned.mp4"
    burn_captions_onto_mp4(
        visual_master_review,
        en_manifest,
        captioned_review,
        audio_wav=soundtrack_wav,
        crf="19",
        preset="medium",
    )
    captioned_dist.write_bytes(captioned_review.read_bytes())
    probe_captioned = probe_video(captioned_review)

    # Static visual check verifying Hindi Devanagari & English fonts on 540x960 without mojibake
    s3_hero = review_dir / "heroes" / "s03_hero_f108.png"
    if not s3_hero.exists():
        s3_hero = film.film_dir / "review" / "v03" / "heroes" / "s03_hero_f108.png"
    if s3_hero.exists():
        with Image.open(s3_hero) as im:
            base_hi = im.convert("RGBA").resize((prev_prof.width, prev_prof.height), Image.Resampling.LANCZOS)
            hi_ov = Image.fromarray(render_caption_card_srgb_rgba(prev_prof.width, prev_prof.height, hi_manifest.segments[2].text, language="hi"))
            base_hi.alpha_composite(hi_ov)
            draw = ImageDraw.Draw(base_hi)
            draw.text((20, 18), "UNICODE DEVANAGARI CAPTION SAFE-ZONE CHECK (SEG 03)", fill=(255, 224, 150, 255))
            base_hi.convert("RGB").save(diag_dir / "captions_hi_unicode_check.png")

    metrics = {
        "exec_profile": exec_prof.name,
        **partial,
        "audio": audio_info,
        "preview_540x960": {
            "visual_master_mp4": str(visual_master_review),
            "visual_master_dist_mp4": str(visual_master_dist),
            "narrated_clean_mp4": str(sfx_master_mp4),
            "captioned_preview_mp4": str(captioned_review),
            "captioned_preview_dist_mp4": str(captioned_dist),
            "srt_en": str(review_dir / "en.srt"),
            "assemble_sec": round(assemble_sec, 3),
            "decoded_frames_clean": probe_clean.nb_decoded_frames,
            "decoded_frames_narrated_clean": probe_narrated_clean.nb_decoded_frames,
            "decoded_frames_captioned": probe_captioned.nb_decoded_frames,
            "duration_sec": round(probe_captioned.duration_sec, 3),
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
    (review_dir / "v03_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["heroes", "preview", "all"], default="all")
    ap.add_argument("--review-subdir", type=str, default="v03")
    args = ap.parse_args()

    exec_prof = resolve_execution_profile("laptop")
    apply_cooperative_niceness(exec_prof.default_nice)

    film = resolve_film("005_why_steam_trains_have_rods")
    review_dir = film.film_dir / "review" / args.review_subdir
    review_dir.mkdir(parents=True, exist_ok=True)
    metrics_name = f"{args.review_subdir}_metrics.json"

    partial: dict = {}
    if args.stage in ("heroes", "all"):
        partial = run_heroes(film, review_dir)
    if args.stage == "heroes":
        (review_dir / metrics_name).write_text(
            json.dumps({"exec_profile": exec_prof.name, **partial}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(partial, indent=2))
        return

    full = run_preview(film, review_dir, exec_prof, partial)
    (review_dir / metrics_name).write_text(json.dumps(full, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(full, indent=2))


if __name__ == "__main__":
    main()
