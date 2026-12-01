"""Tests for V0.2.5 cutout_rig_2d, border_flood/crop_norm prep, minimal audio synthesis, and Film 003."""

from __future__ import annotations

import copy
import json
import wave
from pathlib import Path

import numpy as np
from PIL import Image

from core.audio import AudioCue, mux_wav_into_mp4, synthesize_soundtrack_wav
from core.cache import PlateCache
from core.capabilities import resolve_capability, validate_capabilities
from core.context import RenderContext
from core.exporter import assemble_film, instantiate_shot, probe_video
from renderers.python2d.asset_prep import AssetPrepSpec, prepare_asset
from renderers.python2d.rig import (
    RigDrawing,
    RigNode,
    evaluate_rig_transforms,
    exposure_schedule_from_xsheet,
    render_rig_to_frame,
    select_pose_by_frame,
)
from tools.common import REPO_ROOT, resolve_film


def test_cutout_rig_2d_hierarchy_pivots_and_pose_schedule() -> None:
    assert validate_capabilities(["cutout_rig_2d"]) == ("cutout_rig_2d",)
    rig_mod = resolve_capability("cutout_rig_2d")
    assert hasattr(rig_mod, "render_rig_to_frame")

    torso_rgba = np.zeros((40, 40, 4), dtype=np.float32)
    torso_rgba[10:35, 10:30] = [0.2, 0.3, 0.6, 1.0]
    head_rgba = np.zeros((24, 24, 4), dtype=np.float32)
    head_rgba[4:20, 4:20] = [0.8, 0.6, 0.5, 1.0]

    nodes = [
        RigNode(
            name="torso",
            parent=None,
            pos_offset_px=(0.0, 4.0),
            angle_deg=0.0,
            z_order=10,
            drawing_id="base",
            drawings={"base": RigDrawing(torso_rgba, pivot_norm=(0.5, 0.8))},
        ),
        RigNode(
            name="head",
            parent="torso",
            anchor_in_parent_norm=(0.5, 0.25),
            angle_deg=12.0,
            z_order=20,
            drawing_id="alt",
            drawings={"alt": RigDrawing(head_rgba, pivot_norm=(0.5, 0.9))},
        ),
    ]
    mats = evaluate_rig_transforms(nodes, root_pos_px=(64.0, 80.0))
    assert "torso" in mats and "head" in mats

    canvas = np.zeros((128, 128, 3), dtype=np.float32)
    out = render_rig_to_frame(canvas, nodes, root_pos_px=(64.0, 80.0))
    assert out.shape == (128, 128, 3) and out.dtype == np.float32
    assert float(out.max()) > 0.5

    assert select_pose_by_frame(0, [(0, "a"), (6, "b"), (16, "c")]) == "a"
    assert select_pose_by_frame(10, [(0, "a"), (6, "b"), (16, "c")]) == "b"
    assert select_pose_by_frame(20, [(0, "a"), (6, "b"), (16, "c")]) == "c"


def test_border_flood_and_crop_norm_prep(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    prep_dir = tmp_path / "prepared"
    raw_dir.mkdir()

    # Warm parchment backdrop with an interior cream collar shape enclosed by dark ink
    img = np.full((120, 200, 3), [248, 244, 232], dtype=np.uint8)
    img[20:100, 110:180] = [40, 32, 30]  # ink border
    img[24:96, 114:176] = [235, 224, 198]  # interior cream collar should remain opaque!
    Image.fromarray(img, mode="RGB").save(raw_dir / "sheet.png")

    spec = AssetPrepSpec(
        id="right_fig",
        raw_relpath="sheet.png",
        kind="cutout",
        matte_mode="border_flood",
        chroma_val_min=24,
        softness_px=0.8,
        crop_norm=(0.5, 0.0, 1.0, 1.0),
        target_size=(100, 120),
        validate_alpha=True,
    )
    entry = prepare_asset(spec, raw_root=raw_dir, prepared_root=prep_dir)
    assert entry["alpha_valid"] is True
    out = np.array(Image.open(prep_dir / "right_fig.png"))
    assert out.shape == (120, 100, 4)
    # Exterior border transparent, interior cream center opaque
    assert int(out[5, 5, 3]) == 0
    assert int(out[60, 45, 3]) >= 245


def test_audio_synth_determinism_and_mp4_mux(tmp_path: Path) -> None:
    cues = [
        AudioCue(kind="room_ambience", start_sec=0.0, duration_sec=0.5, gain=0.05),
        AudioCue(kind="mech_click", start_sec=0.15, duration_sec=0.08, gain=0.45, freq_hz=2600.0),
        AudioCue(kind="celestial_chime", start_sec=0.25, duration_sec=0.25, gain=0.18, freq_hz=330.0),
    ]
    wav1 = synthesize_soundtrack_wav(0.5, cues, tmp_path / "a.wav", seed=42)
    wav2 = synthesize_soundtrack_wav(0.5, cues, tmp_path / "b.wav", seed=42)
    assert wav1.read_bytes() == wav2.read_bytes()
    with wave.open(str(wav1), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 48000
        assert wf.getnframes() == 24000

    # Assemble 4-frame smoke clip and mux audio without modifying silent original
    import shutil

    src_film = REPO_ROOT / "films" / "000_core_smoke_test"
    tmp_film_dir = tmp_path / "smoke_audio"
    shutil.copytree(src_film / "shots", tmp_film_dir / "shots")
    mf = json.loads((src_film / "film.json").read_text(encoding="utf-8"))
    mf["shots"] = [mf["shots"][0]]
    mf["shots"][0]["frames"] = 12
    (tmp_film_dir / "film.json").write_text(json.dumps(mf), encoding="utf-8")

    film = resolve_film(str(tmp_film_dir))
    silent_mp4, _, probe_silent = assemble_film(film, film.resolve_profile("draft"), REPO_ROOT)
    silent_bytes_before = silent_mp4.read_bytes()

    sound_mp4 = tmp_path / "with_sound.mp4"
    mux_wav_into_mp4(silent_mp4, wav1, sound_mp4)
    assert silent_mp4.read_bytes() == silent_bytes_before
    probe_sound = probe_video(sound_mp4)
    assert probe_sound.nb_decoded_frames == probe_silent.nb_decoded_frames == 12


def test_film_003_all_shots_render_deterministically_with_motion(tmp_path: Path) -> None:
    film = resolve_film("003_astronomer_discovery")
    assert sum(s.frames for s in film.shots) == 120
    prof = film.resolve_profile("draft")

    for s_idx, sample_pair in enumerate([(2, 16), (4, 24), (2, 24)]):
        sc = film.shots[s_idx]
        params = copy.deepcopy(sc.params)
        ctx = RenderContext(
            film.id, sc.id, sc.frames, film.seed, sc.seed_offset,
            prof.width, prof.height, prof.fps, prof.name, prof.scale,
            f"v025_test_{sc.id}", PlateCache(tmp_path / sc.id, sc.id, f"v025_test_{sc.id}"),
        )
        shot = instantiate_shot(film, sc)
        shot.setup(ctx, params)
        fa = shot.frame(sample_pair[0], ctx)
        fb = shot.frame(sample_pair[1], ctx)
        assert fa.shape == (640, 360, 3) and fa.dtype == np.float32
        assert np.all(np.isfinite(fa)) and np.all(np.isfinite(fb))
        assert float(np.mean(np.abs(fb - fa))) > 1e-4

        # Also verify Approach A (`pose_sub`) on Shot 2
        if sc.id == "s02_anticipation_turn":
            p_sub = copy.deepcopy(params)
            p_sub["technique"] = "pose_sub"
            shot_sub = instantiate_shot(film, sc)
            shot_sub.setup(ctx, p_sub)
            f_sub = shot_sub.frame(19, ctx)
            assert f_sub.shape == (640, 360, 3) and np.all(np.isfinite(f_sub))


def test_v025_1_xsheet_schedule_and_front_head_turn_poses(tmp_path: Path) -> None:
    rows = [
        {"frames": [0, 4], "drawing": "study"},
        {"frames": [5, 9], "drawing": "anticipation"},
        {"frames": [10, 15], "drawing": "alert_up"},
        {"frames": [16, 20], "drawing": "turn_front"},
        {"frames": [21, 25], "drawing": "turn_mid"},
        {"frames": [26, 47], "drawing": "turn_wonder"},
    ]
    sched = exposure_schedule_from_xsheet(rows)
    assert select_pose_by_frame(13, sched) == "alert_up"
    assert select_pose_by_frame(18, sched) == "turn_front"
    assert select_pose_by_frame(23, sched) == "turn_mid"

    sheet = json.loads((REPO_ROOT / "films" / "003_astronomer_discovery" / "docs" / "shot_sheet.json").read_text(encoding="utf-8"))
    s02_sheet = next(s for s in sheet["shots"] if s["id"] == "s02_anticipation_turn")
    s02_sched = exposure_schedule_from_xsheet(s02_sheet["exposure_sheet"])
    assert select_pose_by_frame(18, s02_sched) == "turn_front"

    film = resolve_film("003_astronomer_discovery")
    prof = film.resolve_profile("draft")
    sc = next(s for s in film.shots if s.id == "s02_anticipation_turn")
    ctx = RenderContext(
        film.id, sc.id, sc.frames, film.seed, sc.seed_offset,
        prof.width, prof.height, prof.fps, prof.name, prof.scale,
        "v025_1_test", PlateCache(tmp_path / "cache", sc.id, "v025_1_test"),
    )

    shot_refined = instantiate_shot(film, sc)
    shot_refined.setup(ctx, copy.deepcopy(sc.params))
    f_alert = shot_refined.frame(13, ctx)
    f_front = shot_refined.frame(18, ctx)
    assert float(np.mean(np.abs(f_front - f_alert))) > 1e-3

    p_legacy = copy.deepcopy(sc.params)
    p_legacy["legacy_v025_schedule"] = True
    shot_legacy = instantiate_shot(film, sc)
    shot_legacy.setup(ctx, p_legacy)
    f_legacy_front = shot_legacy.frame(18, ctx)
    assert float(np.mean(np.abs(f_front - f_legacy_front))) > 1e-3
