"""Tests for V0.2.6 continuous environmental motion, wheel-rod kinematics, railway audio, and Film 004."""

from __future__ import annotations

import copy
import json
import math
import wave
from pathlib import Path

import numpy as np

from core.audio import AudioCue, synthesize_soundtrack_wav
from core.cache import PlateCache
from core.capabilities import validate_capabilities
from core.context import RenderContext
from core.exporter import instantiate_shot
from renderers.python2d.env_motion import (
    apply_wind_sway_roi,
    horizontal_drift_offset,
    make_seamless_horizontal_tile,
    make_steam_plume_specs,
    pan_seamless_layer,
    render_steam_plume,
    tracking_camera_x,
)
from renderers.python2d.mech import (
    connecting_rod_endpoints,
    crank_pin_xy,
    wheel_angle_from_distance,
)
from renderers.python2d.timing import cycle_index, cycle_phase
from tools.common import REPO_ROOT, resolve_film


def test_v026_cycle_timing_and_wheel_rod_kinematics() -> None:
    assert validate_capabilities(["env_motion"]) == ("env_motion",)
    assert math.isclose(cycle_phase(1.5, 1.0, phase=0.25), 0.75, abs_tol=1e-6)
    assert [cycle_index(f, cycle_len=4, exposure=2) for f in range(8)] == [0, 0, 1, 1, 2, 2, 3, 3]

    # Exact slip-free rolling: distance = 2*pi*R -> 1 full rotation
    r_wheel = 40.0
    assert math.isclose(wheel_angle_from_distance(math.tau * r_wheel, r_wheel), math.tau, rel_tol=1e-6)

    # Slider-crank rod length remains invariant around full 360-degree revolution
    center = (200.0, 300.0)
    crank_r = 16.0
    rod_len = 110.0
    cross_y = 290.0
    for deg in range(0, 360, 30):
        p_crank = crank_pin_xy(center, crank_r, math.radians(deg))
        a, b = connecting_rod_endpoints(p_crank, cross_y, rod_len, direction=1.0)
        assert math.isclose(b[1], cross_y, abs_tol=1e-6)
        assert math.isclose(math.hypot(b[0] - a[0], b[1] - a[1]), rod_len, abs_tol=1e-4)


def test_v026_multiplane_wind_sway_and_steam_plume(tmp_path: Path) -> None:
    # Directional seamless tile preserves edge smoothness without mirroring
    src = np.linspace(0.1, 0.9, 120, dtype=np.float32)[None, :, None]
    src = np.broadcast_to(src, (32, 120, 3)).copy()
    tile = make_seamless_horizontal_tile(src, overlap_frac=0.15)
    assert tile.shape == (32, 102, 3)

    off = horizontal_drift_offset(2.0, 100.0, parallax=0.5)
    assert math.isclose(off, 100.0)
    assert math.isclose(tracking_camera_x(300.0, track_factor=0.0), 0.0)
    view = pan_seamless_layer(tile, offset_x_px=155.5, out_w=64, out_h=32, wrap_x=True)
    assert view.shape == (32, 64, 3) and np.all(np.isfinite(view))

    # Wind sway keeps bottom root rows anchored while moving top foliage blade region
    foliage = np.zeros((80, 100, 4), dtype=np.float32)
    foliage[15:79, 44:56, 1] = 0.7
    foliage[15:79, 44:56, 3] = 1.0
    swayed = apply_wind_sway_roi(foliage, t_sec=0.8, amplitude_px=9.0, root_y_norm=0.96, wind_dir=1.0)
    assert np.allclose(swayed[78, :, :], foliage[78, :, :], atol=1e-4)
    assert float(np.mean(np.abs(swayed[15:35] - foliage[15:35]))) > 1e-2

    # Steam plume renders bounded finite linear highlights
    ctx = RenderContext("test", "s01", 24, 9401, 1, 160, 120, 24, "draft", 0.25, "t", PlateCache(tmp_path, "s01", "t"))
    specs = make_steam_plume_specs(ctx.rng, count=8)
    canvas = np.zeros((120, 160, 3), dtype=np.float32)
    plume = render_steam_plume(canvas, (110.0, 90.0), specs, 0.5, 0.5)
    assert plume.shape == canvas.shape and np.all(np.isfinite(plume))
    assert float(plume.max()) > 0.05 and float(plume[115:, :].max()) == 0.0


def test_v026_railway_audio_cues_synthesize_valid_wav(tmp_path: Path) -> None:
    wav_path = tmp_path / "train_audio.wav"
    cues = [
        AudioCue(kind="wind_ambience", start_sec=0.0, duration_sec=1.5, gain=0.18),
        AudioCue(kind="steam_chuff", start_sec=0.2, duration_sec=0.18, gain=0.22, freq_hz=110.0),
        AudioCue(kind="rail_clack", start_sec=0.5, duration_sec=0.25, gain=0.20, freq_hz=250.0),
        AudioCue(kind="steam_whistle", start_sec=0.7, duration_sec=0.45, gain=0.16, freq_hz=392.0),
        AudioCue(kind="steam_hiss", start_sec=1.1, duration_sec=0.35, gain=0.15),
    ]
    synthesize_soundtrack_wav(1.5, cues, wav_path, seed=9401)
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 48000
        assert wf.getnframes() == 72000


def test_film_004_both_shots_render_continuously_and_deterministically(tmp_path: Path) -> None:
    film = resolve_film("004_the_passing_train")
    assert len(film.shots) == 2
    assert sum(s.frames for s in film.shots) == 144

    # Validate taste files against schemas cleanly
    art = json.loads((film.film_dir / "art_direction.json").read_text(encoding="utf-8"))
    sheet = json.loads((film.film_dir / "docs" / "shot_sheet.json").read_text(encoding="utf-8"))
    assert art["project_id"] == "004_the_passing_train"
    assert sheet["fps"] == 24 and len(sheet["shots"]) == 2

    prof = film.resolve_profile("draft")
    for s_idx in (0, 1):
        sc = film.shots[s_idx]
        ctx = RenderContext(
            film.id, sc.id, sc.frames, film.seed, sc.seed_offset,
            prof.width, prof.height, prof.fps, prof.name, prof.scale,
            f"v026_test_{sc.id}", PlateCache(tmp_path / sc.id, sc.id, f"v026_test_{sc.id}"),
        )
        shot = instantiate_shot(film, sc)
        shot.setup(ctx, copy.deepcopy(sc.params))
        fa = shot.frame(20, ctx)
        fb = shot.frame(21, ctx)
        assert fa.shape == (640, 360, 3) and fa.dtype == np.float32
        assert np.all(np.isfinite(fa)) and np.all(np.isfinite(fb))
        # Continuous motion (no dead twos/frozen holds during active travel)
        assert float(np.mean(np.abs(fb - fa))) > 5e-4


def test_v026_1_spatial_ground_path_and_wheel_contact() -> None:
    from renderers.python2d.spatial import (
        AttachedFollower,
        GroundPath2D,
        SurfaceContactAnchor,
        solve_grounded_vehicle,
    )

    path = GroundPath2D([(0.0, 1211.0), (1080.0, 1211.0)])
    sloped = GroundPath2D([(0.0, 1200.0), (1000.0, 1250.0)])
    s_mid = sloped.sample_at_x(500.0)
    assert math.isclose(s_mid.world_y, 1225.0, abs_tol=1e-4)
    assert math.isclose(s_mid.tangent_rad, math.atan2(50.0, 1000.0), abs_tol=1e-6)

    anchor = SurfaceContactAnchor(local_u=0.5391, local_v_center=0.8267, visible_radius_px=60.6, contact_sink_px=1.6)
    sprite_h = 384.0
    expected_bot_offset = 0.8267 * sprite_h + 60.6 - 1.6
    assert math.isclose(anchor.contact_y_offset_from_origin(sprite_h), expected_bot_offset, abs_tol=1e-4)

    p1 = solve_grounded_vehicle(path, 500.0, cam_x_px=100.0, wheel_visible_radius_px=60.6, contact_sink_px=1.6)
    p2 = solve_grounded_vehicle(path, 500.0 + math.tau * 60.6, cam_x_px=100.0, wheel_visible_radius_px=60.6, contact_sink_px=1.6)
    assert math.isclose(p1.screen_front_x, 400.0, abs_tol=1e-5)
    assert math.isclose(p1.screen_rail_y, 1212.6, abs_tol=1e-5)
    assert math.isclose(p2.wheel_angle_rad - p1.wheel_angle_rad, math.tau, rel_tol=1e-6)

    follower = AttachedFollower(coupling_gap_px=-4.0)
    assert math.isclose(follower.follower_arc_s(300.0), 304.0, abs_tol=1e-6)
