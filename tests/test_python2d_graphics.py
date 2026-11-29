"""Unit tests for V0.2 reusable Python 2D graphics modules (camera, paint, ink, mech, lighting, timing)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from renderers.python2d.camera import Camera3D, NEAR_PLANE, voronoi_blocks
from renderers.python2d.ink import LocalizedCel, boil_points, catmull_rom_spline
from renderers.python2d.lighting import (
    add_lantern_illumination,
    apply_disc_bokeh,
    apply_film_finishing,
    disc_aperture_kernel,
)
from renderers.python2d.mech import coupled_angle, draw_cel_gear, draw_engraved_ring_cel
from renderers.python2d.paint import (
    paint_aged_brass,
    paint_aged_timber,
    paint_night_clouds,
    paint_weathered_stone,
)
from renderers.python2d.timing import keyed_scalar, quantize_exposure


def test_camera_projection_clipping_and_plane_warp() -> None:
    cam = Camera3D.from_fov(eye=(0.0, 0.0, 1.0), target=(0.0, 4.0, 1.0), fov_vertical_deg=50.0, width=360, height=640)
    xy, z = cam.project(np.array([[0.0, 4.0, 1.0], [1.0, 4.0, 1.0]]))
    assert z[0] == pytest.approx(4.0, abs=1e-4)
    assert xy[0, 0] == pytest.approx(180.0, abs=1e-2)
    assert xy[0, 1] == pytest.approx(320.0, abs=1e-2)
    assert xy[1, 0] > xy[0, 0]

    # Segment crossing behind camera clips cleanly at NEAR_PLANE; segment fully behind returns None
    assert cam.clip_segment((0.0, -2.0, 1.0), (0.0, -0.5, 1.0)) is None
    clipped = cam.clip_segment((0.0, -1.0, 1.0), (0.0, 3.0, 1.0))
    assert clipped is not None and clipped.shape == (2, 2) and np.all(np.isfinite(clipped))

    # Warp a horizontal floor plane at z=0
    tex = np.ones((64, 64, 3), dtype=np.float32) * 0.5
    warped = cam.warp_plane(tex, p0=(-2.0, 2.0, 0.0), e1=(1.0, 0.0, 0.0), e2=(0.0, 1.0, 0.0), meters_w=4.0, meters_h=4.0)
    assert warped.shape == (640, 360, 4) and warped.dtype == np.float32
    assert float(warped[..., 3].max()) > 0.9
    # Sky pixels above horizon must remain zero alpha
    assert float(warped[20, 180, 3]) == 0.0


def test_painted_materials_are_deterministic_and_finite() -> None:
    s1 = paint_weathered_stone(128, 128, 0.5, seed=7)
    s2 = paint_weathered_stone(128, 128, 0.5, seed=7)
    assert s1.shape == (128, 128, 3) and s1.dtype == np.float32
    assert np.array_equal(s1, s2)

    t1 = paint_aged_timber(128, 96, 0.5, seed=9)
    b1 = paint_aged_brass(96, 96, 0.5, seed=11)
    c1 = paint_night_clouds(128, 128, 0.5, seed=13)
    for arr in (s1, t1, b1, c1):
        assert np.all(np.isfinite(arr))
        assert float(arr.std()) > 0.01  # Not flat uniform fill

    # Voronoi crevice check
    y, x = np.mgrid[0:64, 0:64].astype(np.float32)
    crev, cid = voronoi_blocks(x, y, 20.0, 14.0, seed=5)
    assert float(crev.min()) >= 0.0 and float(cid.max()) <= 1.0


def test_localized_cel_ink_mech_and_lighting() -> None:
    pts = catmull_rom_spline([(10, 10), (40, 20), (60, 55), (25, 70)], closed=True)
    assert len(pts) >= 24

    b_a = boil_points(pts, 0.5, draw_index=4, seed=99)
    b_b = boil_points(pts, 0.5, draw_index=4, seed=99)
    b_c = boil_points(pts, 0.5, draw_index=6, seed=99)
    assert np.array_equal(b_a, b_b)
    assert not np.array_equal(b_a, b_c)

    cel = LocalizedCel(10, 10, 140, 140, supersample=2)
    draw_cel_gear(
        cel,
        80.0,
        80.0,
        52.0,
        16.0,
        12,
        0.3,
        lit_hex="#d6a248",
        shadow_hex="#5c3e1e",
        rim_hex="#ffe49e",
        ink_hex="#1c1522",
        ink_width=2.5,
    )
    draw_engraved_ring_cel(
        cel,
        80.0,
        80.0,
        62.0,
        52.0,
        0.1,
        lit_hex="#c2923c",
        shadow_hex="#4e3418",
        rim_hex="#ffd98a",
        ink_hex="#1c1522",
        ink_width=2.0,
    )
    base = np.full((180, 180, 3), 0.1, dtype=np.float32)
    comp = cel.composite_onto(base)
    assert comp.shape == base.shape and comp.dtype == np.float32
    assert not np.array_equal(comp, base)

    lit = add_lantern_illumination(comp, 40.0, 40.0, 80.0)
    assert float(lit[40, 40, 0]) > float(comp[40, 40, 0])

    k = disc_aperture_kernel(4.0)
    assert float(k.sum()) == pytest.approx(1.0, abs=1e-5)
    fg = np.zeros((64, 64, 4), dtype=np.float32)
    fg[28:36, 28:36] = 1.0
    blurred = apply_disc_bokeh(fg, 3.0)
    assert float(blurred[27, 27, 3]) > 0.0
    assert float(blurred[24, 24, 3]) == 0.0  # outside circular aperture radius

    fin = apply_film_finishing(lit, frame_idx=3, seed=55, scale=0.5)
    assert fin.shape == lit.shape and np.all(np.isfinite(fin))


def test_exposure_timing_and_coupled_rotation() -> None:
    assert [quantize_exposure(f, 2) for f in range(6)] == [0, 0, 2, 2, 4, 4]
    assert [quantize_exposure(f, 3) for f in range(6)] == [0, 0, 0, 3, 3, 3]
    assert coupled_angle(1.0, 60.0, ratio=0.5) == pytest.approx(math.pi, abs=1e-6)
    assert keyed_scalar(0.5, [(0.0, 10.0), (1.0, 20.0)]) == pytest.approx(15.0, abs=1e-5)
