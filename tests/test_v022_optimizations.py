"""Tests for V0.2.2 incremental optimizations: ROI compositing, LUT color accuracy, finishing, warp, held pose."""

from __future__ import annotations

import numpy as np
import pytest

from core.compositor import over_premult, over_premult_roi
from renderers.python2d.ink import LocalizedCel
from renderers.python2d.lighting import (
    add_surface_rim_highlight,
    add_volumetric_shaft,
    project_contact_shadow,
)


def test_over_premult_roi_clipped_negative_offscreen_and_rotated() -> None:
    base = np.full((120, 100, 3), 0.2, dtype=np.float32)

    # Small patch placed at negative (-12, -8) top-left clipping cleanly
    patch = np.zeros((40, 36, 4), dtype=np.float32)
    patch[..., :3] = 0.6 * 0.5
    patch[..., 3] = 0.5
    res_neg = over_premult_roi(base, patch, -12, -8)

    full = np.zeros((120, 100, 4), dtype=np.float32)
    full[0:32, 0:24] = patch[8:40, 12:36]
    ref_neg = over_premult(base, full)
    assert np.allclose(res_neg, ref_neg, atol=1e-7)

    # Bottom-right overhang & completely off-screen patches
    res_br = over_premult_roi(base, patch, 85, 100)
    full_br = np.zeros((120, 100, 4), dtype=np.float32)
    full_br[100:120, 85:100] = patch[:20, :15]
    assert np.allclose(res_br, over_premult(base, full_br), atol=1e-7)

    res_off = over_premult_roi(base, patch, -50, -50)
    assert np.array_equal(res_off, base)
    assert res_off is not base  # Must not alias caller buffer

    # LocalizedCel rotated shape clipped near right/bottom border
    cel = LocalizedCel(70, 80, 45, 45, supersample=2)
    ang = 0.65
    pts = np.array([(92 + 22 * np.cos(a + ang), 102 + 12 * np.sin(a + ang)) for a in np.linspace(0, 2 * np.pi, 12, endpoint=False)])
    cel.fill(pts, "#ffd28a", closed=True)
    x0, y0, roi_p = cel.to_roi_linear_premult()
    assert np.all(np.isfinite(roi_p))
    out_rot = over_premult_roi(base, roi_p, x0, y0)
    assert np.all(out_rot[80:120, 70:100] >= base[80:120, 70:100] - 1e-6)
    assert np.array_equal(out_rot[:75, :65], base[:75, :65])


def test_roi_shadow_rim_and_volumetric_exact_parity() -> None:
    base = np.full((320, 280, 3), 0.15, dtype=np.float32)
    alpha = np.zeros((320, 280), dtype=np.float32)
    alpha[100:160, 90:150] = 0.9

    sh = project_contact_shadow(base, alpha, shift_x=12.0, shift_y=18.0, blur_sigma=4.0, opacity=0.7)
    assert np.all(np.isfinite(sh))
    # Untouched region outside padded shadow radius must remain bit-exact
    assert np.array_equal(sh[:40, :40], base[:40, :40])
    assert float(sh[145, 130, 0]) < float(base[145, 130, 0])

    rim = add_surface_rim_highlight(base, alpha, dir_xy=(0.7, -0.7), width_px=3.0, strength=0.4)
    assert np.array_equal(rim[:40, :40], base[:40, :40])
    assert float(rim[100, 148, 2]) > float(base[100, 148, 2])

    beam = add_volumetric_shaft(base, [(120, 20), (180, 20), (160, 180), (90, 180)], intensity=0.2, soft_px=6.0)
    assert np.array_equal(beam[260:, :], base[260:, :])
    assert float(beam[100, 135, 2]) > float(base[100, 135, 2])


def test_alpha_aware_2d_srgb_lut_exhaustive_exact_match() -> None:
    """Test ALL 65,536 (val_p, alpha) 8-bit pairs for Cairo premultiplied + straight LUT parity."""
    from core.color import (
        cairo_argb32_to_linear_premult_rgba,
        srgb_rgba_u8_to_linear_premult_rgba,
        srgb_to_linear,
    )

    a_vals = np.arange(256, dtype=np.uint8)[:, None]
    v_vals = np.arange(256, dtype=np.uint8)[None, :]
    bgra = np.zeros((256, 256, 4), dtype=np.uint8)
    bgra[..., 0] = v_vals  # B
    bgra[..., 1] = v_vals  # G
    bgra[..., 2] = v_vals  # R
    bgra[..., 3] = a_vals  # A

    lut_out = cairo_argb32_to_linear_premult_rgba(bgra)

    # Exact reference computation (without LUT path, via float32 fallback)
    ref_arr = bgra[..., [2, 1, 0, 3]].astype(np.float32) / 255.0
    ref_alpha = ref_arr[..., 3:4]
    safe_a = np.maximum(ref_alpha, 1e-6)
    straight_srgb = np.where(ref_alpha > 1e-6, np.clip(ref_arr[..., :3] / safe_a, 0.0, 1.0), 0.0)
    ref_out = np.concatenate([srgb_to_linear(straight_srgb) * ref_alpha, ref_alpha], axis=-1).astype(np.float32)

    assert np.array_equal(lut_out, ref_out)
    # Alpha-zero pixels must remain exact zero regardless of color channel garbage
    assert np.all(lut_out[0, :, :] == 0.0)

    # Straight RGBA path parity across all 256x256 (v, a) pairs
    straight_lut = srgb_rgba_u8_to_linear_premult_rgba(bgra, already_premultiplied=False)
    ref_straight = np.concatenate([srgb_to_linear(bgra[..., :3].astype(np.float32) / 255.0) * ref_alpha, ref_alpha], axis=-1).astype(np.float32)
    assert np.array_equal(straight_lut, ref_straight)


def test_film_finishing_immutability_determinism_and_shoulder() -> None:
    from renderers.python2d.lighting import apply_film_finishing

    src = np.full((64, 48, 3), 0.35, dtype=np.float32)
    src[:12, :12] = 1.25  # Above soft shoulder knee
    src_copy = src.copy()

    out1 = apply_film_finishing(src, frame_idx=5, seed=77, scale=0.5)
    out2 = apply_film_finishing(src, frame_idx=5, seed=77, scale=0.5)
    out3 = apply_film_finishing(src, frame_idx=6, seed=77, scale=0.5)

    assert np.array_equal(src, src_copy)  # Input must never be mutated in-place
    assert np.array_equal(out1, out2)
    assert not np.array_equal(out1, out3)  # Deterministic per-frame grain preserved
    assert float(out1.max()) <= 1.0 and float(out1.min()) >= 0.0


def test_camera3d_warp_plane_horizon_near_clip_and_parity() -> None:
    import cv2
    from renderers.python2d.camera import NEAR_PLANE, Camera3D

    cam = Camera3D.from_fov([0.0, -3.2, 1.35], [0.0, 4.0, 0.3], 42.0, 180, 320)
    rng = np.random.default_rng(11)
    tex = rng.random((64, 64, 4), dtype=np.float32)

    # 1. Behind camera returns exact zeros
    behind = cam.warp_plane(tex, [-1.0, -6.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0], 2.0, 2.0)
    assert np.all(behind == 0.0)

    # 2. Tilted plane crossing near-plane and horizon matches brute-force full-screen reference
    p0, e1, e2, mw, mh = [-4.0, -3.5, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], 8.0, 14.0
    fog = ([0.1, 0.15, 0.25], 1.5, 0.15)
    got = cam.warp_plane(tex, p0, e1, e2, mw, mh, fog=fog)

    # Exact brute-force reference using full-frame screen_rays & warpPerspective
    y_g, x_g = np.mgrid[0 : cam.h, 0 : cam.w].astype(np.float32)
    d_cam = np.stack([(x_g - cam.cx) / cam.f, (y_g - cam.cy) / cam.f, np.ones_like(x_g)], axis=-1)
    rays = (d_cam @ cam.R.astype(np.float32)).astype(np.float32)
    normal = np.cross(np.asarray(e1, dtype=np.float64), np.asarray(e2, dtype=np.float64))
    t_ref = cam.plane_depth(p0, normal, rays=rays)
    Hm = cam.plane_homography(p0, e1, e2, tex.shape[1], tex.shape[0], mw, mh)
    ref = cv2.warpPerspective(tex, Hm, (cam.w, cam.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    ref *= (t_ref > NEAR_PLANE)[..., None]
    dist = t_ref * np.linalg.norm(rays, axis=-1)
    k = 1.0 - np.exp(-np.maximum(0.0, dist - fog[1]) * fog[2])
    fog_col = np.asarray(fog[0], dtype=np.float32)[None, None, :]
    ref[..., :3] = ref[..., :3] * (1.0 - k[..., None]) + fog_col * (k[..., None] * ref[..., 3:4])

    assert float(np.max(np.abs(got - ref))) < 2e-5


def test_held_pose_cache_hits_eviction_and_key_invalidation() -> None:
    from renderers.python2d import HeldPoseCache, quantize_exposure

    cache = HeldPoseCache(maxsize=2)
    renders = 0

    def _make_builder(val: float):
        def _build() -> tuple[int, int, np.ndarray]:
            nonlocal renders
            renders += 1
            return 10, 20, np.full((8, 8, 4), val, dtype=np.float32)

        return _build

    # Consecutive frames quantized on twos share draw_idx -> 1 render, 1 hit
    d0 = quantize_exposure(0, exposure=2)
    d1 = quantize_exposure(1, exposure=2)
    assert d0 == d1 == 0
    k0 = ("gear", d0, 1.0, 1080)
    k1 = ("gear", d1, 1.0, 1080)
    a = cache.get_or_render(k0, _make_builder(0.5))
    b = cache.get_or_render(k1, _make_builder(0.5))
    assert a[2] is b[2]
    assert cache.hits == 1 and cache.misses == 1 and renders == 1
    assert not b[2].flags.writeable  # Cached entry must stay read-only

    # Changing camera zoom or draw_idx misses cleanly (no stale pose bleed)
    cache.get_or_render(("gear", d0, 1.005, 1080), _make_builder(0.7))
    cache.get_or_render(("gear", quantize_exposure(2, exposure=2), 1.005, 1080), _make_builder(0.9))
    assert len(cache) == 2  # Strictly bounded LRU maxsize=2
    assert renders == 3
    # Oldest entry ("gear", 0, 1.0, 1080) was evicted after accessing others
    cache.get_or_render(k0, _make_builder(0.5))
    assert renders == 4


