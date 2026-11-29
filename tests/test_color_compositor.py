"""Unit tests for linear-light color conversions, Cairo ARGB32 decoding, and premultiplied alpha compositing."""

from __future__ import annotations

import numpy as np
import pytest

from core.color import (
    cairo_argb32_to_linear_premult_rgba,
    hex_to_linear,
    linear_to_srgb,
    srgb_rgba_u8_to_linear_premult_rgba,
    srgb_to_linear,
)
from core.compositor import linear_rgb_to_srgb_u8, over_premult


def test_srgb_linear_roundtrip() -> None:
    vals = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lin = srgb_to_linear(vals)
    back = linear_to_srgb(lin)
    assert np.allclose(vals, back, atol=1e-5)
    # Mid-gray in sRGB (~0.5) is ~0.214 in linear light
    mid_lin = float(srgb_to_linear(np.array([0.5], dtype=np.float32))[0])
    assert 0.21 < mid_lin < 0.22


def test_premultiplied_over_compositing_and_transparent_edges() -> None:
    # Linear white base (1, 1, 1) and linear black base (0, 0, 0)
    black_base = np.zeros((2, 2, 3), dtype=np.float32)
    # Half-transparent pure linear red premultiplied RGBA -> rgb=(0.5, 0, 0), a=0.5
    half_red = np.zeros((2, 2, 4), dtype=np.float32)
    half_red[..., 0] = 0.5
    half_red[..., 3] = 0.5

    out_over_black = over_premult(black_base, half_red)
    assert np.allclose(out_over_black[..., 0], 0.5, atol=1e-6)
    assert np.allclose(out_over_black[..., 1:], 0.0, atol=1e-6)

    # Zero-alpha transparent edge must leave base completely unchanged (no dark/bright halo)
    edge_base = np.full((2, 2, 3), 0.35, dtype=np.float32)
    zero_alpha_layer = np.zeros((2, 2, 4), dtype=np.float32)
    out_edge = over_premult(edge_base, zero_alpha_layer)
    assert np.allclose(out_edge, edge_base, atol=1e-6)

    # Linear-light half-transparent white (a=0.5) over linear black -> 0.5 linear -> ~188 sRGB u8 (NOT 128!)
    half_white = np.full((1, 1, 4), 0.5, dtype=np.float32)
    comp = over_premult(np.zeros((1, 1, 3), dtype=np.float32), half_white)
    u8 = linear_rgb_to_srgb_u8(comp)
    assert int(u8[0, 0, 0]) == 188


def test_cairo_argb32_premultiplied_bgra_to_linear_rgba() -> None:
    # Simulate Cairo ARGB32 little-endian [B, G, R, A] for ~50% alpha pure sRGB red (#ff0000):
    # sRGB premultiplied R = 128, A = 128 -> straight R ~= 1.0 -> linear R ~= 1.0 -> linear premult R ~= 128/255
    bgra = np.zeros((2, 2, 4), dtype=np.uint8)
    bgra[..., 2] = 128  # R
    bgra[..., 3] = 128  # A

    lin_rgba = cairo_argb32_to_linear_premult_rgba(bgra)
    alpha = 128.0 / 255.0
    assert lin_rgba.dtype == np.float32
    assert np.allclose(lin_rgba[..., 3], alpha, atol=1e-5)
    assert np.allclose(lin_rgba[..., 0], alpha, atol=1e-3)
    assert np.allclose(lin_rgba[..., 1:3], 0.0, atol=1e-6)

    # Transparent pixel (A=0) stays strictly zero
    bgra_zero = np.zeros((1, 1, 4), dtype=np.uint8)
    lin_zero = cairo_argb32_to_linear_premult_rgba(bgra_zero)
    assert np.allclose(lin_zero, 0.0)

    # Compare straight sRGB u8 helper
    straight = np.array([[[255, 128, 0, 128]]], dtype=np.uint8)
    lin_straight = srgb_rgba_u8_to_linear_premult_rgba(straight, already_premultiplied=False)
    expected_g = float(hex_to_linear("#ff8000")[1]) * (128.0 / 255.0)
    assert lin_straight[0, 0, 1] == pytest.approx(expected_g, abs=1e-4)
