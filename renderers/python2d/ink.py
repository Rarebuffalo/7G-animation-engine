"""Variable-width tapered ink curves, deterministic boil, and localized 2x cel rendering."""

from __future__ import annotations

import math
from typing import Sequence

import cairo
import cv2
import numpy as np

from core.color import cairo_argb32_to_linear_premult_rgba, f32, hex_to_linear, hex_to_srgb


def catmull_rom_spline(
    points: Sequence[tuple[float, float]] | np.ndarray,
    *,
    closed: bool = False,
    corners: Sequence[int] = (),
    samples_per_seg: int = 8,
) -> np.ndarray:
    """Evaluate centripetal Catmull-Rom spline with optional sharp corner indices."""
    P = np.asarray(points, dtype=np.float64)
    if len(P) < 2:
        return P
    corner_set = sorted(set(int(i) % len(P) for i in corners))
    if corner_set:
        out: list[np.ndarray] = []
        if closed:
            for a, b in zip(corner_set, corner_set[1:] + [corner_set[0] + len(P)]):
                seg = P[[k % len(P) for k in range(a, b + 1)]]
                out.append(catmull_rom_spline(seg, closed=False, samples_per_seg=samples_per_seg)[:-1])
            return np.concatenate(out, axis=0)
        splits = [0] + [k for k in corner_set if 0 < k < len(P) - 1] + [len(P) - 1]
        for a, b in zip(splits[:-1], splits[1:]):
            out.append(catmull_rom_spline(P[a : b + 1], closed=False, samples_per_seg=samples_per_seg)[:-1])
        return np.vstack(out + [P[-1:]])

    m = len(P)
    if m < 3 and not closed:
        t = np.linspace(0.0, 1.0, max(2, samples_per_seg))[:, None]
        return P[0] * (1.0 - t) + P[-1] * t

    segs: list[np.ndarray] = []
    n_seg = m if closed else m - 1
    for i in range(n_seg):
        if closed:
            p0, p1, p2, p3 = P[(i - 1) % m], P[i], P[(i + 1) % m], P[(i + 2) % m]
        else:
            p1, p2 = P[i], P[i + 1]
            p0 = P[i - 1] if i > 0 else 2.0 * p1 - p2
            p3 = P[i + 2] if i + 2 < m else 2.0 * p2 - p1

        d1 = max(math.hypot(*(p1 - p0)), 1e-4) ** 0.5
        d2 = max(math.hypot(*(p2 - p1)), 1e-4) ** 0.5
        d3 = max(math.hypot(*(p3 - p2)), 1e-4) ** 0.5
        m1 = (p2 - p1) + d2 * ((p1 - p0) / d1 - (p2 - p0) / (d1 + d2))
        m2 = (p2 - p1) + d2 * ((p3 - p2) / d3 - (p3 - p1) / (d2 + d3))

        t = np.linspace(0.0, 1.0, max(3, samples_per_seg), endpoint=False)[:, None]
        h00 = 2.0 * t**3 - 3.0 * t**2 + 1.0
        h10 = t**3 - 2.0 * t**2 + t
        h01 = -2.0 * t**3 + 3.0 * t**2
        h11 = t**3 - t**2
        segs.append(h00 * p1 + h10 * m1 + h01 * p2 + h11 * m2)

    out_pts = np.concatenate(segs, axis=0)
    if not closed:
        out_pts = np.vstack([out_pts, P[-1]])
    return out_pts


def boil_points(
    points: np.ndarray,
    amplitude_px: float,
    draw_index: int,
    seed: int = 0,
) -> np.ndarray:
    """Apply subtle deterministic hand-ink jitter keyed by held drawing index (no per-frame shimmer)."""
    if amplitude_px <= 0.0:
        return np.asarray(points, dtype=np.float64)
    rng = np.random.default_rng(abs(int(seed)) * 10007 + abs(int(draw_index)) * 7919)
    return np.asarray(points, dtype=np.float64) + rng.normal(0.0, amplitude_px, size=np.shape(points))


def _resample_polyline(pts: np.ndarray, step_px: float = 3.0) -> np.ndarray:
    if len(pts) < 2:
        return pts
    diffs = np.diff(pts, axis=0)
    seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
    keep = np.r_[True, seg_len > 1e-5]
    pts = pts[keep]
    if len(pts) < 2:
        return pts
    cum = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    total = float(cum[-1])
    if total < 1e-4:
        return pts
    n = max(3, int(total / max(0.5, step_px)) + 1)
    u = np.linspace(0.0, total, n)
    return np.column_stack([np.interp(u, cum, pts[:, 0]), np.interp(u, cum, pts[:, 1])])


class LocalizedCel:
    """2x supersampled localized PyCairo cel surface emitting linear premultiplied RGBA."""

    def __init__(self, x0: int, y0: int, width: int, height: int, *, supersample: int = 2) -> None:
        self.x0 = int(x0)
        self.y0 = int(y0)
        self.w = max(2, int(width))
        self.h = max(2, int(height))
        self.ss = max(1, int(supersample))
        self.surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, self.w * self.ss, self.h * self.ss)
        self.ctx = cairo.Context(self.surface)
        self.ctx.scale(self.ss, self.ss)
        self.ctx.translate(-self.x0, -self.y0)
        self.ctx.set_antialias(cairo.ANTIALIAS_BEST)

    def path(self, pts: np.ndarray, *, closed: bool = True, new_path: bool = True) -> None:
        P = np.asarray(pts, dtype=np.float64)
        if len(P) == 0:
            return
        if new_path:
            self.ctx.new_path()
        self.ctx.move_to(float(P[0, 0]), float(P[0, 1]))
        for x, y in P[1:]:
            self.ctx.line_to(float(x), float(y))
        if closed:
            self.ctx.close_path()

    def fill(self, pts: np.ndarray, hex_color: str, alpha: float = 1.0, *, closed: bool = True) -> None:
        r, g, b = [float(v) for v in hex_to_srgb(hex_color)]
        self.path(pts, closed=closed)
        self.ctx.set_source_rgba(r, g, b, float(alpha))
        self.ctx.fill()

    def shade_clipped(
        self,
        base_pts: np.ndarray,
        shadow_pts: np.ndarray,
        shadow_hex: str,
        alpha: float = 1.0,
    ) -> None:
        """Paint a hard-edged cel shadow region clipped strictly inside base_pts."""
        self.ctx.save()
        self.path(base_pts, closed=True)
        self.ctx.clip()
        self.fill(shadow_pts, shadow_hex, alpha=alpha, closed=True)
        self.ctx.restore()

    def stroke_tapered(
        self,
        pts: np.ndarray,
        ink_hex: str,
        base_width: float,
        *,
        taper_start: float = 0.35,
        taper_end: float = 0.35,
        pressure_seed: int = 0,
        alpha: float = 1.0,
        closed: bool = False,
    ) -> None:
        """Stroke a variable-width organic ink ribbon along pts."""
        P = np.asarray(pts, dtype=np.float64)
        if closed and len(P) >= 3:
            P = np.vstack([P, P[0:1]])
        P = _resample_polyline(P, step_px=3.0)
        n = len(P)
        if n < 2:
            return

        tangents = np.zeros_like(P)
        tangents[1:-1] = P[2:] - P[:-2]
        tangents[0] = P[1] - P[0]
        tangents[-1] = P[-1] - P[-2]
        norms = np.hypot(tangents[:, 0], tangents[:, 1])[:, None]
        tangents = tangents / np.maximum(norms, 1e-6)
        normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])

        u = np.linspace(0.0, 1.0, n)
        if closed:
            envelope = np.ones(n, dtype=np.float64)
        else:
            s_env = np.clip(u / 0.14, 0.0, 1.0)
            e_env = np.clip((1.0 - u) / 0.14, 0.0, 1.0)
            envelope = np.minimum(
                taper_start + (1.0 - taper_start) * s_env,
                taper_end + (1.0 - taper_end) * e_env,
            )

        rng = np.random.default_rng(abs(int(pressure_seed)) + 17)
        # Smooth organic pen-pressure undulation
        ctrl = rng.uniform(0.82, 1.18, size=max(4, n // 6 + 2))
        pressure = np.interp(np.linspace(0.0, len(ctrl) - 1, n), np.arange(len(ctrl)), ctrl)
        half_w = (base_width * 0.5) * envelope * pressure

        left = P + normals * half_w[:, None]
        right = (P - normals * half_w[:, None])[::-1]
        ribbon = np.vstack([left, right])
        self.fill(ribbon, ink_hex, alpha=alpha, closed=True)

    def to_roi_linear_premult(self) -> tuple[int, int, np.ndarray]:
        """Downsample supersampled ROI and return (x0, y0, linear_premult_rgba float32)."""
        self.surface.flush()
        buf = np.frombuffer(self.surface.get_data(), dtype=np.uint8)
        bgra = buf.reshape((self.h * self.ss, self.w * self.ss, 4))
        if self.ss > 1:
            bgra = cv2.resize(bgra, (self.w, self.h), interpolation=cv2.INTER_AREA)
        return self.x0, self.y0, cairo_argb32_to_linear_premult_rgba(bgra)

    def composite_onto(self, full_linear_rgb: np.ndarray, opacity: float = 1.0) -> np.ndarray:
        """Composite localized ROI directly onto full linear RGB frame (H, W, 3)."""
        x0, y0, roi_rgba = self.to_roi_linear_premult()
        fh, fw = full_linear_rgb.shape[:2]
        rx0 = max(0, x0)
        ry0 = max(0, y0)
        rx1 = min(fw, x0 + self.w)
        ry1 = min(fh, y0 + self.h)
        if rx1 <= rx0 or ry1 <= ry0:
            return full_linear_rgb

        sx0, sy0 = rx0 - x0, ry0 - y0
        sx1, sy1 = sx0 + (rx1 - rx0), sy0 + (ry1 - ry0)
        patch = roi_rgba[sy0:sy1, sx0:sx1]
        la = np.clip(patch[..., 3:4] * opacity, 0.0, 1.0)
        out = full_linear_rgb.copy()
        out[ry0:ry1, rx0:rx1] = patch[..., :3] * opacity + out[ry0:ry1, rx0:rx1] * (1.0 - la)
        return out.astype(f32)
