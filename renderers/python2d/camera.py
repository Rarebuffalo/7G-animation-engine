"""Resolution-independent metric 3D pinhole camera, plane projection, and Voronoi blocks."""

from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np

from core.color import f32

NEAR_PLANE = 0.05


class Camera3D:
    """Right-handed world-space (+X right, +Y forward, +Z up) pinhole camera."""

    def __init__(
        self,
        eye: Sequence[float],
        target: Sequence[float],
        focal_px: float,
        width: int,
        height: int,
        *,
        cx: float | None = None,
        cy: float | None = None,
        roll: float = 0.0,
    ) -> None:
        self.eye = np.asarray(eye, dtype=np.float64)
        self.target = np.asarray(target, dtype=np.float64)
        self.f = float(focal_px)
        self.w = int(width)
        self.h = int(height)
        self.cx = self.w * 0.5 if cx is None else float(cx)
        self.cy = self.h * 0.5 if cy is None else float(cy)

        fwd = self.target - self.eye
        fwd_norm = float(np.linalg.norm(fwd))
        if fwd_norm < 1e-8:
            raise ValueError("Camera eye and target must not coincide")
        fwd /= fwd_norm

        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(fwd @ up)) > 0.999:
            up = np.array([0.0, 1.0, 0.0], dtype=np.float64)

        right = np.cross(fwd, up)
        right /= np.linalg.norm(right)
        up_cam = np.cross(right, fwd)

        if roll:
            c, s = math.cos(roll), math.sin(roll)
            right, up_cam = right * c + up_cam * s, up_cam * c - right * s

        # World -> camera basis: +x right, +y down on screen, +z forward
        self.R = np.stack([right, -up_cam, fwd], axis=0)
        self.K = np.array([[self.f, 0.0, self.cx], [0.0, self.f, self.cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    @classmethod
    def from_fov(
        cls,
        eye: Sequence[float],
        target: Sequence[float],
        fov_vertical_deg: float,
        width: int,
        height: int,
        *,
        cx_norm: float = 0.5,
        cy_norm: float = 0.5,
        roll: float = 0.0,
    ) -> Camera3D:
        """Construct a resolution-independent camera from vertical field-of-view in degrees."""
        focal_px = (height * 0.5) / math.tan(math.radians(fov_vertical_deg) * 0.5)
        return cls(
            eye=eye,
            target=target,
            focal_px=focal_px,
            width=width,
            height=height,
            cx=width * cx_norm,
            cy=height * cy_norm,
            roll=roll,
        )

    def world_to_cam(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64)
        return (pts - self.eye) @ self.R.T

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project world points -> (screen_xy, z_cam)."""
        c = self.world_to_cam(points)
        z = c[..., 2]
        zz = np.where(z > NEAR_PLANE, z, NEAR_PLANE)
        xy = np.stack([c[..., 0] / zz * self.f + self.cx, c[..., 1] / zz * self.f + self.cy], axis=-1)
        return xy, z

    def scale_at(self, point: Sequence[float]) -> float:
        """Return screen pixels per world meter at `point`."""
        z = float(self.world_to_cam(np.asarray(point, dtype=np.float64))[2])
        return self.f / max(z, NEAR_PLANE)

    def clip_segment(self, a: Sequence[float], b: Sequence[float]) -> np.ndarray | None:
        """Clip a 3D line segment against z_cam >= NEAR_PLANE and project to 2D screen endpoints."""
        pa = np.asarray(a, dtype=np.float64)
        pb = np.asarray(b, dtype=np.float64)
        za = float(self.world_to_cam(pa)[2])
        zb = float(self.world_to_cam(pb)[2])
        if za < NEAR_PLANE and zb < NEAR_PLANE:
            return None
        if za < NEAR_PLANE:
            t = (NEAR_PLANE - za) / (zb - za)
            pa = pa + (pb - pa) * t
        elif zb < NEAR_PLANE:
            t = (NEAR_PLANE - zb) / (za - zb)
            pb = pb + (pa - pb) * t
        pts2d, _ = self.project(np.stack([pa, pb], axis=0))
        return pts2d

    def screen_rays(self) -> np.ndarray:
        """Return world-space ray directions per pixel (z_cam = 1.0 along camera forward)."""
        y, x = np.mgrid[0 : self.h, 0 : self.w].astype(f32)
        d = np.stack([(x - self.cx) / self.f, (y - self.cy) / self.f, np.ones_like(x)], axis=-1)
        return (d @ self.R.astype(f32)).astype(f32)

    def plane_depth(self, p0: Sequence[float], normal: Sequence[float], rays: np.ndarray | None = None) -> np.ndarray:
        """Per-pixel ray distance along camera forward to hit plane (p0, normal); 0 behind camera."""
        d = self.screen_rays() if rays is None else rays
        n = np.asarray(normal, dtype=np.float64)
        den = d @ n.astype(f32)
        num = float((np.asarray(p0, dtype=np.float64) - self.eye) @ n)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = num / den
        return np.where(np.isfinite(t) & (t > NEAR_PLANE), t, 0.0).astype(f32)

    def plane_homography(
        self,
        p0: Sequence[float],
        e1: Sequence[float],
        e2: Sequence[float],
        tex_w: int,
        tex_h: int,
        meters_w: float,
        meters_h: float,
    ) -> np.ndarray:
        """Build exact 3x3 homography mapping texture px (u, v) -> screen px (x, y)."""
        v1 = np.asarray(e1, dtype=np.float64)
        v2 = np.asarray(e2, dtype=np.float64)
        origin = np.asarray(p0, dtype=np.float64)
        scale_mat = np.array([[meters_w / tex_w, 0.0, 0.0], [0.0, meters_h / tex_h, 0.0], [0.0, 0.0, 1.0]])
        basis = np.stack([self.R @ v1, self.R @ v2, self.R @ (origin - self.eye)], axis=1)
        return self.K @ basis @ scale_mat

    def warp_plane(
        self,
        texture: np.ndarray,
        p0: Sequence[float],
        e1: Sequence[float],
        e2: Sequence[float],
        meters_w: float,
        meters_h: float,
        *,
        fog: tuple[Sequence[float], float, float] | None = None,
        interp: int = cv2.INTER_LINEAR,
    ) -> np.ndarray:
        """Perspective-project a linear-RGB or premultiplied linear-RGBA texture into screen space."""
        th, tw = texture.shape[:2]
        if texture.shape[2] == 3:
            tex = np.dstack([texture.astype(f32), np.ones((th, tw), dtype=f32)])
        else:
            tex = texture.astype(f32)

        Hm = self.plane_homography(p0, e1, e2, tw, th, meters_w, meters_h)
        normal = np.cross(np.asarray(e1, dtype=np.float64), np.asarray(e2, dtype=np.float64))
        t_hit = self.plane_depth(p0, normal)

        warped = cv2.warpPerspective(tex, Hm, (self.w, self.h), flags=interp, borderMode=cv2.BORDER_CONSTANT)
        mask = (t_hit > NEAR_PLANE)[..., None].astype(f32)
        warped = warped * mask

        if fog is not None:
            fog_rgb, fog_start, fog_density = fog
            rays = self.screen_rays()
            dist = t_hit * np.linalg.norm(rays, axis=-1)
            k = 1.0 - np.exp(-np.maximum(0.0, dist - fog_start) * fog_density)
            fog_col = np.asarray(fog_rgb, dtype=f32)[None, None, :]
            warped[..., :3] = warped[..., :3] * (1.0 - k[..., None]) + fog_col * (k[..., None] * warped[..., 3:4])

        return warped.astype(f32)


def voronoi_blocks(
    u: np.ndarray,
    v: np.ndarray,
    cell_w: float,
    cell_h: float,
    *,
    seed: int = 0,
    jitter: float = 0.62,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 3x3 Voronoi distance for irregular stone blocks: returns (crevice_dist, cell_id_01)."""
    rng = np.random.default_rng(seed)
    tab = rng.random((4096, 2), dtype=f32)
    tid = rng.random(4096, dtype=f32)

    x = u.astype(f32) / float(cell_w)
    y = v.astype(f32) / float(cell_h)
    ix = np.floor(x).astype(np.int64)
    iy = np.floor(y).astype(np.int64)

    d1 = np.full(x.shape, 9.0, dtype=f32)
    d2 = np.full(x.shape, 9.0, dtype=f32)
    cell_id = np.zeros(x.shape, dtype=f32)

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            nx = ix + dx
            ny = iy + dy
            h = ((nx * 73856093) ^ (ny * 19349663)) & 4095
            px = nx.astype(f32) + 0.5 + (tab[h, 0] - 0.5) * jitter
            py = ny.astype(f32) + 0.5 + (tab[h, 1] - 0.5) * jitter
            dist = np.hypot(x - px, y - py)

            closer_1 = dist < d1
            d2 = np.where(closer_1, d1, np.minimum(d2, dist))
            d1 = np.where(closer_1, dist, d1)
            cell_id = np.where(closer_1, tid[h], cell_id)

    return np.maximum(0.0, d2 - d1), cell_id
