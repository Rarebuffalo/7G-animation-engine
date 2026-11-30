"""Local hybrid asset preparation pipeline (immutable raw -> prepared sRGB derivatives + manifest).

Handles:
- Embedded ICC profile -> sRGB normalization via PIL.ImageCms (straight alpha preserved)
- Strict alpha matte validation
- HSV chroma-key matte extraction + foreground color edge decontamination
- Polygon & curved architectural arch matte cutouts (feathered antialiased edges)
- Overscan padding & premultiplied-linear resizing to eliminate border fringes
- Content-addressed SHA-256 caching + JSON-schema-conformant `asset_manifest.json`
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageCms

from core.color import f32, linear_to_srgb, srgb_rgba_u8_to_linear_premult_rgba
from renderers.python2d.assets import resize_premult_rgba


class AssetValidationError(ValueError):
    """Raised when a raw or prepared hybrid asset violates matte/alpha/color requirements."""


@dataclass(frozen=True)
class AssetPrepSpec:
    """Declarative preparation instruction mapping one immutable raw image to one prepared asset."""

    id: str
    raw_relpath: str
    kind: str = "cutout"  # "plate" | "cutout"
    target_size: tuple[int, int] | None = None  # (w, h)
    overscan_px: tuple[int, int, int, int] = (0, 0, 0, 0)  # top, right, bottom, left
    overscan_mode: str = "transparent"  # "transparent" | "edge"
    matte_mode: str = "existing_alpha"  # "existing_alpha" | "none" | "hsv_chroma" | "border_flood" | "polygon" | "polygon_extend" | "arch"
    chroma_hue_range: tuple[int, int] = (42, 82)
    chroma_sat_min: int = 45
    chroma_val_min: int = 35
    softness_px: float = 1.5
    decontaminate: bool = True
    decontaminate_radius: int = 4
    crop_norm: tuple[float, float, float, float] | None = None  # (x0, y0, x1, y1) in [0, 1]
    polygons: tuple[tuple[tuple[float, float], ...], ...] = ()
    arch: tuple[float, float, float, float, float] | None = None  # cx_n, cy_n, rx_n, ry_n, bottom_y_n
    invert_mask: bool = False
    pivot: tuple[float, float] = (0.5, 0.5)
    z_order: int = 0
    validate_alpha: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _sha256_json(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def normalize_icc_to_srgb(pil_img: Image.Image) -> tuple[Image.Image, bool]:
    """Convert any embedded non-empty ICC profile to canonical sRGB while keeping straight alpha."""
    icc_bytes = pil_img.info.get("icc_profile")
    has_alpha = "A" in pil_img.getbands()
    work = pil_img.convert("RGBA" if has_alpha else "RGB")
    if not icc_bytes:
        return work, False

    src_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
    dst_profile = ImageCms.createProfile("sRGB")
    if has_alpha:
        r, g, b, a = work.split()
        rgb = Image.merge("RGB", (r, g, b))
        converted_rgb = ImageCms.profileToProfile(
            rgb, src_profile, dst_profile, renderingIntent=ImageCms.Intent.PERCEPTUAL, outputMode="RGB"
        )
        cr, cg, cb = converted_rgb.split()
        out = Image.merge("RGBA", (cr, cg, cb, a))
    else:
        out = ImageCms.profileToProfile(
            work, src_profile, dst_profile, renderingIntent=ImageCms.Intent.PERCEPTUAL, outputMode="RGB"
        )
    out.info.pop("icc_profile", None)
    return out, True


def validate_alpha_matte(
    rgba_u8: np.ndarray,
    *,
    min_fg_frac: float = 0.005,
    min_bg_frac: float = 0.005,
    strict: bool = False,
) -> dict[str, Any]:
    """Validate that an 8-bit RGBA cutout actually carries meaningful foreground & transparent regions."""
    if rgba_u8.ndim != 3 or rgba_u8.shape[2] != 4:
        raise AssetValidationError(f"Expected 4-channel RGBA image, got shape {rgba_u8.shape}")
    alpha = rgba_u8[..., 3]
    fg_frac = float((alpha >= 230).mean())
    bg_frac = float((alpha <= 12).mean())
    partial_frac = float(((alpha > 12) & (alpha < 230)).mean())
    alpha_valid = (fg_frac >= min_fg_frac) and (bg_frac >= min_bg_frac)
    stats = {
        "alpha_valid": alpha_valid,
        "fg_frac": round(fg_frac, 6),
        "bg_frac": round(bg_frac, 6),
        "partial_frac": round(partial_frac, 6),
    }
    if strict and not alpha_valid:
        raise AssetValidationError(
            f"Asset alpha matte validation failed (fg_frac={fg_frac:.4f}, bg_frac={bg_frac:.4f}); "
            "expected non-trivial foreground and transparent background regions."
        )
    return stats


def decontaminate_edges(
    rgb_u8: np.ndarray,
    alpha_u8: np.ndarray,
    *,
    radius_px: int = 4,
    solid_thresh: int = 240,
) -> np.ndarray:
    """Replace fringe/spill RGB color on semi-transparent edges using nearby solid foreground color."""
    if radius_px <= 0:
        return rgb_u8.copy()
    solid = (alpha_u8 >= solid_thresh).astype(f32)
    if not np.any(solid > 0.0) or np.all(solid > 0.0):
        return rgb_u8.copy()

    ksize = max(3, int(radius_px) * 2 + 1)
    sigma = max(0.8, radius_px * 0.5)
    weight = cv2.GaussianBlur(solid, (ksize, ksize), sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)
    rgb_solid = rgb_u8.astype(f32) * solid[..., None]
    bleed = cv2.GaussianBlur(rgb_solid, (ksize, ksize), sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)
    safe_w = np.maximum(weight[..., None], f32(1e-4))
    propagated = np.clip(bleed / safe_w, 0.0, 255.0).astype(np.uint8)

    out = rgb_u8.copy()
    fringe_mask = (alpha_u8 > 0) & (alpha_u8 < solid_thresh) & (weight > 1e-3)
    out[fringe_mask] = propagated[fringe_mask]
    out[alpha_u8 == 0] = 0
    return out


def extract_chroma_key_rgba(
    rgb_u8: np.ndarray,
    *,
    hue_range: tuple[int, int] = (42, 82),
    sat_min: int = 45,
    val_min: int = 35,
    softness_px: float = 1.5,
    decontaminate: bool = True,
    decontaminate_radius: int = 4,
) -> np.ndarray:
    """Extract straight 8-bit RGBA cutout from an HSV chroma-key backdrop with edge decontamination."""
    hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV)
    h_c = hsv[..., 0].astype(f32)
    s_c = hsv[..., 1].astype(f32)
    v_c = hsv[..., 2].astype(f32)

    h_lo, h_hi = float(hue_range[0]), float(hue_range[1])
    h_mid = 0.5 * (h_lo + h_hi)
    h_half = max(1.0, 0.5 * (h_hi - h_lo))
    # Distance outside hue window (normalized: 0 inside key band, >1 well outside)
    h_dist = np.maximum(0.0, np.abs(h_c - h_mid) - h_half) / 8.0
    s_drop = np.clip((float(sat_min) - s_c) / 28.0 + 1.0, 0.0, 1.0)
    s_in = 1.0 - s_drop
    v_in = 1.0 - np.clip((float(val_min) - v_c) / 28.0 + 1.0, 0.0, 1.0)

    is_key = np.clip(1.0 - h_dist, 0.0, 1.0) * np.clip(s_in, 0.0, 1.0) * np.clip(v_in, 0.0, 1.0)
    alpha_f = np.clip(1.0 - is_key, 0.0, 1.0)
    if softness_px > 0.0:
        alpha_f = cv2.GaussianBlur(alpha_f.astype(f32), (0, 0), sigmaX=float(softness_px))
    alpha_u8 = np.clip(np.rint(alpha_f * 255.0), 0, 255).astype(np.uint8)

    out_rgb = decontaminate_edges(rgb_u8, alpha_u8, radius_px=decontaminate_radius) if decontaminate else rgb_u8.copy()
    out_rgb[alpha_u8 == 0] = 0
    return np.dstack([out_rgb, alpha_u8])


def extract_border_flood_rgba(
    rgb_u8: np.ndarray,
    *,
    tol: int = 26,
    softness_px: float = 1.2,
    decontaminate: bool = True,
    decontaminate_radius: int = 4,
) -> np.ndarray:
    """Extract foreground RGBA by flood-filling uniform backdrop colors strictly from image borders."""
    h, w = rgb_u8.shape[:2]
    work = rgb_u8.copy()
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    corners = np.array([rgb_u8[0, 0], rgb_u8[0, w - 1], rgb_u8[h - 1, 0], rgb_u8[h - 1, w - 1]], dtype=np.float32)
    ref_col = np.median(corners, axis=0)
    flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
    lo_diff = (tol, tol, tol)
    hi_diff = (tol, tol, tol)

    seeds: list[tuple[int, int]] = []
    for x in range(0, w, max(1, w // 16)):
        seeds.extend([(x, 0), (x, h - 1)])
    for y in range(0, h, max(1, h // 16)):
        seeds.extend([(0, y), (w - 1, y)])
    for sx, sy in seeds:
        if ff_mask[sy + 1, sx + 1] == 0 and float(np.linalg.norm(rgb_u8[sy, sx].astype(np.float32) - ref_col)) <= tol * 1.4:
            cv2.floodFill(work, ff_mask, (sx, sy), (0, 0, 0), loDiff=lo_diff, upDiff=hi_diff, flags=flags)

    # Trim 1px exterior border anti-aliasing halo from light/parchment sheets before decontamination
    fg_bin = (ff_mask[1:-1, 1:-1] == 0).astype(np.uint8) * 255
    fg_bin = cv2.erode(fg_bin, np.ones((3, 3), dtype=np.uint8), iterations=1)
    alpha_f = fg_bin.astype(f32) / f32(255.0)
    if softness_px > 0.0:
        alpha_f = cv2.GaussianBlur(alpha_f, (0, 0), sigmaX=float(softness_px))
    alpha_u8 = np.clip(np.rint(alpha_f * 255.0), 0, 255).astype(np.uint8)
    out_rgb = decontaminate_edges(rgb_u8, alpha_u8, radius_px=decontaminate_radius) if decontaminate else rgb_u8.copy()
    out_rgb[alpha_u8 == 0] = 0
    return np.dstack([out_rgb, alpha_u8])


def extract_polygon_or_arch_cutout_rgba(
    rgba_or_rgb_u8: np.ndarray,
    *,
    polygons: tuple[tuple[tuple[float, float], ...], ...] = (),
    arch: tuple[float, float, float, float, float] | None = None,
    invert_mask: bool = False,
    feather_px: float = 1.5,
    decontaminate: bool = True,
    decontaminate_radius: int = 3,
) -> np.ndarray:
    """Create straight 8-bit RGBA cutout using normalized polygons and/or an arched window shape.

    `polygons`: normalized `[(x_norm, y_norm), ...]` rings in `[0, 1]`.
    `arch`: `(cx_norm, cy_norm, rx_norm, ry_norm, bottom_y_norm)` architectural arch silhouette.
    """
    h, w = rgba_or_rgb_u8.shape[:2]
    rgb_u8 = rgba_or_rgb_u8[..., :3]
    base_alpha = (
        rgba_or_rgb_u8[..., 3].astype(f32) / f32(255.0)
        if rgba_or_rgb_u8.shape[2] == 4
        else np.ones((h, w), dtype=f32)
    )

    ss = 2
    sw, sh = w * ss, h * ss
    mask_ss = np.zeros((sh, sw), dtype=np.uint8)
    for poly in polygons:
        if len(poly) >= 3:
            pts = np.array([(int(round(px * sw)), int(round(py * sh))) for px, py in poly], dtype=np.int32)
            cv2.fillPoly(mask_ss, [pts], 255)

    if arch is not None:
        cx_n, cy_n, rx_n, ry_n, bot_n = arch
        thetas = np.linspace(math.pi, 0.0, 96, endpoint=True)
        arc_pts = [
            (
                int(round((cx_n + rx_n * math.cos(th)) * sw)),
                int(round((cy_n - ry_n * math.sin(th)) * sh)),
            )
            for th in thetas
        ]
        arc_pts.append((int(round((cx_n + rx_n) * sw)), int(round(bot_n * sh))))
        arc_pts.append((int(round((cx_n - rx_n) * sw)), int(round(bot_n * sh))))
        cv2.fillPoly(mask_ss, [np.array(arc_pts, dtype=np.int32)], 255)

    mask_f = cv2.resize(mask_ss.astype(f32) / f32(255.0), (w, h), interpolation=cv2.INTER_AREA)
    if feather_px > 0.0:
        mask_f = cv2.GaussianBlur(mask_f, (0, 0), sigmaX=float(feather_px))
    if invert_mask:
        mask_f = f32(1.0) - mask_f

    alpha_u8 = np.clip(np.rint(np.clip(base_alpha * mask_f, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    out_rgb = decontaminate_edges(rgb_u8, alpha_u8, radius_px=decontaminate_radius) if decontaminate else rgb_u8.copy()
    out_rgb[alpha_u8 == 0] = 0
    return np.dstack([out_rgb, alpha_u8])


def extend_polygon_background_rgb(
    rgb_u8: np.ndarray,
    *,
    polygons: tuple[tuple[tuple[float, float], ...], ...] = (),
    erode_px: int = 2,
) -> np.ndarray:
    """Keep interior pixels inside `polygons` and extend nearest interior color outward for parallax safety."""
    h, w = rgb_u8.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for poly in polygons:
        if len(poly) >= 3:
            pts = np.array([(int(round(px * w)), int(round(py * h))) for px, py in poly], dtype=np.int32)
            cv2.fillPoly(mask, [pts], 255)
    if erode_px > 0:
        k = max(3, int(erode_px) * 2 + 1)
        mask = cv2.erode(mask, np.ones((k, k), dtype=np.uint8), iterations=1)
    if not np.any(mask > 0) or np.all(mask > 0):
        return rgb_u8.copy()

    # distanceTransform computes distance to nearest zero pixel; invert so exterior gets nearest interior label
    inv_binary = (mask == 0).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(
        inv_binary, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    valid_yx = np.argwhere(mask > 0)
    # Map label IDs (1..N in raster order of mask > 0 pixels) back to source coordinates
    # Note: OpenCV DIST_LABEL_PIXEL labels zero-pixels sequentially 1..N; guard safely with flat lookup.
    ys, xs = valid_yx[:, 0], valid_yx[:, 1]
    n_valid = len(ys)
    out = rgb_u8.copy()
    ext_mask = mask == 0
    lbl_ext = np.clip(labels[ext_mask] - 1, 0, max(0, n_valid - 1))
    if n_valid > 0:
        out[ext_mask] = rgb_u8[ys[lbl_ext], xs[lbl_ext]]
        # Lightly soften only the extended exterior zone so stone-edge color transitions stay smooth
        blurred = cv2.GaussianBlur(out, (0, 0), sigmaX=4.0)
        out[ext_mask] = blurred[ext_mask]
    return out


def apply_overscan_padding(
    rgba_u8: np.ndarray,
    overscan_px: tuple[int, int, int, int],
    *,
    mode: str = "transparent",
) -> np.ndarray:
    """Pad `(top, right, bottom, left)` pixels transparently or edge-clamped for camera motion."""
    top, right, bottom, left = (max(0, int(v)) for v in overscan_px)
    if (top, right, bottom, left) == (0, 0, 0, 0):
        return rgba_u8
    if mode == "edge":
        return cv2.copyMakeBorder(rgba_u8, top, bottom, left, right, cv2.BORDER_REPLICATE)
    if mode == "transparent":
        return cv2.copyMakeBorder(rgba_u8, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
    raise AssetValidationError(f"Unknown overscan_mode {mode!r}; expected 'transparent' or 'edge'")


def resize_straight_via_premult_linear(rgba_u8: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    """Resize straight 8-bit RGBA cleanly through premultiplied linear-light space."""
    tw, th = int(target_size[0]), int(target_size[1])
    h, w = rgba_u8.shape[:2]
    if (w, h) == (tw, th):
        return rgba_u8
    lin_premult = srgb_rgba_u8_to_linear_premult_rgba(rgba_u8, already_premultiplied=False)
    resized = resize_premult_rgba(lin_premult, (tw, th))
    alpha = np.clip(resized[..., 3], 0.0, 1.0)
    safe_a = np.maximum(alpha[..., None], f32(1e-6))
    straight_lin = np.where(alpha[..., None] > 1e-5, np.clip(resized[..., :3] / safe_a, 0.0, 1.0), 0.0)
    straight_srgb = linear_to_srgb(straight_lin)
    rgb_u8 = np.clip(np.rint(straight_srgb * 255.0), 0, 255).astype(np.uint8)
    alpha_u8 = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
    rgb_u8[alpha_u8 == 0] = 0
    return np.dstack([rgb_u8, alpha_u8])


def compute_tight_crop_box(rgba_u8: np.ndarray) -> tuple[int, int, int, int]:
    """Return tight `[x, y, w, h]` bounding box of non-transparent pixels (`[0, 0, w, h]` if opaque)."""
    h, w = rgba_u8.shape[:2]
    ys, xs = np.nonzero(rgba_u8[..., 3] > 0)
    if len(xs) == 0:
        return (0, 0, 0, 0)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return (x0, y0, x1 - x0, y1 - y0)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _atomic_write_png(path: Path, pil_img: Image.Image) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp.png", dir=str(path.parent))
    os.close(fd)
    try:
        pil_img.save(tmp_name, format="PNG")
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def prepare_asset(
    spec: AssetPrepSpec,
    *,
    raw_root: Path,
    prepared_root: Path,
    existing_entry: dict[str, Any] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Prepare one immutable raw asset into normalized prepared PNG + metadata dictionary."""
    raw_path = (raw_root / spec.raw_relpath).resolve()
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw asset not found: {raw_path}")
    raw_sha = _sha256_file(raw_path)

    spec_payload = {
        "kind": spec.kind,
        "target_size": spec.target_size,
        "overscan_px": spec.overscan_px,
        "overscan_mode": spec.overscan_mode,
        "matte_mode": spec.matte_mode,
        "chroma_hue_range": spec.chroma_hue_range,
        "chroma_sat_min": spec.chroma_sat_min,
        "chroma_val_min": spec.chroma_val_min,
        "softness_px": spec.softness_px,
        "decontaminate": spec.decontaminate,
        "decontaminate_radius": spec.decontaminate_radius,
        "polygons": spec.polygons,
        "arch": spec.arch,
        "invert_mask": spec.invert_mask,
        "pivot": spec.pivot,
        "z_order": spec.z_order,
    }
    if spec.crop_norm is not None:
        spec_payload["crop_norm"] = spec.crop_norm
    prep_sig = _sha256_json({"raw_sha256": raw_sha, "spec": spec_payload})
    out_path = prepared_root / f"{spec.id}.png"

    if (
        not force
        and existing_entry is not None
        and existing_entry.get("raw_sha256") == raw_sha
        and existing_entry.get("prep_sha256") == prep_sig
        and out_path.exists()
    ):
        return existing_entry

    with Image.open(raw_path) as raw_pil:
        raw_pil.load()
        norm_pil, icc_converted = normalize_icc_to_srgb(raw_pil)

    arr = np.array(norm_pil.convert("RGBA"), dtype=np.uint8)
    if spec.crop_norm is not None:
        ch, cw = arr.shape[:2]
        x0 = max(0, min(cw - 2, int(round(spec.crop_norm[0] * cw))))
        y0 = max(0, min(ch - 2, int(round(spec.crop_norm[1] * ch))))
        x1 = max(x0 + 2, min(cw, int(round(spec.crop_norm[2] * cw))))
        y1 = max(y0 + 2, min(ch, int(round(spec.crop_norm[3] * ch))))
        arr = arr[y0:y1, x0:x1].copy()

    if spec.matte_mode == "hsv_chroma":
        arr = extract_chroma_key_rgba(
            arr[..., :3],
            hue_range=spec.chroma_hue_range,
            sat_min=spec.chroma_sat_min,
            val_min=spec.chroma_val_min,
            softness_px=spec.softness_px,
            decontaminate=spec.decontaminate,
            decontaminate_radius=spec.decontaminate_radius,
        )
        if spec.polygons:
            arr = extract_polygon_or_arch_cutout_rgba(
                arr,
                polygons=spec.polygons,
                invert_mask=spec.invert_mask,
                feather_px=max(0.8, spec.softness_px * 0.8),
                decontaminate=False,
            )
    elif spec.matte_mode == "border_flood":
        arr = extract_border_flood_rgba(
            arr[..., :3],
            tol=int(spec.chroma_val_min) if spec.chroma_val_min != 35 else 26,
            softness_px=spec.softness_px,
            decontaminate=spec.decontaminate,
            decontaminate_radius=spec.decontaminate_radius,
        )
        if spec.polygons:
            arr = extract_polygon_or_arch_cutout_rgba(
                arr,
                polygons=spec.polygons,
                invert_mask=spec.invert_mask,
                feather_px=max(0.8, spec.softness_px * 0.8),
                decontaminate=False,
            )
    elif spec.matte_mode in ("polygon", "arch"):
        arr = extract_polygon_or_arch_cutout_rgba(
            arr,
            polygons=spec.polygons,
            arch=spec.arch,
            invert_mask=spec.invert_mask,
            feather_px=spec.softness_px,
            decontaminate=spec.decontaminate,
            decontaminate_radius=spec.decontaminate_radius,
        )
    elif spec.matte_mode == "polygon_extend":
        ext_rgb = extend_polygon_background_rgb(
            arr[..., :3],
            polygons=spec.polygons,
            erode_px=max(1, int(spec.decontaminate_radius)),
        )
        arr = np.dstack([ext_rgb, np.full(ext_rgb.shape[:2], 255, dtype=np.uint8)])
    elif spec.matte_mode == "none":
        arr[..., 3] = 255
    elif spec.matte_mode != "existing_alpha":
        raise AssetValidationError(f"Unknown matte_mode {spec.matte_mode!r}")

    arr = apply_overscan_padding(arr, spec.overscan_px, mode=spec.overscan_mode)
    if spec.target_size is not None:
        arr = resize_straight_via_premult_linear(arr, spec.target_size)

    alpha_valid = True
    if spec.kind == "cutout" and spec.validate_alpha:
        alpha_stats = validate_alpha_matte(arr, strict=True)
        alpha_valid = bool(alpha_stats["alpha_valid"])
    elif spec.kind == "plate":
        arr = arr[..., :3]
        alpha_valid = True

    out_mode = "RGBA" if arr.shape[2] == 4 else "RGB"
    _atomic_write_png(out_path, Image.fromarray(arr, mode=out_mode))

    if out_mode == "RGBA":
        crop_box = list(compute_tight_crop_box(arr))
    else:
        crop_box = [0, 0, int(arr.shape[1]), int(arr.shape[0])]

    return {
        "id": spec.id,
        "kind": spec.kind,
        "raw_path": spec.raw_relpath,
        "prepared_path": out_path.relative_to(prepared_root).as_posix(),
        "raw_sha256": raw_sha,
        "prep_sha256": prep_sig,
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
        "crop_box": crop_box,
        "pivot": [float(spec.pivot[0]), float(spec.pivot[1])],
        "z_order": int(spec.z_order),
        "overscan_px": [int(v) for v in spec.overscan_px],
        "icc_converted": bool(icc_converted),
        "matte_mode": spec.matte_mode,
        "alpha_valid": alpha_valid,
    }


def prepare_asset_batch(
    film_id: str,
    specs: list[AssetPrepSpec],
    *,
    raw_root: Path,
    prepared_root: Path,
    manifest_path: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Prepare a batch of hybrid assets and write `asset_manifest.json` with SHA-256 cache hits."""
    mf_path = manifest_path or (prepared_root.parent / "asset_manifest.json")
    existing_by_id: dict[str, dict[str, Any]] = {}
    if mf_path.exists():
        try:
            old_data = json.loads(mf_path.read_text(encoding="utf-8"))
            for row in old_data.get("assets", []):
                if isinstance(row, dict) and "id" in row:
                    existing_by_id[str(row["id"])] = row
        except (OSError, json.JSONDecodeError):
            existing_by_id = {}

    entries: list[dict[str, Any]] = []
    for spec in specs:
        entry = prepare_asset(
            spec,
            raw_root=raw_root,
            prepared_root=prepared_root,
            existing_entry=existing_by_id.get(spec.id),
            force=force,
        )
        entries.append(entry)

    entries.sort(key=lambda item: (int(item["z_order"]), item["id"]))
    manifest = {
        "schema_version": "v0.2.2",
        "film_id": film_id,
        "prepared_root": prepared_root.as_posix(),
        "assets": entries,
    }
    _atomic_write_json(mf_path, manifest)
    return manifest
