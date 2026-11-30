"""CLI utility to prepare immutable hybrid raw assets into normalized sRGB derivatives & asset_manifest.json.

Usage:
  uv run python tools/prepare_assets.py 002_forgotten_observatory --spec films/002_forgotten_observatory/assets/prep_specs.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from renderers.python2d.asset_prep import AssetPrepSpec, prepare_asset_batch
from tools.common import resolve_film


def _spec_from_dict(item: dict) -> AssetPrepSpec:
    target = item.get("target_size")
    overscan = item.get("overscan_px", [0, 0, 0, 0])
    chroma_h = item.get("chroma_hue_range", [42, 82])
    polys = tuple(tuple(tuple(float(v) for v in pt) for pt in poly) for poly in item.get("polygons", []))
    arch_raw = item.get("arch")
    arch = tuple(float(v) for v in arch_raw) if arch_raw is not None else None
    crop_raw = item.get("crop_norm")
    crop_norm = (float(crop_raw[0]), float(crop_raw[1]), float(crop_raw[2]), float(crop_raw[3])) if crop_raw is not None else None
    pivot_raw = item.get("pivot", [0.5, 0.5])
    return AssetPrepSpec(
        id=str(item["id"]),
        raw_relpath=str(item["raw_relpath"]),
        kind=str(item.get("kind", "cutout")),
        target_size=(int(target[0]), int(target[1])) if target is not None else None,
        overscan_px=(int(overscan[0]), int(overscan[1]), int(overscan[2]), int(overscan[3])),
        overscan_mode=str(item.get("overscan_mode", "transparent")),
        matte_mode=str(item.get("matte_mode", "existing_alpha")),
        chroma_hue_range=(int(chroma_h[0]), int(chroma_h[1])),
        chroma_sat_min=int(item.get("chroma_sat_min", 45)),
        chroma_val_min=int(item.get("chroma_val_min", 35)),
        softness_px=float(item.get("softness_px", 1.5)),
        decontaminate=bool(item.get("decontaminate", True)),
        decontaminate_radius=int(item.get("decontaminate_radius", 4)),
        crop_norm=crop_norm,
        polygons=polys,
        arch=arch,  # type: ignore[arg-type]
        invert_mask=bool(item.get("invert_mask", False)),
        pivot=(float(pivot_raw[0]), float(pivot_raw[1])),
        z_order=int(item.get("z_order", 0)),
        validate_alpha=bool(item.get("validate_alpha", True)),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare raw hybrid artwork into normalized sRGB assets + manifest")
    ap.add_argument("film", help="Film ID under films/ or path to film directory")
    ap.add_argument("--spec", required=True, help="JSON list/object specifying raw assets to prepare")
    ap.add_argument("--raw-dir", default=None, help="Override raw input directory (default: <film>/assets/raw)")
    ap.add_argument("--out-dir", default=None, help="Override prepared dir (default: <film>/assets/prepared)")
    ap.add_argument("--manifest", default=None, help="Override asset_manifest.json path")
    ap.add_argument("--force", action="store_true", help="Rebuild all derivatives even when SHA-256 matches")
    args = ap.parse_args()

    film = resolve_film(args.film)
    raw_dir = Path(args.raw_dir) if args.raw_dir else film.film_dir / "assets" / "raw"
    out_dir = Path(args.out_dir) if args.out_dir else film.film_dir / "assets" / "prepared"
    mf_path = Path(args.manifest) if args.manifest else film.film_dir / "assets" / "asset_manifest.json"

    spec_data = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    raw_items = spec_data["assets"] if isinstance(spec_data, dict) else spec_data
    specs = [_spec_from_dict(it) for it in raw_items]

    manifest = prepare_asset_batch(
        film.id,
        specs,
        raw_root=raw_dir,
        prepared_root=out_dir,
        manifest_path=mf_path,
        force=args.force,
    )
    print(f"Prepared {len(manifest['assets'])} assets -> {mf_path}")


if __name__ == "__main__":
    main()
