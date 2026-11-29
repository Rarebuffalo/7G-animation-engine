"""Render a single frame, 1:1 crop, or sequential contact sheet for visual QA.

Usage:
  uv run python tools/still.py 000_core_smoke_test 30 --quality draft --crop 100,200,160,160
  uv run python tools/still.py 000_core_smoke_test --shot s01_gear_field 12 --sheet 0:18:3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.exporter import render_single_frame
from core.qa import save_contact_sheet, save_crop_png, save_still_png
from core.timeline import Timeline
from tools.common import REPO_ROOT, resolve_film


def main() -> None:
    ap = argparse.ArgumentParser(description="Render single frame, 1:1 crop, or contact sheet")
    ap.add_argument("film", help="Film ID under films/ or path to film directory")
    ap.add_argument("frame", type=int, help="Canonical global frame (or local frame if --shot is passed)")
    ap.add_argument("--shot", default=None, help="Optional shot ID (treats frame as local shot frame)")
    ap.add_argument("--quality", default="draft", choices=("draft", "preview", "production"))
    ap.add_argument("--crop", default=None, help="1:1 crop x,y,w,h in target profile pixels")
    ap.add_argument("--sheet", default=None, help="Sequential strip start:end:step (in same frame basis)")
    ap.add_argument("--no-cache", action="store_true", help="Disable plate cache")
    ap.add_argument("--out", default=None, help="Optional output PNG path")
    args = ap.parse_args()

    film = resolve_film(args.film)
    tl = Timeline(film)

    def to_global(f_idx: int) -> int:
        if args.shot:
            span = tl.shot_span(args.shot)
            if f_idx < 0 or f_idx >= span.frames:
                raise SystemExit(f"Local frame {f_idx} out of range [0, {span.frames}) for shot {args.shot!r}")
            return span.start_frame + f_idx
        return f_idx

    qa_dir = film.film_dir / "qa" / args.quality
    global_f = to_global(args.frame)
    linear_rgb, ctx, shot_id, local_f = render_single_frame(
        film, args.quality, global_f, REPO_ROOT, use_cache=not args.no_cache
    )

    out_png = Path(args.out) if args.out else (qa_dir / f"{shot_id}_f{local_f:04d}_g{global_f:04d}.png")
    save_still_png(linear_rgb, out_png)
    print(f"Still saved -> {out_png} ({ctx.width}x{ctx.height}, {shot_id} local={local_f}, hits={ctx.cache.hits}, misses={ctx.cache.misses})")

    if args.crop:
        parts = [int(v.strip()) for v in args.crop.split(",")]
        if len(parts) != 4:
            raise SystemExit("--crop must be x,y,w,h")
        x, y, w, h = parts
        crop_png = out_png.with_name(out_png.stem + f"_crop_{x}_{y}_{w}x{h}.png")
        save_crop_png(linear_rgb, x, y, w, h, crop_png)
        print(f"1:1 crop saved -> {crop_png}")

    if args.sheet:
        parts = [int(v.strip()) for v in args.sheet.split(":")]
        if len(parts) not in (2, 3):
            raise SystemExit("--sheet must be start:end or start:end:step")
        start = parts[0]
        end = parts[1]
        step = parts[2] if len(parts) == 3 else 1
        frames_lin = []
        labels = []
        for idx in range(start, end, step):
            gf = to_global(idx)
            fr, _, sid, lf = render_single_frame(film, args.quality, gf, REPO_ROOT, use_cache=not args.no_cache)
            frames_lin.append(fr)
            labels.append(f"{sid} f{lf} (g{gf})")
        sheet_png = qa_dir / f"sheet_{args.shot or 'global'}_{start}_{end}_{step}.png"
        save_contact_sheet(frames_lin, labels, sheet_png)
        print(f"Contact sheet saved -> {sheet_png}")


if __name__ == "__main__":
    main()
