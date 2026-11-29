"""Render individual shots or all shots of a film to verified MKV caches.

Usage:
  uv run python tools/render.py 000_core_smoke_test --shot s01_gear_field --quality draft
  uv run python tools/render.py 000_core_smoke_test --quality production --workers 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.exporter import render_shot
from core.timeline import Timeline
from tools.common import REPO_ROOT, resolve_film


def main() -> None:
    ap = argparse.ArgumentParser(description="Render independent shot(s) to out/<shot>.mkv")
    ap.add_argument("film", help="Film ID under films/ or path to film directory")
    ap.add_argument("--shot", default=None, help="Optional single shot ID to render")
    ap.add_argument("--quality", default="draft", choices=("draft", "preview", "production"))
    ap.add_argument("--workers", type=int, default=1, help="Worker processes (default: 1 sequential)")
    ap.add_argument("--force", action="store_true", help="Re-render even if completed shot cache is valid")
    ap.add_argument("--no-cache", action="store_true", help="Disable plate & shot caching")
    args = ap.parse_args()

    film = resolve_film(args.film)
    profile = film.resolve_profile(args.quality)
    tl = Timeline(film)

    targets = [tl.shot_span(args.shot).config] if args.shot else list(film.shots)
    for shot_cfg in targets:
        res = render_shot(
            film,
            shot_cfg,
            profile,
            REPO_ROOT,
            workers=args.workers,
            force=args.force,
            use_cache=not args.no_cache,
        )
        status = "CACHED" if res.cached else "RENDERED"
        print(
            f"[{status}] {res.shot_id}: {res.frames} frames ({profile.width}x{profile.height}@{profile.fps}) "
            f"in {res.elapsed_sec:.2f}s | peak_pss={res.peak_pss_mb:.1f} MiB | peak_rss={res.peak_rss_mb:.1f} MiB "
            f"(procs={res.max_processes}) | plate_hits={res.plate_hits} misses={res.plate_misses} -> {res.mkv_path}"
        )


if __name__ == "__main__":
    main()
