"""Inspect or clear two-tier plate and completed-shot caches for a film.

Usage:
  uv run python tools/cache.py 000_core_smoke_test status
  uv run python tools/cache.py 000_core_smoke_test clean --shot s01_gear_field
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.cache import clear_film_cache, inspect_film_cache
from tools.common import resolve_film


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect or clear 7G film caches")
    ap.add_argument("film", help="Film ID under films/ or path to film directory")
    ap.add_argument("action", choices=("status", "clean"))
    ap.add_argument("--shot", default=None, help="Scope clean to a single shot ID")
    args = ap.parse_args()

    film = resolve_film(args.film)
    if args.action == "status":
        print(json.dumps(inspect_film_cache(film.film_dir), indent=2))
    else:
        removed = clear_film_cache(film.film_dir, shot_id=args.shot)
        scope = f"shot={args.shot}" if args.shot else "all shots"
        print(f"Removed {removed} cached file(s) ({scope}) in {film.film_dir}")


if __name__ == "__main__":
    main()
