"""Benchmark rendering time and peak RSS memory across 1, 2, and 4 workers.

Usage:
  uv run python tools/benchmark.py 000_core_smoke_test --quality production
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.common import REPO_ROOT, resolve_film


def _run_worker_bench(film_arg: str, quality: str, workers: int) -> tuple[float, str]:
    """Run assemble in a fresh subprocess so resource.getrusage peak RSS is isolated per worker count."""
    cmd = [
        sys.executable,
        str(REPO_ROOT / "tools" / "assemble.py"),
        film_arg,
        "--quality",
        quality,
        "--workers",
        str(workers),
        "--force",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
    elapsed = time.perf_counter() - t0
    return elapsed, proc.stdout


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark 1, 2, and 4 worker rendering")
    ap.add_argument("film", help="Film ID under films/ or path to film directory")
    ap.add_argument("--quality", default="production", choices=("draft", "preview", "production"))
    ap.add_argument("--workers", default="1,2,4", help="Comma-separated worker counts to benchmark")
    args = ap.parse_args()

    film = resolve_film(args.film)
    worker_list = [int(w.strip()) for w in args.workers.split(",")]
    print(f"Benchmarking {film.id} ({args.quality}) across workers={worker_list}...")

    for w in worker_list:
        elapsed, out = _run_worker_bench(args.film, args.quality, w)
        peaks = [line.strip() for line in out.splitlines() if "peak_pss=" in line or "peak_rss=" in line]
        print(f"\n=== workers={w} | wall_time={elapsed:.2f}s ===")
        for line in peaks:
            print(" ", line)


if __name__ == "__main__":
    main()
