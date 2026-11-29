"""Assemble verified shot MKVs into final H.264 MP4 and run ffprobe verification.

Usage:
  uv run python tools/assemble.py 000_core_smoke_test --quality production --workers 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.execution import (
    CancellationController,
    RenderCancelledError,
    apply_cooperative_niceness,
    resolve_execution_profile,
)
from core.exporter import assemble_film, export_delivery_mp4
from tools.common import REPO_ROOT, resolve_film


def main() -> None:
    ap = argparse.ArgumentParser(description="Render missing shots and assemble verified MP4")
    ap.add_argument("film", help="Film ID under films/ or path to film directory")
    ap.add_argument("--quality", default="production", choices=("draft", "preview", "production"))
    ap.add_argument("--exec-profile", default="laptop", choices=("laptop", "laptop_burst"))
    ap.add_argument("--workers", type=int, default=None, help="Override execution profile worker count (default: 1)")
    ap.add_argument("--nice", type=int, default=None, help="Optional Linux niceness increment (e.g. 5 or 10)")
    ap.add_argument("--force", action="store_true", help="Force re-render all shots")
    ap.add_argument("--no-cache", action="store_true", help="Disable caching")
    ap.add_argument("--delivery", action="store_true", help="Also emit smaller H.264 share/delivery MP4 from master")
    ap.add_argument(
        "--publishing-profile",
        choices=("master", "youtube", "share"),
        default=None,
        help="Optional separated publishing preset derived from the assembled master",
    )
    ap.add_argument("--out", default=None, help="Optional custom output MP4 path")
    args = ap.parse_args()

    exec_prof = resolve_execution_profile(args.exec_profile)
    nice_inc = args.nice if args.nice is not None else exec_prof.default_nice
    if nice_inc > 0:
        apply_cooperative_niceness(nice_inc)

    film = resolve_film(args.film)
    profile = film.resolve_profile(args.quality)
    out_path = Path(args.out) if args.out else None

    try:
        with CancellationController(install_signals=exec_prof.graceful_cancel) as cancel_ctrl:
            mp4_path, results, probe = assemble_film(
                film,
                profile,
                REPO_ROOT,
                output_path=out_path,
                workers=args.workers,
                force=args.force,
                use_cache=not args.no_cache,
                exec_profile=exec_prof,
                cancel_token=cancel_ctrl,
            )
    except RenderCancelledError as exc:
        print(f"\n[CANCELLED] {exc}", file=sys.stderr)
        sys.exit(130)

    for res in results:
        tag = "CACHED" if res.cached else "RENDERED"
        warn = (
            f" [ADVISORY: PSS > {exec_prof.memory_target_mb:.0f} MiB]"
            if res.peak_pss_mb > exec_prof.memory_target_mb
            else ""
        )
        print(
            f"  [{tag}] {res.shot_id}: {res.frames}f in {res.elapsed_sec:.2f}s "
            f"(peak_pss={res.peak_pss_mb:.1f} MiB, peak_rss={res.peak_rss_mb:.1f} MiB, "
            f"sys_avail_min={res.min_system_avail_mb:.0f} MiB, swap_used={res.peak_swap_used_mb:.0f} MiB, "
            f"procs={res.max_processes}){warn}"
        )

    print(f"\nAssembled MP4 -> {mp4_path} ({mp4_path.stat().st_size / 1024:.1f} KiB)")
    print(
        f"FFprobe verified: {probe.width}x{probe.height} @ {probe.r_frame_rate} "
        f"(avg={probe.avg_frame_rate}), decoded_frames={probe.nb_decoded_frames}, duration={probe.duration_sec:.3f}s, "
        f"codec={probe.codec_name}, pix_fmt={probe.pix_fmt}, "
        f"color={probe.color_space}/{probe.color_primaries}/{probe.color_transfer} range={probe.color_range}"
    )

    pub_preset = args.publishing_profile or ("share" if args.delivery else None)
    if pub_preset is not None:
        deliv_path, deliv_probe = export_delivery_mp4(mp4_path, preset_name=pub_preset)
        print(
            f"Publishing [{pub_preset}] -> {deliv_path} ({deliv_path.stat().st_size / 1024:.1f} KiB, "
            f"decoded_frames={deliv_probe.nb_decoded_frames})"
        )


if __name__ == "__main__":
    main()
