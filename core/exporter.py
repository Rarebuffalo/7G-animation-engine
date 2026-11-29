"""FFmpeg video rendering, atomic shot assembly, and ffprobe verification."""

from __future__ import annotations

import importlib
import json
import multiprocessing as mp
import os
import resource
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.cache import (
    PlateCache,
    ShotCache,
    compute_encoding_fingerprint,
    compute_shared_engine_fingerprint,
    compute_shot_fingerprint,
)
from core.compositor import linear_rgb_to_srgb_u8
from core.config import FilmConfig, QualityProfile, ShotConfig
from core.context import RenderContext
from core.execution import CancellationController, ExecutionProfile
from core.shot import Shot, validate_frame_output
from core.telemetry import ProcessTreeMonitor, sample_system_memory_mb
from core.timeline import Timeline

# Worker-process globals initialized once per Pool worker
_WORKER_SHOT: Shot | None = None
_WORKER_CTX: RenderContext | None = None


class FFmpegError(RuntimeError):
    """Raised when ffmpeg or ffprobe exits with a non-zero status."""

    def __init__(self, tool: str, returncode: int, cmd: list[str], stderr: str) -> None:
        self.tool = tool
        self.returncode = returncode
        self.cmd = cmd
        self.stderr = stderr.strip()
        msg = f"{tool} failed with exit code {returncode}: {self.stderr or '(no stderr)'}"
        super().__init__(msg)


@dataclass(frozen=True)
class VideoProbe:
    path: Path
    width: int
    height: int
    codec_name: str
    pix_fmt: str
    r_frame_rate: str
    avg_frame_rate: str
    nb_frames: int
    nb_decoded_frames: int
    duration_sec: float
    color_range: str | None
    color_space: str | None
    color_transfer: str | None
    color_primaries: str | None

    def stream_signature(self) -> tuple[Any, ...]:
        return (
            self.codec_name,
            self.width,
            self.height,
            self.pix_fmt,
            self.r_frame_rate,
            self.color_range,
            self.color_space,
            self.color_transfer,
            self.color_primaries,
        )


@dataclass(frozen=True)
class RenderShotResult:
    shot_id: str
    mkv_path: Path
    frames: int
    cached: bool
    elapsed_sec: float
    peak_pss_mb: float
    peak_rss_mb: float
    max_processes: int
    plate_hits: int
    plate_misses: int
    min_system_avail_mb: float = 0.0
    peak_swap_used_mb: float = 0.0


def _peak_rss_mb() -> float:
    """Peak resident set size (max across self + waited children) in MiB."""
    self_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return round(max(self_kb, child_kb) / 1024.0, 2)


def _run_checked(cmd: list[str], tool: str) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise FFmpegError(tool, proc.returncode, cmd, proc.stderr)
    return proc


def probe_video(video_path: Path, ffprobe_bin: str = "ffprobe") -> VideoProbe:
    """Inspect video stream metadata and actual decoded frame count with ffprobe."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-count_frames",
        "-count_packets",
        "-select_streams",
        "v:0",
        "-show_entries",
        (
            "stream=width,height,codec_name,pix_fmt,r_frame_rate,avg_frame_rate,"
            "nb_frames,nb_read_frames,nb_read_packets,duration,"
            "color_range,color_space,color_transfer,color_primaries"
        ),
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(video_path),
    ]
    proc = _run_checked(cmd, "ffprobe")
    data = json.loads(proc.stdout)
    streams = data.get("streams") or []
    if not streams:
        raise FFmpegError("ffprobe", 1, cmd, f"No video streams found in {video_path}")
    s = streams[0]
    raw_frames = s.get("nb_read_frames") or s.get("nb_frames") or s.get("nb_read_packets") or "0"
    decoded_frames = int(s.get("nb_read_frames") or raw_frames)
    raw_dur = s.get("duration") or (data.get("format") or {}).get("duration") or "0"
    return VideoProbe(
        path=video_path,
        width=int(s["width"]),
        height=int(s["height"]),
        codec_name=str(s["codec_name"]),
        pix_fmt=str(s["pix_fmt"]),
        r_frame_rate=str(s["r_frame_rate"]),
        avg_frame_rate=str(s["avg_frame_rate"]),
        nb_frames=int(raw_frames),
        nb_decoded_frames=decoded_frames,
        duration_sec=float(raw_dur),
        color_range=s.get("color_range"),
        color_space=s.get("color_space"),
        color_transfer=s.get("color_transfer"),
        color_primaries=s.get("color_primaries"),
    )


def _probe_frame_count(video_path: Path) -> int:
    return probe_video(video_path).nb_decoded_frames


_INJECTED_FILM_DIRS: set[str] = set()


def instantiate_shot(film: FilmConfig, shot_cfg: ShotConfig) -> Shot:
    """Import and instantiate the Shot class for a given ShotConfig."""
    film_dir = film.film_dir.resolve()
    film_dir_str = str(film_dir)
    # Remove any other previously injected film roots so regular `shots/__init__.py` packages
    # from another film cannot shadow a namespace `shots/` directory earlier in `sys.path`.
    for stale_dir in list(_INJECTED_FILM_DIRS):
        if stale_dir != film_dir_str:
            while stale_dir in sys.path:
                sys.path.remove(stale_dir)
    if film_dir_str in sys.path:
        sys.path.remove(film_dir_str)
    sys.path.insert(0, film_dir_str)
    _INJECTED_FILM_DIRS.add(film_dir_str)

    # Evict stale top-level shot package entries bound to a different film directory in-process
    pkg_name = shot_cfg.module.split(".")[0]
    existing_pkg = sys.modules.get(pkg_name)
    if existing_pkg is not None:
        pkg_paths = [Path(str(p)).resolve() for p in getattr(existing_pkg, "__path__", ())]
        existing_file = getattr(existing_pkg, "__file__", None)
        if existing_file is not None:
            pkg_paths.append(Path(existing_file).resolve())
        if not pkg_paths or any(not p.is_relative_to(film_dir) for p in pkg_paths):
            for mod_key in [k for k in list(sys.modules) if k == pkg_name or k.startswith(f"{pkg_name}.")]:
                sys.modules.pop(mod_key, None)

    importlib.invalidate_caches()
    mod = importlib.import_module(shot_cfg.module)
    mod = importlib.reload(mod)
    shot_cls = getattr(mod, "Shot", None)
    if shot_cls is None:
        raise AttributeError(f"Module {shot_cfg.module!r} must define a Shot class")
    inst = shot_cls()
    if not isinstance(inst, Shot):
        raise TypeError(f"{shot_cfg.module}.Shot must inherit from core.shot.Shot")
    return inst


def build_render_context(
    film: FilmConfig,
    shot_cfg: ShotConfig,
    profile: QualityProfile,
    repo_root: Path,
    *,
    use_cache: bool = True,
) -> RenderContext:
    shared_hash = compute_shared_engine_fingerprint(repo_root)
    shot_fp = compute_shot_fingerprint(film, shot_cfg, profile, shared_hash)
    plate_cache = PlateCache(
        cache_root=film.film_dir / "cache",
        shot_id=shot_cfg.id,
        shot_fingerprint=shot_fp,
        enabled=use_cache,
    )
    return RenderContext(
        film_id=film.id,
        shot_id=shot_cfg.id,
        shot_frames=shot_cfg.frames,
        film_seed=film.seed,
        shot_seed_offset=shot_cfg.seed_offset,
        width=profile.width,
        height=profile.height,
        fps=profile.fps,
        quality=profile.name,
        scale=profile.scale,
        shot_fingerprint=shot_fp,
        cache=plate_cache,
    )


def render_single_frame(
    film: FilmConfig,
    quality: str,
    global_frame: int,
    repo_root: Path,
    *,
    use_cache: bool = True,
) -> tuple[Any, RenderContext, str, int]:
    """Render one global canonical frame and return (linear_rgb, ctx, shot_id, local_frame)."""
    profile = film.resolve_profile(quality)
    timeline = Timeline(film)
    span, local_frame = timeline.resolve_frame(global_frame)
    ctx = build_render_context(film, span.config, profile, repo_root, use_cache=use_cache)
    shot = instantiate_shot(film, span.config)
    shot.setup(ctx, span.config.params)
    frame = validate_frame_output(shot.frame(local_frame, ctx), ctx)
    return frame, ctx, span.shot_id, local_frame


def _init_worker(film: FilmConfig, shot_cfg: ShotConfig, ctx: RenderContext) -> None:
    global _WORKER_SHOT, _WORKER_CTX
    # Guard against native OpenCV / BLAS oversubscription inside worker processes
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        cv2 = importlib.import_module("cv2")
        cv2.setNumThreads(1)
    except ImportError:
        pass

    _WORKER_CTX = ctx
    shot = instantiate_shot(film, shot_cfg)
    shot.setup(ctx, shot_cfg.params)
    _WORKER_SHOT = shot


def _render_worker_frame(local_frame: int) -> bytes:
    assert _WORKER_SHOT is not None and _WORKER_CTX is not None
    linear_rgb = validate_frame_output(_WORKER_SHOT.frame(local_frame, _WORKER_CTX), _WORKER_CTX)
    return linear_rgb_to_srgb_u8(linear_rgb).tobytes()


def _ffmpeg_encode_cmd(
    width: int,
    height: int,
    fps: int,
    crf: str,
    preset: str,
    out_path: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
    faststart: bool = False,
) -> list[str]:
    cmd = [
        ffmpeg_bin,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-vf",
        (
            "format=gbrp,"
            "zscale=tin=iec61966-2-1:min=gbr:pin=709:rin=full:"
            "t=709:m=709:p=709:r=tv:f=lanczos:d=ordered,"
            "format=yuv420p,setsar=1"
        ),
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        crf,
        "-profile:v",
        "high",
        "-level",
        "4.2",
        "-g",
        str(fps * 2),
        "-x264-params",
        "aq-mode=3:colorprim=bt709:transfer=bt709:colormatrix=bt709",
        "-color_range",
        "tv",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
    ]
    if faststart:
        cmd.extend(["-movflags", "+faststart"])
    cmd.append(str(out_path))
    return cmd


def render_shot(
    film: FilmConfig,
    shot_cfg: ShotConfig,
    profile: QualityProfile,
    repo_root: Path,
    *,
    workers: int | None = None,
    force: bool = False,
    use_cache: bool = True,
    ffmpeg_bin: str = "ffmpeg",
    exec_profile: ExecutionProfile | None = None,
    cancel_token: CancellationController | None = None,
) -> RenderShotResult:
    """Render an independent shot to out/<shot_id>.mkv with atomic cache promotion."""
    eff_workers = workers if workers is not None else (exec_profile.workers if exec_profile is not None else 1)
    if eff_workers < 1:
        raise ValueError(f"workers must be >= 1, got {eff_workers}")
    if cancel_token is not None:
        cancel_token.raise_if_cancelled(f"before shot {shot_cfg.id}")

    t0 = time.perf_counter()
    ctx = build_render_context(film, shot_cfg, profile, repo_root, use_cache=use_cache)
    enc_fp = compute_encoding_fingerprint(profile)
    out_dir = film.film_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    shot_cache = ShotCache(out_dir)
    entry = shot_cache.entry(shot_cfg.id, ctx.shot_fingerprint, enc_fp)

    if use_cache and not force and shot_cache.is_valid(entry, shot_cfg.frames, _probe_frame_count):
        sys_mem = sample_system_memory_mb()
        return RenderShotResult(
            shot_id=shot_cfg.id,
            mkv_path=entry.mkv_path,
            frames=shot_cfg.frames,
            cached=True,
            elapsed_sec=round(time.perf_counter() - t0, 3),
            peak_pss_mb=0.0,
            peak_rss_mb=_peak_rss_mb(),
            max_processes=1,
            plate_hits=ctx.cache.hits,
            plate_misses=ctx.cache.misses,
            min_system_avail_mb=sys_mem.mem_available_mb,
            peak_swap_used_mb=sys_mem.swap_used_mb,
        )

    fd, tmp_name = tempfile.mkstemp(prefix=f".{shot_cfg.id}.", suffix=".tmp.mkv", dir=str(out_dir))
    os.close(fd)
    tmp_mkv = Path(tmp_name)

    cmd = _ffmpeg_encode_cmd(
        profile.width,
        profile.height,
        profile.fps,
        profile.crf,
        profile.preset,
        tmp_mkv,
        ffmpeg_bin=ffmpeg_bin,
        faststart=False,
    )

    with ProcessTreeMonitor() as mem_mon:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None and proc.stderr is not None

        try:
            try:
                if eff_workers == 1:
                    shot = instantiate_shot(film, shot_cfg)
                    shot.setup(ctx, shot_cfg.params)
                    for f in range(shot_cfg.frames):
                        if cancel_token is not None:
                            cancel_token.raise_if_cancelled(f"{shot_cfg.id} frame {f}")
                        linear_rgb = validate_frame_output(shot.frame(f, ctx), ctx)
                        rgb_bytes = linear_rgb_to_srgb_u8(linear_rgb).tobytes()
                        proc.stdin.write(rgb_bytes)
                else:
                    # Ensure plate cache is warmed once before parallel workers spawn
                    shot_warm = instantiate_shot(film, shot_cfg)
                    shot_warm.setup(ctx, shot_cfg.params)
                    del shot_warm

                    mp_ctx = mp.get_context("spawn")
                    with mp_ctx.Pool(
                        processes=eff_workers,
                        initializer=_init_worker,
                        initargs=(film, shot_cfg, ctx),
                    ) as pool:
                        for f_idx, rgb_bytes in enumerate(
                            pool.imap(_render_worker_frame, range(shot_cfg.frames), chunksize=1)
                        ):
                            if cancel_token is not None:
                                cancel_token.raise_if_cancelled(f"{shot_cfg.id} frame {f_idx}")
                            proc.stdin.write(rgb_bytes)
            except BrokenPipeError as exc:
                stderr_text = proc.stderr.read().decode("utf-8", errors="replace")
                rc = proc.wait()
                raise FFmpegError(ffmpeg_bin, rc, cmd, stderr_text or "broken stdin pipe") from exc

            proc.stdin.close()
            stderr_text = proc.stderr.read().decode("utf-8", errors="replace")
            rc = proc.wait()
            if rc != 0:
                raise FFmpegError(ffmpeg_bin, rc, cmd, stderr_text)

            actual_frames = _probe_frame_count(tmp_mkv)
            if actual_frames != shot_cfg.frames:
                raise FFmpegError(
                    "ffprobe",
                    1,
                    cmd,
                    f"Shot {shot_cfg.id!r} decoded {actual_frames} frames, expected {shot_cfg.frames}",
                )

            shot_cache.promote(
                entry,
                tmp_mkv,
                expected_frames=shot_cfg.frames,
                shot_fingerprint=ctx.shot_fingerprint,
                encoding_fingerprint=enc_fp,
                profile=profile,
            )
        except BaseException:
            try:
                if not proc.stdin.closed:
                    proc.stdin.close()
            except OSError:
                pass
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            tmp_mkv.unlink(missing_ok=True)
            raise

    mem = mem_mon.result()
    return RenderShotResult(
        shot_id=shot_cfg.id,
        mkv_path=entry.mkv_path,
        frames=shot_cfg.frames,
        cached=False,
        elapsed_sec=round(time.perf_counter() - t0, 3),
        peak_pss_mb=mem.peak_pss_mb,
        peak_rss_mb=max(mem.peak_rss_mb, _peak_rss_mb()),
        max_processes=mem.max_processes,
        plate_hits=ctx.cache.hits,
        plate_misses=ctx.cache.misses,
        min_system_avail_mb=mem.min_system_avail_mb,
        peak_swap_used_mb=mem.peak_swap_used_mb,
    )


def assemble_film(
    film: FilmConfig,
    profile: QualityProfile,
    repo_root: Path,
    *,
    output_path: Path | None = None,
    workers: int | None = None,
    force: bool = False,
    use_cache: bool = True,
    ffmpeg_bin: str = "ffmpeg",
    exec_profile: ExecutionProfile | None = None,
    cancel_token: CancellationController | None = None,
) -> tuple[Path, list[RenderShotResult], VideoProbe]:
    """Ensure all shots are rendered & verified, then concat cleanly into an MP4 master."""
    timeline = Timeline(film)
    results: list[RenderShotResult] = []
    for sp in timeline.spans:
        res = render_shot(
            film,
            sp.config,
            profile,
            repo_root,
            workers=workers,
            force=force,
            use_cache=use_cache,
            ffmpeg_bin=ffmpeg_bin,
            exec_profile=exec_profile,
            cancel_token=cancel_token,
        )
        results.append(res)

    # Verify every shot MKV decoded frame count and stream compatibility before -c:v copy concat
    expected_sig: tuple[Any, ...] | None = None
    for sp, res in zip(timeline.spans, results):
        probe = probe_video(res.mkv_path)
        if probe.nb_decoded_frames != sp.frames:
            raise FFmpegError(
                "ffprobe",
                1,
                ["ffprobe", str(res.mkv_path)],
                f"Shot {sp.shot_id!r} decoded {probe.nb_decoded_frames} frames, expected {sp.frames}",
            )
        sig = probe.stream_signature()
        if expected_sig is None:
            expected_sig = sig
        elif sig != expected_sig:
            raise FFmpegError(
                "ffprobe",
                1,
                ["ffprobe", str(res.mkv_path)],
                f"Stream mismatch on shot {sp.shot_id!r}: {sig} != {expected_sig}",
            )

    dist_dir = film.film_dir / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    final_mp4 = output_path or (dist_dir / f"{film.id}_{profile.name}.mp4")
    final_mp4.parent.mkdir(parents=True, exist_ok=True)

    out_dir = film.film_dir / "out"
    concat_list = out_dir / f"concat_{profile.name}.txt"
    concat_list.write_text(
        "".join(f"file '{res.mkv_path.resolve().as_posix()}'\n" for res in results),
        encoding="utf-8",
    )

    fd, tmp_mp4_name = tempfile.mkstemp(prefix=f".{final_mp4.name}.", suffix=".tmp.mp4", dir=str(final_mp4.parent))
    os.close(fd)
    tmp_mp4 = Path(tmp_mp4_name)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-v",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list),
        "-c:v",
        "copy",
        "-color_range",
        "tv",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-movflags",
        "+faststart",
        str(tmp_mp4),
    ]
    try:
        _run_checked(cmd, ffmpeg_bin)
        probe = probe_video(tmp_mp4)
        if probe.nb_decoded_frames != timeline.total_frames:
            raise FFmpegError(
                "ffprobe",
                1,
                cmd,
                f"Assembled MP4 decoded {probe.nb_decoded_frames} frames, expected {timeline.total_frames}",
            )
        os.replace(tmp_mp4, final_mp4)
    except BaseException:
        tmp_mp4.unlink(missing_ok=True)
        raise

    return final_mp4, results, probe_video(final_mp4)


@dataclass(frozen=True)
class PublishingPreset:
    """Separated delivery/publishing H.264 encode preset derived from assembled master."""

    name: str
    crf: str
    preset: str
    maxrate: str | None = None
    bufsize: str | None = None
    suffix: str = "delivery"


PUBLISHING_PRESETS: dict[str, PublishingPreset] = {
    "master": PublishingPreset(name="master", crf="16", preset="slow", maxrate=None, bufsize=None, suffix="master"),
    "youtube": PublishingPreset(
        name="youtube", crf="18", preset="slower", maxrate="10000k", bufsize="20000k", suffix="youtube"
    ),
    "share": PublishingPreset(
        name="share", crf="23", preset="slower", maxrate="4500k", bufsize="9000k", suffix="share"
    ),
}


def export_delivery_mp4(
    master_mp4: Path,
    output_path: Path | None = None,
    *,
    preset_name: str | None = None,
    crf: str | None = None,
    preset: str | None = None,
    maxrate: str | None = None,
    bufsize: str | None = None,
    ffmpeg_bin: str = "ffmpeg",
) -> tuple[Path, VideoProbe]:
    """Transcode a smaller Shorts-ready or high-detail publishing MP4 from a verified master MP4."""
    resolved = PUBLISHING_PRESETS.get(preset_name) if preset_name is not None else PUBLISHING_PRESETS["share"]
    if preset_name is not None and resolved is None:
        raise ValueError(f"Unknown publishing preset {preset_name!r}; expected one of {sorted(PUBLISHING_PRESETS)}")
    assert resolved is not None

    eff_crf = str(crf if crf is not None else resolved.crf)
    eff_preset = str(preset if preset is not None else resolved.preset)
    eff_maxrate = maxrate if maxrate is not None else resolved.maxrate
    eff_bufsize = bufsize if bufsize is not None else resolved.bufsize
    suffix = resolved.suffix if preset_name is not None else "delivery"

    master_probe = probe_video(master_mp4)
    delivery_mp4 = output_path or master_mp4.with_name(
        f"{master_mp4.stem.removesuffix('_production')}_{suffix}.mp4"
    )
    delivery_mp4.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{delivery_mp4.name}.", suffix=".tmp.mp4", dir=str(delivery_mp4.parent)
    )
    os.close(fd)
    tmp_mp4 = Path(tmp_name)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-v",
        "error",
        "-i",
        str(master_mp4),
        "-c:v",
        "libx264",
        "-preset",
        eff_preset,
        "-crf",
        eff_crf,
    ]
    if eff_maxrate is not None and eff_bufsize is not None:
        cmd.extend(["-maxrate", eff_maxrate, "-bufsize", eff_bufsize])
    cmd.extend([
        "-pix_fmt",
        "yuv420p",
        "-x264-params",
        "colorprim=bt709:transfer=bt709:colormatrix=bt709",
        "-color_range",
        "tv",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-movflags",
        "+faststart",
        str(tmp_mp4),
    ])
    try:
        _run_checked(cmd, ffmpeg_bin)
        probe = probe_video(tmp_mp4)
        if probe.nb_decoded_frames != master_probe.nb_decoded_frames:
            raise FFmpegError(
                "ffprobe",
                1,
                cmd,
                f"Delivery MP4 decoded {probe.nb_decoded_frames} frames, expected {master_probe.nb_decoded_frames}",
            )
        os.replace(tmp_mp4, delivery_mp4)
    except BaseException:
        tmp_mp4.unlink(missing_ok=True)
        raise

    return delivery_mp4, probe_video(delivery_mp4)
