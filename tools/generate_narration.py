"""Standalone CPU-bounded Kokoro ONNX narration utility (isolated Python 3.12 runtime)."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

DEFAULT_TTS_PYTHON = Path.home() / ".local" / "share" / "7g-narration" / "venv" / "bin" / "python"
DEFAULT_MODEL_DIR = Path.home() / ".local" / "share" / "7g-narration" / "models"


def _maybe_reexec_isolated_python(argv: list[str]) -> None:
    """Delegate cleanly to the isolated Python 3.12 Kokoro venv if running under main Python 3.14."""
    try:
        import kokoro_onnx  # noqa: F401
        return
    except ImportError:
        target_py = Path(os.environ.get("SEVEN_G_TTS_PYTHON", str(DEFAULT_TTS_PYTHON)))
        if not target_py.exists():
            raise SystemExit(
                f"Isolated Kokoro Python runtime not found at {target_py}. "
                "Create a uv Python 3.12 venv and install kokoro-onnx first."
            )
        if Path(sys.executable).resolve() == target_py.resolve():
            raise
        env = os.environ.copy()
        threads = "2"
        for i, tok in enumerate(argv):
            if tok == "--threads" and i + 1 < len(argv):
                threads = str(max(1, int(argv[i + 1])))
        env.setdefault("OMP_NUM_THREADS", threads)
        env.setdefault("OPENBLAS_NUM_THREADS", threads)
        env.setdefault("MKL_NUM_THREADS", threads)
        proc = subprocess.run([str(target_py), str(Path(__file__).resolve()), *argv], env=env)
        raise SystemExit(proc.returncode)


def _sample_cpu_temp_c() -> float | None:
    hwmon_root = Path("/sys/class/hwmon")
    preferred_names = ("k10temp", "zenpower", "coretemp", "acpitz")
    candidates: list[tuple[int, Path]] = []
    if hwmon_root.exists():
        for entry in sorted(hwmon_root.iterdir()):
            try:
                name = (entry / "name").read_text(encoding="utf-8", errors="ignore").strip().lower()
            except OSError:
                continue
            prio = preferred_names.index(name) if name in preferred_names else len(preferred_names)
            for tfile in sorted(entry.glob("temp*_input")):
                candidates.append((prio, tfile))
    for _, tfile in sorted(candidates, key=lambda item: item[0]):
        try:
            raw = int(tfile.read_text(encoding="utf-8", errors="ignore").strip())
            t_c = raw / 1000.0 if raw > 1000 else float(raw)
            if 5.0 <= t_c <= 130.0:
                return round(t_c, 1)
        except (OSError, ValueError):
            continue
    for z in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
        try:
            raw = int(z.read_text(encoding="utf-8").strip())
            t_c = raw / 1000.0 if raw > 1000 else float(raw)
            if 5.0 <= t_c <= 130.0:
                return round(t_c, 1)
        except (OSError, ValueError):
            pass
    return None


def _sample_self_mem_mb() -> tuple[float, float]:
    """Read exact current process PSS and VmHWM/RSS from Linux procfs in MiB."""
    pss_kb = 0.0
    rss_kb = 0.0
    try:
        for ln in Path("/proc/self/smaps_rollup").read_text(encoding="utf-8").splitlines():
            if ln.startswith("Pss:"):
                pss_kb = float(ln.split()[1])
            elif ln.startswith("Rss:"):
                rss_kb = float(ln.split()[1])
    except OSError:
        pass
    try:
        for ln in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if ln.startswith("VmHWM:"):
                rss_kb = max(rss_kb, float(ln.split()[1]))
    except OSError:
        pass
    return round(pss_kb / 1024.0, 2), round(rss_kb / 1024.0, 2)


def _infer_lang(voice: str, explicit_lang: str | None) -> str:
    if explicit_lang:
        return explicit_lang
    if voice.startswith(("bf_", "bm_")):
        return "en-gb"
    if voice.startswith(("hf_", "hm_")):
        return "hi"
    return "en-us"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(1048576)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _resample_audio(arr, src_sr: int, dst_sr: int):
    import numpy as np

    a = np.asarray(arr, dtype=np.float64)
    if src_sr == dst_sr or len(a) < 2:
        return a
    if dst_sr == 2 * src_sr:
        # Clean zero-phase Kaiser-windowed half-band sinc 2x upsample (24 kHz -> 48 kHz)
        taps = 63
        half = taps // 2
        n_idx = np.arange(-half, half + 1, dtype=np.float64)
        h = np.sinc(0.5 * n_idx) * np.kaiser(taps, 8.6)
        h /= np.sum(h)
        up = np.zeros(len(a) * 2, dtype=np.float64)
        up[::2] = a * 2.0
        return np.convolve(up, h, mode="same")
    new_len = max(1, int(round(len(a) * (float(dst_sr) / float(src_sr)))))
    x_old = np.linspace(0.0, 1.0, len(a), dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, new_len, dtype=np.float64)
    return np.interp(x_new, x_old, a)


def _normalize_rms_headroom(arr, target_rms_dbfs: float | None, max_peak_dbfs: float = -3.0):
    import numpy as np

    a = np.asarray(arr, dtype=np.float64)
    if len(a) == 0:
        return a, 1.0
    nz = a[np.abs(a) > 1e-4]
    rms = float(np.sqrt(np.mean(nz ** 2))) if len(nz) > 0 else float(np.sqrt(np.mean(a ** 2)))
    peak = float(np.max(np.abs(a)))
    gain = 1.0
    if target_rms_dbfs is not None and rms > 1e-9:
        desired_rms = 10.0 ** (float(target_rms_dbfs) / 20.0)
        gain = desired_rms / rms
    peak_cap = 10.0 ** (float(max_peak_dbfs) / 20.0)
    if peak * gain > peak_cap and peak > 1e-9:
        gain = peak_cap / peak
    return a * gain, round(gain, 4)


def _write_mono_pcm16_wav(samples_f32, sample_rate: int, out_path: Path) -> tuple[float, float, float]:
    import numpy as np

    arr = np.asarray(samples_f32, dtype=np.float64)
    peak = float(np.max(np.abs(arr))) if len(arr) else 0.0
    if peak > 0.96:
        arr = arr * (0.94 / peak)
    rms = float(np.sqrt(np.mean(arr ** 2))) if len(arr) else 0.0
    peak_after = float(np.max(np.abs(arr))) if len(arr) else 0.0
    rms_db = round(20.0 * float(np.log10(max(1e-9, rms))), 2)
    peak_db = round(20.0 * float(np.log10(max(1e-9, peak_after))), 2)

    pcm = np.clip(np.rint(arr * 32767.0), -32767, 32767).astype("<i2")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp.wav", dir=str(out_path.parent))
    os.close(fd)
    try:
        with wave.open(tmp_name, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm.tobytes())
        os.replace(tmp_name, out_path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return round(len(arr) / float(sample_rate), 3), rms_db, peak_db


def _build_kokoro_cpu(model_path: Path, voices_path: Path, threads: int):
    import onnxruntime as rt
    from kokoro_onnx import Kokoro

    opts = rt.SessionOptions()
    opts.intra_op_num_threads = max(1, int(threads))
    opts.inter_op_num_threads = 1
    opts.execution_mode = rt.ExecutionMode.ORT_SEQUENTIAL
    sess = rt.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
    sess._model_path = str(model_path)  # type: ignore[attr-defined]
    return Kokoro.from_session(sess, str(voices_path))


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    _maybe_reexec_isolated_python(raw_argv)

    ap = argparse.ArgumentParser(description="Generate CPU-bounded offline narration WAV using kokoro-onnx.")
    ap.add_argument("--text", type=str, default=None, help="Direct text string to synthesize.")
    ap.add_argument("--manifest", type=Path, default=None, help="Path to 7G narration_en.json manifest.")
    ap.add_argument("--segments", nargs="*", default=None, help="Subset of manifest segment IDs to join.")
    ap.add_argument("--align-timeline", action="store_true", help="Place segments at manifest start_sec offsets (errors on overlap/truncation).")
    ap.add_argument("--save-segments-dir", type=Path, default=None, help="Directory to write individual native-rate segment WAVs.")
    ap.add_argument("--reuse-segments", action="store_true", help="Reuse existing segment WAVs in --save-segments-dir if present.")
    ap.add_argument("--voice", type=str, default="bm_george", help="Kokoro voice preset ID.")
    ap.add_argument("--lang", type=str, default=None, help="Phonemizer language (`en-us`, `en-gb`, `hi`).")
    ap.add_argument("--speed", type=float, default=1.0, help="Speech rate multiplier (1.0 = default).")
    ap.add_argument("--lead-in-sec", type=float, default=0.0, help="Leading silence before first segment in sequential mode.")
    ap.add_argument("--pause-sec", type=float, default=0.35, help="Pause gap between joined segments in seconds.")
    ap.add_argument("--tail-pad-sec", type=float, default=0.0, help="Trailing silence after final segment in sequential mode.")
    ap.add_argument("--sample-rate", type=int, default=24000, help="Output WAV sample rate (24000 native or 48000 upsampled).")
    ap.add_argument("--target-rms-dbfs", type=float, default=None, help="Optional scalar active-speech RMS normalization (zero compression).")
    ap.add_argument("--threads", type=int, default=2, help="Bounded ONNX Runtime intra-op CPU threads.")
    ap.add_argument("--model-dir", type=Path, default=Path(os.environ.get("SEVEN_G_KOKORO_MODELS", str(DEFAULT_MODEL_DIR))))
    ap.add_argument("--out", type=Path, default=None, help="Output mono 16-bit PCM WAV path.")
    ap.add_argument("--meta-out", type=Path, default=None, help="Optional JSON telemetry output path.")
    ap.add_argument("--list-voices", action="store_true", help="List voices in voices-v1.0.bin and exit.")
    args = ap.parse_args(raw_argv)

    if hasattr(os, "nice"):
        try:
            os.nice(5)
        except OSError:
            pass

    model_path = args.model_dir / "kokoro-v1.0.onnx"
    voices_path = args.model_dir / "voices-v1.0.bin"
    if not model_path.exists() or not voices_path.exists():
        raise SystemExit(f"Missing Kokoro model/voice assets under {args.model_dir}")

    temp_before = _sample_cpu_temp_c()
    t_init0 = time.perf_counter()
    kokoro = _build_kokoro_cpu(model_path, voices_path, args.threads)
    init_sec = round(time.perf_counter() - t_init0, 3)

    if args.list_voices:
        print(json.dumps(sorted(kokoro.get_voices()), indent=2))
        return 0

    if args.out is None:
        raise SystemExit("--out PATH is required unless --list-voices is set.")
    if args.text is None and args.manifest is None:
        raise SystemExit("Provide either --text or --manifest.")

    import numpy as np

    lang = _infer_lang(args.voice, args.lang)
    sr = 24000
    peak_pss_mb = 0.0
    peak_rss_mb = 0.0
    seg_timings: list[dict[str, Any]] = []

    t_synth0 = time.perf_counter()
    if args.text is not None:
        audio, sr = kokoro.create(args.text, voice=args.voice, speed=float(args.speed), lang=lang)
        full_audio = np.asarray(audio, dtype=np.float32)
        seg_timings.append({"id": "inline", "duration_sec": round(len(full_audio) / float(sr), 3)})
    else:
        data = json.loads(args.manifest.read_text(encoding="utf-8"))
        text_key = "text_hi_draft" if lang.startswith("hi") else "text"
        all_segs = list(data.get("segments", []))
        if args.segments:
            wanted = set(args.segments)
            segs = [s for s in all_segs if s["id"] in wanted]
        else:
            segs = all_segs

        synth_segs: list[tuple[dict[str, Any], Any]] = []
        for seg in segs:
            txt = str(seg.get(text_key) or seg.get("text", "")).strip()
            if not txt:
                continue
            seg_wav_path = (args.save_segments_dir / f"{seg['id']}.wav") if args.save_segments_dir else None
            reused = False
            if args.reuse_segments and seg_wav_path is not None and seg_wav_path.exists():
                with wave.open(str(seg_wav_path), "rb") as wf:
                    sr = wf.getframerate()
                    a_seg = (np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0)
                reused = True
            else:
                a_seg, sr = kokoro.create(txt, voice=args.voice, speed=float(args.speed), lang=lang)
                a_seg = np.asarray(a_seg, dtype=np.float32)
                if seg_wav_path is not None:
                    _write_mono_pcm16_wav(a_seg, sr, seg_wav_path)
            synth_segs.append((seg, a_seg))
            pss_now, rss_now = _sample_self_mem_mb()
            peak_pss_mb = max(peak_pss_mb, pss_now)
            peak_rss_mb = max(peak_rss_mb, rss_now)
            actual_d = round(len(a_seg) / float(sr), 3)
            slot_d = round(float(seg["end_sec"]) - float(seg["start_sec"]), 3)
            seg_timings.append(
                {
                    "id": seg["id"],
                    "shot_id": seg.get("shot_id"),
                    "slot_start_sec": float(seg["start_sec"]),
                    "slot_end_sec": float(seg["end_sec"]),
                    "slot_sec": slot_d,
                    "actual_sec": actual_d,
                    "delta_sec": round(actual_d - slot_d, 3),
                    "reused_cached_segment": reused,
                    "segment_wav": str(seg_wav_path) if seg_wav_path is not None else None,
                }
            )

        if args.align_timeline:
            total_dur = float(data.get("duration_sec", 36.0))
            overlaps: list[str] = []
            for idx, (seg, a_seg) in enumerate(synth_segs):
                s0 = float(seg["start_sec"])
                act = len(a_seg) / float(sr)
                if s0 + act > total_dur + 1e-4:
                    overlaps.append(f"{seg['id']} truncates past {total_dur:.3f}s (ends {s0 + act:.3f}s)")
                if idx + 1 < len(synth_segs):
                    nxt_s0 = float(synth_segs[idx + 1][0]["start_sec"])
                    if s0 + act > nxt_s0 - 0.02:
                        overlaps.append(
                            f"{seg['id']} ends at {s0 + act:.3f}s, overlapping next {synth_segs[idx + 1][0]['id']} ({nxt_s0:.3f}s)"
                        )
            if overlaps:
                raise ValueError("Refusing --align-timeline because segments overlap/truncate:\n  - " + "\n  - ".join(overlaps))
            out_buf = np.zeros(max(1, int(round(total_dur * sr))), dtype=np.float32)
            for seg, a_seg in synth_segs:
                i0 = max(0, int(round(float(seg["start_sec"]) * sr)))
                n_cp = min(len(a_seg), max(0, len(out_buf) - i0))
                if n_cp > 0:
                    out_buf[i0 : i0 + n_cp] += a_seg[:n_cp]
            full_audio = out_buf
        else:
            joined: list[Any] = []
            cursor = 0.0
            if float(args.lead_in_sec) > 0.0:
                lead = np.zeros(int(round(float(args.lead_in_sec) * sr)), dtype=np.float32)
                joined.append(lead)
                cursor += len(lead) / float(sr)
            gap = np.zeros(max(0, int(round(float(args.pause_sec) * sr))), dtype=np.float32)
            for idx, (_seg, a_seg) in enumerate(synth_segs):
                if idx > 0 and len(gap) > 0:
                    joined.append(gap)
                    cursor += len(gap) / float(sr)
                seg_start = round(cursor, 3)
                joined.append(np.asarray(a_seg, dtype=np.float32))
                cursor += len(a_seg) / float(sr)
                seg_timings[idx]["assembled_start_sec"] = seg_start
                seg_timings[idx]["assembled_end_sec"] = round(cursor, 3)
            if float(args.tail_pad_sec) > 0.0:
                joined.append(np.zeros(int(round(float(args.tail_pad_sec) * sr)), dtype=np.float32))
            full_audio = np.concatenate(joined) if joined else np.zeros(1, dtype=np.float32)

    synth_sec = round(time.perf_counter() - t_synth0, 3)
    pss_end, rss_end = _sample_self_mem_mb()
    peak_pss_mb = max(peak_pss_mb, pss_end)
    peak_rss_mb = max(peak_rss_mb, rss_end)

    out_sr = int(args.sample_rate) if args.sample_rate else sr
    audio_out = _resample_audio(full_audio, sr, out_sr)
    audio_out, norm_gain = _normalize_rms_headroom(audio_out, args.target_rms_dbfs, max_peak_dbfs=-3.0)
    dur_sec, rms_db, peak_db = _write_mono_pcm16_wav(audio_out, out_sr, args.out)
    sr = out_sr
    temp_after = _sample_cpu_temp_c()

    pkg_vers = {}
    for pkg in ("kokoro-onnx", "onnxruntime", "soundfile", "phonemizer", "espeakng-loader", "numpy"):
        try:
            pkg_vers[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass

    meta = {
        "voice": args.voice,
        "lang": lang,
        "speed": float(args.speed),
        "threads": int(args.threads),
        "sample_rate": int(sr),
        "norm_gain": norm_gain,
        "out_wav": str(args.out.resolve()),
        "out_wav_sha256": _sha256_file(args.out),
        "duration_sec": dur_sec,
        "rms_dbfs": rms_db,
        "peak_dbfs": peak_db,
        "init_sec": init_sec,
        "synth_sec": synth_sec,
        "realtime_factor": round(synth_sec / max(1e-3, dur_sec), 3),
        "peak_pss_mb": peak_pss_mb,
        "peak_rss_mb": peak_rss_mb,
        "cpu_temp_before_c": temp_before,
        "cpu_temp_after_c": temp_after,
        "python_version": sys.version.split()[0],
        "packages": pkg_vers,
        "model_path": str(model_path),
        "model_sha256": _sha256_file(model_path),
        "voices_sha256": _sha256_file(voices_path),
        "segments": seg_timings,
    }
    if args.meta_out is not None:
        args.meta_out.parent.mkdir(parents=True, exist_ok=True)
        args.meta_out.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
