"""Regression tests for 7G V0.3 narration/captions localization and Chronicle 005 mechanics."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from core.config import load_film_config
from core.exporter import render_single_frame
from core.narration import (
    build_ducking_envelope,
    export_srt,
    load_mono_wav_float64,
    load_narration_manifest,
    mix_narration_and_sfx,
)
from renderers.python2d.captions import render_caption_card_srgb_rgba

REPO_ROOT = Path(__file__).resolve().parent.parent
FILM_005_DIR = REPO_ROOT / "films" / "005_why_steam_trains_have_rods"


def _write_test_wav(path: Path, freq_hz: float, dur_sec: float, sr: int = 24000, amp: float = 0.35) -> None:
    n = int(round(dur_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = np.sin(2.0 * np.pi * freq_hz * t) * amp
    pcm = np.clip(np.rint(sig * 32767.0), -32767, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_narration_manifest_srt_ducking_and_wav_import(tmp_path: Path) -> None:
    manifest = FILM_005_DIR / "captions" / "narration_en.json"
    en = load_narration_manifest(manifest, language="en")
    hi = load_narration_manifest(manifest, language="hi")

    assert len(en.segments) == 5
    assert en.duration_sec == 41.0
    assert hi.segments[0].text != en.segments[0].text
    assert "भाप" in hi.segments[0].text

    cap_cues = load_narration_manifest(manifest, language="en", use_caption_cues=True)
    assert len(cap_cues.segments) == 10

    en_srt = export_srt(cap_cues, tmp_path / "en.srt")
    hi_srt = export_srt(hi, tmp_path / "hi.srt")
    assert "00:00:00,150 --> 00:00:04,220" in en_srt.read_text(encoding="utf-8")
    assert "भाप के इंजन" in hi_srt.read_text(encoding="utf-8")

    # Verify SFX ducking drops cleanly during speech (`0.5..3.8s`) and recovers in gap (`11.85..12.05s`)
    env = build_ducking_envelope(en.duration_sec, en.segments, sample_rate=1000, duck_db=-10.0)
    assert float(np.mean(env[600:3800])) < 0.35
    assert float(np.mean(env[11920:12060])) > 0.96

    sfx_wav = tmp_path / "sfx.wav"
    ext_wav = tmp_path / "external_voice.wav"
    out_wav = tmp_path / "mixed.wav"
    _write_test_wav(sfx_wav, 180.0, 41.0, sr=24000, amp=0.25)
    _write_test_wav(ext_wav, 520.0, 4.0, sr=24000, amp=0.35)

    meta = mix_narration_and_sfx(sfx_wav, out_wav, en, narration_wav=ext_wav, duck_db=-10.0)
    assert meta["narration_imported"] is True
    mixed = load_mono_wav_float64(out_wav, target_sr=48000)
    assert len(mixed) == 41 * 48000
    assert float(np.max(np.abs(mixed))) > 0.15


def test_caption_card_rendering_english_and_hindi() -> None:
    manifest = FILM_005_DIR / "captions" / "narration_en.json"
    en = load_narration_manifest(manifest, language="en")
    hi = load_narration_manifest(manifest, language="hi")

    for track in (en, hi):
        rgba = render_caption_card_srgb_rgba(540, 960, track.segments[2].text, language=track.language)
        assert rgba.shape == (960, 540, 4)
        ys, xs = np.nonzero(rgba[..., 3] > 0)
        assert len(ys) > 200
        # Enforce Shorts mobile safe zones: keep clear of bottom 16.5%, right 12%, and upper half
        assert int(ys.max()) <= int(round(960 * (1.0 - 0.165))) + 2
        assert int(xs.max()) <= int(round(540 * (1.0 - 0.12))) + 2
        assert int(ys.min()) >= int(round(960 * 0.50))


def test_chronicle_005_shot_timing_and_determinism() -> None:
    film = load_film_config(FILM_005_DIR)
    assert film.fps == 24
    assert film.base_resolution == (1080, 1920)
    assert len(film.shots) == 5
    assert sum(s.frames for s in film.shots) == 984

    # Shot 2 (`s02_hidden_steam_force` starts at 108f): opposite live-steam admission strokes differ clearly
    f_s2_90, _, _, _ = render_single_frame(film, "draft", 108 + 13, REPO_ROOT, use_cache=False)
    f_s2_270, _, _, _ = render_single_frame(film, "draft", 108 + 39, REPO_ROOT, use_cache=False)
    assert float(np.mean(np.abs(f_s2_90 - f_s2_270))) > 0.004

    # Shot 3 (`s03_linear_to_rotation` starts at 108+180=288f): exact repeatability + active crosshead motion
    f_s3_a, _, _, _ = render_single_frame(film, "draft", 288 + 15, REPO_ROOT, use_cache=False)
    f_s3_b, _, _, _ = render_single_frame(film, "draft", 288 + 15, REPO_ROOT, use_cache=False)
    f_s3_opp, _, _, _ = render_single_frame(film, "draft", 288 + 45, REPO_ROOT, use_cache=False)
    assert np.array_equal(f_s3_a, f_s3_b)
    assert float(np.mean(np.abs(f_s3_a - f_s3_opp))) > 0.005
