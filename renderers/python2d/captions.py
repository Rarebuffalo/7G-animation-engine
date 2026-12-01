"""Mobile-safe Unicode caption rendering (English & Hindi Devanagari) over clean visual masters."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.color import f32, srgb_rgba_u8_to_linear_premult_rgba
from core.narration import NarrationSegment, NarrationTrack

_FONT_CANDIDATES: dict[str, tuple[str, ...]] = {
    "hi": (
        "/usr/share/fonts/noto/NotoSansDevanagariUI-Bold.ttf",
        "/usr/share/fonts/noto/NotoSansDevanagari-Bold.ttf",
        "/usr/share/fonts/noto/NotoSansDevanagariUI-Regular.ttf",
        "/usr/share/fonts/noto/NotoSans-Bold.ttf",
    ),
    "en": (
        "/usr/share/fonts/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    ),
}


def resolve_caption_font(language: str = "en", size_px: int = 38) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Locate a crisp Unicode system font for English/Latin or Hindi/Devanagari captions."""
    lang = "hi" if language.lower().startswith("hi") else "en"
    for p_str in _FONT_CANDIDATES[lang] + _FONT_CANDIDATES["en"]:
        p = Path(p_str)
        if p.exists():
            return ImageFont.truetype(str(p), size=max(12, int(size_px)))
    return ImageFont.load_default()


def wrap_caption_lines(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width_px: int,
) -> list[str]:
    """Word-wrap caption text cleanly within Shorts mobile safe margins."""
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        cand = f"{cur} {w}"
        bbox = draw.textbbox((0, 0), cand, font=font)
        if (bbox[2] - bbox[0]) <= max_width_px:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def render_caption_card_srgb_rgba(
    width: int,
    height: int,
    text: str,
    *,
    language: str = "en",
    safe_bottom_frac: float = 0.165,
    safe_right_frac: float = 0.12,
    font_size_base: int = 40,
) -> np.ndarray:
    """Render sRGB uint8 `(H, W, 4)` mobile-safe subtitle pill + outlined warm cream typography."""
    scale = float(width) / 1080.0
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    if not text.strip():
        return np.array(img, dtype=np.uint8)

    draw = ImageDraw.Draw(img)
    font = resolve_caption_font(language, int(round(font_size_base * scale)))
    # Reserve right-side Shorts action icons (~12%) & left margin (~8%)
    safe_x0 = int(round(width * 0.07))
    safe_x1 = int(round(width * (1.0 - safe_right_frac)))
    max_w = max(80, safe_x1 - safe_x0 - int(round(28 * scale)))

    lines = wrap_caption_lines(draw, text, font, max_w)
    line_heights: list[int] = []
    line_widths: list[int] = []
    for ln in lines:
        bb = draw.textbbox((0, 0), ln, font=font)
        line_widths.append(bb[2] - bb[0])
        line_heights.append(max(int(round(font_size_base * scale * 1.15)), bb[3] - bb[1]))

    pad_x = int(round(22 * scale))
    pad_y = int(round(14 * scale))
    gap_y = int(round(8 * scale))
    box_w = min(safe_x1 - safe_x0, max(line_widths) + pad_x * 2)
    box_h = sum(line_heights) + gap_y * max(0, len(lines) - 1) + pad_y * 2

    center_x = (safe_x0 + safe_x1) // 2
    y_bot = int(round(height * (1.0 - safe_bottom_frac)))
    bx0 = center_x - box_w // 2
    by0 = max(int(round(height * 0.08)), y_bot - box_h)

    radius = int(round(16 * scale))
    draw.rounded_rectangle(
        [bx0, by0, bx0 + box_w, by0 + box_h],
        radius=radius,
        fill=(18, 19, 34, 186),
        outline=(255, 194, 110, 110),
        width=max(1, int(round(2.0 * scale))),
    )

    cy = by0 + pad_y
    stroke_w = max(1, int(round(2.5 * scale)))
    for ln, lw, lh in zip(lines, line_widths, line_heights):
        tx = center_x - lw // 2
        draw.text(
            (tx, cy),
            ln,
            font=font,
            fill=(255, 246, 224, 255),
            stroke_width=stroke_w,
            stroke_fill=(20, 20, 36, 255),
        )
        cy += lh + gap_y

    return np.array(img, dtype=np.uint8)


def render_caption_overlay_linear_rgba(
    width: int,
    height: int,
    text: str,
    *,
    language: str = "en",
    safe_bottom_frac: float = 0.165,
) -> np.ndarray:
    """Return premultiplied linear float32 `(H, W, 4)` caption overlay."""
    u8 = render_caption_card_srgb_rgba(width, height, text, language=language, safe_bottom_frac=safe_bottom_frac)
    return srgb_rgba_u8_to_linear_premult_rgba(u8, already_premultiplied=False).astype(f32)


def active_caption_for_time(segments: Sequence[NarrationSegment], t_sec: float) -> str:
    """Return active segment text at timeline timestamp `t_sec` (empty string between beats)."""
    for seg in segments:
        if seg.start_sec <= t_sec <= seg.end_sec:
            return seg.text
    return ""


def burn_captions_onto_mp4(
    clean_visual_mp4: Path,
    track: NarrationTrack,
    out_captioned_mp4: Path,
    *,
    audio_wav: Path | None = None,
    crf: str = "19",
    preset: str = "medium",
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Burn mobile-safe Unicode captions onto a clean visual master MP4 without altering the source master."""
    cap = cv2.VideoCapture(str(clean_visual_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open clean visual master MP4: {clean_visual_mp4}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(round(cap.get(cv2.CAP_PROP_FPS) or 24.0))

    # Pre-rasterize only unique segment overlays (memory-light for laptop execution!)
    seg_overlays: list[tuple[float, float, np.ndarray, np.ndarray]] = []
    for seg in track.segments:
        ov_u8 = render_caption_card_srgb_rgba(w, h, seg.text, language=track.language)
        a = ov_u8[..., 3:4].astype(np.float32) / 255.0
        rgb_srgb = ov_u8[..., :3].astype(np.float32)
        seg_overlays.append((seg.start_sec, seg.end_sec, rgb_srgb, a))

    out_captioned_mp4.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_captioned_mp4.name}.", suffix=".tmp.mp4", dir=str(out_captioned_mp4.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)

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
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
    ]
    if audio_wav is not None and audio_wav.exists():
        cmd.extend(["-i", str(audio_wav), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "128k", "-shortest"])

    cmd.extend(
        [
            "-vf",
            "zscale=matrixin=bt709:transferin=iec61966-2-1:primariesin=bt709:rangein=full:"
            "matrix=bt709:transfer=bt709:primaries=bt709:range=tv,format=yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            crf,
            "-preset",
            preset,
            "-color_range",
            "tv",
            "-colorspace",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_primaries",
            "bt709",
            "-movflags",
            "+faststart",
            str(tmp_path),
        ]
    )

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        frame_idx = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = bgr[..., ::-1]
            t_sec = frame_idx / float(max(1, fps))
            for s0, s1, ov_rgb, ov_a in seg_overlays:
                if s0 <= t_sec <= s1:
                    comp = ov_rgb * ov_a + rgb.astype(np.float32) * (1.0 - ov_a)
                    rgb = np.clip(np.rint(comp), 0, 255).astype(np.uint8)
                    break
            proc.stdin.write(rgb.tobytes())
            frame_idx += 1
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg caption burn failed ({rc}): {stderr.strip()}")
        os.replace(tmp_path, out_captioned_mp4)
    except BaseException:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
        proc.wait()
        tmp_path.unlink(missing_ok=True)
        raise
    finally:
        cap.release()

    return out_captioned_mp4
