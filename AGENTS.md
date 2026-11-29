# AGENTS.md — 7G Animation Engine Studio Guidelines

Read `workflows/INDEX.md`, `docs/PRODUCTION_CONTRACT.md`, and `workflows/7g-taste/README.md` before starting work (use `docs/VISION.md` / `docs/ARCHITECTURE.md` only when modifying core architecture).

## 1. Project Identity & Environment
- **Project:** 7G Animation Engine (7th Gear Studio)
- **Python Environment:** Isolated `uv`-managed virtual environment (`pyproject.toml`, `uv.lock`, `.python-version`). Always run Python/tests via `uv run` or `.venv/bin/python`; never rely on undeclared global Python packages.
- **External System Dependencies:** `ffmpeg` and `ffprobe` (and system `cairo` libraries for building/running `pycairo`).
- **Canonical Output:** `1080 × 1920 @ 24fps` vertical Shorts (`draft`: `360×640 @ 24fps`, `preview`: `540×960 @ 24fps`). All profiles share identical canonical frame counts and durations.
- **Hardware Guardrails:** Arch Linux, AMD Ryzen 5 5500U (6C/12T), ~14 GiB RAM, integrated AMD Radeon Graphics (512 MiB VRAM). Default to `--exec-profile laptop` (`--workers 1`, ~2.5 GiB aggregate PSS target, cooperative scheduling); when benchmarking multiprocessing, set `cv2.setNumThreads(1)` and keep queues bounded.

## 2. Hard Rules for All Coding Agents
1. **Keep Core Clean & Backend-Independent:** `core/` must never import `cairo`, `cv2`, or art-style modules.
2. **Linear-Light Color Discipline:** Treat palettes/artwork as sRGB; convert to linear RGB premultiplied RGBA `float32` for compositing; explicitly convert to sRGB for PNGs and BT.709 for MP4 output.
3. **Order-Independent Determinism:** Never expose or use a shared mutable RNG on `RenderContext`, and never use Python's built-in `hash()` for seeds. Always derive streams via `ctx.rng(namespace, frame=..., object_id=...)` (SHA-256).
4. **Resolution Independence:** Never hardcode `1080` or `1920` inside shots or renderers; derive dimensions from `ctx.width`, `ctx.height`, and `ctx.scale`.
5. **Atomic Caching:** Never write directly to final cache paths; write temp files and atomically rename (`os.replace`) only after verification.
6. **Clean-Room Originality:** Never copy unlicensed code or copyrighted assets from external repositories.
7. **Visual & Automated QA:** Run `pytest` after engine changes, inspect actual rendered stills/crops via `tools/still.py`, and verify final MP4 outputs with `ffprobe`.
