# 7G Animation Engine (V0.1 — Core MVP)

Modular, deterministic, linear-light animation production engine for 7th Gear Studio.

## External System Requirements
- `ffmpeg` and `ffprobe` (FFmpeg 6+ / tested on FFmpeg n9.1)
- System `cairo` development libraries (`cairo >= 1.18`, `pkg-config`, `gcc`) for `pycairo`

## Setup
```bash
uv sync
```

## CLI Usage
```bash
# Single frame + 1:1 crop inspection
uv run python tools/still.py 000_core_smoke_test 30 --quality draft --crop 100,200,160,160

# Render a single shot
uv run python tools/render.py 000_core_smoke_test --shot s01_gear_field --quality draft

# Assemble final MP4 with ffprobe verification
uv run python tools/assemble.py 000_core_smoke_test --quality production --workers 1

# Inspect or clear cache
uv run python tools/cache.py 000_core_smoke_test status
uv run python tools/cache.py 000_core_smoke_test clean --shot s01_gear_field

# Run automated tests
uv run pytest
```
