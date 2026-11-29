# 7G Animation Engine — System Architecture

## 1. Verified Hardware & Runtime Baseline

Measured directly on the target workstation:

| Component | Observed Specification | Architectural Constraint |
| :--- | :--- | :--- |
| **OS** | Arch Linux (`7.3.6-arch1-1`, `x86_64`) | Native Linux POSIX multiprocessing; no macOS/Metal assumptions. |
| **CPU** | AMD Ryzen 5 5500U (6 physical cores / 12 threads) | Sequential rendering (`workers=1`) is the safe initial default; configurable `--workers` (`1, 2, 4` benchmarked) with `cv2.setNumThreads(1)` inside workers to prevent native thread oversubscription. |
| **RAM** | 14 GiB total (~5.0 GiB available under desktop load) | Keep frame queues bounded, stream raw frames directly into FFmpeg stdin, avoid holding full films as uncompressed frame arrays, and avoid full-scene supersampling by default. |
| **GPU** | AMD Lucienne Radeon Graphics (integrated, 512 MiB VRAM, Mesa OpenGL 4.6) | Integrated 512 MiB VRAM shares system RAM; use CPU-vectorized Python 2D rendering for Phase 1–2. |
| **Python & Env** | Isolated `uv`-managed virtual environment (`pyproject.toml`, `uv.lock`, `.python-version`) | Declare all Python dependencies explicitly; do not rely on global system Python packages. Keep FFmpeg and system Cairo headers as documented external dependencies. |
| **Node / Video** | Node `v26.13.1`, npm `12.2.3`, FFmpeg `n9.1` | External FFmpeg handles H.264/AAC encoding, BT.709 color conversion, and `ffprobe` verification. |

---

## 2. Architectural Critique of Reference Repositories

Direct inspection of `ChetasLua/don-film`, `noroi-iwai`, `the-tea-ride`, and `the-last-page` revealed three pitfalls 7G deliberately avoids:

1. **Global Hardcoded Resolution (`from lp import W, H`):**  
   Binding pixel dimensions at module import time blocks seamless switching between `draft`, `preview`, and `production`.  
   **7G Decision:** Pass an explicit immutable `RenderContext` into `setup(ctx, params)` and `frame(local_frame, ctx)`.
2. **Manual Cache Version Strings (`VER = 'b4'`):**  
   Manual cache strings risk stale `.npy` collisions when config params, code, or profiles change.  
   **7G Decision:** Two-tier atomic content-addressed caching (plate/asset cache + completed-shot video cache) with conservative shared-source, asset, and config fingerprints.
3. **Unlicensed Reference Code:**  
   None of the four reference repositories provide a root open-source `LICENSE`.  
   **7G Decision:** 100% clean-room original code and original assets.

---

## 3. Layered System Boundaries

```text
7g-animation-engine/
├── pyproject.toml          # Isolated uv project dependencies
├── uv.lock                 # Locked dependency resolution
├── .python-version         # Target Python interpreter version
├── core/                   # Style- & backend-independent infrastructure (no Cairo/OpenCV imports)
│   ├── config.py           # JSON film schema validation & canonical 24 FPS quality profiles
│   ├── context.py          # Immutable RenderContext + stateless SHA-256 RNG stream derivation
│   ├── timeline.py         # Canonical 24 FPS frame mapping & shot boundary validation
│   ├── shot.py             # Shot ABC + explicit FrameOutput contract validation
│   ├── color.py            # sRGB <-> linear RGB, premultiplied RGBA, Cairo ARGB32 conversion
│   ├── compositor.py       # Linear-light premultiplied RGBA compositing & sRGB uint8 output
│   ├── cache.py            # Atomic two-tier PlateCache & ShotCache + invalidation/inspection
│   ├── exporter.py         # Bounded FFmpeg pipe export (BT.709 conversion/tagging) + ffprobe verification
│   └── qa.py               # Still export, 1:1 macro crops, consecutive strip contact sheets
├── renderers/              # Swappable rendering backends
│   └── python2d/           # V0.1 Python 2D backend (PyCairo + OpenCV + NumPy)
│       ├── backend.py      # Cairo layer adapter -> linear premult RGBA + thread safety
│       └── primitives.py   # V0.1 minimal vector gear, plates, and deterministic particle layers
├── films/                  # Self-contained film projects
│   └── 000_core_smoke_test/# V0.1 5s (120-frame) 2-shot technical benchmark
├── tools/                  # CLI entrypoints (still.py, render.py, assemble.py, cache.py, benchmark.py)
├── tests/                  # Automated pytest suite covering all V0.1 acceptance criteria
├── docs/                   # Vision, architecture, production contract, roadmap
└── AGENTS.md               # Studio-wide agent execution contract
```

---

## 4. Core Contracts & Decisions

### 4.1 Renderer Boundary & Frame Output Contract
`core/` must never import `cairo`, `cv2`, or any renderer-specific artistic module. Communication between `Shot` implementations (which may use any backend) and `core/` happens through an explicit `FrameOutput` contract:
- **Shape:** `(ctx.height, ctx.width, 3)`
- **Dtype:** `np.float32` (finite values, no NaN/Inf)
- **Color Space:** `linear_rgb` (unpremultiplied opaque RGB frame returned by `Shot.frame()`)
- **Active Layer Buffers:** Premultiplied RGBA `float32` `(H, W, 4)` in linear RGB for compositing (`core/compositor.py`).
- **Frame Ownership:** Caller (`exporter`/`qa`) owns the returned array; `Shot.frame()` must return a fresh frame with no shared mutable buffer leaked across frames.

### 4.2 Minimal Linear-Light Color Pipeline
- Standard artwork, hex colors, and palettes are interpreted as **sRGB**.
- Channels convert to **linear RGB** via exact IEC 61966-2-1 transfer functions (`core/color.py`) before compositing (`over_premult`) or lighting math.
- PyCairo renders in native `FORMAT_ARGB32` (little-endian premultiplied `B, G, R, A` `uint8` in sRGB). `core.color.cairo_argb32_to_linear_premult_rgba` unpremultiplies sRGB safely (`alpha > 0`), converts `BGR -> RGB`, transforms `sRGB -> linear RGB`, and re-multiplies by `alpha` into `float32` premultiplied RGBA.
- Still PNGs convert explicitly from linear RGB -> sRGB `uint8`.
- MP4 video export converts linear RGB -> sRGB `rgb24` and runs FFmpeg with explicit `zscale` transfer, matrix, primaries, and TV range conversion (`format=gbrp,zscale=tin=iec61966-2-1:min=gbr:pin=709:rin=full:t=709:m=709:p=709:r=tv:f=lanczos:d=ordered,format=yuv420p,setsar=1`) plus explicit stream metadata (`-x264-params colorprim=bt709:transfer=bt709:colormatrix=bt709 -color_range tv -colorspace bt709 -color_primaries bt709 -color_trc bt709`).
  *Why `zscale` instead of `scale`:* During V0.1 verification, `scale=out_color_matrix=bt709:out_range=tv` copied raw sRGB gamma values without applying the `iec61966-2-1 -> bt709` transfer curve (causing decoded midtones/shadows like `32, 64, 128` to darken to `19, 54, 121`). Using `zscale` preserves tonal fidelity within ±1 LSB across the entire ramp.

### 4.2.1 Telemetry & Determinism Scope
- **Process-Tree Memory (`core/telemetry.py`):** Polls `/proc/<pid>/smaps_rollup` across the Python parent, spawned worker pool, and `ffmpeg` child concurrently at `50ms` intervals to report true aggregate **Peak PSS** (Proportional Set Size) and **Peak RSS**.
- **Determinism Guarantee:** Frame pre-encoding RGB buffers are bit-identical across sequential, random-order, single-frame, and `1/2/4`-worker runs on the same locked Python/NumPy/Cairo/OpenCV environment (`uv.lock`). Cross-CPU/cross-OS floating-point library upgrades may introduce ≤1 LSB differences.

### 4.3 Canonical 24 FPS Timeline & Quality Profiles
All profiles share the exact same canonical **24 FPS** timeline, shot durations, and frame counts:

| Profile | Resolution | FPS | Purpose |
| :--- | :--- | :--- | :--- |
| `draft` | `360 × 640` | `24` | Fast layout, timeline, and motion smoke tests (1/9th pixel area). |
| `preview` | `540 × 960` | `24` | Mid-res creative pacing and lighting check. |
| `production` | `1080 × 1920` | `24` | Final YouTube Short master (`libx264`, `yuv420p`, BT.709). |

Reduced-frame-rate preview sampling (e.g., 12 FPS) is deferred until an explicit time-mapping contract is designed and tested. Traditional animation exposure holds (on twos/threes) are authored independently of the 24 FPS container rate.

### 4.4 Order-Independent Deterministic RNG
`RenderContext` never exposes a shared mutable RNG. Instead:
```python
rng = ctx.rng(namespace="particles", frame=None, object_id="dust_04")
```
This computes a 256-bit seed via `hashlib.sha256` over `(film_seed, shot_id, namespace, frame, object_id)`—never Python's process-randomized `hash()`—producing identical `np.random.Generator` streams regardless of frame order, worker count, or single-frame vs sequential rendering.

### 4.5 Two-Tier Atomic Cache Architecture
1. **Plate / Asset Cache (`cache/plates/<shot_id>/<name>_<hash>.npy` + `.meta.json`):**
   Keyed by `(film_id, shot_id, quality, width, height, film_seed, shot_seed_offset, shot_params, shot_source_hash, shared_engine_hash, referenced_asset_hashes, renderer_version)`.
2. **Completed-Shot Cache (`cache/shots/<shot_id>_<hash>.mkv` + `.meta.json`):**
   Keyed by everything above **plus** encoding parameters (`codec`, `crf`, `preset`, `pix_fmt`, `fps`, `color_pipeline`). Validated with `ffprobe` frame-count check.
3. **Atomic Writes & Safe Failure:**
   Write to temporary files in the target directory, `flush()`/`fsync()`, and atomically `os.replace()` only after full completion. Interrupted renders leave no valid `.meta.json` and are never treated as cache hits.

---

## 5. V0.1 Acceptance Criteria

1. Manifest validation rejects invalid dimensions, non-positive frame counts, duplicate shot IDs, and malformed configurations.
2. Timeline frame mapping maps global `<-> (shot_id, local_frame)` cleanly at all shot boundaries.
3. Single-frame rendering works (`tools/still.py`).
4. Independent shot rendering works (`tools/render.py --shot <id>`).
5. All quality profiles (`draft`, `preview`, `production`) preserve identical 5.0s duration and 120-frame count.
6. Random-order frame rendering produces bit-identical pre-encoding pixels.
7. Cached plates and completed shots are reused when inputs are unchanged.
8. Relevant source, asset, and config changes invalidate affected caches.
9. Editing one shot does not invalidate unrelated shots when shared dependencies remain unchanged.
10. Interrupted renders never produce valid cache entries.
11. FFmpeg failures surface clear diagnostic errors including exit code and stderr.
12. Final MP4 output is verified with `ffprobe` (`1080×1920`, `24 fps`, `120` frames, `5.0s`, `h264`, `yuv420p`, `bt709`).
13. Linear-light color-space and premultiplied-alpha edge tests pass.
14. All automated `pytest` unit and integration tests pass inside the `uv` environment.
15. Sequential (`workers=1`) vs `workers=2` and `workers=4` render times and peak RSS memory are measured on this machine.
