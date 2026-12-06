# 7G Animation Engine — Agent Workflow & Capability Index

Read this concise index first to locate only the specifications needed for the current task (avoid loading unrelated film scripts or historical logs).

---

## 1. Shared Engine Capabilities (`core/capabilities.py`)
| Capability ID | Module | Purpose |
| --- | --- | --- |
| `procedural_2d` | `renderers.python2d.backend` | PyCairo supersampled inked cels, NumPy painters (`paint.py`), `mech.py`, `lighting.py`, `timing.py` |
| `perspective_plane_3d` | `renderers.python2d.camera` | Horizon/near-plane clipped `Camera3D.warp_plane` + Voronoi spatial relief |
| `held_pose_cache` | `renderers.python2d.pose_cache` | Bounded LRU `HeldPoseCache(maxsize=2)` keyed by pose + scale + draw index |
| `hybrid_assets` | `renderers.python2d.asset_prep` | Immutable raw -> prepared sRGB normalization (ICC `ImageCms`, alpha checks, HSV/border-flood/polygon/arch cutout, `crop_norm`, edge decontam, overscan, `asset_manifest.json`) |
| `cutout_rig_2d` | `renderers.python2d.rig` | Parent-child 2D FK hierarchy, embedded drawing pivots, pose substitution & bounded ROI compositing |
| `audio_synth` | `core.audio` | Minimal deterministic 48 kHz PCM WAV cue synthesis (`room_ambience`, `mech_click`, `celestial_chime`) + FFmpeg AAC muxing |

- **Core Contract:** [`docs/PRODUCTION_CONTRACT.md`](../docs/PRODUCTION_CONTRACT.md) (`core/` never imports `cairo`, eager `cv2`, or style packs).
- **Architecture:** [`docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md).

## 2. Workflows & Style Packs
- **Artistic Direction & Review (All Styles):** [`workflows/7g-taste/README.md`](7g-taste/README.md) (`art_direction.schema.json`, max 2 correction rounds, human creative approval).
- **2D Traditional Cel Anime:** [`workflows/cel-animation/README.md`](cel-animation/README.md) + active style pack `style_packs/cel/` (`CEL_NOCTURNAL_WARM_COOL`).
- **Publishing & Delivery Presets (`core/exporter.py`):** `master` (`CRF 16 slow`), `youtube` (`CRF 18 slower maxrate=10M bufsize=20M`), `share` (`CRF 23 slower maxrate=4.5M`).

## 3. Existing Films & Examples
- `films/000_core_smoke_test/` — Dual-shot engine regression & determinism fixture (`s01_gear_field`, `s02_reverse_pulse`).
- `films/001_midnight_astrolabe/` — `5s` (`120f`) single-shot nocturnal observatory benchmark.
- `films/002_forgotten_observatory/` — `15s` (`360f`, 4 shots) multi-shot hybrid-ready observatory study (`shots/observatory_props.py` reusable mechanical props).
- `films/003_astronomer_discovery/` — `5s` (`120f`, 3 shots) expressive character animation study (`pose_sub` vs `hybrid_rig_sub`, gouache backgrounds, synchronized minimal audio).

## 4. Automated Artwork Production & Asset Workflow (Antigravity + 7G)
- **Authorized Artwork Generation (`image-generator`):** Within Antigravity, coding agents invoke the built-in `image-generator` subagent directly (no manual app switching, no extra API keys or credential extraction) to generate original backgrounds, character sheets, pose/expression packs, props, and gouache material textures, or to edit reference artwork. *(Verified local fallback: `gemini-api` CLI and plugin accounts are not configured in this environment; if `image-generator` is unavailable, place user-supplied PNG/JPG files in `films/<id>/assets/raw/`.)*
- **Automated Local Intake & Prep (`tools/prepare_assets.py`):**
  1. Save raw source artwork unchanged (preserving ICC profile) inside `films/<id>/assets/raw/`.
  2. Declare `prep_specs*.json` (`kind`: `plate` | `cutout`, `matte_mode`: `none` | `existing_alpha` | `hsv_chroma` | `polygon` | `polygon_extend` | `arch`, `decontaminate`, `target_size`, `pivot`, `z_order`).
  3. Run `uv run python tools/prepare_assets.py <film_id> --spec <spec_json>` to normalize ICC->sRGB, extract/decontaminate mattes, resize in linear premultiplied space, validate alpha, and write SHA-256 provenance into `assets/asset_manifest.json`.
  4. Reference prepared outputs declaratively in shots/params and evaluate with `workflows/7g-taste/README.md` (`art_direction.json`, max 2 correction rounds).
- **Generation-Budget Planning (Before Calling `image-generator`):**
  1. Audit existing reusable assets (`assets/raw/`, `char_*_ref_sheet_raw.png`) and partial local swaps (eye blinks, gaze shifts) before generating new images.
  2. List exact required key poses, perspective breakdown drawings (e.g., `0°` front turn), and expression variations tied to `docs/shot_sheet.json` `exposure_sheet` rows.
  3. Match suitable source resolution (`>= 768px` per pose; prefer dedicated single-pose squares over tiny cropped grids when full detail is needed) and import directly from `<Artifact Directory Path>` to avoid chat-UI downscaling.
  4. Verify quota availability with 1 targeted call; if `HTTP 429 RESOURCE_EXHAUSTED` occurs, stop immediately at the asset checkpoint instead of retrying blindly.

## 5. Hardware Constraints & Laptop Execution Profile (`core/execution.py`)
- **Host:** `AMD Ryzen 5 5500U` (`6C/12T`), `~14 GiB` RAM (`~5 GiB` typically free), `AMD Radeon Renoir` (`512 MiB` VRAM carveout), Arch Linux.
- **Default Execution Profile:** `--exec-profile laptop` (`workers=1`, `memory_target_mb=2560 MiB` advisory, cooperative `nice=5`, `SIGINT/SIGTERM` safe cancellation, atomic shot resumption, `cv2.setNumThreads(1)`). Never degrade quality/FPS/resolution to chase speed.
- **Thermal & Memory Telemetry (`core/telemetry.py`):** `ProcessTreeMonitor` tracks aggregate PSS/RSS and `sample_cpu_temp_c()` samples Linux sysfs (`k10temp`/thermal zones).
- **Current Production Status:** Chronicle `005_why_steam_trains_have_rods` V0.3 `540×960` preview & narration master (`audio/narration_en.wav`) staged for Stage 2 timing/audio integration.

---

## 6. Offline Narration Generation (`tools/generate_narration.py`)
- **Isolated Runtime:** Runs CPU-only inference (`--threads 2`, `OMP_NUM_THREADS=2`, `ORT_SEQUENTIAL`) inside a dedicated Python `3.12` venv (`/home/Krishna-Singh/.local/share/7g-narration/venv`, `kokoro-onnx==0.6.1`, Apache-2.0 weights in `/home/Krishna-Singh/.local/share/7g-narration/models/`), keeping the main Python `3.14` animation engine completely isolated and idle during animation renders.
- **Approved Default & Audition Voice Presets (`speed=1.0`):**
  - **`af_heart`** (`en-us`, Flagship Grade-A female documentary — *default for 7G Chronicle / Film 005*)
  - **`am_fenrir`** (`en-us`, energetic male storytelling narrator preset)
  - **`bm_george`** (`en-gb`, calm British documentary narrator preset)
- **Usage for Any Film Manifest:**
  ```bash
  uv run python tools/generate_narration.py \
    --manifest films/<film_id>/captions/narration_en.json \
    --save-segments-dir films/<film_id>/review/v03_1/segments \
    --voice af_heart --lang en-us --speed 1.0 --threads 2 \
    --lead-in-sec 0.15 --pause-sec 0.50 --tail-pad-sec 0.55 \
    --sample-rate 48000 --target-rms-dbfs -18.0 \
    --out films/<film_id>/audio/narration_en.wav
  ```
- **Timeline Alignment Safety:** `--align-timeline` strictly validates that synthesized segments never overlap adjacent `start_sec` windows or truncate past `duration_sec`; extend shot durations or refine scripts before aligning if speech exceeds allocated slots. Once approved at `films/<film_id>/audio/narration_en.wav`, `core/narration.py:mix_narration_and_sfx()` automatically imports it with raised-cosine SFX ducking.
