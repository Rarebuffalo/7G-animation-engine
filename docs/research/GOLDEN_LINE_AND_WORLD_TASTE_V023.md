# Golden Line, world-taste, Persistent Asset Reuse & Optional 3D Feasibility (V0.2.3)

## 1. Research: `StarKnightt/golden-line` & `StarKnightt/world-taste`

### 1.1 Licensing Audit
- `https://github.com/StarKnightt/world-taste` (`main` branch) and `https://github.com/StarKnightt/golden-line` (`master` branch) both include root `LICENSE` files under the **MIT License** (`Copyright (c) 2026 Prasenjit` / `Prasenjit Nayak`).
- Specifically for `StarKnightt/golden-line`: earlier revisions lacked a root license and `package.json` still declares `"private": true` without a `"license"` field; commit `923fdfa5cc77af165dc558e5aed501f5d35cd9ac` (`2026-11-29T18:02:40Z`, `"Rewrite README, add screenshots, build prompt and MIT license"`) added the root `LICENSE` file (also reflected in GitHub API `spdx_id: MIT`; inspected `HEAD`: `279ad16b35cb5518c3bb581a433df336e0761625` on `2026-11-30T08:19:58Z`).
- MIT permits reuse, modification, and adaptation of workflow principles and ideas with copyright and permission notice preservation (`workflows/7g-taste/NOTICE.md`).
- **Rule applied:** Zero external source code or bulk Three.js/WebGPU bundles copied into 7G; no RTX 4060 / Windows / NVENC hardware assumptions adopted.

### 1.2 Architectural Principles Extracted from `StarKnightt/golden-line`
Inspected `README.md`, `package.json`, `src/camera/shots.js`, `src/camera/cameraman.js`, `src/capture/film.js`, `src/train/consist.js`, `src/structures/bridgekit.js`, `src/structures/writer.js`, `src/structures/instances.js`, `src/core/rng.js`, `src/audio/engine.js`:
1. **Single Canonical Geometry/Anchor Truth (`src/train/consist.js`):** One shared coordinate/anchor spec (`LOCO_ANCHORS`, `COACH`, `DRIVER_RADIUS`) is read by visuals, camera rigs, smoke emitters, and audio triggers so geometry, cameras, and cues never disagree.
2. **Typed Prefab Instancing & Indexed Geometry Batching (`src/structures/writer.js`, `instances.js`):** Merging repeating stonework/props into few indexed buffers with per-instance metadata vectors (`vec4(seed, horizonTan, tunnelDepth, tint)`) keeps draw overhead tiny.
3. **Self-Aware Camera Rigs (`src/camera/shots.js`, `cameraman.js`):** Each reusable camera preset declares `fits(ctx)` (eligibility) and deterministic `update(...)`, separating shot grammar from scene modeling.
4. **Deterministic Streaming/Fixed-Step Offline Capture (`src/capture/film.js`, `src/core/rng.js`):** Deterministic seeded streams (`hash32`), readiness barriers before capture (`built()`), and decoupled fixed `dt` stepping + same-record offline audio rendering.
5. **What 7G Rejects from Golden Line:** Continuous open-world chunk streaming, RTX 4060 WebGPU compute pipelines, headless Chromium WebCodecs/NVENC dependency as baseline requirements.

### 1.3 Workflow Principles Adapted from `StarKnightt/world-taste`
Inspected `SKILL.md`, `references/art-directions.md`, `references/check.md`, `references/motion.md`:
1. **Up-Front Creative Declaration Block + Tunable Dials:** Declaring time-of-day, hero shot, art direction, and expressive dials before writing code prevents aimless gradient/vector guesswork.
2. **Mandatory External Visual References (`refs/CREDITS.md`):** Judging outputs strictly against credited real-world photography/art rather than the author's own render. References stay cleanly separated from shippable production assets.
3. **One Light / One Coherence Rule + Layered Depth (`near, middle, far`):** Unified key light direction, atmospheric horizon scatter matching sky hue, avoiding pure digital `#000`/`#fff`, and enforcing foreground-midground-background scale contrast.
4. **Constrained Iterative Review (`Max 2 Rounds`):** Capture hero + multi-angle contact sheets + `0.25x` slow-motion inspectability, name the concrete differences vs references, fix the single largest flaw per round, and escalate or switch technique after 2 rounds rather than polishing a broken method.
5. **Metrics Detect Broken Renders — Humans Judge Taste:** Quantitative checks (black/blank detection, blown highlights, flat contrast, frozen motion) catch technical failures only; artistic quality remains human-owned.

---

## 2. Persistent Reusable Asset Identity Proposal (No Database / No Heavy Scene Graph)

Inspired by `golden-line`'s shared anchor tables (`consist.js`) while strictly staying lightweight within 7G's declarative manifests:

### Design: Film-Scoped `assets/reusable_catalog.json` + Shared Python Helpers
Rather than building an asset server, SQLite database, or dynamic dependency graph:
1. **Identity & Revisions:** Extend existing `asset_manifest.json` / optional per-project `catalog.json` entries with clean string IDs (`"env.observatory_workshop@r1"`, `"prop.astrolabe_brass@r1"`, `"char.astronomer@r1"`), SHA-256 content hashes, pixel `pivot`, default `z_order`, and world/screen **anchor points** (e.g., `{"lantern_mount": [0.22, 0.64], "eyeline": [0.51, 0.32]}`).
2. **Environments, Props & Materials:** Pure Python prop modules (e.g., `films/_assets/` or `films/<series>/shared_props.py` referenced declaratively in `film.json` / `shots/*.py`) expose named palette/material keys (`style_packs/cel`), depth `z_depth`, and anchor coordinates without duplicating drawing logic per shot.
3. **Reusable Camera Presets:** Lightweight dataclass presets in `renderers/python2d/camera.py` (or `camera_presets.py`) mapping named shot framings (`"establish_low_angle"`, `"workshop_dolly_in"`, `"macro_tabletop_push"`) to pure interpolation paths (`eye_start`, `eye_end`, `target`, `fov_deg`) parameterized by `ctx.scale` and timeline progress.
4. **Animation Cues & Revisions:** Named normalized time/frame cue markers inside `ShotConfig.params["cues"]` (e.g., `{"pawl_engage": 0.12, "lantern_flare": 0.45}`) synchronize prop motion, lighting swells, and future audio stingers deterministically while invalidating only shots whose referenced asset revision hash or cue changes.
5. **Custom Shots Remain First-Class:** Arbitrary Python `Shot` classes remain unrestricted.

---

## 3. Optional Future Light-3D Backend Feasibility (Ryzen 5 5500U / Arch Linux)

### Empirical Hardware & Software Probe Results (Measured)
- **GPU & Driver (`glxinfo -B`):** `AMD Radeon Graphics (radeonsi, renoir, ACO, DRM 3.64)` on Mesa `26.3.1`, **OpenGL `4.6` Core / OpenGL ES `3.2` accelerated**, `512 MB` dedicated carveout + `~7.2–8.1 GiB` unified system GTT memory. WebGL 2 is natively supported via OpenGL ES 3.x / ANGLE.
- **Installed Local Tooling:** `/usr/bin/chromium`, `/usr/bin/firefox`, `/usr/bin/node`, `/usr/bin/ffmpeg` (`ffprobe`) are already present; **Node/Playwright/Three.js packages are NOT installed inside the engine**.

### Architectural Verdict for Optional Future 3D (`renderers/web3d/` or `renderers/gl3d/`)
- **Viability on This Laptop:** Feasible for **small, bounded stylized 3D sets** (e.g., single observatory room, architectural backdrop, rigid mechanical props) at native `1080×1920` offline frame-by-frame capture—NOT open-world streaming.
- **Linux Offline Capture Path:** Headless Chromium (`--use-gl=angle --use-angle=vulkan` or EGL/Mesa `radeonsi`, fixed virtual clock `dt = 1/24` + WebGL `readPixels` / OffscreenCanvas piped to existing `core/exporter.py` FFmpeg BT.709 encoder) OR tiny headless Python `ModernGL` (`standalone=True` EGL) for simple cel-shaded geometry + baked textures.
- **Mandatory Resource Discipline:**
  - Keep all 3D dependencies strictly optional behind `core/capabilities.py` (`resolve_capability(...)`).
  - Bake ambient/sky irradiance into small textures (`<= 1024px`), limit dynamic shadow maps (`<= 1` directional cascade), instance repeated props, enforce strict geometry/texture `.dispose()` between shots, and stay under the `2.5 GiB` aggregate PSS laptop target (512 MiB GPU carveout + system RAM shared!).
