# 7G Animation Engine — Agent Workflow & Capability Index

Read this concise index first to locate only the specifications needed for the current task (avoid loading unrelated film scripts or historical logs).

---

## 1. Shared Engine Capabilities (`core/capabilities.py`)
| Capability ID | Module | Purpose |
| --- | --- | --- |
| `procedural_2d` | `renderers.python2d.backend` | PyCairo supersampled inked cels, NumPy painters (`paint.py`), `mech.py`, `lighting.py`, `timing.py` |
| `perspective_plane_3d` | `renderers.python2d.camera` | Horizon/near-plane clipped `Camera3D.warp_plane` + Voronoi spatial relief |
| `held_pose_cache` | `renderers.python2d.pose_cache` | Bounded LRU `HeldPoseCache(maxsize=2)` keyed by pose + scale + draw index |
| `hybrid_assets` | `renderers.python2d.asset_prep` | Immutable raw -> prepared sRGB normalization (ICC `ImageCms`, alpha checks, HSV/arch cutout, edge decontam, overscan, `asset_manifest.json`) |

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

## 4. Hardware Constraints & Laptop Execution Profile (`core/execution.py`)
- **Host:** `AMD Ryzen 5 5500U` (`6C/12T`), `~14 GiB` RAM (`~5 GiB` typically free), `AMD Radeon Renoir` (`512 MiB` VRAM carveout), Arch Linux.
- **Default Execution Profile:** `--exec-profile laptop` (`workers=1`, `memory_target_mb=2560 MiB` advisory, cooperative `nice=5`, `SIGINT/SIGTERM` safe cancellation, atomic shot resumption, `cv2.setNumThreads(1)`). Never degrade quality/FPS/resolution to chase speed.
- **Current Production Limits:** Hybrid Shot 2 awaits user-supplied Gemini plates ([Shot 2 Instructions](../films/002_forgotten_observatory/HYBRID_ASSET_INSTRUCTIONS.md)); cut-out character rigs & optional light-3D backends are planned ([V0.2.3 Research](../docs/research/GOLDEN_LINE_AND_WORLD_TASTE_V023.md)), not yet built.
