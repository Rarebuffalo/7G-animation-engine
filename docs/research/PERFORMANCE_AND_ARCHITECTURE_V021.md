# 7G Animation Engine — V0.2.1 Performance, Architecture & Delivery Research

**Hardware Baseline:** AMD Ryzen 5 5500U (`6` cores / `12` threads, `70%` scaling), `14 GiB` RAM (`~5.3 GiB` available), Arch Linux, Python `3.14.3`, FFmpeg `n9.1`.
**Workloads Profiled:** `001_midnight_astrolabe` (`s01`) + all 4 shots of `002_forgotten_observatory` (`s01`–`s04`) at full `1080 × 1920` production profile (`scale=1.0`, `workers=1`), plus `24`-frame `1080×1920` `zscale` + `libx264` (`CRF 16`, `preset=slow`) pipe encode benchmark.

Raw telemetry resides in [v021_profile_results.json](../benchmarks/v021_profile_results.json) and [delivery_profile_comparison.json](../benchmarks/delivery_profile_comparison.json).

---

## 1. Measured Per-Frame Production Profile (`1080 × 1920`)

| Film / Shot | Frame | Cold `setup()` | Cold `frame()` | Warm `setup()` (`n=3` mean) | Warm `frame()` (`n=3` mean) | Peak PSS (Warm) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `001` / `s01_observatory_astrolabe` | `f=60` | `2.58 s` | `1.46 s` | `0.06 s` | `1.47 s` | `821.2 MiB` |
| `002` / `s01_exterior_observatory` | `f=36` | `2.99 s` | `0.58 s` | `0.08 s` | `0.52 s` | `826.7 MiB` |
| `002` / `s02_interior_reveal` | `f=36` | `2.14 s` | `1.69 s` | `0.06 s` | `1.74 s` | `850.5 MiB` |
| `002` / `s03_mechanical_awakening` | `f=48` | `0.82 s` | `1.32 s` | `0.01 s` | `1.28 s` | `776.2 MiB` |
| `002` / `s04_the_discovery` | `f=82` | `1.83 s` | `1.39 s` | `0.04 s` | `1.41 s` | `802.0 MiB` |

- **Plate Caching Efficacy:** `PlateCache` already cuts cold `setup()` synthesis (`0.82–2.99 s`, dominated by `paint_weathered_stone` `494–805 ms` and `paint_night_clouds` `394–598 ms`) by **35×–80×** down to `0.01–0.08 s` on warm frames.
- **FFmpeg Production Encoding (`24f`, `1080×1920`, `zscale` sRGB→BT.709 + `x264 CRF 16 slow`):** `1.62 s` total (`67.6 ms/frame`), `973.8 MiB` combined parent+FFmpeg PSS. Per-frame CPU rendering (`520–1740 ms/frame`) is **8×–25× heavier** than FFmpeg encoding (`67.6 ms/frame`).
- **Python vs Native Split (`cProfile` warm):** Time is dominated by **array-wide Python/NumPy elementwise passes** allocating full `1080×1920` `float32` buffers (`apply_film_finishing` `220–301 ms`, `over_premult` `85–161 ms`, `srgb_to_linear` `63–198 ms`, `linear_to_srgb` `61–64 ms`, `np.ndarray.astype` `25–104 ms`, `_clip` `32–65 ms`), while actual native C rasterizers/blurs (`cv2.GaussianBlur` `26–64 ms`, `cv2.resize` `18 ms`, PyCairo fill/stroke primitives `~120–155 ms`) are already reasonably lean.

---

## 2. Five Largest Measured Bottlenecks
1. **`apply_film_finishing` (`lighting.py`) — `305–339 ms/frame` (`20%–58%` of warm frame):** Evaluates exact transcendental `np.power(..., 1/2.2)` and `np.power(..., 2.2)` across all `6.22M` float32 channels twice every frame alongside full-frame `rng.normal()`, `_lum()`, `tanh()`, and `clip()` allocations (~10–12 `24 MiB` full-res temporaries per frame).
2. **`to_roi_linear_premult` + `srgb_to_linear` (`ink.py` / `color.py`) — `114–318 ms/frame` in `s03`/`s04`:** Shots drawing multiple or full-screen `LocalizedCel(0, 0, 1080, 1920, supersample=2)` allocate `2160×3840×4` Cairo surfaces (`33.1 MB`) and run `float32 pow()` sRGB→linear conversion across **empty transparent background pixels** instead of tight dynamic ROIs and a 256-entry uint8 LUT.
3. **`Camera3D.warp_plane` (`camera.py`) — `232–240 ms/frame` (`001`, `s02`, `s04`):** Rebuilds full `1080×1920` `np.mgrid` + inverse homography maps + `exp()` fog + full-frame `cv2.remap` per frame, including above-horizon rows whose planar alpha is `0.0`.
4. **Full-Frame Compositing & Shadow/Light Masks (`over_premult`, `project_contact_shadow`, `add_volumetric_shaft`, `apply_directional_and_ambient`) — `260–430 ms/frame`:** `over_premult` allocates new `1080×1920×3` float32 arrays `3–6×` per frame (`98–178 ms`), while `project_contact_shadow` warps and Gaussian-blurs entire `1920×1080` canvases for props covering `< 20%` of screen area (`157–192 ms` in `001`/`s02`).
5. **Cold Procedural Surface Painting & Compression I/O (`paint_weathered_stone` `494–805 ms`, `paint_night_clouds` `394–598 ms`, `.npz` cache load `37–82 ms`):** Only triggers once per plate (`cold` setup), though loading `float32` `sky_clouds` (`31.2 MB`) + 4 other plates adds `~40–80 ms` per cold process start and `~800 MiB` working set.

---

## 3. Research Findings & Optimization Assessment

| Source / System | Relevant Pattern | Assessment for 7G Engine | Primary Source Reference |
| :--- | :--- | :--- | :--- |
| **NumPy (`ufunc.out`)** | Pre-allocated destination buffers (`out=` / in-place `np.multiply`, `np.add`) eliminating temporary `24 MiB` arrays and GC churn. | **High Priority.** Eliminates multiple full-res allocations inside `over_premult`, `apply_film_finishing`, `linear_to_srgb`. | `numpy.org` — Universal Functions (`ufunc`) `out` parameter docs |
| **OpenCV (`remap`, `convertMaps`, ROI)** | Sub-matrix ROI processing + fixed-point `CV_16SC2` LUT maps (`cv2.convertMaps`) or `cv2.warpPerspective` on cropped horizon slice instead of Python meshgrids. | **High Priority.** Cuts `Camera3D.warp_plane` and `project_contact_shadow` / `add_surface_rim_highlight` memory & CPU by processing only nonzero bounding boxes. | `opencv.org` — `cv::remap`, `cv::convertMaps`, ROI & T-API best practices |
| **libvips** | Demand-driven partial images & tiny L1/L2 tile evaluation keeping peak RSS flat instead of materializing whole-frame pipelines. | **Conceptual Guide (no `libvips` dep yet).** Adopting ROI bounding-box slicing in `LocalizedCel`, `project_contact_shadow`, and horizon cropping captures ~70% of the benefit cleanly in NumPy/OpenCV. | `https://www.libvips.org/API/8.17/index.html`, `https://www.libvips.org/` |
| **PixiJS v8 (`RenderGroup`, `GCSystem`)** | Caching static container instruction/texture groups (`cacheAsTexture`) + time/budget-based texture eviction (`gcMaxUnusedTime`). | **Medium-High Priority.** Directly informs caching static workbench lighting (`apply_directional_and_ambient` baked into plate or cached static subgroup) and memory-budgeted plate caches for future multi-shot worker pools. | `pixijs.com` — RenderGroup, `cacheAsTexture`, and `GCSystem` |
| **Cairo (`cairo_recording_surface_create`)** | Record high-level vector commands once, replay onto cropped tiles/extents without rebuilding PyCairo path tessellation. | **Low-Medium Priority.** Useful later for heavy background vector architectural overlays across zoom scales; today vector draw (`stroke_tapered` + `fill` = `~120–155 ms`) is secondary to pixel post-processing. | `cairographics.org` — `cairo_recording_surface_create` manual |
| **Pixar OpenUSD (`OpenMasked`, Payloads)** | Stage Population Masks & unloaded Payloads skip traversing or loading assets outside the active shot/camera scope. | **Architectural Pattern (High Value).** Maps directly to per-shot declarative `asset_manifest.json` + lazy backend capability loading so manga/hybrid/3D shots never load unused renderers. | `openusd.org` — `UsdStagePopulationMask` & Payloads |
| **Blender (`Depsgraph`)** | Separating original immutable data blocks from context-evaluated DAG instances + granular dirty tagging (`evaluated_depsgraph_get`). | **Architectural Pattern.** Supports splitting raw untouched assets vs prepared derivatives (`asset_manifest.json`) and held pose caching (`on twos` frames reusing cached mechanical ROI!). | `https://docs.blender.org/api/current/bpy.types.Depsgraph.html` |
| **Bazel / Ninja (Action Cache & DAG)** | Content-addressed action keys hashing inputs + command signatures (`Skyframe`) + strict skipping when unchanged. | **Already Partially Present (`core/cache.py`).** Extending our existing `ShotConfig.assets` + plate cache keys cleanly beats building a heavy custom scheduler. | `https://bazel.cloud/concepts/glossary`, `https://bazel.cloud/concepts/dependencies`, `https://bazel.cloud/remote/caching` |
| **Skia CPU (`SkSurface::Raster`)** | Dedicated C++ scanline rasterizer + coverage masks with "gamma hack" transfer handling. | **Defer.** Swapping PyCairo to Skia would only save part of `~120–155 ms` vector time while adding heavy native build/wheel complexity; fix Python LUTs & ROIs first. | `https://skia.googlesource.com/skia/+/master/docs/architecture/CPU.md`, `https://skia.org/docs/dev/design/raster_tragedy/` |
| **Three.js (`InstancedMesh`)** | Batching repeated instances & per-instance CPU bounding-box frustum culling / `.count` truncation. | **Future 3D/Particle Reference.** Applicable to large deterministic particle fields or future V0.3 procedural 3D shots. | `threejs.org` — `THREE.InstancedMesh` documentation |

### Prioritized Optimization Roadmap (Without Rewriting Engine)
1. **Tier 1 (Zero visual impact, ~2×–3× speedup):**
   - `256`-entry uint8→linear `float32` LUT inside `cairo_argb32_to_linear_premult_rgba` + tight bbox ROIs in `s03`/`s04` (`~150–250 ms` saved in `s03`).
   - Fast perceptual LUT / fused NumPy `out=` pass + precomputed vignette map in `apply_film_finishing` (`~200–250 ms` saved across *all* shots).
   - Tight bounding-box ROI slicing in `project_contact_shadow` & `over_premult(..., roi=...)` + Horizon-row `y >= y_min` slice via `cv2.warpPerspective` in `Camera3D.warp_plane` (`~250–350 ms` saved in `001`/`s02`/`s04`).
   - Held-pose mechanical cel caching (`quantize_exposure(..., 2)`): cache the 2× mechanical `LocalizedCel` output across `(even, odd)` `on twos` frame pairs in `s03`/`s04` when camera scale matches (`~50%` fewer gear tessellations!).

---

## 4. Long-Term Lightweight Execution Architecture
The current independent shot architecture scales cleanly without a monolithic universal scene graph or generic DAG scheduler:
- **Keep `core/` slim & renderer-blind:** Retain deterministic `RenderContext`, SHA-256 `PlateCache`/`ShotCache`, and FFmpeg BT.709 export.
- **Lazy Capability Registration:** Keep optional importers (`assets.py`, future `manga`, `3d`, `vfx`) dynamically imported by shots that declare them in `film.json` (`capabilities: ["cel", "hybrid_assets"]`), ensuring idle workflows cost `0 MiB` RAM.
- **Asset Manifest + Raw/Prepared Split:** Use `asset_manifest.json` (schema defined in `films/002_forgotten_observatory/docs/asset_manifest.schema.json`) so prepared crops/mattes are validated once, cached deterministically, and hashed by `ShotConfig.assets`.
- **Multi-Film Package Isolation Review:** Tested bidirectional switching (`000` → `002` → `001` → `002` → `000`) cleanly after fixing both stale `"shots"` module eviction AND stale injected `sys.path` film-root cleanup in `core/exporter.py:instantiate_shot` (noting that Python's `importlib` allows a regular `shots/__init__.py` package anywhere on `sys.path` to shadow a namespace `shots/` directory even if earlier in `sys.path`).
  - *Shortcoming of current approach:* Generic top-level `"shots"` package names require managing `sys.modules` + `sys.path` roots when switching films in-process.
  - *Recommended clean future improvement (V0.3):* Load film modules under unique namespace keys `films.<film_id>.shots.<shot>` (or `importlib.util.spec_from_file_location`), avoiding `sys.path` mutation and module collisions permanently.

---

## 5. Video Delivery Profile Evaluation (Identical Source: `001_midnight_astrolabe_production.mp4`, `1080×1920`, `5.0s`, `120f`)

YouTube official 1080p SDR upload guidelines (`google.com` YouTube Help) specify **H.264 High Profile, Progressive 4:2:0, CABAC, 2 B-frames, Closed GOP (half frame rate), MP4 `+faststart`, ~8 Mbps target bitrate** for 24/25/30 fps SDR.

| Profile | CRF / Cap | Size (`MiB`) | Avg Bitrate (`kbps`) | Encode (`s`) | SSIM vs Master | PSNR (`dB`) | Visual Assessment (`1:1` Dark Stone & Brass Linework Crops) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`master_crf16`** | `16` / uncapped (`slow`) | `30.71` (`32.20 MB`) | `51,526` | — | `1.00000` | `∞` | Reference fidelity; preserves fine silver-halide grain and dark gouache texture verbatim (~`90+ MiB` for 15s). |
| **`crf18_yt8m`** | `18` / `10M` (`slower`) | `6.49` | `10,886` | `33.12 s` | `0.94195` | `32.28` | **Recommended Publishing Profile:** Matches YouTube ~8–10 Mbps SDR headroom (`4.7×` smaller); preserves crisp ink lines and subtle dark stone grain without blocking. |
| **`crf20_hq`** | `20` / `8M` (`slower`) | `4.13` | `6,928` | `29.24 s` | `0.94308` | `32.29` | Good compact publishing candidate (`7.4×` smaller); very mild softening of deep-shadow silver-halide grain, clean sky gradient & brass edges. |
| **`crf23_4m5`** | `23` / `4.5M` (`slower`) | `1.45` | `2,431` | `18.55 s` | `0.94348` | `32.25` | **Lightweight Mobile/Review Share Only:** `21×` smaller, but dark mortar stone brush & subtle grain smooth visibly into flat waxy zones. |

*(Note: Nearly constant SSIM ~0.942 / PSNR ~32.28 dB across `CRF 18–23` reflects temporal random film grain re-quantization against uncompressed-like `CRF 16` noise; visual `1:1` inspection confirms `CRF 18–20` retains vastly superior dark shadow brushwork over `CRF 23`.)*

**Recommendation:** Keep **`production` Master (`CRF 16`, `slow`)** untouched; adopt **`CRF 18` (`maxrate=10M`, `slower`)** as the **YouTube/Publishing delivery** preset and keep **`CRF 23` (`maxrate=4.5M`)** strictly for quick lightweight preview/messaging sharing.
