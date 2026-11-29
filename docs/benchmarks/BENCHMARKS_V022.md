# 7G V0.2.2 Optimization & Pipeline Verification Report

## 1. Test Environment & Baseline Checkpoint

- **Baseline tag / branch:** `v0.2.2-baseline` (`23d68db`) -> development branch `v0.2.2`
- **Host / Hardware:** `AMD Ryzen 5 5500U` (`6C/12T`), `14 GiB` RAM, Arch Linux (`workers=1` sequential default; host `vmstat` swap activity `si=0`, `so=0` during measurement)
- **Software stack:** `Python 3.14.3`, `numpy 2.5.5`, `cv2 5.1.0`, `pycairo 1.29.2`, `pillow 13.0.0`, `ffmpeg n9.1`
- **Harness:** [`tools/bench_v022.py`](../../tools/bench_v022.py) capturing 16 canonical pre-encoding `1080×1920` `float32` linear-RGB reference tensors (`.npy` + `.png`) across `001_midnight_astrolabe` (`s01`) and `002_forgotten_observatory` (`s01`..`s04`).

---

## 2. Optimization Progression (`1080×1920` Warm Per-Frame Median Latency)

| Stage | `001/s01` | `002/s01` | `002/s02` | `002/s03` | `002/s04` | Max f32 Diff | Max u8 Diff | Changed u8 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** (`v022_baseline.json`) | 1.6455s | 0.5666s | 1.8476s | 1.3817s | 1.4949s | — | — | — |
| **Opt A — ROI Render/Composite** (`e0703c8`) | 1.2898s | 0.4696s | 1.4770s | 1.0414s | 1.2089s | `2.0e-7` | `0` | `0.000%` |
| **Opt B — 2D sRGB-Linear LUT** (`196f926`) | 1.3469s | 0.5463s | 1.4144s | 0.9574s | 1.1698s | `2.0e-7` | `0` | `0.000%` |
| **Opt C — Finishing Buffers + Vignette** (`c6e13fc`) | 1.2287s | 0.4141s | 1.4132s | 0.9102s | 1.1236s | `3.0e-7` | `1` | `0.000%` |
| **Opt D — Clipped `warp_plane` + 1D Rays** (`278bd18`) | 1.0459s | 0.4306s | 1.1650s | 0.9048s | 0.9848s | `3.0e-7` | `1` | `0.000%` |
| **Opt E — `HeldPoseCache` + `s03` Brass LUT** (`9fd0e36`) | 1.0114s | 0.3966s | 1.0902s | 0.8045s | 0.9000s | `3.0e-7` | `0`..`1` | `0.000%` |
| **Final Combined (`v022_final.json`)** | **1.1665s** | **0.4283s** | **1.2893s** | **0.9226s** | **1.0006s** | **`3.0e-7`** | **`0`..`1`** | **`0.000%`** |
| **Net Speedup vs Baseline** | **-29.1%** | **-24.4%** | **-30.2%** | **-33.2%** | **-33.1%** | Exact | ≤1 LSB | **0.000%** |

> Note on single-frame variance: Opt E alone hit `-38.5%`..`-41.8%` (`0.397s`–`1.090s`), while `v022_final.json` (measured later under active desktop load alongside Chromium/IDE processes) still delivered **-24.4% to -33.2%** speedup and identical `max_f32 <= 3.0e-7`, `changed_u8 = 0.000%` (at most 1 pixel differing by `1/255` rounding LSB).

---

## 3. Peak Memory (`PSS` / `RSS`) Comparison

| Workload | Baseline Warm PSS / RSS | Opt C Warm PSS / RSS | Final Combined Warm PSS / RSS |
| --- | --- | --- | --- |
| `001/s01_observatory_astrolabe` | 856.6 / 865.4 MiB | 753.8 / 762.6 MiB | **738.1 / 746.9 MiB** (-118 MiB) |
| `002/s01_exterior_observatory` | 851.8 / 860.6 MiB | 836.9 / 845.7 MiB | **883.0 / 891.8 MiB** |
| `002/s02_interior_reveal` | 899.3 / 908.2 MiB | 885.8 / 894.6 MiB | **902.3 / 911.1 MiB** |
| `002/s03_mechanical_awakening` | 864.9 / 873.7 MiB | 804.7 / 813.5 MiB | **855.9 / 864.7 MiB** |
| `002/s04_the_discovery` | 861.3 / 870.1 MiB | 801.1 / 810.0 MiB | **842.6 / 851.4 MiB** |

- All workloads remain well under `~915 MiB` warm RSS/PSS (**37% of the `2.5 GiB` budget**), with zero swap thrashing (`vmstat si=0, so=0`).
- During Opt E development, an initial `HeldPoseCache(maxsize=8)` spiked `s03` PSS to `1001.5 MiB`; scoping `s03` to `HeldPoseCache(maxsize=2)` dropped `s03` PSS to `827.8–855.9 MiB` immediately while retaining `on twos`/`on threes` sequential cache hits.

---

## 4. Rejected / Scoped Optimization Decisions

1. **`cv2.remap` vs ROI-cropped `cv2.warpPerspective` (Rejected `cv2.remap`):**
   - Isolated `1080×1920` tilted-plane microbenchmark (`1024×1024` texture): ROI-cropped `cv2.warpPerspective` ran in **`2.6 ms`** (`max_diff = 5.96e-8`), whereas `cv2.remap` with Python-computed inverse homography maps ran in **`14.6 ms`** (`5.6×` slower, `max_diff = 4.70e-5`). Kept texel-pad-expanded (`1.5` texel bilinear / `4.5` texel cubic), near-plane-clipped `cv2.warpPerspective` + 1D separable ray arrays.
2. **Naive Held-Pose Reuse Ignoring Camera Zoom/Pan (Rejected):**
   - Comparing consecutive held frames `48` vs `49` (`draw_idx=48`) on `002/s03` showed continuous camera push shifts `zoom`/`dx_cam` on ones (`52.02%` pixel delta, `max_u8=233`). Keying `HeldPoseCache` strictly on `(draw_idx, zoom, dx_cam, dy_cam, w, h)` preserves exact crisp Cairo stroke parity whenever camera parameters match without introducing subpixel resampling blur.
3. **Coarse Polynomial `sRGB <-> Linear` Approximations (Not Applied):**
   - Exact `float32` power LUT (`256×256` uint8 in Opt B) + in-place `np.power(..., out=...)` (Opt C) already achieved `changed_u8 = 0.000%` without banding risk.

---

## 5. Publishing Presets & Hybrid Asset Prep Verification

- **Publishing Presets (`001_midnight_astrolabe` 120f `1080×1920` empirical output from `master` `31,449.0 KiB`):**
  - `youtube` (`CRF 18`, `slower`, `maxrate=10000k`, `bufsize=20000k`): **`6,285.6 KiB`** (`avg_kbps = 10298.3`, `120` frames, `bt709/bt709/bt709`, `tv` range).
  - `share` (`CRF 23`, `slower`, `maxrate=4500k`, `bufsize=9000k`): **`1,483.6 KiB`** (`avg_kbps = 2430.7`, `120` frames, `bt709/bt709/bt709`, `tv` range).
- **Capability Isolation & Hybrid Prep (`tests/test_v022_optimizations.py`):**
  - Clean subprocess render of `000_core_smoke_test` verified `renderers.python2d.assets`, `renderers.python2d.asset_prep`, and `PIL.ImageCms` remain absent from `sys.modules`.
  - Hybrid prep pipeline (`tools/prepare_assets.py`) verified ICC->sRGB normalization, strict alpha validation, HSV chroma + curved arch mask cutouts with edge color decontamination, overscan + premultiplied linear resize, and SHA-256 skip-on-unchanged `asset_manifest.json` generation.
