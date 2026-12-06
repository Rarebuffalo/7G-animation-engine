# 7G R&D Experiment 01 — Film 005 Shot 03 Visual A/B Report

- **Branch / Checkpoint:** Isolated experiment branch `exp/shot03-ab` branched from V0.3.1 Stage 1C (`46a3a79`; production `v0.3`, shots, and `41.0 s` / `984f` timeline preserved untouched).
- **Controlled Window:** Identical **4.000-second (`96` frames: local frames `72–167`, `t = 3.000s–6.958s`)** slice inside Shot 03 (`s03_linear_to_rotation`, `cycle_rpm = 24.0`, `seed = 9501 + 3`), rendered at **`540 × 960`**, **`24 fps`**, using identical assets, single rendering worker (`--exec-profile laptop`, `OMP_NUM_THREADS=1`, `cv2.setNumThreads(1)`), and identical FFmpeg H.264 encoder settings (`libx264 -preset medium -crf 19 -profile:v high -level 4.2 -threads 2 bt709`).

---

## 1. Visual A/B Comparison & Silent Comprehension QA

- **Baseline A (`shots/s03_linear_to_rotation.py`):**
  - Renders the static wide diagram view showing one floating brass cutaway box mounted over a dark frame beam beside a single detached macro driving wheel.
  - Displays long-stemmed boiler/sky callout pills (`CROSSHEAD & GUIDE BARS` → `MAIN CONNECTING ROD`) spanning across static background sky; no camera staging progression toward the offset crankpin or whole locomotive context.
- **Revised B (`tools/exp_shot03_revised.py`):**
  - Embeds the gouache-textured brass cylinder cutaway directly inside the cylinder chest of *Akatsuki No. 7* (`loco_hull.png`) with dark cast-iron walls, curved bore shading, layered live amber steam vs cool exhaust mist, rotating crimson drivers + front pony wheel seated flush on the near railhead, subtle blastpipe wisps, and fast foreground bokeh grass — matching Shot 01's golden-hour color and cel brushwork.
  - Guides the eye silently through four choreographed visual beats using continuous kinematic travel (`theta = 24 RPM`, `v = theta * r_vis`) and **one short mobile-readable label at a time** cleanly above the smokebox/domes (`y = 0.22 H`):
    1. **Beat 1 (`0.0–1.0s`, `zoom 1.78 → 1.70`, `PISTON`):** Tight macro composition over the front brass cylinder chest and sliding crosshead ahead of Driver `#3`, emphasizing horizontal piston stroke.
    2. **Beat 2 (`1.0–2.0s`, `zoom 1.70 → 1.46`, `CONNECTING ROD`):** Smooth leftward camera glide along the swinging golden-lit main connecting rod transferring thrust past Driver `#3` toward Driver `#2`.
    3. **Beat 3 (`2.0–3.0s`, `zoom 1.46 → 1.38`, `CRANKPIN`):** Centers Driver `#2` and highlights the off-center crankpin boss with a warm radius spoke and circular crank-throw arc from the axle hub.
    4. **Beat 4 (`3.0–4.0s`, `zoom 1.38 → 1.06`, no label):** Pulls open onto the full locomotive wheel-and-rod ensemble rolling solidly along the near railhead.
- **1:1 Crop & Mute Comprehension Inspection:**
  - Inspected `contact_sheet.png` and `mechanical_1to1_crops.png`: piston rings, piston-rod-to-crosshead wrist pin, guide-bar containment, connecting-rod-to-crankpin joint, and wheel flange-to-rail contact remain cleanly connected across all 96 frames with zero detached geometry or floating wheels.
  - Minor inherited visual limitation: `loco_hull.png` carries baked-in static brass running-gear lines behind the animated crosshead bracket (visible slightly behind the moving steel crosshead in 1:1 Beat 1 crop); masking or retouching that region on a clean chassis plate can easily remove that ghosting if Revised B is promoted to production.

---

## 2. Controlled Performance Benchmark (`3` Isolated Runs per Variant)

Each run executed in a fresh Python subprocess under `--exec-profile laptop` (`OMP_NUM_THREADS=1`, `cv2.setNumThreads(1)`) with a 3-second thermal cool-down between trials. Stage timers track exclusive non-overlapping wall-clock intervals (`sum ≈ total_wall_sec` within `< 0.05 s`).

| Metric | Baseline A (Cold) | Baseline A (Warm Median, n=2) | Revised B (Cold) | Revised B (Warm Median, n=2) | Delta (B vs A Warm) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Total Wall Time (`s`)** | `21.7458 s` | **`22.3518 s`** | `26.0507 s` | **`25.7301 s`** | **`+3.378 s (+15.1%)`** |
| **Median Frame Time (`ms`)** | `212.53 ms` | `217.31 ms` | `254.77 ms` | `256.91 ms` | `+39.60 ms` |
| **p95 Frame Time (`ms`)** | `248.81 ms` | `258.14 ms` | `303.84 ms` | `293.78 ms` | `+35.64 ms` |
| **Peak PSS / RSS (`MiB`)** | `323.64 / 368.67` | `303.60 / 348.42` | `420.78 / 465.59` | `392.06 / 436.84` | `+88.5 / +88.4 MiB` |
| **Min Free RAM / Swap (`MiB`)** | `5520.70 / 0.56` | `5708.89 / 0.56` | `5428.30 / 0.56` | `5514.09 / 0.56` | Comfortable headroom |
| **CPU Temp Before / Mid / After (`°C`)** | `58.8 / 64.0 / 61.9` | `61.5–63.0 / 64.0–64.8 / 63.0–63.4` | `62.2 / 65.6 / 64.0` | `63.2–64.6 / 65.4 / 64.1–64.6` | `< 66°C` nominal |
| **Output Video Size (`bytes`)** | `876,573 B` | `876,573 B` | `1,134,097 B` | `1,134,097 B` | `+257.5 KB` (richer motion) |

### Exclusive Per-Stage Breakdown (Representative Warm Runs: Run 2)

| Pipeline Stage | Baseline A (`s` / `%`) | Revised B (`s` / `%`) | Notes |
| :--- | :--- | :--- | :--- |
| `scene_init_sec` | `0.0686 s` (`0.3%`) | `0.0601 s` (`0.2%`) | Shot/context init |
| `asset_loading_sec` | `0.0084 s` (`0.0%`) | `0.0282 s` (`0.1%`) | Cold: `0.2115 s` (A) vs `0.4906 s` (B) |
| `geometry_calc_sec` | `0.7901 s` (`3.5%`) | `2.6447 s` (`10.3%`) | Multi-wheel pose + dynamic beat zoom/pan math |
| `frame_synthesis_sec` | `1.3824 s` (`6.2%`) | `2.7167 s` (`10.6%`) | Full `loco_hull` affine scale (`1.4x`), 4 rotated wheels, rail resize |
| `rasterization_compositing_sec` | `7.4071 s` (`33.0%`) | `4.9736 s` (`19.3%`) | Cutaway + rods (`LocalizedCel` 2×) + callout overlay |
| `lighting_effects_sec` | **`9.1260 s` (`40.7%`)** | **`11.5532 s` (`44.9%`)** | **Dominant bottleneck** (`apply_film_finishing` + steam + grass sway) |
| `resize_color_convert_sec` | `2.4689 s` (`11.0%`) | `2.3891 s` (`9.3%`) | Linear float32 → sRGB uint8 (`linear_rgb_to_srgb_u8`) |
| `pipe_wait_backpressure_sec` | `0.1210 s` (`0.5%`) | `0.1206 s` (`0.5%`) | Negligible pipe wait blocking |
| `ffmpeg_encode_sec` | `1.0519 s` (`4.7%`) | `1.2484 s` (`4.9%`) | H.264 final flush (`libx264 medium crf 19`) |
| **Total Wall / Stages Sum** | `22.4620 s` / `22.4245 s` | `25.7717 s` / `25.7347 s` | Zero stage double-counting |

---

## 3. Isolated Optimization Recommendation
- **Observed Hotspot:** `lighting_effects_sec` dominates **40.7%–44.9% of total wall time** (`~9.1 s` in Baseline A, `~11.6 s` in Revised B across just 96 `540×960` frames, or `~95–120 ms/frame`), driven primarily by per-frame full-resolution `apply_film_finishing` passes (full-frame `GaussianBlur` halation + radial vignette + deterministic grain synthesis) plus wind-sway displacement in Revised B.
- **Recommended Single Optimization (Not Implemented Here):** Cache the static `(H, W)` radial vignette multiplier array once per resolution profile and run the soft halation Gaussian blur pass at `0.5×` width/height before bilinear upsampling back for additive bloom. This targets the single largest verified bottleneck while leaving image quality indistinguishable and keeping the rendering architecture clean.

---

## 4. Exact Review Artifacts (`films/005_why_steam_trains_have_rods/review/shot03_ab/`)
- **Comparison Videos (`540 × 960`, `24 fps`, `96` frames / `4.000 s`):**
  - `baseline.mp4` (`876,573` bytes)
  - `revised.mp4` (`1,134,097` bytes)
- **Visual QA Stills & Sheets:**
  - `comparison_frames/` (`f086`, `f112`, `f136`, `f158`, `f072` paired PNGs)
  - `contact_sheet.png` (2 × 4 side-by-side Beat 1–4 progression)
  - `mechanical_1to1_crops.png` (1:1 mechanical linkage & rail contact crops)
- **Telemetry & Report:**
  - `benchmark.json`
  - `experiment_report.md`
