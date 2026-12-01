# Creative Brief & Storyboard — `005_why_steam_trains_have_rods`

- **Series / Film ID:** `7G Chronicle` / `005_why_steam_trains_have_rods`
- **Title:** *Why Do Steam Trains Have Those Moving Metal Rods?*
- **Format:** `1080 × 1920` (9:16 vertical Short) production / `540 × 960` preview, canonical `24 fps`, `36.0 seconds` (`864` frames across 5 shots)
- **Localization Architecture:** Clean caption-free visual master (`*_visual_master.mp4`) supporting pluggable narration WAV import (`narration_en.wav`, future `narration_hi.wav`), automatic SFX ducking, UTF-8 `.srt` subtitles, and optional burned-in mobile-safe Unicode captions.
- **Locomotive Disclaimer:** Visual demonstrations feature 7th Gear Studio's fictional *"Akatsuki No. 7"* (2-6-0 Mogul) to illustrate universal real-world double-acting steam locomotive linkage mechanics—not a specific historical prototype.

---

## 1. Final Researched Narration Script (`92` words, `36.0s`)

| Shot | Time (`s`) | Frames | Narration Line | Mechanical Focus |
| :--- | :--- | :--- | :--- | :--- |
| **`s01_the_hook`** | `0.0–3.2s` | `0–77` (`77f`) | *"Ever wondered why steam trains carry all those moving metal rods?"* | Immediate visual hook: macro moving crimson drivers & steel rods slicing along golden-lit steel rail (`WHY ALL THE METAL RODS?` mobile hook overlay). |
| **`s02_hidden_steam_force`** | `3.2–10.5s` | `77–252` (`175f`) | *"Inside that brass front cylinder, high-pressure steam pushes a piston back and forth in a straight line—yet wheels must spin."* | Double-acting cylinder cutaway: 90°-led **D-slide valve** uncovers alternating **admission ports** (`#ffbf5e` amber live steam) and central **exhaust cavity** (`#9db3d9` venting up blastpipe), reciprocating piston & rod horizontally. |
| **`s03_linear_to_rotation`** | `10.5–19.5s` | `252–468` (`216f`) | *"A sliding crosshead keeps the piston rod straight along guide bars, while the main connecting rod drives an offset crankpin—turning straight thrust into rotation."* | Isolates **piston rod**, sliding **crosshead** constrained between top/bottom **guide bars**, **main connecting rod**, and offset **crankpin** driving the main wheel cleanly without bending the cylinder seal. |
| **`s04_coupling_traction`** | `19.5–28.0s` | `468–672` (`204f`) | *"One driven axle can slip on smooth steel rails. So horizontal coupling rods lock every driving wheel together, multiplying traction across the track."* | Contrasts brief single-axle slip risk on smooth steel rails against highlighted **coupling rods (side rods)** synchronizing all 3 coupled driving wheel pairs in lockstep along `GroundPath2D`. |
| **`s05_golden_valley_payoff`** | `28.0–36.0s` | `672–864` (`192f`) | *"And that's how simple straight-line steam pressure powers an entire locomotive across the golden countryside."* | Sweeping golden-hour viaduct wide shot: coupled *Akatsuki No. 7* + vintage green coach grounded cleanly on near steel railhead (`y_near`), billowing cel steam, wind-bent wildflower grass, and passing whistle. |

---

## 2. Reused Assets & Minimum New Generation Budget (`3` Calls)
- **Reused from Film 004 (`004_the_passing_train`):** `bg_wide_valley`, `fg_wide_hillside`, `track_sky`, `track_far_hills`, `track_railbed`, `cloud_left`, `cloud_right`, `fg_meadow_grass`, `loco_hull`, `loco_wheel_drive`, `loco_wheel_pony`, `coach_carriage`, `_train_rig` anchor logic, `env_motion`, `spatial`, `mech`, and railway audio cues.
- **New `image-generator` Calls (`3` max):**
  1. `cylinder_cutaway_housing_raw` (`16:9`, `#00ff00`): Hand-painted brass & charcoal steam cylinder outer jacket/chest cutaway frame with clean hollow `#00ff00` interior windows so procedural PyCairo drives the exact D-slide valve, piston, ports, steam & exhaust colors inside.
  2. `macro_driver_wheel_raw` (`1:1`, `#00ff00`): `1024×1024` ultra-crisp crimson/steel/brass close-up driving wheel anchored to *Akatsuki No. 7* for sharp `1080p` macro shots (`s01`, `s03`).
  3. `macro_track_bg_raw` (`9:16`): High-resolution macro low-angle golden-hour gravel ballast, gleaming steel rail, and soft-bokeh valley sunset backdrop preventing blurred upscaled tracks during Shot 1 & Shot 3 close-ups.
