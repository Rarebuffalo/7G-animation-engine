# V0.2.4 Next Experiment Plan: *Astronomer Discovery* Automated Character Assets

> **Gate:** Implementation of the full character animation remains **deferred** pending studio owner approval of the Shot 2 hybrid comparison (`review/hybrid_comparison/`). Builds directly on [`CHARACTER_BENCHMARK_PLAN_V023.md`](CHARACTER_BENCHMARK_PLAN_V023.md).

---

## 1. Minimum Required Character Artwork (`image-generator` -> `assets/raw/`)
Instead of manual multi-layer painting in external software, generate **3 compact source sheets** via Antigravity's built-in `image-generator` subagent using `films/002_forgotten_observatory/assets/raw/workshop_interior_raw.png` as the style/palette reference:

1. **`char_astronomer_ref_sheet_raw.png` (`refs/` + `assets/raw/`):**
   - Three-quarter and side-profile model sheet of the older astronomer (dark indigo scholar's coat, dusty ochre scarf/cloak, silver-grey beard, muted sepia-ink outlines matching the 1990s gouache workshop plate).
2. **`char_astronomer_parts_raw.png` (flat `#00ff00` chroma-green packing):**
   - Cleanly spaced, non-overlapping rigid cut-out parts on `#00ff00` chroma green:
     - `torso_coat` (trunk + shoulders, pivot `[0.50, 0.88]`)
     - `head_base` (cranium + beard silhouette, neck pivot `[0.45, 0.85]`)
     - `arm_upper_L` & `arm_forearm_L` (circular overlap joint sockets)
     - `cloak_flap` (trailing coat hem/scarf, shoulder pivot `[0.65, 0.12]`)
     - `parchment_held` (rolled celestial scroll)
3. **`char_astronomer_swaps_raw.png` (flat `#00ff00` chroma-green packing):**
   - `3` compact facial expression patches (`<= 160x160` prepared): `face_calm`, `face_alert` (raised brow), `face_wonder` (warm amber eye catchlight).
   - `2` hand swaps: `hand_hold_scroll`, `hand_open_reach`.

---

## 2. Automated Asset Prep & Rig Integration (`tools/prepare_assets.py`)
- Add `cutout` specs in `prep_specs_character.json` using existing `matte_mode="hsv_chroma"` + `decontaminate=True` + tight polygon sub-crops (`polygons` per part) to slice the 2 packed sheets into normalized straight-RGBA cutouts and register `pivot`, `z_order`, and `raw_sha256` in `asset_manifest.json`.
- **Minimal Engine Capability (`cutout_rig_2d`, ~120 lines in `renderers/python2d/rig.py`):**
  - Pure NumPy `2x3` affine FK hierarchy (`M_world = M_parent @ M_local`) + `swap_selector(draw_idx)` + tight ROI `cv2.warpAffine` into `over_premult_roi`.
  - Reuse the existing `HeldPoseCache` (`maxsize=2` in `--exec-profile laptop`, up to `4` when opted in) keyed by `(pose_key, scale, draw_idx)` so `on twos` / `on threes` holds cache 100% of character rasterization while the Approach B multiplane camera moves `on ones`.
  - Reuse `add_tabletop_contact_shadow` / `project_contact_shadow` and `add_surface_rim_highlight` for warm `#ffa947` lantern bounce along the astronomer's coat edge.

---

## 3. Verification Criteria Before Scaling Further
- Render `4.0s` (`96f @ 24fps`) `Astronomer Discovery` benchmark at `1080x1920` under `--exec-profile laptop` (`workers=1`).
- Inspect `0.25x` (`step=1`) contact sheet across anticipation/turn (`f36-f54`) for foot/bench anchor stability (`delta_y <= 2px`) and clean socket joins.
- Confirm peak aggregate PSS stays well under `2,560 MiB` (`< 1,000 MiB` target) and CPU temperature remains thermally safe.
