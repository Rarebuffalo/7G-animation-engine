# V0.2.3 Character Animation Benchmark Plan (3–5s *Astronomer Discovery*)

> **Status:** Planning blueprint ONLY — implementation deferred until after Shot 2 hybrid artwork review. Follows Toon Boom Harmony cut-out hierarchy principles, ChetasLua/animated-short staging, and `workflows/7g-taste/`.

---

## 1. Narrative Beat (`4.0s` / `96 frames` @ `24 fps`, `1080×1920`)
**Scene:** Inside the workshop near dawn/midnight (*Astronomer's Workshop* continuity).
- `0–36f` (`0.0–1.5s`, **Establish / Hold**): The older astronomer stands quietly on the left third, silhouetted profile studying a rolled parchment chart, coat edges shifting gently with breathing (`on threes`).
- `36–54f` (`1.5–2.25s`, **Trigger & Anticipation**): A brass click + warm amber pulse emanates from the astrolabe on the right (`cues["astrolabe_chime"] = 0.38`); the astronomer's brow raises (`head_swap: "alert"`), shoulders recoil slightly, then **head turns first** followed 3 frames later by torso/cloak twist (`on twos`, `ones` on peak snap `f46–f50`).
- `54–96f` (`2.25–4.0s`, **Approach & Curiosity Settle**): Steps a half-stride forward (`foot_plant` anchored to bench floor, weight dip -> settle), leaning carefully over the desk edge (`arm_forearm -> hand` rotating toward lantern warmth), cloak tail trailing 2–4 frames behind body motion and settling softly (`on twos -> threes`).

---

## 2. Asset Requirements (Clean Cut-Out + Expression Pack)
Prepared once via `tools/prepare_assets.py` into `asset_manifest.json` (`pivot` + `z_order` + `raw_sha256`):
1. **Master Character Reference Sheet (Gemini-generated or painted):** Approved front/three-quarter model sheet kept in `refs/` + immutable `assets/raw/`.
2. **Rigid Body Cut-Out Parts (Transparent sRGB->Linear Premult PNGs, ~7 pieces):**
   - `torso_coat`: Core trunk & collar (`pivot` at hip `[0.50, 0.88]`).
   - `head_base`: Cranium & beard silhouette (`pivot` at neck `[0.45, 0.85]`).
   - `arm_upper_L`, `arm_forearm_hand_L`: Shoulder/elbow sockets (`pivot` circular overlap joints).
   - `cloak_flap`: Back coat hem/scarf trailing layer (rotated/pivoted from shoulder `[0.65, 0.12]`; **zero heavy TPS/Delaunay mesh deformation needed** in V1).
   - `parchment_prop`: Held scroll parented to wrist anchor.
3. **Lightweight Pose & Expression Swap Sprites (`3–4` small patches, `<= 160×160` px):**
   - `face_calm`, `face_alert` (raised brow/wide eye), `face_wonder` (soft warm amber eye reflection); `hand_hold_scroll`, `hand_open_reach`.
4. **Shared Environment Reuse:** Reuses `002` Observatory workshop plate + procedural astrolabe/lantern (`observatory_props.py`).

---

## 3. Technical Design (Minimal Engine Extensions)
- **Tiny FK Hierarchy Helper (`~120` lines NumPy in `renderers/python2d/rig.py`, opt-in capability `cutout_rig_2d`):**
  - Evaluates parent -> child `2x3` affine transforms (`M_world = M_parent @ M_local`) across the 7–9 nodes.
  - Supports simple swap binding (`node.part_id = swap_selector(draw_idx)`), deterministic overlap sockets, and localized `cv2.warpAffine` directly into tight bounding ROIs for `over_premult_roi`.
- **Caching & Timing:**
  - Camera parallax push (`on ones`) operates cleanly on the background/multiplane composite **separately** from local character rig coordinates, allowing `HeldPoseCache(maxsize=4)` to hit **100% on every held `on twos` / `on threes` frame**!
  - Quantitative motion sanity test: `0.25x` contact sheet inspection (`step=1`), anchored foot/table contact height check (`delta_y <= 2px` when planted).
- **Avoided Complexity (Explicitly Excluded in V1):**
  - No 2D skeletal inverse-kinematics solver, rigid-body cloth physics, multi-triangle skinning mesh warps, or phoneme lip-sync trees.

---

## 4. Expected Resource & Laptop Budget (`1080×1920`, `workers=1`)
- Prepared cutout pack total raw disk size: `~3–6 MiB`; decoded linear `float32` atlas RAM: **`< 25 MiB`**.
- `HeldPoseCache(maxsize=4)` character ROI footprint: **`~20–35 MiB`**.
- Expected peak process-tree PSS: **`~780–980 MiB`** (well below `2,560 MiB` laptop budget); expected warm per-frame time: **`~0.75–1.05s/f`** (`~55–75%` cache hits on `twos` poses).

---

## 5. Artistic Acceptance Criteria (`workflows/7g-taste/`)
1. **Readability in 2 Seconds:** Character silhouette and glowing astrolabe read distinctly (`near`/`mid`/`far` separation, zero muddy background blending).
2. **Coherent Light Integration:** Character cloak rim & face expression pick up warm `#ffbb5c` lantern bounce from the right without pasted-on sticker edges (`project_contact_shadow` grounding torso/hand near table).
3. **Expressive Acting:** Head anticipates & leads turn by `2–4` frames (`on ones` smear/ease peak), cloak lags & settles smoothly, and idle posture subtly breathes.
4. **Gate:** Passes `0.25x` sequential inspection (`max 2` correction rounds) + studio owner visual sign-off.
