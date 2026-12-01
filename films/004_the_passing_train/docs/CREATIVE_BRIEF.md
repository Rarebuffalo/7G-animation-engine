# Creative Brief & Storyboard — `004_the_passing_train`

- **Film ID:** `004_the_passing_train`
- **Title:** *The Passing Train*
- **Format:** `1080 × 1920` (vertical 9:16) production / `540 × 960` preview, canonical `24 fps`, `6.0 seconds` (`144` frames across 2 shots × `72` frames)
- **Primary Style:** 1990s Japanese theatrical cel-anime gouache environment painting + finely inked mechanical components & multiplane motion (`workflows/7g-taste/`).

---

## 1. Visual Identity & World Rules

### Locomotive Identity — *"Akatsuki No. 7"* (2-6-0 Mogul + Coal Tender & Vintage Coach)
- **Silhouette & Proportions:** Charcoal-iron cylindrical boiler and smokebox (`#282b38`), flared brass-rimmed smokestack, front-mounted warm amber headlamp (`#ffcf6b`), central brass steam dome & whistle, oxblood-crimson cab and buffer beam (`#8c2f32`) with cream-gold lining (`#e6d09c`), open cab window glowing faintly from firebox embers, three coupled large crimson-spoked driving wheels + smaller front leading pony wheel, and four-wheel coal tender coupled to a forest-green/cream vintage timber passenger coach.
- **Persistent Travel Continuity:** Both Shot 1 and Shot 2 move strictly **left-to-right (`+X`)**, keeping boiler front facing right, light hitting upper-right faces, and wind/exhaust streaming backward (`-X`).
- **Mechanical Coherence:** Wheel angular rotation obeys `Δθ = Δx / R_wheel` (no wheel sliding against sleepers/rails). Main connecting rod, coupling rod, and piston crosshead follow exact crankpin kinematics (`x_pin = r cos θ`, `y_pin = r sin θ`) coupled to wheel angle.

### Landscape & Lighting Polarity
- **Geography:** Upper sunset sky fading from dusk cobalt (`#4a6494`) to warm apricot-peach horizon (`#f0c08a`) → far atmospheric misty mountain ridge & winding river valley (`#7a7899`) → midground stone-and-gravel railway embankment with wooden sleepers, gleaming steel rail top, and telegraph poles → near foreground sunlit wildflower/reed meadow slope.
- **Lighting Polarity:** Low late golden-hour sun from **upper-right** (`~32°` elevation, `#ffba66`), catching upper-right boiler brass, upper cloud rims, grass blade tips, and steel rail specular glints; shadows lean forward-left in cool slate-violet (`#2b3054`, never neutral `#000000`).

---

## 2. Two-Shot Storyboard (`144` Frames / `6.0 s`)

### Shot 1 — `s01_approaching_train` (`0–72f` / `0.0–3.0 s`)
- **Purpose:** Prove living environment life under a **locked stationary camera** (`camera motion = 0`).
- **Depth Tiers (Back → Front):**
  1. **Far Sky & Clouds:** Golden-hour sky backdrop with slow-drifting sunlit cumulus clouds moving gently rightward (`+X`).
  2. **Far Valley & Hills:** Soft atmospheric rural foothills and river valley.
  3. **Midground Embankment & Rails:** Horizontal stone viaduct/ballast track running cleanly left-to-right across lower-mid third (`y ≈ 0.65 H`), with telegraph posts anchoring midground scale.
  4. **Hero Subject (`Akatsuki No. 7` + Coach):** Enters from left edge (`f0..f16`, preceded by glowing amber headlamp pool & rising steam plume), crosses midground embankment smoothly (`f36` hero passage centered over bridge/culvert with trailing passenger coach entering left), and carries continuously past center-right through `f71`. Casts dark cool-violet rail contact shadow underneath wheels and boiler.
  5. **Drifting Exhaust Plume:** Multi-lobe painterly steam puffs emit deterministically from smokestack and drift up-left (`-X, -Y`) while expanding and dispersing in the evening breeze.
  6. **Near Foreground Wind Meadow:** Bottom 22% sunlit wildflower grass bank rooted cleanly along bottom edge ripples in travelling rightward wind gusts via localized ROI wind-wave deformation without distorting midground rails or hills.

### Shot 2 — `s02_travelling_alongside` (`72–144f` / `3.0–6.0 s`)
- **Purpose:** Track closely beside *"Akatsuki No. 7"* facing right (`+X`), spotlighting coherent wheel rotation, reciprocating connecting/coupling rods, multiplane countryside parallax, and billowing exhaust.
- **Depth Tiers & Parallax Ratios (relative to track speed `V = 1.0x`):**
  1. **Far Sky & Drifting Clouds (`0.08x`):** Distant sunlit dusk sky and slow-moving painted clouds (seamless wrap).
  2. **Far Hills & Cypress Ridge (`0.26x`):** Warm misty rural ridges scrolling smoothly `-X` with seamless horizontal wrap (zero hard seam or exposed border).
  3. **Midground Meadow, Embankment & Passing Telegraph Posts (`0.65x`):** Countryside embankment + passing wooden telegraph poles and catenary/wire silhouettes creating crisp rhythm and depth.
  4. **Track Bed, Wooden Sleepers & Steel Rail (`1.00x`):** High-speed scrolling ballast & sleeper rhythm synced identically (`dx_px`) to the locomotive driving wheel circumferential travel (`ω * R * dt`).
  5. **Hero Locomotive Side Rig (`Akatsuki No. 7`, center-right lead framing):** Independently rotating spoked driving wheels (`3`) + pony wheel (`1`) + tender wheels (`2`) + articulated steel coupling & main connecting rods + reciprocating crosshead + subtle harmonic suspension bounce synchronized to rail-joint beats + firebox cab amber flicker + headlamp volumetric dust cone + trailing exhaust puffs blowing fast leftward (`-X`).
  6. **Near Foreground Blurred Wild Grass Silhouettes (`1.45x`):** Soft-bokeh wind-bent meadow stalks whipping fast across the very bottom foreground edge (`8%` height) for visceral speed without obstructing the wheels/rods!

---

## 3. Image-Generation Budget Plan (Max 5–6 Requests)
1. `train_master_bg_wide_raw` (`9:16`) — Shot 1 Master wide golden-hour countryside valley & empty railway embankment (no train, no smoke).
2. `loco_side_hero_raw` (`16:9`, `#00ff00`) — Orthographic right-facing *"Akatsuki No. 7"* crimson-brass 2-6-0 steam locomotive + coal tender (no smoke, no rails).
3. `coach_and_wheel_sheet_raw` (`16:9`, `#00ff00`, anchored to Request 2) — Matching vintage pine-green/cream passenger coach + large isolated circular crimson-spoked driving wheel for lossless mechanical rotation.
4. `side_scroll_countryside_raw` (`16:9`, anchored to Request 1) — Clean side-scrolling rural hills, meadow slope, and track bed plate without sky/train for Shot 2 seamless parallax.
5. `fg_grass_and_clouds_sheet_raw` (`1:1`, `#00ff00`, anchored to Request 1) — Isolated golden-lit cumulus cloud wisps (top band) + lush rooted tall meadow grass & wildflowers (bottom band).

*(Multi-layer sky, hills, foreground meadow, and masked locomotive wheel wells are further derived deterministically via `prep_specs.json` masks & crops without extra generator calls.)*

---

## 4. Film 003 Playback Review Baseline Notes (Preserved Untouched at `f58dfea`)
- Inspected [003_astronomer_discovery_preview_sound.mp4](file:///home/Krishna-Singh/7g-animation-engine/films/003_astronomer_discovery/review/v025_1/003_astronomer_discovery_preview_sound.mp4): `540×960 @ 24 fps`, `120` frames (`4.999s`), `yuv420p` BT.709 video + `48 kHz` mono AAC audio verified via `ffprobe` & `cv2.VideoCapture`.
- Documented remaining limited-animation traits left as-is for human playback approval: discrete 5–6 frame stepped breakdown transitions across `f15→f16`, `f20→f21`, and `f25→f26`; slight hair silhouette shift across substituted drawings; single-drawing close-up in `s03_reaction_wonder`.
- Shifting focus in V0.2.6 to **continuous object motion, multiplane parallax, and living environment animation**.
