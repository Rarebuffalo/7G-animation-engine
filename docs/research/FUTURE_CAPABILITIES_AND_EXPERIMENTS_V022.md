# V0.2.2 Future Capabilities Research & 3 Creative Experiment Plans

> Scope: Technical evaluation of lightweight next-stage animation capabilities for 7G on CPU-only `AMD Ryzen 5 5500U` (`14 GiB` RAM, `workers=1` default) plus detailed **planning blueprints** (not yet implemented) for three `3–5s` benchmark experiments.

---

## 1. Architectural Principles & Hardware Envelope

1. **Keep `core/` dependency-free and timeline-canonical (`24 FPS`):** `core/capabilities.py` already enforces opt-in capability registration with lazy resolution, ensuring unrelated procedural renders never import `PIL.ImageCms`, hybrid prep pipelines, or future mesh/3D libraries.
2. **Memory & Latency Budget:** Every new capability must operate safely within `<= 2.5 GiB` aggregate PSS (`<= 1.2 GiB` single-worker target) using localized ROIs, immutable setup caches, and bounded LRUs (`HeldPoseCache`).
3. **Avoid monolithic bloat:** No universal game-engine scene graph, GPU lock-in, or unnecessary runtime frameworks.

---

## 2. Capability & Reference Evaluation

### 2.1 Lightweight Multiplane Camera & Z-Parallax
- **Reference Patterns:**
  - *Toon Boom Harmony Multiplane Camera documentation:* Separates scene artwork into foreground/midground/background Z-planes with Top/Side frustum verification and *"Maintain Size"* inverse depth compensation so pushing a background plate deeper preserves framing size while increasing natural parallax ratio during camera pans/trucks.
  - *ChetasLua (`don-film`, `noroi-iwai`, `the-last-page`):* Layer depth factors (`scroll_x = cam_x * depth_factor`) combined with depth-proportional atmospheric blur/fog and painted overscanned plates.
- **Fit in 7G:**
  - Fits directly atop `Camera3D` + `over_premult_roi`. Adding a tiny pure-Python `MultiplaneLayer(rgba, z_depth, maintain_size=True)` helper computes exact apparent screen scale `(z_ref / z_depth)` and `(dx, dy)` screen ROI offset without requiring full 3D homography when plates face the camera orthogonally.

### 2.2 Cut-Out Character Rigs & Parent-Child Node Hierarchies
- **Reference Patterns:**
  - *Toon Boom Harmony Cut-Out Hierarchy:* `Master Peg -> Hip/Torso -> Chest -> Neck/Head` and limb FK chains (`Shoulder -> Forearm -> Hand`), separating articulation transforms from swapped drawing frames (`exposure` holds on twos/threes).
- **Fit in 7G:**
  - Can be expressed cleanly in ~150 lines of pure NumPy (`RigNode(name, parent, pivot_px, local_pos, angle_rad, scale, z_order)`), evaluating exact `2x3` world affine matrices via topological parent traversal (`M_world = M_parent @ M_local`).
  - Composited back-to-front by `(z_order, node_index)` using localized `cv2.warpAffine` into tight bounding ROIs, avoiding a general scene graph while supporting authentic silhouette articulation.

### 2.3 Sprite Sheets, Pose Swaps & Expression Atlases
- **Reference Patterns:**
  - Classic anime limited animation swaps mouths, eyes/blinks, hands, and prop variants (`twos`/`threes`) over held torsos (`HeldPoseCache`).
- **Fit in 7G:**
  - `asset_manifest.json` (`docs/specs/asset_manifest.schema.json`) already captures `crop_box`, normalized `pivot`, and `z_order`. Extending each manifest entry with optional `frames: {"idle": [x,y,w,h], "blink": ...}` enables zero-allocation ROI slicing from a single sRGB->linear-premultiplied RGBA sheet into `RigNode` attachments.

### 2.4 Simple 2D Mesh Deformation (Cloth, Capes, Foliage, Impact Squashes)
- **Reference Techniques (Python CPU stack):**
  - *Piecewise Affine Triangulation:* `scipy.spatial.Delaunay` + triangle-masked `cv2.warpAffine` (or `skimage.transform.PiecewiseAffineTransform`), preserving crisp straight segments inside triangles.
  - *Grid / Thin-Plate Control Warp (`cv2.remap`):* Smooth low-degree control grid (`4x4` or `6x6` Bezier/TPS control points interpolated once onto a local ROI `(map_x, map_y)` `float32` grid + fast C++ SIMD `cv2.remap(..., INTER_LINEAR)`).
- **Recommendation for 7G:**
  - Prefer a tiny **bilinear/bicubic control-lattice -> `cv2.remap`** helper over `skimage` or `thin-plate-spline` dependencies (zero extra PyPI packages needed: uses existing `numpy` + `cv2.remap`), strictly restricted to tight foreground prop/cloth ROIs (`<= 400x400` px) so cost stays `< 8 ms/frame`.

### 2.5 Animated Manga Pipeline (Panels, Speedlines, Moiré-Safe Screentones)
- **Key Technical Challenge — Screentone Moiré:**
  - Periodic AM halftone dot grids shimmer violently under fractional zoom/pan due to Nyquist beating against the 1080×1920 pixel grid and `4:2:0` chroma/luma quantization.
- **Proven Mitigations from Research:**
  1. Screen-space-locked tones (sample screentone pattern in screen pixel coordinates rather than zooming the dot matrix with camera scale) OR chunky lower-frequency grids (`~24–30 LPI` equivalent at `1080p`, ~`4–6 px` cell pitch) tilted `30°`/`45°`.
  2. Stochastic stippling / continuous wash grain instead of sharp high-frequency dot matrices on zoomed panels.
  3. Subtle optical low-pass pre-filter (`0.35–0.65 px` Gaussian blur) prior to compositing during camera moves.

### 2.6 Optional Lightweight 3D Rendering
- **Reference Patterns:**
  - *ChetasLua (`the-tea-ride`):* Self-contained Three.js 3D short film.
  - *Python Headless 3D (`ModernGL` vs `Pygfx`):* `ModernGL` (`standalone=True` via EGL / Mesa `llvmpipe`) offers tiny GLSL offscreen framebuffers (`framebuffer.read()` -> NumPy) with zero display server; `Pygfx` (`wgpu-py`) provides higher-level WebGPU scene graphs.
- **Recommendation for 7G:**
  - Keep 3D **strictly optional** behind a future opt-in capability (`gl_3d` or external pre-rendered depth/normal passes) so `7g` never pulls OpenGL/Vulkan/Node dependencies into baseline Python environments. Current `Camera3D` metric homographies + painted multiplane layers already cover 90% of 2.5D anime camera needs on CPU.

### Primary References Consulted
- Toon Boom Harmony Documentation — *Multiplane Camera, Maintain Size & Cut-Out Character Rigging Hierarchy* (Help/Learn Docs, Toon Boom Animation).
- ChetasLua Reference Films — `don-film`, `noroi-iwai`, `the-tea-ride`, `the-last-page` (`github.com/ChetasLua/*`).
- SciPy / OpenCV / Pillow / ModernGL / Pygfx Official Documentation — piecewise affine meshes, `cv2.remap`, `PIL.ImageCms`, headless EGL/wgpu offscreen rendering.
- Digital Manga & Compositing References (Clip Studio Paint / Broadcast OLPF guidelines) — halftone LPI sizing, screen angles, and anti-moiré micro-blur filtering.

---

## 3. Detailed Plans for Three 3–5 Second Creative Benchmark Experiments

> Note: These are **plans only** for V0.3+ scoping — not implemented in V0.2.2.

### Experiment 1 — Retro 1980s/90s Cinematic Anime (`3.5s` / `84 frames`, `1080×1920`)
1. **Concept & Shot Plan:**
   - Single evocative nocturnal shot or 2-shot cut (`s01` `48f` wide rain-streaked train overpass looking down onto sodium-lit wet asphalt + `s02` `36f` tight moody profile/windmill/lamp close-up).
   - Visual target: muted teal-slate shadow bias, deep warm amber halation bloom on streetlamps, subtle analog optical gate weave (`+-0.35 px` periodic low-freq drift `on ones`), gentle warm-edge film grain, painter-ly background plate (`hybrid_assets` or multiplane procedural).
2. **Capabilities Used:** `procedural_2d`, optional `hybrid_assets`, optional `multiplane` (`z_depth` parallax between sky moon, midground telephone poles, foreground raindrops).
3. **Timing & Exposure Discipline:** Background drift `on ones`; rain droplets staggered across depth planes; mechanical/prop accent `on twos`.
4. **Acceptance Metrics & Risks:**
   - Verify no plastic vector gradients (require multi-scale pigment wash + cel shadow edge halftone/soft-knee finishing).
   - Ensure optical weave + halation preserve deterministic frame fingerprints (`shot_seed` SHA-256) and stay `<= 1.1s/f` warm render time (`<= 950 MiB` PSS).

### Experiment 2 — Character Action Cut (`4.0s` / `96 frames`, `1080×1920`)
1. **Concept & Shot Plan:**
   - Hooded/cloaked scout leaps/dashes diagonally across broken stone ruins between parallax pillars (`0–40f` anticipation coil `on twos`, `40–68f` fast dash + smear arc `on ones` with scarf/cape flutter, `68–96f` dynamic landing settle `on twos->threes`).
2. **Capabilities Used:** `procedural_2d`, `held_pose_cache`, proposed `rig_2d` (10-node FK hierarchy + swap hand/head atlas) and lightweight `mesh_warp_2d` (4×4 control lattice -> `cv2.remap` for cloak tail ripple).
3. **Timing & Exposure Discipline:** Dynamic variable exposure (`twos` holds, `ones` impact/smear frames via explicit frame exposure table); camera shake impulse decoupled from limb rigs (`on ones`).
4. **Acceptance Metrics & Risks:**
   - Risk: Elbow/knee silhouette gaps during rapid joint bends -> mitigate with circular overlap joint sockets at `pivot_px`.
   - Risk: Cape lattice distortion tearing ink outlines -> clamp control point strain (`<= 25%` rest edge stretch) and test clean premultiplied alpha boundaries.
   - Performance gate: `< 1.0s/f` average across 96 frames, `PSS <= 1.2 GiB`.

### Experiment 3 — Animated Manga Kinetic Spread (`3.5s` / `84 frames`, `1080×1920`)
1. **Concept & Shot Plan:**
   - Classic vertical manga page layout (`3` interlocking tilted ink panels with crisp white gutters): top wide establish (`0–28f`), middle diagonal eye/astrolabe reaction snap (`28–56f`), bottom full-bleed impact shatter breaking out over the panel border (`56–84f`).
   - Aesthetic: bold tapered dip-pen (`G-pen` variance) ink lines, stark sumi-e blacks, screen-locked `28 LPI` dot screentones / hatch patterns, radial beta-flash speedlines, single dramatic vermilion spot accent (`#d93829`).
2. **Capabilities Used:** `procedural_2d`, localized panel mask compositor (`over_premult_roi`), proposed `manga_tone` utility (screen-locked tileable pattern + sub-pixel `0.4 px` OLPF pass during panel zoom).
3. **Timing & Exposure Discipline:** `on twos` line boil inside held ink panels; `on ones` panel-slide entrance eases, camera push, and speedline flicker bursts.
4. **Acceptance Metrics & Risks:**
   - Primary risk: Temporal moiré shimmer in screentones under zoom & `yuv420p` bitrate compression (`youtube` `10 Mbps` vs `share` `4.5 Mbps`).
   - Verification check: Compare `temporal high-frequency diff` between screen-locked OLPF tones vs naive scaling; visually inspect encoded `youtube` & `share` MP4 crops at panel borders and fine crosshatching.
