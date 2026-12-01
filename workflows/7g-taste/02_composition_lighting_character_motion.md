# 02 — Composition, Materials, Character & Motion Taste

## 1. Composition & Cinematography
- **Depth Tiers:** Establish distinct **near**, **midground subject**, and **far horizon** separation cleanly (`fg` blurred silhouette or anchor edge, `mid` focal object/character, `bg` low-contrast atmospheric wash).
- **Scale Contrast:** Pair large monumental silhouettes against delicate fine craft details (ticks, rivets, wood grain, foliage clusters).
- **No Empty Edges / Dead Bottom Third:** Anchor ground planes, tabletops, or architectural bases cleanly into camera perspective before animating camera push.

## 2. Material & Lighting Coherence
- **One Polarity Story:** Every key rim, shadow cast, and volumetric shaft must agree with the declared light positions (`key_light_hex` / `focal_accent_hex`).
- **Avoid Pure Black/White Slop:** Deep shadows retain atmospheric chromaticity; highlights use filmic shoulder roll-off rather than flat `#ffffff` blocks.
- **Break Plastic Uniformity:** Prefer painterly edge variance, directional lighting wrap, and tonal value grouping over raw HSV gradients or noisy procedural confetti.

## 3. Character & Prop Consistency
- Maintain fixed reference proportions, color keys, pivot joints, and silhouette readability across cuts (`asset_manifest.json` pivots & anchor metadata).
- Ensure grounded contacts: feet plant cleanly on terrain/floor without skating; held props inherit wrist/table anchors with grounded contact shadows.
- **5 Evaluation Pillars (Never Conflate Moving Wallpaper with Acting):**
  1. **Beautiful Artwork:** Consistent hand-painted brushwork, line weight, and silhouette craft.
  2. **Convincing Movement:** Clear anticipation, curved motion arcs, ease-in/ease-out, and staggered follow-through (`scarf`, `hair`, `cloak`).
  3. **Character Acting:** Readable intention, gaze shifts, eye blinks, and genuine perspective key-pose substitutions—never rigidly rotating a flat frontal face to fake a turn.
  4. **Visual Integration:** Matched ink values, grounded contact shadows, and reactive rim/bounce lighting across character and background.
  5. **Cinematic Storytelling:** Purposeful staging, shot-scale progression, exposure cadence, and synchronized sound cues.

## 4. Motion Direction & Exposure Timing
- **Purposeful Cadence:** Pair smooth `on ones` camera pans/push-ins cleanly against crisp `on twos` / `on threes` cel action or mechanical holds (use `ones` selectively on impact/smear frames).
- **No Frozen Idles:** Even quiet scenes breathe via ambient dust motes, flickering flame warmth, gentle secondary cloth/hair follow-through, or subtle anticipation/settle curves.
- **0.25x Slow-Motion Rule:** Inspect sequential strips (`tools/still.py --sheet`) closely to catch foot slide, joint gap, popping line weights, or dead holds early.

## 5. Spatial Consistency & Surface Contact Gate (Mandatory)
For every scene placing characters, vehicles, furniture, or props in an environment, explicitly verify **both numerically and via visual diagnostic overlays (`near_rail`, floor plane, ground shadow)**:
- **Ground & Surface Contact:** Visible tire treads, boots, or bases must rest cleanly on the true foreground surface line (account for transparent sprite margins; zero unexplained hover gaps).
- **Consistent Perspective & Scale:** Match camera/ground-plane horizon tilt and elevation (distinguish near vs far rails or curb planes) without distorting sprites to mask misprojection.
- **Attachment & Occlusion:** Attached elements (coaches, limbs, carried props) share a canonical parent/path coordinate; foreground grass, rails, or desks occlude lower contacts cleanly.
- **Contact Shadows & Relative Motion:** Pair tight dark contact AO creases at actual touch points with directional cast shadows and slip-free motion (`Δθ = Δs / R`) relative to the true scrolled/stationary surface.
- **Visual Proof Over Metrics:** A passing unit test does **not** prove physical integration; inspect start, mid, and end frame crops before approving.
