# 06 — Lighting & Linear Compositing

1. **Linear-Light Operations Only:**
   - All directional lighting, lantern falloffs, contact shadows, dust scatter, and `over_premult` compositing occur in **linear RGB `float32`**.
2. **Light Coherence Checklist:**
   - Define the primary cool sky/moonlight direction vector and warm practical `(lx, ly, radius)` coordinates before shading props.
   - Match the cel-shadow terminator angle (`light_angle_rad`) on gears/props and the cast contact shadow offset (`project_contact_shadow`) on the supporting workbench/floor to the actual light source positions.
3. **Restrained Optical Finishing (`style.finish(img, local_frame, ctx)`):**
   - Keep `halation_amt <= 0.18`, `grain_amt <= 0.02`, and `vignette_amt <= 0.28`.
   - Effects must support atmosphere and focal hierarchy—never mask weak geometry or muddy values.
