# 03 — Storyboard & Shot Sheet Template

Store the machine-readable shot sheet at `films/<film_id>/docs/shot_sheet.json` (validated against `shot_sheet.schema.json`) alongside `films/<film_id>/film.json`.

## Per-Shot Checklist
- **Shot ID (`s01_...`):** Unique identifier matching `films/<id>/shots/<shot_id>.py`.
- **Canonical Frames:** Integer multiple of `24` (or exact `24fps` frame count).
- **Composition & Camera (`Camera3D`):**
  - Eye start/end in meters (`+X` right, `+Y` forward, `+Z` up)
  - Off-axis optical center (`cx_norm` around `0.45–0.62`, rule-of-thirds focal anchor)
  - Vertical FOV (`38°–52°`)
- **Depth Bands (Back to Front):**
  1. Far sky / clouds / atmospheric vista
  2. Architectural enclosure / terrain planes
  3. Midground hero workbench / props / characters
  4. Foreground out-of-focus framing silhouette (`apply_disc_bokeh`)
- **Lighting & Color Script:** Cool directional angle, warm practical `(x, y, radius)`, cast shadow offset.
- **Exposure Timing:** Camera (`1s`), mechanical/character props (`2s`), distant background sway (`3s`).
