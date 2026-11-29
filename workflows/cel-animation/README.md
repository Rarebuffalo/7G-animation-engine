# 7G Cel Animation Workflow (`workflows/cel-animation/`)

Sequential production workflow guiding human producers and AI coding agents from an original story idea to a rendered `1080 × 1920 @ 24fps` film using `core/`, `renderers/python2d/`, and `style_packs/cel/`.

---

## Engine vs. Film Separation (Mandatory)

| Lives in Shared Engine (`core/`, `renderers/python2d/`, `style_packs/cel/`) | Lives in Film Project (`films/<film_id>/`) |
| :--- | :--- |
| Timeline, `RenderContext`, SHA-256 RNG, atomic `PlateCache` / `ShotCache`, FFmpeg BT.709 export, QA crop tools | `film.json`, shot sheet, story-specific `shots/*.py`, film-specific palette overrides |
| `Camera3D`, Voronoi stone/timber/brass/cloud painters, `LocalizedCel`, `mech`, `lighting`, `timing` | Scene geometry, camera eye/target path, asset composition, shot lighting placement |
| `CelStylePack` rules (color shadow polarity, ink weight, exposure defaults, finishing) | Specific props, mechanical assemblies, story beats |

**Rule:** Never put film-specific coordinates or scene layouts inside `core/`, `renderers/`, or `style_packs/`.

---

## Sequential Production Pipeline
1. `01_creative_brief_template.md` — Define story, emotional arc, duration, and focal object.
2. `02_art_direction_bible.md` — Lock color script, shadow hues, and anti-vector rules.
3. `03_storyboard_and_shot_sheet.md` + `shot_sheet.schema.json` — Break film into `24fps` shots.
4. `04_scene_and_asset_planning.md` — Separate cached static plates from animated localized cels.
5. `05_animation_and_timing.md` — Apply ones/twos/threes exposure and deterministic RNG.
6. `06_lighting_and_compositing.md` — Compose in linear premultiplied RGBA with coherent shadows.
7. `07_qa_and_delivery_checklist.md` — Execute Stages A–E visual QA, `pytest`, performance check, and `ffprobe` verification.
