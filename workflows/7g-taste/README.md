# 7G Taste V0.1 (`workflows/7g-taste/`)

Reusable, **rendering-backend-independent** artistic intelligence workflow preventing technically valid but visually flat, derivative, or plastic animation. Load alongside your chosen rendering workflow (`workflows/INDEX.md`).

> Attribution: Visual reference, criticism, and bounded iteration practices adapt concepts from `StarKnightt/world-taste` (MIT License, Copyright (c) 2026 Prasenjit Nayak — see `NOTICE.md`).

---

## Core Operating Loop

1. **Declare Brief & Dials (`01_creative_brief_and_direction.md`):** Complete the versioned `art_direction.json` (adapted from `art_direction_template.json`) and name the 2-second visual hook, focal light, and hero frame before writing shot code.
2. **Collect External References:** Gather 4–6 external visual references (film stills, gouache/bg art, photographs, live-action motion frames) in a separate non-shipped `refs/` directory with `refs/CREDITS.md`. **Never bundle un-licensed references as production textures or training inputs.**
3. **Establish Rules (`02_composition_lighting_character_motion.md`):** Lock composition (`near / middle / far`), single coherent light mood, non-black/non-white shadow polarity, character anchors, and intentional exposure cadence (`ones / twos / threes`).
4. **Hero-First Render & Bounded Correction (`03_criticism_and_approval_loop.md`):**
   - Render ONE hero frame -> compare side-by-side against `refs/`.
   - Name the **single largest concrete artistic weakness**.
   - Execute **at most 2 substantial correction rounds**. If still weak after round 2, stop and ask the studio owner or switch approach (e.g., procedural -> hybrid painted plate).

## Workflow Files
- `01_creative_brief_and_direction.md` — Creative brief, art direction dials, visual reference selection.
- `02_composition_lighting_character_motion.md` — Cinematography, materials/lighting, character & motion taste rules.
- `03_criticism_and_approval_loop.md` — Structured criticism, quantitative sanity vs human judgment, approval gates.
- `art_direction_template.json` + `art_direction.schema.json` — Versioned `v0.1` art-direction instruction config.
