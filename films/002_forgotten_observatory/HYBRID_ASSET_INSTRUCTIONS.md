# Forgotten Observatory Shot 2 — Automated Hybrid Asset Workflow (V0.2.4)

## 1. End-to-End Antigravity + 7G Pipeline
1. **Generate or Import Raw Artwork (`assets/raw/`):**
   - Use Antigravity's `image-generator` subagent directly from the agent session (zero external paid API setup or app switching) to generate/edit backgrounds, material plates, or `#00ff00` chroma-keyed props, **or** place an imported image verbatim at `films/002_forgotten_observatory/assets/raw/workshop_interior_raw.png`.
   - Never overwrite files inside `assets/raw/`; preserve source pixels and embedded ICC profiles.
2. **Prepare Deterministic Derivatives & Masks (`assets/prepared/` + `asset_manifest.json`):**
   - `prep_specs.json` preserves the V0.2.3 single-arch cutout spec (`mid_observatory_workshop`).
   - `prep_specs_v024.json` prepares all V0.2.4 hybrid comparison & gouache-prop derivatives from `assets/raw/`:
     - `bg_observatory_plate` (`plate`, `none`) — Approach A unified painted background (`1080x1920`).
     - `bg_sky_moon` (`plate`, `polygon_extend`) — Approach B distant moonlit sky extended cleanly outside the pointed gothic arch (`1080x1920`).
     - `mid_observatory_workshop_poly` (`cutout`, `polygon` inverted + decontaminated) — Approach B pointed-arch interior cutout (`1080x1920`).
     - `brass_gouache_tex` (`plate`, `none`) — Hand-painted gouache antique brass plate (`512x512`) sampled with per-gear rotation on the programmable astrolabe.
     - `lantern_gouache` (`cutout`, `hsv_chroma` + edge decontamination) — Hand-painted gouache oil lantern sprite (`320x426`) paired with live flame pulse and tabletop contact shadow.

## 2. Two Commands to Prepare & Run the Hybrid Comparison
```bash
uv run python tools/prepare_assets.py 002_forgotten_observatory --spec films/002_forgotten_observatory/assets/prep_specs_v024.json
uv run python tools/compare_s02_hybrid.py
```

Outputs in `films/002_forgotten_observatory/review/hybrid_comparison/`:
- `s02_procedural_hero.png`, `s02_hybrid_approach_a_hero.png`, `s02_hybrid_approach_b_hero.png`, `s02_hybrid_hero.png`
- `s02_procedural_vs_hybrid_sheet.png`, `s02_actual_pixel_crops.png`, `s02_motion_contact_sheet.png`
- `s02_procedural_draft.mp4`, `s02_hybrid_draft.mp4`, `comparison_metrics.json`

*(Manual fallback if `image-generator` is unavailable in another environment: drop PNG/JPG files into `assets/raw/` and run the exact same `prepare_assets.py` command.)*
