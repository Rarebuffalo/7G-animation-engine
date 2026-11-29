# Studio Owner Guide: Forgotten Observatory Shot 2 Hybrid Asset

We need **one single generated background painting** from Gemini. 7G will automatically carve the arched sky opening cleanly, normalize ICC -> sRGB color, and composite our existing animated moonlight sky, oak workbench, glowing 3D astrolabe, oil lantern, and dust motes directly into it.

---

## 1. What to Generate & Attach in Gemini
- **Attach this exact reference image:**
  `films/002_forgotten_observatory/review/hero/s02_hero.png`
- **Why only 1 image?** The sky/moon, wooden foreground table, brass astrolabe, lantern, light shafts, and foreground vignette remain procedural so camera parallax, rotating gears, and flame flicker animate cleanly on `ones`/`twos`. *(A separate `bg_sky_moon.png` or `fg_silhouette_frame.png` is optional later, not needed now.)*

---

## 2. Exact Gemini Generation Prompt
Attach `s02_hero.png` and paste this prompt verbatim:

> Repaint only the ancient stone observatory interior room, carved arched window masonry, rough timber rafters, dark oak bookshelves with aged astronomy books, glassware jars, and atmospheric midnight interior walls of this vertical 9:16 composition (`1080x1920`) in lush traditional hand-painted theatrical anime gouache style (Makoto Shinkai / Studio Ghibli architectural background painting quality). Keep the arched stone window centered-right in the exact same position and silhouette framing as the reference, filled inside with flat deep twilight sky blue so it can be cleanly masked out. **Do NOT draw any floating workbench, oak foreground table top, brass astrolabe, oil lantern, bright moon, stars, dust particles, text, or watermark** — keep the foreground lower third softly shaded and open for 7G's 3D table and animated props. Subtle warm-cool nocturnal palette (`#1a213d` indigo stone shadows, warm dusty ochre woodwork accents, subtle rim moonlight along inner stone window bevels).

---

## 3. Where to Save the Raw File
Download the generated PNG from Gemini and save it **exactly** at:

```text
films/002_forgotten_observatory/assets/raw/workshop_interior_raw.png
```

*(Never edit or overwrite files inside `assets/raw/`; prepared normalized outputs go automatically into `assets/prepared/`.)*

---

## 4. Two Commands to Prepare & Render the Comparison

**Step A — Prepare, carve the arch window matte, decontaminate edges, normalize sRGB & write `asset_manifest.json`:**
```bash
uv run python tools/prepare_assets.py 002_forgotten_observatory --spec films/002_forgotten_observatory/assets/prep_specs.json
```

**Step B — Render Procedural vs Hybrid Shot 2 (`1080×1920` heroes, side-by-side sheet, `3s` draft MP4s & performance comparison):**
```bash
uv run python tools/compare_s02_hybrid.py
```

Outputs will be saved inside `films/002_forgotten_observatory/review/hybrid_comparison/` (`s02_procedural_hero.png`, `s02_hybrid_hero.png`, `s02_procedural_vs_hybrid_sheet.png`, `s02_procedural_draft.mp4`, `s02_hybrid_draft.mp4`).
