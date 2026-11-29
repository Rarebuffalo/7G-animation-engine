# 01 — Creative Brief, Art Direction & Reference Selection

## 1. Declare Before Coding
Write a filled `art_direction.json` (validating against `art_direction.schema.json`) and a concise creative declaration:
- **Premise:** What reads in the first 2 seconds of a vertical `1080×1920` feed?
- **Time & Atmosphere:** Key light temperature, shadow hue polarity, weather/dust cues.
- **Hero Shot:** The exact still frame (`shot_id` + `frame`) that proves artistic intent.
- **Artistic Dials (`v0.1`):** Expressive instructions interpreted by the active style pack—never hardcode generic shaders/filters across unrelated styles.

## 2. Visual Reference Collection (Mandatory for New Look Development)
Never judge renders solely against your own code or imagination:
1. Gather **3–6 credited references** (public-domain/CC photography, licensed concept paintings, studio-supplied references) stored in a separate non-shipped directory (`films/<id>/refs/`) with `refs/CREDITS.md` (`File | Source | Author | License | What It Proves`).
2. Extract **5–8 concrete visual observations** before coding:
   - e.g. *"Moonlit masonry shadows shift cool indigo `#181d38`, never neutral grey."*
   - *"Warm brass specular highlights clip softly toward cream `#fff4cc`, not neon yellow."*
3. **Strict Legal Isolation:** Keep reference images strictly isolated from `assets/prepared/` and shipped builds unless their explicit license permits production derivative use.
