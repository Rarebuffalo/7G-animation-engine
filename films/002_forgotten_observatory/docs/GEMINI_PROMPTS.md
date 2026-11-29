# Gemini Image-Generation Prompts — Hybrid Shot 2 (`hybrid_s02`)

Use the same style/seed cues across prompts so palette, brushwork, and architectural scale align cleanly with **The Forgotten Observatory** Style Bible (`CEL_NOCTURNAL_WARM_COOL`).

---

## Prompt 1 — `bg_sky_moon.png` (Static Distant Sky Plate)
**Target dimensions:** Vertical 9:16 (`1210 × 2150` or highest 9:16 portrait upscale downsampled to `1210 × 2150`, PNG).

> Traditional Japanese theatrical anime background painting (Shinkai / Ghibli nocturnal gouache style), vertical 9:16 composition. Deep indigo twilight night sky (#121936 at zenith to #4b5891 near horizon at 58% height). A crisp luminous pale ice-blue full moon (#f5f7ff) positioned at upper-right (about 64% across, 27% down) surrounded by subtle atmospheric indigo halo and faint scattered pinpoint stars. Below the horizon line (bottom 42% of image), a dense sea of billowing midnight-blue and slate-violet clouds with sharp gouache cloud steps and silvery moonlit upper crests. Hand-painted brush texture, restrained saturation, zero characters, zero foreground objects, zero architecture, zero text or watermarks.

---

## Prompt 2 — `mid_observatory_workshop.png` (Main Observatory Interior Plate — Requires Clean Arch & Empty Bench Anchor)
**Target dimensions:** Vertical 9:16 (`1166 × 2074`, PNG RGBA with clean sky-opening cutout or uniform chroma/easy mask inside the archway).

> Traditional Japanese theatrical anime background art, hand-painted gouache on paper, vertical 9:16 framing, quiet forgotten medieval stone observatory workshop at night. Camera at human standing eye height angled gently downward (~10 degrees) toward a thick weathered ashlar stone wall centered slightly right (x=55%) with a tall pointed gothic stone archway opening. Leave the inside of the pointed archway completely empty solid flat sky or clean bright blue keyable opening (nothing blocking the arch interior). Recessed stone sill along the base of the window opening. Wooden library bookshelves carved into the left and far-right stone recesses packed asymmetrically with worn leather astrological folios, rolled celestial parchment tubes, brass dividers, and small glass phials. Spanning the entire lower 36% of the frame is a heavy dark walnut astronomer's workbench running horizontally in clean perspective; on the far-left side of the bench rest stacked leather books, an open star-chart manuscript, an hourglass, and drafting compass leaving room at left (x=20%, y=58%) and keeping the center-right wooden tabletop (x=42% to 84%) completely clear and uncluttered with NO large brass astrolabe or clockwork on it. Dual natural lighting: cool pale blue moonlight streaming down-left across the stone sill, wood grain, and shelves from the upper-right arch; soft warm amber candlelight grazing the left bench clutter and left stone jamb. Rich hand-painted brushwork, selective minimal ink only on small prop edges, no people, no text, no glowing magic effects.

*(Post-generation prep note before dropping in `assets/hybrid_s02/`: knock out the archway opening pixels cleanly to `alpha = 0` so `bg_sky_moon.png` shows through cleanly behind the wall with smooth parallax.)*

---

## Prompt 3 — `fg_silhouette_frame.png` (Foreground Bokeh Silhouette Overlay)
**Target dimensions:** Vertical 9:16 (`1080 × 1920`, PNG RGBA with transparent center).

> Minimalist anime foreground framing silhouette on pure transparent background (alpha=0 across center 80% of frame), vertical 9:16. Along the extreme left edge (leftmost 8% width only), an out-of-focus dark indigo-charcoal (#1c1b36) weathered stone pillar edge and a single hanging wrought-iron observatory counterweight chain silhouette in upper-left. Along the extreme bottom-right corner only, a small dark corner of a wooden bench edge. Crisp flat dark-indigo gouache silhouettes ready for lens blur, completely empty clean center opening, no dust, no glow, no text.
