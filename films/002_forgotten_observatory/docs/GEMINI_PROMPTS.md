# Gemini Master-Reference Prompts — `s02_interior_reveal` Hybrid Comparison

**Workflow Change (Master-Reference Strategy):** Do **not** generate unrelated sky, interior, and foreground images separately. First generate **one cohesive master observatory interior composition** anchored to our procedural [s02_hero.png](file:///home/Krishna-Singh/7g-animation-engine/films/002_forgotten_observatory/review/hero/s02_hero.png) perspective & layout, then pass that **master image back into Gemini as an image reference** to extract/edit aligned layers with matching brushwork, stone courses, shelves, and dual moonlight/warm-lamp color grading.

You do **not** need exact pixel dimensions or spotless PNG transparency from Gemini — the local Pillow + NumPy + OpenCV prep pipeline handles resizing, overscan, edge defringing, and alpha extraction cleanly from `assets/hybrid_s02/raw/`.

---

## Step 1 — Master Observatory Interior Composition (`master_raw.png`)
**Attachments to pass to Gemini:** `films/002_forgotten_observatory/review/hero/s02_hero.png` (structural & perspective layout reference).

> Use the attached vertical 9:16 observatory image strictly as a layout, horizon, and perspective reference, elevating it into a rich hand-painted traditional Japanese theatrical anime background painting (Makoto Shinkai / Studio Ghibli nocturnal gouache watercolor style, no glossy 3D CGI look). Keep the tall pointed gothic stone archway centered at upper-right framing a deep indigo twilight sky, pale luminous moon at upper-right, and sea of silver-blue clouds below. Keep recessed wooden library shelves packed asymmetrically with worn leather astrological folios, rolled scrolls, and glass phials on the left and right walls. Across the lower 36% of the frame, paint a heavy aged walnut workbench with leather tomes, an unrolled parchment star chart pinned at lower-left-center, brass drafting dividers, inkwell, and a small hourglass on the right edge. **CRITICAL:** Leave the center-right wooden tabletop area in front of the archway (where the large brass astrolabe sits in the reference) completely clear empty walnut planks, and leave the small lantern spot on the lower-left bench empty or only softly bathed in warm amber light without painting the moving oil lantern or rotating brass gears themselves. Maintain cool upper-right moonlight entering through the arch opposing warm amber candlelight warming the left workbench, books, and left stone jamb. Hand-painted brush texture, subtle selective ink only on small prop edges, no people, no text, no blown-out magic glow.

---

## Step 2 — Aligned Layer Extraction (Using `master_raw.png` as Reference)

### Layer A — `bg_sky_moon.png` (Distant Sky & Moonlit Cloud Sea)
**Attachments:** `master_raw.png`.

> Using the attached master observatory painting as exact lighting and palette reference, paint ONLY the outdoor night sky, pale upper-right full moon, faint scattered stars, twilight gradient (#121936 to #4b5891), and billowing moonlit sea of clouds extending all the way across the full 9:16 frame with ZERO stone arch wall, ZERO interior library shelves, ZERO workbench, and ZERO foreground silhouette. Keep the moon position and cloud height aligned cleanly behind where the pointed arch opening sits in the master painting.

### Layer B — `mid_workshop_empty_center.png` (Workshop Stone Arch, Shelves & Empty Bench)
**Attachments:** `master_raw.png`.

> Using the attached master observatory painting cleanly, keep the exact weathered ashlar stone archway wall, bookshelves, books, unrolled star-chart scroll, hourglass, walnut workbench, and warm-cool dual lighting identical in perspective and brushwork, with two strict changes: (1) fill the inside interior of the pointed gothic archway opening with a clean uniform solid flat bright green/cyan chroma color (#00ff88) with zero clouds or moon inside the opening so it can be masked out cleanly locally; (2) ensure the center-right tabletop and archway center remain completely clear empty walnut planks and empty stone sill with NO large brass astrolabe and NO bright moving flame tongue.

### Layer C — `fg_silhouette_frame.png` (Foreground Framing Pillars & Counterweight Chain)
**Attachments:** `master_raw.png`.

> On a clean solid pure white (#ffffff) or pure magenta (#ff00ff) flat keyable background matching the framing of the attached master painting, paint ONLY the extreme close-up dark nocturnal indigo (#1c1b36) foreground framing elements: a rugged out-of-focus stone pillar edge along the leftmost 9% of the frame with a hanging iron counterweight chain at upper-left, and a tiny dark walnut table corner at the extreme bottom-right corner. Keep the entire center 80% of the canvas cleanly empty solid flat key color, with zero clouds, zero wall, zero books, and no glow.

### Layer D — Optional Fine Mask / Bench Props Overlay (`props_bench_mask.png`, optional)
*(Needed only if the procedural astrolabe plinth needs partial occlusion behind foreground scroll/book edges.)*
**Attachments:** `master_raw.png`.

> Using the attached master painting, output a clean black-and-white matte mask silhouette at identical framing: pure white (#ffffff) covering ONLY objects sitting *in front of* the central astrolabe pedestal (specifically the unrolled lower-left parchment scroll and lower foreground edge), and pure black (#000000) everywhere else.
