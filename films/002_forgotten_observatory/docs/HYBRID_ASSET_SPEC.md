# Hybrid Artwork Specification — `s02_interior_reveal` Comparison

## 1. Objective
Prepare a clean A/B comparison between:
- **Pure Procedural (`s02_interior_reveal`):** 100% Python/PyCairo/NumPy/OpenCV synthesized shot.
- **Hybrid (`s02_interior_reveal_hybrid`):** Studio-owner-supplied Gemini-generated static painted layers composited and animated inside the exact 7G linear-light 3D camera, parallax, mechanical astrolabe, oil lantern flicker, lighting, and BT.709 export pipeline.

Zero external AI API calls or automated credit usage exist in code; assets are read strictly from local disk and SHA-256 hashed via `ShotConfig.assets` in `film.json`.

## 2. Directory Layout
Place generated files in:
`films/002_forgotten_observatory/assets/hybrid_s02/`
- `bg_sky_moon.png` — Static painted distant sky + moon + cloud deck
- `mid_observatory_workshop.png` — Static painted stone arch, rear bookshelves, and oak workbench with **transparent gothic arch cutout (`alpha = 0`)** and clean central bench clear zone (`(560, 1020)` to `(840, 1260)`) where the procedural astrolabe plinth sits
- `props_bench_left.png` — Optional transparent cutout of stacked leather books, rolled star parchment, hourglass, and brass calipers positioned on the left bench (`alpha = 0` outside props)
- `fg_silhouette_frame.png` — Transparent foreground framing mullion & draped chain/scroll corner (`alpha = 0` in center viewport)

## 3. Technical Image Requirements
| Asset | Resolution (px) | Color Space & Format | Alpha | Horizon & Perspective |
| :--- | :--- | :--- | :--- | :--- |
| `bg_sky_moon.png` | `1210 × 2150` (oversized ~1.12× for parallax push-in) | 8-bit or 16-bit **sRGB PNG**, no embedded weird ICC profile | Opaque RGB | Horizon at `y ≈ 58%` from top (`~1247 px`); pale moon centered near `(x=64%, y=27%)` (`~774, 580 px`). |
| `mid_observatory_workshop.png` | `1166 × 2074` (oversized ~1.08× for parallax) | **sRGB RGBA PNG**, clean straight alpha | `alpha = 0` strictly inside gothic arch opening (`x ≈ 27%–83%`, `y ≈ 11%–64%`) so sky plate shows through! | Slight elevated 3/4 view looking slightly down (`~10°`) toward a stone wall & flat horizontal wooden workbench spanning bottom `35%` of frame. Clear wooden table top space on center-right (`x ≈ 42%–82%`, `y ≈ 58%–68%`) for procedural brass astrolabe & shadow. |
| `props_bench_left.png` *(optional split)* | `1080 × 1920` | **sRGB RGBA PNG**, straight alpha | `alpha = 0` everywhere except lower-left bench clutter | Seated flush on the same bench plane (`y ≈ 55%–82%`, `x ≈ 8%–45%`), leaving space around `(x=20%, y=58%)` for animated procedural oil lantern or painted unlit lantern base. |
| `fg_silhouette_frame.png` | `1080 × 1920` | **sRGB RGBA PNG**, straight alpha | `alpha = 0` across ≥80% center frame | Extreme close foreground vertical stone pillar edge on far-left (`0%–10%` width) + corner ceiling timber beam top-right (`82%–100%`). Engine applies procedural `apply_disc_bokeh` at render time—keep edge crisp before defocus! |

## 4. Lighting & Color Consistency Rules
- **Key Cool Light:** Upper-right pale indigo-silver moonlight (`#9eb8eb`, coming through the stone arch opening down-left onto the bench & stone jambs).
- **Warm Practical Light:** Soft warm amber glow (`#ffa947`) originating on the left side of the workbench (`x ≈ 20%, y ≈ 58%`), warming book spines, stone left jamb, and parchment edges. Do **not** bake blown-out neon bloom or lens flares onto the static PNGs; the 7G engine adds dynamic flicker glow, cast shadows, floating dust motes, halation, and subtle 35mm grain identically across both shots.
- **Keep Center Hero Mechanism Absent:** Do **not** paint the large brass astrolabe itself in `mid_observatory_workshop.png` — leave clear tabletop planks so the procedural 2× supersampled brass astrolabe (rotating gears, etched dials, animated shadow) sits convincingly in front of the archway!

## 5. How the Loader Integrates (`renderers/python2d/assets.py`)
`load_srgb_plate()` and `load_rgba_asset()` decode sRGB uint8/uint16 PNGs cleanly into canonical linear `float32` RGB and premultiplied linear `float32` RGBA matching `PlateCache` (`(H, W, 3)` / `(H, W, 4)`), preserving V0.1 color management and SHA-256 asset fingerprinting.
