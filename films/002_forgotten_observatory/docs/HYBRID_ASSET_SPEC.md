# Hybrid Asset Specification & Local Prep Workflow — `s02_interior_reveal`

## 1. Philosophy: Immutable Raw Sources → Prepared Deterministic Derivatives
- **Raw artwork untouched:** Place original Gemini downloads verbatim under `films/002_forgotten_observatory/assets/hybrid_s02/raw/` (`master_raw.png`, `bg_sky_moon.png`, `mid_workshop_empty_center.png`, `fg_silhouette_frame.png`, optional `props_bench_mask.png`). Never overwrite originals.
- **Prepared derivatives isolated:** Local prep scripts (using strictly **Pillow + NumPy + OpenCV**) output normalized, overscanned, color-checked, defringed linear-ready PNGs into `assets/hybrid_s02/prepared/` alongside `asset_manifest.json` containing SHA-256 checksums for `ShotConfig.assets` invalidation.

## 2. Target Layer Dimensions, Overscan & Alpha Rules
| Logical Layer | Prepared Size (`1080p` ref) | Overscan Factor | Color / Format | Alpha Requirement | Perspective & Alignment Anchor |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `bg_sky_moon` | `1210 × 2150` | `1.12×` | 8/16-bit sRGB PNG (RGB) | Opaque (`255`) | Moon centered `(0.65, 0.25)` aligned with arch opening |
| `mid_workshop` | `1166 × 2074` | `1.08×` | 8/16-bit sRGB PNG (RGBA) | Straight alpha (`0` strictly inside pointed gothic arch window opening!) | Bench horizon plane around `y ≈ 0.58`; center-right planks clear between `x=[0.42, 0.84]` |
| `fg_silhouette` | `1080 × 1920` | `1.00×` (scrolls subtly across margin) | sRGB PNG (RGBA) | Straight alpha (`0` across ≥80% interior); unblurred crisp edges for engine `apply_disc_bokeh` | Left mullion `x ∈ [0, 0.09]`, bottom-right sill `x ∈ [0.80, 1.0], y ∈ [0.88, 1.0]` |

## 3. Evaluation of Existing `renderers/python2d/assets.py`
Currently implemented:
- `load_srgb_plate()`, `load_rgba_asset()`, `resize_premult_rgba()`: handle sRGB uint8/uint16 → linear `float32` conversion, straight vs premultiplied sRGB decoding, and `INTER_AREA` / `INTER_LINEAR` premultiplied resizing.

Minimum missing local prep capabilities required before hybrid production (all achievable cleanly with Pillow + NumPy + OpenCV without heavy AI segmentation or core rewrite):
1. **Image Validation & Geometry Checks:** Verify valid non-corrupt decode, aspect ratio tolerance against `9:16` (`|w/h - 0.5625| <= 0.03`), minimum source resolution (`>= 720×1280` for sharp `1080p` presentation), and explicit ICC / 8-vs-16-bit sRGB handling (`ImageCms` optional profile convert to sRGB via Pillow!).
2. **Real Alpha-Channel Verification:** Reject "fake transparent" PNGs (where every pixel has `alpha == 255` or low-variance alpha) and reject baked JPEG/checkerboard pattern artifacts before compositing.
3. **Local Matte & Edge Preparation (`numpy` + `cv2`):**
   - Chroma/flat-key alpha extraction (`#00ff88` green screen in arch opening, or `#ffffff`/`#ff00ff` key in `fg_silhouette_frame`) via HSV/color-distance keying + morphological edge erosion (`1–2 px`) + edge-color decontamination (replacing greenish matte fringe colors on boundary pixels using nearest valid opaque neighbor dilation before premultiplying!).
   - Premultiplied-alpha mip/overscan resizing (`cv2.INTER_AREA` downsample).
4. **Asset Alignment & Metadata (`pivot_norm`, `horizon_y_norm`, `crop_box`):** Store crop offset, arch bounding box, lantern anchor `(lx, ly)`, and astrolabe plinth contact `y` in `asset_manifest.json`, avoiding magic pixel constants inside Python shot modules.
5. **Cached Prepared Derivatives & Hashing:** Write SHA-256 of both `raw` source file and prep parameters into `asset_manifest.json` and feed prepared paths into `ShotConfig.assets` so `PlateCache` and `ShotCache` auto-invalidate cleanly whenever Gemini artwork or prep knobs change.

## 4. Simple Local Manual / Semi-Auto Mask Workflow
If automated chroma keying leaves minor hand-painted brush fringes around the stone arch stones:
1. Open `raw/mid_workshop_empty_center.png` in GIMP / Krita (free local tools).
2. Add an Alpha channel → Fuzzy/Color Select the chroma region inside the arch → Grow selection by `1 px` → Feather `1 px` → Clear (`Delete`), verify clean checkerboard inside the arch, and export as 8-bit/16-bit sRGB PNG (`prepared/mid_workshop.png`).
3. Inspect edge quality cleanly at `1:1` zoom against a bright magenta & deep indigo test fill before running `002_forgotten_observatory`.
