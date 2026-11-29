# 07 — Visual QA, Performance & Delivery Checklist

## Mandatory 5-Stage Visual Development Loop
1. **Stage A — Composition Studies (`draft` / `preview`):** Render ≥3 distinct camera/focal/lighting layouts, inspect visually, select strongest vertical framing.
2. **Stage B — Hero Frame & 1:1 Crop Audit (`1080 × 1920`):** Inspect full frame + 1:1 crops (`tools/still.py --crop`) covering stonework, timber, metal, ink edges, lighting, and depth separation; run ≥2 targeted refinement passes.
3. **Stage C — Motion Test:** Inspect low-res motion test (`draft`) for camera smoothness, exposure rhythm (`on twos`), particle stability, and zero texture/line flicker.
4. **Stage D — Complete Draft & Sequential Strip:** Render full `draft` MP4 + consecutive frame contact sheet (`--sheet`) to verify continuity.
5. **Stage E — Production Master & Delivery:** Render full `1080 × 1920 @ 24fps` MP4 (`tools/assemble.py --quality production`), inspect `ffprobe` metadata, and package review assets.

## Performance Budget (Ryzen 5 5500U / ~5 GiB Available RAM)
- Safe default: `--workers 1` (sequential); optionally `--workers 2` when memory permits.
- Target per-frame production budget: **`~1.0s/frame` or better** once plates are cached.
- Measure cold-cache vs warm-cache render time and aggregate process-tree **Peak PSS / Peak RSS**.
- Confirm `uv run pytest` passes 100% before delivery.
