# 04 — Scene & Asset Planning

1. **Separate Static Painted Plates from Per-Frame Animated Layers:**
   - Any surface that does not deform internally (sky/cloud deck, stone masonry walls, timber workbenches, static foreground mullions) MUST be painted once in `Shot.setup(ctx, params)` and stored via `ctx.cache.get_or_build(..., compact_f16=True)`.
   - Use `Camera3D.warp_plane` (or affine depth-parallax warps) per frame at `24fps` to move smoothly over cached plates.
2. **Keep Supersampling Strictly Localized:**
   - Never allocate `2W × 2H` full-screen Cairo buffers.
   - Compute tight screen-space bounding boxes around moving props/gears/characters and allocate `LocalizedCel(x0, y0, bw, bh, supersample=2)`.
3. **Resolution Independence:**
   - Derive all plate sizes, line widths, blur sigmas, and particle radii from `ctx.width`, `ctx.height`, and `ctx.scale` (`width / 1080.0`) so `draft` (`360×640`), `preview` (`540×960`), and `production` (`1080×1920`) frame identically.
