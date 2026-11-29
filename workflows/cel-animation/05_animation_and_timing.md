# 05 — Animation & Exposure Timing

1. **Canonical 24 FPS Timeline:**
   - `Shot.frame(local_frame, ctx)` is always invoked at canonical `24 fps`.
2. **Traditional Exposure Holds (`renderers.python2d.timing`):**
   - Smooth camera pushes, dust drift, and light flicker run **on ones** (`exposure=1`, 24 updates/sec).
   - Mechanical rings, gears, and hand-inked cel props animate **on twos** (`draw_idx = style.draw_index(local_frame, "prop")`, 12 unique drawings/sec) or **on threes** (`exposure=3`).
3. **Zero Shimmer Rule:**
   - Pass `draw_idx` (NOT `local_frame`) into `boil_points` and tapered pressure seeds so held frames remain rock-solid without high-frequency line jitter.
4. **Order-Independent Determinism:**
   - Persistent particles/dust must derive `(x0, y0, speed, radius, phase)` from `ctx.rng("dust", object_id=i)` in `setup()` and evaluate position analytically as a function of `t = ctx.time_sec(local_frame)`.
