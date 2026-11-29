# V0.2.1 Benchmarks Summary

- Machine-readable production-frame profiler output: [v021_profile_results.json](./v021_profile_results.json)
- Video delivery CRF comparison table (`CRF 16` Master vs `CRF 18` / `20` / `23`): [delivery_profile_comparison.json](./delivery_profile_comparison.json)
- `1:1` decoded visual comparison crops (`dark_stone` and `linework_brass`): [delivery_crops/](./delivery_crops/)
- Full written analysis & research findings: [PERFORMANCE_AND_ARCHITECTURE_V021.md](../research/PERFORMANCE_AND_ARCHITECTURE_V021.md)

## Quick Highlights (`1080 × 1920`, `workers=1`)
- **Cold → Warm `setup()` (`PlateCache`):** `0.82–2.99 s` → `0.01–0.08 s` (`35×–80×` reduction).
- **Warm per-frame render time (`frame()` + `linear_rgb_to_srgb_u8`):**
  - `001` `s01_observatory_astrolabe`: `1.47 s` (`821.2 MiB` peak PSS)
  - `002` `s01_exterior_observatory`: `0.52 s` (`826.7 MiB` peak PSS)
  - `002` `s02_interior_reveal`: `1.74 s` (`850.5 MiB` peak PSS)
  - `002` `s03_mechanical_awakening`: `1.28 s` (`776.2 MiB` peak PSS)
  - `002` `s04_the_discovery`: `1.41 s` (`802.0 MiB` peak PSS)
- **FFmpeg `24f` `1080×1920` `zscale + libx264 (CRF 16, slow)` encode:** `1.62 s` (`67.6 ms/frame`, `973.8 MiB` combined parent+FFmpeg peak PSS).
- **`002` Complete 15s (`360f`) Draft (`360×640`, `workers=1`):** `81.57 s` sum of rendered shots (`6.91s` + `22.69s` + `21.96s` + `30.01s`), `882.6 KiB` final MP4, `242.1–257.5 MiB` peak PSS per shot.
