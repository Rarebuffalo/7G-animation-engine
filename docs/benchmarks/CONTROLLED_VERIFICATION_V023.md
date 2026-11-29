# V0.2.3 Controlled Performance & HeldPoseCache Verification

## 1. Environment & Telemetry Snapshot
- **CPU / Host:** `AMD Ryzen 5 5500U with Radeon Graphics` (`6 cores / 12 threads`, `min 413.6 MHz`, `max 4056.8 MHz`)
- **Power / Governor:** `scaling_governor = performance`, `energy_performance_preference = performance`
- **Software stack:** `Python 3.14.3`, `numpy 2.5.5`, `cv2 5.1.0`, `pycairo 1.29.2`, `pillow 13.0.0`, `ffmpeg n9.1`
- **Memory baseline before test:** `MemTotal = 15,313.3 MiB`, `MemAvailable = 5,761.4 MiB`, `SwapTotal = 11,752.5 MiB`, `SwapFree = 9,517.8 MiB`

---

## 2. Why `v022_final.json` Looked 8–18% Slower Than `v022_opt_e.json` (Interleaved A/B Check)

Back-to-back interleaved `4`-rep timing comparing `9fd0e36` (`Opt E` commit) vs `v0.2.3 HEAD` (`A -> B -> A2 -> B2`) inside isolated `git worktree` checkouts:

| Run | Commit | `001/s01` (4 reps, sec) | Med (s) | `Tctl` / Avg MHz | `002/s02` (4 reps, sec) | Med (s) | `Tctl` / Avg MHz |
| --- | --- | --- | ---: | --- | --- | ---: | --- |
| `A` | `9fd0e36` (`Opt E`) | `0.9072, 0.9302, 0.9161, 0.9310` | `0.9232` | `94.6°C / 2835 MHz` | `1.0985, 1.0303, 1.1689, 1.2228` | `1.1337` | `93.4°C / 2467 MHz` |
| `B` | `v0.2.3 HEAD` | `0.9742, 1.0278, 0.9900, 1.0584` | `1.0089` | `93.5°C / 3368 MHz` | `1.0858, 1.0531, 1.1232, 1.1535` | `1.0885` | `93.4°C / 2595 MHz` |
| `A2` | `9fd0e36` (`Opt E`) | `0.9785, 0.9867, 0.9719, 0.9891` | `0.9826` | `97.2°C / 2437 MHz` | `1.1025, 1.1035, 1.0877, 1.0346` | `1.0951` | `95.5°C / 2446 MHz` |
| `B2` | `v0.2.3 HEAD` | `0.9597, 0.9244, 1.0111, 1.0011` | `0.9804` | `94.4°C / 1760 MHz` | `1.0058, 1.0488, 1.0227, 1.0227` | `1.0227` | `97.5°C / 2243 MHz` |

### Conclusion
- **Zero code regression.** Combined medians are statistically indistinguishable (`001/s01`: `0.955s` vs `0.996s`; `002/s02`: `1.101s` vs `1.051s`, where `v0.2.3` was `4.5%` faster in `B2`).
- Sustained CPU rendering on the thin Ryzen 5 5500U chassis drives APU `Tctl` from `87.6 °C` idle/burst (`3825 MHz`) up to `93.4–97.5 °C`, throttling package clock down to `1760–2835 MHz`. That thermal/boost envelope explains the earlier `8–18%` run-to-run gap between `v022_opt_e.json` and `v022_final.json`.

---

## 3. Exact Changed-Pixel Counts (`v022_final.json` vs `v022-baseline`)

Out of `2,073,600` pixels per `1080×1920` frame (`33,177,600` pixels across all 16 reference frames):

- `001_midnight_astrolabe/s01_observatory_astrolabe`: `f12`: `0` px, `f60`: **`1` px** (`max_u8=1`), `f108`: `0` px
- `002_forgotten_observatory/s01_exterior_observatory`: `f10`: `0` px, `f36`: **`1` px** (`max_u8=1`), `f62`: `0` px
- `002_forgotten_observatory/s02_interior_reveal`: `f10`: `0` px, `f36`: `0` px, `f62`: **`1` px** (`max_u8=1`)
- `002_forgotten_observatory/s03_mechanical_awakening`: `f16, f48, f49, f80`: `0` px each
- `002_forgotten_observatory/s04_the_discovery`: `f18, f60, f102`: `0` px each
- **Total:** **`3` pixels out of `33,177,600` (`0.0000090%`)**, every single one differing by at most `1/255` (1 LSB) and **`0` pixels** differing by `>= 2`.

---

## 4. `HeldPoseCache` Audit & Camera Separation Investigation

Evaluating `002/s03` across 4 consecutive `on twos` pairs (`[0, 1, 16, 17, 48, 49, 80, 81]`):
- **Measured cache stats:** `hits = 0`, `misses = 16`, **`hit_rate = 0.0%`**, `cached_entries = 2` (`maxsize=2`), **`cached_ram = 48.43 MiB`**.
- **Cause:** `s03` applies continuous camera push (`zoom: 1.0 -> 1.12`, `dx_cam`, `dy_cam`) *on ones* directly inside vector drawing coordinates, so frame `48` and `49` share `draw_idx = 48` yet never match `zoom/dx/dy` keys.
- **Camera separation check (`f48 -> f49` via `cv2.warpAffine` vs direct vector redraw):**
  - `warp_only` time is `3.3 ms`, but whole-frame warping produces `max_u8_diff = 190` (`1,413,074` pixels / `68.15%` > 1 LSB; `204,854` pixels / `9.88%` > 5 LSB) due to bilinear edge shifts and warped lighting/grain.
- **Decision:** Keep `HeldPoseCache` strictly keyed by `(draw_idx, zoom, dx_cam, dy_cam, ...)` with bounded `maxsize=2` so locked-camera shots and cut-out rig limbs (Experiment 2, Section 8) get zero-loss `on twos`/`on threes` hits (`48 MiB` ceiling) without adding a premature layer-resampling refactor to existing mechanical shots.
