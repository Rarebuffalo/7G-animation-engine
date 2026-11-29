# 7G Animation Engine — Production Contract

This contract governs how human producers and AI coding agents collaborate on any film inside `films/<film_id>/`.

---

## 1. Ownership & Isolation Boundaries

| Role / Lane | Owns | Must NOT Modify Unrequested |
| :--- | :--- | :--- |
| **Core Architect** | `core/`, `tools/`, `tests/` | Film-specific `shots/` |
| **Backend Engineer** | `renderers/<backend>/` | `core/` public interfaces without migration |
| **Director / Storyboard** | `films/<id>/film.json`, `docs/` | `core/`, `renderers/` |
| **Shot Animator** | `films/<id>/shots/<shot_id>.py` | Other shots' files, `core/`, `renderers/` |
| **QA Reviewer** | `films/<id>/qa/` inspection reports | Engine internals |

Core (`core/`) must remain strictly independent of `renderers/` (no `cairo` or `cv2` imports in `core/`).

---

## 2. Shot Module Interface & Frame Contract

Every shot module `films/<film_id>/shots/<shot_id>.py` MUST:
1. Implement `Shot.setup(self, ctx: RenderContext, params: dict) -> None` and `Shot.frame(self, local_frame: int, ctx: RenderContext) -> np.ndarray`.
2. Be **100% pure, order-independent, and worker-safe**:
   - `frame(local_frame, ctx)` must depend solely on `local_frame`, `ctx`, and immutable cached/prepared data from `setup()`.
   - Never use shared mutable RNG state or Python's built-in `hash()`. Derive all random generators via `ctx.rng(namespace, frame=..., object_id=...)`.
   - Never mutate or return a shared persistent array buffer across frames.
3. Obey the **Frame Output Contract**:
   - Return `np.ndarray` of shape `(ctx.height, ctx.width, 3)`, `dtype=np.float32`, finite **linear RGB** values (typically `[0.0, 1.0]`).
   - Any intermediate RGBA compositing layers must be premultiplied **linear RGBA `float32`** `(H, W, 4)`.
4. Respect resolution independence: scale coordinates, strokes, and radii from `ctx.width`, `ctx.height`, and `ctx.scale` so `draft`, `preview`, and `production` render identical framing and identical canonical 24 FPS frame counts.

---

## 3. Two-Tier Caching & Atomic Write Rules

1. **Plate / Asset Cache (`ctx.cache.get_or_build_plate(...)`):**
   Hash incorporates film/shot config, resolution, profile, deterministic seed, shot source hash, conservative shared-engine fingerprint, and referenced asset file hashes.
2. **Completed-Shot Cache (`out/<shot_id>.mkv` + `.meta.json`):**
   Hash incorporates all plate/shot inputs plus FFmpeg encoding parameters (`codec`, `crf`, `preset`, `pix_fmt`, `fps`, `color_pipeline`).
3. **Atomic Writes:**
   All cache artifacts and rendered videos must be written to a temporary file first and atomically promoted (`os.replace`) only upon verified completion. Interrupted runs must never leave valid cache metadata.
4. **Selective Re-Rendering:**
   Editing one shot's file or `params` invalidates only that shot's caches; unrelated shots remain cached when shared core/renderer sources are unchanged.

---

## 4. Mandatory Visual Quality Assurance (QA) Protocol

A shot or benchmark is **not** complete until:
1. All automated `pytest` unit and integration tests pass inside the `uv` environment.
2. Representative frames from every shot are rendered via `tools/still.py` and visually inspected as full PNGs and `1:1` actual-pixel crops (`--crop`).
3. Sequential strips (`--sheet`) confirm smooth motion and clean shot cuts.
4. Final MP4 exports are verified with `ffprobe` for exact dimensions, FPS, canonical frame count, pixel format, and BT.709 color metadata.

---

## 5. Clean-Room & Legal Compliance

- Never copy code, geometry tables, palettes, or audio synthesizers from unlicensed external repositories.
- Never include third-party copyrighted characters or assets.
- All code and test fixtures must be original.
