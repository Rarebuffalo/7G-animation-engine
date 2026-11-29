# 7G Animation Engine — Roadmap & Benchmarks

---

## 1. Phased Milestones

| Phase | Milestone | Scope & Deliverables | Verification Gate |
| :--- | :--- | :--- | :--- |
| **Phase 1** | **Architecture & Foundation Docs** | Environment audit, reference repo audit, architecture docs, `AGENTS.md`. | Architecture approved by producer. |
| **Phase 2 (`V0.1`)** *(Active)* | **Core MVP & Engineering Smoke Test** | Isolated `uv` env (`pyproject.toml`, `uv.lock`, `.python-version`), `core/` (manifest, timeline, linear-light color, compositor, SHA-256 RNG, two-tier atomic cache, FFmpeg/FFprobe exporter, QA crops/sheets), minimal `renderers/python2d/`, CLI tools, `pytest` suite, and `films/000_core_smoke_test/`. | All 15 mandatory V0.1 acceptance tests pass; `draft` & `production` (`1080×1920 @ 24fps`) MP4s verified with `ffprobe`, benchmarked across 1/2/4 workers, and visually inspected. |
| **Phase 3 (`V0.2`)** *(Pending V0.1 review)* | **Artistic Engine & *The Midnight Astrolabe*** | Procedural gouache brushwork, tapered Catmull-Rom ink cels with `boil`, 3D pinhole `Camera3D` projection, directional shadows, foreground disc bokeh, halation, and the 5-second *Midnight Astrolabe* artistic benchmark. | 1:1 pixel crop audit and motion review against studio quality bar. |
| **Phase 4 (`V0.3`)** | **First Complete 30–45s Short** | Modular multi-shot narrative short, reusable prop/character rigs, style pack extraction. | End-to-end YouTube-ready vertical Short. |
| **Phase 5 (`V0.4`)** | **Bilingual Audio & Subtitles** | Audio bus, human VO + local Piper TTS (`en_US` + `hi_IN`), voice ducking, SFX sync, captions. | Bilingual English & Hindi builds from one film config. |
| **Phase 6 (`V0.5`)** | **Hybrid Static-Art Pack** | Lighting, parallax, and particle animation over transparent illustrated plates. | Hybrid workflow Short. |
| **Phase 7 (`V0.6+`)** | **Three.js Backend & Agent Workflows** | Linux Chromium + FFmpeg Three.js backend and role-based workflow specs. | Cross-backend film verification. |

---

## 2. V0.1 Engineering Smoke Test (`films/000_core_smoke_test/`)

Purpose: Exercise the entire V0.1 core pipeline without premature character rigs or advanced painterly shaders.

- **Duration:** `5.0 seconds` (`120` canonical frames @ `24 fps`)
- **Structure:** Two independently renderable shots joined by a direct cut at frame `60`:
  - `s01_gear_field` (`60` frames, `0..59`): Cool slate-indigo cached gradient/grid background plate + rotating mechanical brass gear (`PyCairo` vector -> linear premult RGBA) + deterministic seeded drifting particles (`ctx.rng("particles", object_id=i)`).
  - `s02_reverse_pulse` (`60` frames, `60..119`): Warm amber-charcoal cached background plate + counter-rotating dual-ring mechanical hub + independent seeded ascending ember particles.
- **API Coverage:** Exercises `film.json` validation, `Timeline`, `RenderContext` stateless SHA-256 RNG streams, `PlateCache` reuse across frames, `ShotCache` per-shot MKV caching, linear-light premultiplied compositing, `still.py` crops/sheets, and `assemble.py` `1080×1920 @ 24fps` BT.709 MP4 verification.

---

## 3. V0.2 Artistic Benchmark (Deferred Until V0.1 Sign-Off): *The Midnight Astrolabe*

Preserved for Phase 3 (`V0.2`):
- Stone observatory arch and night clouds.
- Rotating brass mechanical astrolabe.
- Warm amber oil lantern against cool moonlight.
- Cinematic 3D perspective and foreground depth.
- Atmospheric dust motes.
- Traditional anime timing ("on twos"/"on threes") and slow 24 FPS camera movement.
