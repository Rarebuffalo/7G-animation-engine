# 7G Animation Engine — Vision

**Studio:** 7th Gear Studio  
**Primary Format:** 30–90 second vertical YouTube Shorts (`1080 × 1920`, `24 fps`), with multi-aspect support for landscape experiments (`1920 × 1080`).  
**Languages:** English and Hindi localization pipelines.

---

## 1. Purpose

7G Animation Engine is an original, reusable, deterministic, code-driven animation studio built to produce high-craft animated short films locally without proprietary GUI animation suites or generative AI video models.

Instead of prompting an AI to output pixels or one-off HTML files, coding agents and human creators operate on a shared, modular production system:
- **Stories and art direction live in explicit film projects**, not hardcoded inside engine internals.
- **Core production infrastructure** (timeline, deterministic seeding, camera math, caching, compositing, audio bus, QA, MP4 export) is written once and reused across every film.
- **Rendering backends and visual style packs** remain decoupled from the core so the studio can evolve from procedural 2D cel/gouache painting into stylized 3D worlds, mechanical explainers, historical documentaries, and hybrid static-art animation.

---

## 2. Long-Term Capabilities

1. **Multi-Backend Rendering:**
   - **Python 2D (`python2d`)** — Primary Phase 1–2 backend (`numpy`, `opencv`, `pycairo`, `Pillow`) for procedural painting, tapered ink cels, 3D-projected perspective planes, and 35mm film finishing.
   - **Browser 3D / Canvas (`threejs`, `canvas2d`)** — Future backend for score-driven 3D dioramas, interactive previews, and web-rendered motion graphics.
2. **Modular Style Packs:**
   - *Cel* (hand-inked, gouache-painted anime aesthetic)
   - *Ink* (high-contrast manga brushwork, screentones, smears, impact frames)
   - *Chronicle* (animated historical maps, documents, archival cuts)
   - *Mechanica* (exploded diagrams, gears, linkages, scientific simulations)
   - *World* (stylized 3D environments)
   - *Hybrid* (static artwork or human/AI illustrations driven by deterministic code cameras, lighting, particles, and timing)
3. **Bilingual Audio & Narration:**
   - Support recorded human voiceovers (0% AI) alongside local neural TTS (e.g., Piper English & Hindi voices), synchronized music/SFX buses, and frame-accurate word/phrase captions.
4. **Agent-Operated Production Studio:**
   - Model-independent workflows (`AGENTS.md` + role contracts) so human direction pairs cleanly with coding agents (Gemini, Claude, Codex, or others) executing structured shot briefs and visual 1:1 pixel QA loops.

---

## 3. Non-Negotiable Principles

- **Style-Independent Core:** Timeline, caching, color compositing, export, and QA never depend directly on Cairo, OpenCV, or any particular art style.
- **Linear-Light Color Pipeline:** Standard palettes/artwork are interpreted as sRGB, converted to linear RGB (`float32` premultiplied RGBA) for compositing and lighting, explicitly converted to sRGB for stills, and converted/tagged as BT.709 for MP4 video output.
- **Canonical 24 FPS Timeline:** All quality profiles preserve identical shot durations and canonical 24 FPS frame counts; reduced-FPS preview sampling is deferred until an explicit time-mapping contract exists.
- **Order-Independent Determinism:** Every random stream is derived deterministically from `(film_seed, shot_id, namespace, frame/object_id)` via SHA-256—never via shared mutable RNG state or Python's built-in `hash()`.
- **Original Clean-Room Code & IP:** Learn engineering patterns from reference repositories without copying unlicensed source code, copyrighted characters, or fan-film assets.
- **Modular Shots & Selective Re-Rendering:** Shots render and cache independently; fixing one 3-second shot never forces re-rendering an entire film.
- **Lightweight Local Execution:** Sequential rendering (`workers=1`) is the safe initial default on mid-range Linux hardware (`Ryzen 5 5500U`, ~5 GiB free RAM), with bounded queues, direct FFmpeg streaming, and configurable multiprocessing.
- **Build Technology Alongside Films:** Every milestone validates itself through an engineering smoke test (`V0.1`), artistic benchmark (`V0.2`), or complete short film (`V0.3+`).
