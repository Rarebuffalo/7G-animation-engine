# 03 — Visual Criticism, Correction Caps & Final Approval

## 1. Automated Technical Checks (Gate Only — Never Judges Taste)
Use automated checks (`pytest`, `ffprobe`, diff/contrast/luma range scans) strictly to catch **broken renders**:
- Blank, black, NaN, or single-color frames.
- Clipped highlights (`> 1.0`) or dead/frozen sequential frames during active motion.
- Misaligned masks, dark matte fringes, or overlapping polygon alpha seams.

**Metrics cannot evaluate artistic beauty, story clarity, or stylistic authenticity.** Always inspect actual images via `tools/still.py` + image viewer.

## 2. Visual Review Loop (Capped at Max 2 Correction Rounds)
1. **Render Hero Frame:** Generate full `1080×1920` hero still + `1:1` detail crop.
2. **Compare Side-by-Side vs `refs/`:** Name concrete visual differences in plain language (value hierarchy, shadow hue, edge craft, silhouette clarity, material depth).
3. **Fix Biggest Flaw (Round 1 -> Round 2):** Address the largest structural/artistic weakness per round.
4. **Hard Stop After Round 2:**
   - Do **not** endlessly add extra particles, glow, noise, or tweaks to compensate for an unsuitable rendering approach.
   - If the output still falls short after Round 2, halt iteration and ask the studio owner to either approve direction, supply a painted/Gemini hybrid plate (`tools/prepare_assets.py`), or switch rendering technique.

## 3. Final Artistic Approval
- Technical completion (passing `pytest`, `ffprobe`, benchmarks) is necessary but **insufficient**.
- The **studio owner** retains sole final creative approval before rendering full-length `1080×1920` production MP4s.
