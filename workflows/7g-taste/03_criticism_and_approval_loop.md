# 03 — Visual Criticism, Correction Caps & Final Approval

## 1. Automated Technical Checks (Gate Only — Never Judges Taste)
Use automated checks (`pytest`, `ffprobe`, diff/contrast/luma range scans) strictly to catch **broken renders**:
- Blank, black, NaN, or single-color frames.
- Clipped highlights (`> 1.0`) or dead/frozen sequential frames during active motion.
- Misaligned masks, dark matte fringes, or overlapping polygon alpha seams.

**Metrics cannot evaluate artistic beauty, story clarity, or stylistic authenticity.** Always inspect actual images via `tools/still.py` + image viewer.

A passing unit test never guarantees convincing physical grounding or spatial attachment—use temporary diagnostic overlays (surface rails, axle centers, contact ticks) across start/mid/end frames and keep overlays disabled in final renders.

## 2. Expressive Character & Scene Approval Sequence (Capped at Max 2 Correction Rounds)
1. **Establish Approved Character Identity:** Generate and inspect the character reference sheet before creating shot poses.
2. **Storyboard & Staging:** Lock `near / mid / far` depth tiers, shot progression, and emotional beats.
3. **Generate Major Key Poses:** Create key poses and expression/eye swaps strictly anchored to the reference sheet.
4. **Inspect Identity & Anatomy Consistency:** Check proportions, costume, hair silhouette, and line weight at `1:1` before animating.
5. **Animatic / Motion Preview:** Test lightweight pose-substitution vs cut-out rig motion on short strips (`--sheet`).
6. **Review Timing, Anticipation & Reaction:** Verify `twos`/`ones` holds, arcs, gaze lead, and follow-through (`0.25x` inspection).
7. **Render Hero Frames (`1080×1920`):** Compare side-by-side against `refs/` across value hierarchy, shadow hue, edge craft, and light integration.
8. **Render Draft MP4 & Bounded Correction:** Fix the single largest structural/artistic weakness per round (max `2` rounds). If a technique produces robotic motion or inconsistent anatomy, switch technique rather than adding particle/glow clutter.

## 3. Final Artistic Approval
- Technical completion (passing `pytest`, `ffprobe`, benchmarks) is necessary but **insufficient**.
- The **studio owner** retains sole final creative approval before rendering full-length `1080×1920` production MP4s.
