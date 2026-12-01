# 7G Chronicle — Film 005 Production Proposal
**Topic:** *"Why do steam trains have those moving metal rods?"*  
**Format:** Vertical `1080 × 1920` (9:16) YouTube Short | `24 FPS` | `~36 seconds` (`864` frames) | English launch (`en`), bilingual-ready for Hindi (`hi`) from the same visual master.

> **Disclaimer on Historical Accuracy:** Our visual locomotive (*"Akatsuki No. 7"*, 2-6-0 Mogul) is an original fictional anime design used strictly to illustrate universal real-world steam-locomotive linkage principles—not to represent a specific preserved historical prototype.

---

## 1. Fact-Checked Engineering Summary & Sources

### Key Mechanical Components (Distinguished Clearly)
1. **Cylinder & Piston:** High-pressure steam enters alternating ends of the fixed front cylinder, pushing the internal piston forward and backward along a strictly straight line.
2. **Piston Rod & Crosshead:** Because a wheel turns in a circle while the piston only moves linearly, the rigid piston rod terminates in a **crosshead** block sliding horizontally along fixed **guide bars** so sideways bending forces cannot damage the cylinder seals.
3. **Main Connecting Rod (`Main Rod`):** Links the linearly sliding crosshead to an offset **crankpin** on the primary (**main**) driving wheel—converting back-and-forth linear thrust into circular wheel torque (identical in principle to your shin driving a bicycle pedal).
4. **Coupling Rods (`Side Rods`):** Link the crankpin of the main driving wheel horizontally across to the crankpins of the remaining coupled driving wheels. This locks all driving wheels to turn in exact phase, multiplying traction weight across multiple axles so heavy trains do not spin helplessly on smooth steel rails. *(Note: On real locomotives, left- and right-side crankpins are offset by 90° "quartering" so one cylinder always has leverage when the other hits dead-center—worth a visual beat!)*

### Credible Reference Sources
- National Railway Museum (UK) — *Locomotion & Steam Locomotive Valve/Drive Collections*: https://www.railwaymuseum.org.uk/objects-and-stories
- Wikipedia / Engineering Reference — *Connecting Rod*, *Coupling Rod*, and *Steam Locomotive Components*:
  - https://en.wikipedia.org/wiki/Coupling_rod
  - https://en.wikipedia.org/wiki/Steam_locomotive_components
  - https://en.wikipedia.org/wiki/Crosshead

---

## 2. Concise English Narration Script (~88 words, ~35s paced)

> **[0–4s | Shot 1 — Hook]**  
> "Look under any classic steam train—why is there a whole orchestra of spinning metal rods outside the wheels?"
>
> **[4–11s | Shot 2 — Piston vs Wheel Problem]**  
> "Inside that brass front cylinder, steam only pushes a piston *back and forth* in a straight line. To roll forward, that linear push must spin a round wheel."
>
> **[11–20s | Shot 3 — Crosshead & Main Connecting Rod]**  
> "The sliding **crosshead** keeps the piston rod perfectly straight, while the heavy **main connecting rod** acts like your leg on a bicycle pedal—turning straight thrust into rotation."
>
> **[20–29s | Shot 4 — Coupling Rods & Traction]**  
> "One axle alone would slip on smooth steel rails. So **coupling rods** link every driving wheel together, spreading engine torque across all six wheels at once."
>
> **[29–36s | Shot 5 — Payoff]**  
> "And that's why every chuff of steam drives this mesmerizing mechanical dance—turning straight pressure into miles of momentum."

---

## 3. Shot-by-Shot Storyboard (`36.0s` / `864 Frames @ 24 fps`)

| Shot ID | Time / Frames | Framing & Visual Action | Primary Motion & Explainer Layer |
| :--- | :--- | :--- | :--- |
| **`s01_hook_wheel_dance`** | `0.0–4.0s` (`96f`) | Tight close tracking beside *Akatsuki No. 7*'s crimson driving wheels & rods slicing past sunlit sleepers (`1.00x` rail speed). | High-energy continuous side tracking; clean crank/rod stroke on rails + crisp exhaust puff; punchy animated kinetic title hook (*"WHY ALL THE METAL RODS?"*). |
| **`s02_cylinder_linear_push`** | `4.0–11.0s` (`168f`) | Camera pans slightly forward onto the gleaming brass front cylinder with a glowing painterly cutaway overlay inside the cylinder sleeve. | Alternate amber-white high-pressure steam pulses flood left/right chambers, driving piston & piston rod back and forth linearly (`sin(θ)` cutaway clarity). |
| **`s03_crosshead_and_main_rod`** | `11.0–20.0s` (`216f`) | Macro view of the sliding crosshead block + guide bar + main connecting rod joining the middle driver crankpin (`drv2`). | Slowed schematic beats isolate vertical vs horizontal components (`F_linear` vs `F_rotational` subtle hand-inked diagram arrows + subtle pedal analogy ghost arc). |
| **`s04_coupling_traction`** | `20.0–29.0s` (`216f`) | Medium side view spanning all 3 driving wheels: briefly contrasts uncoupled single-wheel slip micro-beat against full synchronized **coupling rod** lock across `drv1–drv3`. | Clean highlight ink glow isolates the horizontal coupling rod + crankpins locking all drivers cleanly along `GroundPath2D` rails; zero wheel slip once coupled. |
| **`s05_golden_valley_payoff`** | `29.0–36.0s` (`168f`) | Cuts back out to our sweeping locked golden-hour rural viaduct as locomotive + vintage coach glide rightward under wind-swaying meadow & sunset clouds. | Full rhythmic steam plume, wind-bent foreground grass, distant steam whistle + fading wind ambience; clean end card space for bilingual caption channel badge. |

---

## 4. Reusable Foundation vs Minimum New Requirements

### Reused Immediately from V0.2.4 – V0.2.6.1
- **Visual Assets:** `train_master_bg_wide_raw`, `side_scroll_countryside_raw`, `fg_grass_and_clouds_sheet_raw`, `loco_hull`, `loco_wheel_drive`, `loco_wheel_pony`, `coach_carriage`.
- **Engine Capabilities:** `hybrid_assets` (`asset_prep`), `env_motion` (5-tier parallax, root-anchored wind sway, cel-contoured steam plume), `spatial` (`GroundPath2D`, `AttachedFollower`, `solve_grounded_vehicle`), `mech` (`wheel_angle_from_distance`, `crank_pin_xy`, `connecting_rod_endpoints`, `draw_steel_rod_cel`), `LocalizedCel`, `apply_film_finishing`, and `core/audio.py` railway SFX.

### Minimum New Artwork Budget (3–4 Calls Only)
1. **Brass Cylinder Cutaway Diagram Plate (`#00ff00` / isolated overlay):** Hand-inked 1990s anime technical cutaway of the steam chest & piston chamber matching *Akatsuki No. 7*'s cylinder proportions.
2. **Painted Hand-Inked Callout Arrows & Minimal Label Icons (`#00ff00`):** Subtle curved parchment/brass callout indicators (no harsh sterile UI boxes) highlighting piston, crosshead, main rod, and coupling rod.
3. *(Optional)* **Tight 3/4 Wheel-Rim & Rail Contact Accent Detail:** Only if close-up shot `s03` needs zoomed texture sharpening beyond `loco_wheel_drive` `316×316` source resolution (or generate a `768×768` macro driver wheel hero plate!).

### Genuinely Missing Engine Utilities (Small, Focused)
1. **Caption & Bilingual Track Renderer (`core/captions.py` or `renderers/python2d/captions.py`):** Renders clean anime-friendly bottom/upper-safe-zone subtitles (matching YouTube Shorts 9:16 safe margins!) from declarative `captions_<lang>.json` / `.srt` timestamps without rebaking base animation pixels (`film` visual `.mkv` cache stays shared between `en` & `hi`!).
2. **Narration Mix Support in `core/audio.py`:** Duck ambient wind/steam bed smoothly (`sidechain-style gain envelope`) during active spoken narration timestamps from a local external `narration_<lang>.wav` + `AudioCue` timeline.

---

## 5. Lightweight Laptop Rendering & Bilingual Delivery Plan
- **Shared Immutable Video Master:** Render Shots 1–5 once under `--exec-profile laptop` (`workers=1`, chunked per-shot atomic `.mkv` cache in `out/`, expected cold time ~3–4 minutes at `1080×1920`, zero redundant re-renders when generating audio/caption tracks!).
- **Dual Language Mastering (`en` first, `hi` drop-in):** Overlay clean `en` or `hi` narration WAV + crisp anti-aliased burned-in Short captions (or sidecar `.srt` + clean UI-safe overlay) over the identical verified visual `.mkv` frames.

## 6. Acceptance Criteria (Creative + Factual)
1. Visual clarity of all 4 mechanical roles (`piston/rod`, `crosshead`, `main connecting rod`, `coupling rods`) proven on first watch even muted.
2. Zero wheel hover/slip across every shot (`GroundPath2D` surface-contact diagnostic pass mandatory).
3. Clean vertical Shorts safe-zone framing (captions clear bottom/right UI overlays).
4. Human review of `540×960` sound + English-captioned draft MP4 before final `1080×1920` production render.
