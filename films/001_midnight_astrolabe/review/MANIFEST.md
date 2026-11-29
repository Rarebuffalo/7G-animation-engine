# 001_midnight_astrolabe — Visual Review Package

All review outputs generated natively via `7g-animation-engine` (100% procedural Python 2D + PyCairo + NumPy + OpenCV + linear-light compositing + FFmpeg `zscale` BT.709 encoding).

## Directory Layout

- `studies/` — Stage A vertical composition studies (`540×960`, `f=48`, `preview`):
  - `study_a_centered_arch.png`: Symmetrical low-angle gothic arch framing centered astrolabe.
  - `study_b_three_quarter.png`: **Selected composition** — three-quarter observatory layout with upper-right moonlight arch opening, anchor brass astrolabe, warm left oil lantern, and perspective oak bench.
  - `study_c_intimate_closeup.png`: Tighter `38°` FOV close-up (rejected due to clipped cradle & moon occlusion).
- `hero/` — Stage B full `1080×1920` hero still (`f=60`, `production`) across visual passes:
  - `hero_pass0.png`: Initial baseline render.
  - `hero_pass1.png`: Pass 1 (perceptual silver-halide grain fix, fixed hollow engraved rings & spoke cutouts, layered night clouds + stars, extended timber bench).
  - `hero_pass2.png`: Pass 2 (**final** — carved stone sill & radial voussoir blocks, open skeletonized outer gear spokes, two-tier pedestal with trunnion bearings, faceted bevel pointer + hub cap, stepped three-zone oil lantern).
- `crops/` — `1:1` actual-pixel crops of stonework, gear teeth/ink edges, oil lantern, and timber/contact shadows (`pass0_*`, `pass1_*`, `pass2_*`).
- `sheets/` — Stage C/D sequential motion verification sheets (`360×640`, `draft`):
  - `sheet_macro_0_120_10.png`: Macro timeline progression (`f0..f110`, step `10`) showing camera push-in, parallax, and rotation.
  - `sheet_twos_48_64_1.png`: Consecutive frames (`f48..f63`, step `1`) proving `on twos` mechanical exposure paired with smooth `on ones` 3D push-in and zero temporal jitter.
- `draft/` — Complete 5s `360×640` `24fps` draft MP4 (`001_midnight_astrolabe_draft.mp4`).
- `production/` — Final 5s `1080×1920` `24fps` BT.709 production MP4 (`001_midnight_astrolabe_production.mp4`).
