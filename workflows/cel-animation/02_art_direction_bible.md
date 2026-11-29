# 02 — Art Direction & Style Bible

## 1. Visual Target
Traditional Japanese theatrical cel animation:
- **Gouache-painted environments** with directional brushwork, multiscale pigment variation, and soft atmospheric depth.
- **Tapered organic ink outlines** (`LocalizedCel` at 2× localized supersampling) with hard-edged cel shadows.
- **Colored shadows:** Shadows shift toward deep indigo, violet, or warm umber—never flat gray or pure `#000000` black.
- **Warm/cool contrast:** Pair cool directional sky/moonlight against localized warm amber practicals (lanterns, candles, embers).

## 2. Anti-Patterns (Strictly Forbidden)
- Flat uniform digital fills or generic CSS/HTML vector shapes.
- Sterile straight rulers or symmetrical tunnel framing (`cx = 0.5` dead-center without visual weight balance).
- Neon/cyberpunk oversaturated gradients.
- Repetitive tiled procedural noise or high-aspect-ratio striping.
- Excessive bloom soup or heavy grain hiding weak drawing/composition.
- Flickering ink lines caused by changing random seeds on every frame instead of held drawing index `d`.
