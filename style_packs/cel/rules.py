"""Style-independent 7G Cel configuration, color conventions, ink rules, and material presets."""

from __future__ import annotations

from dataclasses import dataclass

from core.context import RenderContext
from renderers.python2d.lighting import apply_film_finishing
from renderers.python2d.paint import (
    paint_aged_brass,
    paint_aged_timber,
    paint_night_clouds,
    paint_weathered_stone,
)
from renderers.python2d.timing import quantize_exposure


@dataclass(frozen=True)
class CelPalette:
    """Color script enforcing colored shadows (never muddy gray/black) and restrained saturation."""

    ink_warm_dark: str
    shadow_deep: str
    shadow_ambient: str
    key_cool: str
    accent_warm: str
    accent_core: str
    sky_horizon: str
    cloud_tones: tuple[str, str, str]


@dataclass(frozen=True)
class CelInkRules:
    """Tapered variable-width PyCairo line conventions."""

    ink_hex: str = "#1a1529"
    base_width_px_1080: float = 2.8
    boil_amp_px_1080: float = 0.35
    supersample: int = 2
    taper_start: float = 0.35
    taper_end: float = 0.35


@dataclass(frozen=True)
class CelTimingRules:
    """Independent artistic exposure rules layered on top of canonical 24 FPS."""

    camera_exposure: int = 1
    foreground_prop_exposure: int = 2
    distant_ambient_exposure: int = 3


@dataclass(frozen=True)
class CelMaterialPresets:
    """Generic material palette presets usable across any architectural/mechanical film."""

    stone_base: str
    stone_warm: str
    stone_mortar: str
    stone_moss: str
    timber_base: str
    timber_highlight: str
    timber_seam: str
    metal_lit: str
    metal_shadow: str
    metal_rim: str
    metal_patina: str


@dataclass(frozen=True)
class CelFinishing:
    """Restrained 35mm optical finishing parameters."""

    halation_thresh: float = 0.70
    halation_amt: float = 0.14
    grain_amt: float = 0.015
    vignette_amt: float = 0.22
    fg_bokeh_radius_1080: float = 7.5
    fg_chromatic_px_1080: float = 0.85


@dataclass(frozen=True)
class CelStylePack:
    """Complete reusable 7G Cel style pack independent of any specific scene."""

    name: str
    palette: CelPalette
    ink: CelInkRules
    timing: CelTimingRules
    materials: CelMaterialPresets
    finishing: CelFinishing

    def ink_width(self, ctx: RenderContext, weight_mult: float = 1.0) -> float:
        return max(1.0, self.ink.base_width_px_1080 * ctx.scale * weight_mult)

    def boil_amp(self, ctx: RenderContext) -> float:
        # Keep draft lines crisp without sub-pixel noise exaggeration
        if ctx.quality == "draft":
            return 0.0
        return self.ink.boil_amp_px_1080 * ctx.scale

    def bokeh_radius(self, ctx: RenderContext) -> float:
        return max(1.2, self.finishing.fg_bokeh_radius_1080 * ctx.scale)

    def draw_index(self, local_frame: int, role: str = "prop") -> int:
        if role == "camera":
            exp = self.timing.camera_exposure
        elif role == "ambient":
            exp = self.timing.distant_ambient_exposure
        else:
            exp = self.timing.foreground_prop_exposure
        return quantize_exposure(local_frame, exp)

    def paint_stone(self, w: int, h: int, ctx: RenderContext, seed: int = 101):
        return paint_weathered_stone(
            w,
            h,
            ctx.scale,
            seed=seed,
            base_hex=self.materials.stone_base,
            warm_hex=self.materials.stone_warm,
            mortar_hex=self.materials.stone_mortar,
            moss_hex=self.materials.stone_moss,
        )

    def paint_timber(self, w: int, h: int, ctx: RenderContext, seed: int = 202, plank_count: int = 6):
        return paint_aged_timber(
            w,
            h,
            ctx.scale,
            seed=seed,
            base_hex=self.materials.timber_base,
            highlight_hex=self.materials.timber_highlight,
            seam_hex=self.materials.timber_seam,
            plank_count=plank_count,
        )

    def paint_brass(self, w: int, h: int, ctx: RenderContext, seed: int = 303):
        return paint_aged_brass(
            w,
            h,
            ctx.scale,
            seed=seed,
            bright_hex=self.materials.metal_rim,
            mid_hex=self.materials.metal_lit,
            patina_hex=self.materials.metal_patina,
        )

    def paint_sky_clouds(
        self,
        w: int,
        h: int,
        ctx: RenderContext,
        seed: int = 404,
        horizon_y_norm: float = 0.68,
        moon_center: tuple[float, float] = (0.62, 0.24),
    ):
        return paint_night_clouds(
            w,
            h,
            ctx.scale,
            seed=seed,
            horizon_y_norm=horizon_y_norm,
            moon_center=moon_center,
        )

    def finish(self, linear_rgb, local_frame: int, ctx: RenderContext):
        # Scale grain subtly down in tiny draft previews so detail remains legible
        grain = self.finishing.grain_amt * (0.75 if ctx.quality == "draft" else 1.0)
        return apply_film_finishing(
            linear_rgb,
            frame_idx=local_frame,
            seed=ctx.film_seed + ctx.shot_seed_offset,
            scale=ctx.scale,
            halation_thresh=self.finishing.halation_thresh,
            halation_amt=self.finishing.halation_amt,
            grain_amt=grain,
            vignette_amt=self.finishing.vignette_amt,
        )


CEL_NOCTURNAL_WARM_COOL = CelStylePack(
    name="cel_nocturnal_warm_cool",
    palette=CelPalette(
        ink_warm_dark="#181326",
        shadow_deep="#1c1b36",
        shadow_ambient="#2c325e",
        key_cool="#9eb8eb",
        accent_warm="#ffa947",
        accent_core="#ffe4ad",
        sky_horizon="#4b5891",
        cloud_tones=("#283164", "#5966a3", "#aab6e6"),
    ),
    ink=CelInkRules(),
    timing=CelTimingRules(),
    materials=CelMaterialPresets(
        stone_base="#4a5172",
        stone_warm="#686074",
        stone_mortar="#21233a",
        stone_moss="#364f4a",
        timber_base="#583a2c",
        timber_highlight="#7b533c",
        timber_seam="#23171b",
        metal_lit="#c9933c",
        metal_shadow="#4e3424",
        metal_rim="#fae093",
        metal_patina="#395249",
    ),
    finishing=CelFinishing(),
)


CEL_DAYLIGHT_GOUACHE = CelStylePack(
    name="cel_daylight_gouache",
    palette=CelPalette(
        ink_warm_dark="#261d24",
        shadow_deep="#49456b",
        shadow_ambient="#6c6d94",
        key_cool="#fff2d6",
        accent_warm="#e8a156",
        accent_core="#fff7df",
        sky_horizon="#a8c9cf",
        cloud_tones=("#8a7ba6", "#f3c9a6", "#fff1d4"),
    ),
    ink=CelInkRules(ink_hex="#261d24", base_width_px_1080=2.4),
    timing=CelTimingRules(),
    materials=CelMaterialPresets(
        stone_base="#998f94",
        stone_warm="#c2aa93",
        stone_mortar="#5c5264",
        stone_moss="#5e6b4c",
        timber_base="#78523a",
        timber_highlight="#a37451",
        timber_seam="#382524",
        metal_lit="#d19d47",
        metal_shadow="#61422c",
        metal_rim="#ffe7a6",
        metal_patina="#4a6357",
    ),
    finishing=CelFinishing(halation_amt=0.10, grain_amt=0.012, vignette_amt=0.14),
)
