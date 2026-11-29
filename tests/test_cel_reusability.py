"""Reusability verification: exercise Cel style pack + reusable graphics modules outside Midnight Astrolabe."""

from __future__ import annotations

import numpy as np

from core.cache import PlateCache
from core.compositor import over_premult
from core.context import RenderContext
from core.qa import save_still_png
from renderers.python2d import (
    Camera3D,
    LocalizedCel,
    apply_directional_and_ambient,
    coupled_angle,
    draw_cel_gear,
)
from style_packs.cel import CEL_DAYLIGHT_GOUACHE, CEL_NOCTURNAL_WARM_COOL


def test_cel_style_pack_reusable_independent_scene(tmp_path) -> None:
    style = CEL_DAYLIGHT_GOUACHE
    assert style.name != CEL_NOCTURNAL_WARM_COOL.name

    pc = PlateCache(tmp_path / "cache", "reusable_scene", "fp_reuse_v1")
    ctx = RenderContext(
        film_id="reusability_probe",
        shot_id="s_courtyard",
        shot_frames=24,
        film_seed=901,
        shot_seed_offset=1,
        width=360,
        height=640,
        fps=24,
        quality="draft",
        scale=360.0 / 1080.0,
        shot_fingerprint="fp_reuse_v1",
        cache=pc,
    )

    # 1. Reusable sky/clouds + stone + timber painted with CEL_DAYLIGHT_GOUACHE
    sky = style.paint_sky_clouds(ctx.width, ctx.height, ctx, seed=12, horizon_y_norm=0.58)
    stone_tex = style.paint_stone(256, 256, ctx, seed=34)
    timber_tex = style.paint_timber(256, 128, ctx, seed=56, plank_count=4)

    # 2. Reusable 3D pinhole camera projection of timber deck + stone wall
    cam = Camera3D.from_fov(
        eye=(0.2, -0.4, 1.35),
        target=(0.0, 3.5, 0.85),
        fov_vertical_deg=48.0,
        width=ctx.width,
        height=ctx.height,
    )
    deck_rgba = cam.warp_plane(
        timber_tex,
        p0=(-1.8, 1.4, 0.0),
        e1=(1.0, 0.0, 0.0),
        e2=(0.0, 1.0, 0.0),
        meters_w=3.6,
        meters_h=3.2,
    )
    wall_rgba = cam.warp_plane(
        stone_tex,
        p0=(-1.8, 4.6, 2.2),
        e1=(1.0, 0.0, 0.0),
        e2=(0.0, 0.0, -1.0),
        meters_w=3.6,
        meters_h=2.2,
    )
    comp = over_premult(sky, wall_rgba)
    comp = over_premult(comp, deck_rgba)
    comp = apply_directional_and_ambient(
        comp,
        ambient_hex=style.palette.shadow_ambient,
        ambient_strength=0.35,
        key_hex=style.palette.key_cool,
        key_strength=0.95,
    )

    # 3. Reusable LocalizedCel + mechanical gear on twos
    d = style.draw_index(5, role="prop")
    assert d == 4
    cel = LocalizedCel(90, 220, 180, 180, supersample=2)
    draw_cel_gear(
        cel,
        180.0,
        310.0,
        64.0,
        18.0,
        12,
        coupled_angle(ctx.time_sec(d), 24.0),
        lit_hex=style.materials.metal_lit,
        shadow_hex=style.materials.metal_shadow,
        rim_hex=style.materials.metal_rim,
        ink_hex=style.ink.ink_hex,
        ink_width=style.ink_width(ctx),
        draw_index=d,
        boil_amp=style.boil_amp(ctx),
    )
    comp = cel.composite_onto(comp)
    final_rgb = style.finish(comp, local_frame=5, ctx=ctx)

    assert final_rgb.shape == (640, 360, 3) and final_rgb.dtype == np.float32
    assert np.all(np.isfinite(final_rgb))
    out_png = save_still_png(final_rgb, tmp_path / "reusable_daylight.png")
    assert out_png.exists() and out_png.stat().st_size > 5000
