"""Behavioral tests for N7 v4 scene synthesis: radial Stage3 gain and M4.3 primitives."""
from __future__ import annotations

from dataclasses import replace
import torch

from n7.scenes import STAGE3_CORNER_GAIN_RANGE, make_scenes, random_scenes
from n7.simulate import N7Simulator, SimulatorConfig


def _blank_source(config: SimulatorConfig, batch: int = 1, value: float = 0.22) -> torch.Tensor:
    return torch.full((batch, 3, config.source_side, config.source_side), value, dtype=torch.float32)


def test_radial_stage3_gain_couples_to_field_radius_and_isolates_camera_radiance():
    cfg = SimulatorConfig(native_size=32, context=0, night_probability=0.5)
    params = random_scenes(cfg, 1024, "cpu", 71053)
    r = params["field_radius"]
    s3 = params["stage3_gain"]
    base = params["base_display_gain"]
    gain = params["display_gain"]

    assert bool(((s3 >= 1.0) & (s3 <= STAGE3_CORNER_GAIN_RANGE[1])).all())
    torch.testing.assert_close(gain, base * s3, rtol=1e-6, atol=1e-6)
    assert float(s3[r < 0.12].max()) < 1.08
    assert float(s3[r > 0.90].median()) > 3.6

    small_cfg = SimulatorConfig(native_size=32, context=0, red_lamp_probability=0.,
                                window_bars_probability=0., thin_structure_probability=0.)
    rgb = _blank_source(small_cfg, 2)
    p = random_scenes(small_cfg, 2, "cpu", [51, 52])
    s_on = make_scenes(rgb, True, small_cfg, p)
    s_unit = make_scenes(rgb, True, small_cfg, dict(p, display_gain=torch.ones_like(p["display_gain"])))
    for key in ("background", "reference_scene", "target"):
        assert torch.equal(s_on[key], s_unit[key])
    torch.testing.assert_close(
        s_on["camera_to_linear"],
        s_unit["camera_to_linear"] * p["display_gain"][:, None, None],
        rtol=1e-6,
        atol=1e-6,
    )


def test_m43_red_saturated_green_unclipped_local_lamps_cover_warm_magenta_and_blue_hdr():
    cfg = SimulatorConfig(
        native_size=64, context=0, scene_family="natural", camera_response=True,
        night_probability=1.0, hdr_probability=1.0, red_lamp_probability=1.0,
        window_bars_probability=0.0, thin_structure_probability=0.0,
        occlusion_probability=0.0, nonrigid_probability=0.0, registration_provider="ideal",
    )
    sim = N7Simulator(cfg)
    rgb = _blank_source(cfg, 24, value=0.05)
    seeds = list(range(900, 924))
    p = random_scenes(cfg, len(seeds), "cpu", seeds)
    assert p["labels"]["red_lamp"].all() and p["labels"]["highlight"].all()

    scene = make_scenes(rgb, True, cfg, p)
    unclipped = scene["target"]  # [B, 3, 128, 128] before simulator per-channel white clamp
    # Every sample must contain a multi-pixel HDR colored neon core (R or B in [1.2, 10.5]) with unclipped G < 0.85.
    r_peaks, b_peaks = [], []
    for i in range(len(seeds)):
        rb_max = torch.maximum(unclipped[i, 0], unclipped[i, 2])
        peak = float(rb_max.max())
        assert 1.20 <= peak <= 10.55
        core = rb_max >= max(1.15, 0.90 * peak)
        assert int(core.sum()) >= 8
        g_core = unclipped[i, 1][core]
        assert float(g_core.min()) >= 0.20 and float(g_core.max()) <= 0.86
        r_peaks.append(float(unclipped[i, 0][core].mean()))
        b_peaks.append(float(unclipped[i, 2][core].mean()))

    r_arr = torch.tensor(r_peaks)
    b_arr = torch.tensor(b_peaks)
    # Must span high-headroom (> 4x) R-clipped warm/magenta lamps AND saturated electric-blue neon (B > 1.2, R < 0.85).
    assert bool((r_arr > 4.0).any())
    assert bool(((r_arr > 1.2) & (b_arr < 0.40)).any())  # warm red/amber
    assert bool(((r_arr > 1.2) & (b_arr > 0.48)).any())  # magenta/pink
    assert bool(((b_arr > 1.2) & (r_arr < 0.85)).any())  # electric blue neon

    # Captured sensor observations clip R or B to white (1.0) while Green stays uncensored (< 0.90).
    sample = sim.sample(rgb[:4], seed=seeds[:4], source_linear=True)
    assert not sample["labels"]["ordinary_natural"].any()
    assert ((sample["target"][:, 0] == 1.0) | (sample["target"][:, 2] == 1.0)).any()
    assert float(sample["target"][:, 1].max()) < 0.90


def test_m43_thin_dark_bars_across_bright_windows_preserve_isolated_fixtures():
    # Isolated bright_window fixture defaults to zero bars so boundary/highlight validation masks stay pure.
    pure_cfg = SimulatorConfig(native_size=64, context=0, scene_family="bright_window", highlight_mode="all")
    assert pure_cfg.window_bars_probability == 0.0
    pure_p = random_scenes(pure_cfg, 4, "cpu", 101)
    pure_scene = make_scenes(_blank_source(pure_cfg, 4), True, pure_cfg, pure_p)
    win_mask = pure_scene["highlight_mask"][:, 0]
    assert float(pure_scene["target"][0, 1][win_mask[0]].min()) > 1.35

    # Explicit window_bars_probability=1.0 places 1.5-3.5 native-px dark bars inside the over-white window.
    bar_cfg = replace(pure_cfg, highlight_mode=None, window_bars_probability=1.0, red_lamp_probability=0.0)
    bar_p = random_scenes(bar_cfg, 6, "cpu", 202)
    assert bar_p["labels"]["window_bars"].all()
    assert bool(((bar_p["bar_width"] >= 1.5) & (bar_p["bar_width"] <= 3.5)).all())
    bar_scene = make_scenes(_blank_source(bar_cfg, 6), True, bar_cfg, bar_p)
    for i in range(6):
        w_vals = bar_scene["target"][i, 1][bar_scene["highlight_mask"][i, 0]]
        assert float(w_vals.max()) > 1.01
        assert 0.03 <= float(w_vals.min()) < 0.15
        dark_frac = float((w_vals < 0.30).float().mean())
        assert 0.03 < dark_frac < 0.50


def test_m43_thin_wires_sharp_corners_and_narrow_gap_parallel_strokes_and_batch_parity():
    cfg = SimulatorConfig(
        native_size=96, context=0, scene_family="natural", camera_response=False,
        exposure_ev=0.0, night_probability=0.0, hdr_probability=0.0,
        thin_structure_probability=1.0, red_lamp_probability=0.0, window_bars_probability=0.0,
        occlusion_probability=0.0, nonrigid_probability=0.0, registration_provider="ideal",
    )
    sim = N7Simulator(cfg)
    seeds = [301, 302, 303, 304]
    rgb = _blank_source(cfg, len(seeds), value=0.20)
    p = sim.parameters(len(seeds), seed=seeds)
    assert p["labels"]["thin_structure"].all()
    # Thin-structure samples are excluded from ordinary_natural so real-distribution gates remain pure.
    assert not p["labels"]["ordinary_natural"].any()

    scene = make_scenes(rgb, True, cfg, p)
    target = scene["target"]  # [4, 3, 192, 192]
    assert float(target.max()) <= 0.92 + 1e-6 and float(target.min()) >= 0.0

    # Verify the parallel-stroke badge has 3 distinct dark strokes separated by 2 bright narrow gaps (2-3 rendered px).
    for i in range(len(seeds)):
        # Sample along the badge's perpendicular stroke axis through its exact centre in 2x coordinates.
        scx = p["stroke_centre"][i, 0].item() * cfg.observed_size
        scy = p["stroke_centre"][i, 1].item() * cfg.observed_size
        ang = p["stroke_angle"][i].item()
        half_span = 1.5 * p["stroke_width"][i].item() + p["stroke_gap"][i].item() + 1.0
        t = torch.linspace(-half_span, half_span, 65)
        qx = (scx + t * torch.cos(torch.tensor(ang))) * 2.0 + 0.5
        qy = (scy + t * torch.sin(torch.tensor(ang))) * 2.0 + 0.5
        ix = qx.round().long().clamp(0, target.shape[-1] - 1)
        iy = qy.round().long().clamp(0, target.shape[-2] - 1)
        profile = target[i, 1, iy, ix]
        hi, lo = float(profile.max()), float(profile.min())
        assert hi > 2.5 * lo
        mid = 0.5 * (hi + lo)
        is_dark = (profile < mid).int().tolist()
        # Count contiguous dark stroke runs along the scanline across the plate: must be exactly 3!
        transitions_into_dark = sum(
            1 for prev, curr in zip([0] + is_dark[:-1], is_dark) if prev == 0 and curr == 1
        )
        assert transitions_into_dark == 3, f"expected 3 separated strokes, got {transitions_into_dark}: {profile.tolist()}"

        # Batch vs singleton exact parity.
        single_p = sim.parameters(1, seed=[seeds[i]])
        single_scene = make_scenes(rgb[i:i + 1], True, cfg, single_p)
        assert torch.equal(target[i:i + 1], single_scene["target"])

        # Verify sharp 2D corner vertex has positive 2D structure-tensor minor eigenvalue (unlike 1D straight edges),
        # and isolated wire has narrow 1-2 native-px (<= 4.5 2x-site) cross-section.
        vx_2x = int(round(p["corner_vertex"][i, 0].item() * cfg.observed_size * 2.0))
        vy_2x = int(round(p["corner_vertex"][i, 1].item() * cfg.observed_size * 2.0))
        patch = target[i, 1, max(0, vy_2x - 8):vy_2x + 9, max(0, vx_2x - 8):vx_2x + 9]
        gx = patch[:, 2:] - patch[:, :-2]
        gy = patch[2:, :] - patch[:-2, :]
        j_xx = float((gx[1:-1, :] ** 2).sum())
        j_yy = float((gy[:, 1:-1] ** 2).sum())
        j_xy = float((gx[1:-1, :] * gy[:, 1:-1]).sum())
        det = j_xx * j_yy - j_xy * j_xy
        trace = j_xx + j_yy
        lambda_min = 0.5 * (trace - max(trace * trace - 4.0 * det, 0.0) ** 0.5)
        assert lambda_min > 1e-3

        wcx = p["wire_centre"][i, 0].item() * cfg.observed_size
        wcy = p["wire_centre"][i, 1].item() * cfg.observed_size
        wang = p["wire_angle"][i].item()
        s = torch.linspace(-5.0, 5.0, 41)  # 0.25 native-px = 0.5 2x-site steps normal to wire
        wqx = (wcx - s * torch.sin(torch.tensor(wang))) * 2.0 + 0.5
        wqy = (wcy + s * torch.cos(torch.tensor(wang))) * 2.0 + 0.5
        wix = wqx.round().long().clamp(0, target.shape[-1] - 1)
        wiy = wqy.round().long().clamp(0, target.shape[-2] - 1)
        w_prof = (target[i, 1, wiy, wix] - 0.20).abs()
        peak_w = float(w_prof.max())
        assert peak_w > 0.04
        fwhm_native = float((w_prof >= 0.5 * peak_w).float().sum()) * 0.25
        assert 0.50 <= fwhm_native <= 2.25


def test_default_mixed_training_recipe_activates_all_m4_events_and_keeps_ordinary_disjoint():
    cfg = SimulatorConfig(native_size=32, context=8)
    assert cfg.occlusion_probability == 0.14
    assert cfg.red_lamp_probability == 0.40
    assert cfg.window_bars_probability == 0.50
    assert cfg.thin_structure_probability == 0.18

    sim = N7Simulator(cfg)
    p = sim.parameters(2048, seed=71053)
    labels = p["labels"]
    assert labels["red_lamp"].any()
    assert labels["window_bars"].any()
    assert labels["thin_structure"].any()
    assert 0.08 < float(labels["thin_structure"].float().mean()) < 0.16
    assert not (labels["ordinary_natural"] & (labels["red_lamp"] | labels["window_bars"] | labels["thin_structure"])).any()

    sample = sim.sample(_blank_source(cfg, 4), seed=[11, 12, 13, 14], source_linear=True)
    assert sample["support_frames"].shape == (4, 1, 96, 96)
    assert bool(torch.isfinite(sample["raw"]).all() & torch.isfinite(sample["target"]).all())

