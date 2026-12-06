"""Predictive behaviour on independent analytic camera scenes and sensor noise."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from measurements.heldout_consistency import (aperture_coefficients, sample, measure,
                                             reference_positions, physical_initial, static_blocks, synthetic_burst)

CFA = (2, 1, 1, 0)


def analytic(x, y, *, aperture=False, kernel=0.):
    """Known Fourier field and exact four-point pixel integral, with no image resampler."""
    values = np.zeros((*x.shape, 3), np.float64)
    for c in range(3):
        values[..., c] = .25 + .03 * c
        for amplitude, fx, fy, phase in ((.052, .117, .033, .4), (.042, -.048, .153, 1.1), (.027, .219, -.127, 2.)):
            response = np.cos(np.pi * fx / 2) * np.cos(np.pi * fy / 2) if aperture else 1.
            response *= 1 + kernel * (np.exp(-2 * np.pi ** 2 * .6 ** 2 * (fx * fx + fy * fy)) - 1)
            values[..., c] += amplitude * response * np.sin(2 * np.pi * (fx * x + fy * y) + phase + .25 * c)
    return values.astype(np.float32)


def case(size=128, seed=31, shift=(0., 0.), affine=(0., 0., 0., 0.),
         gain=(1., 1., 1.), bias=(0., 0., 0.), kernel=0., sigma=.004):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:2 * size, :2 * size].astype(np.float32) / 2 - .25
    camera = analytic(x, y)
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    u, v = (xx - size / 2) / (size / 2), (yy - size / 2) / (size / 2)
    px = xx + shift[0] + affine[0] * u + affine[1] * v
    py = yy + shift[1] + affine[2] * u + affine[3] * v
    clean = analytic(px, py, aperture=True, kernel=kernel) * gain + bias
    colour = np.asarray(CFA)[(yy.astype(int) % 2) * 2 + xx.astype(int) % 2]
    mean = np.take_along_axis(clean, colour[..., None], -1)[..., 0]
    raw = (mean[None] + sigma * rng.normal(size=(4, size, size))).astype(np.float32)
    args = dict(raw=raw, kinds=np.zeros(raw.shape, np.uint8),
                flow=np.zeros((4, size // 16, size // 16, 2), np.float32),
                reliability=np.ones((4, size // 2, size // 2), np.float32),
                noise_alpha=0., noise_beta=sigma ** 2, cfa=CFA,
                guide=np.full((size // 2, size // 2, 3), .3, np.float32),
                regions=np.ones((size // 16, size // 16), np.uint8),
                static_mask=np.ones((4, size // 16, size // 16), bool))
    return camera, args


def test_pixel_aperture_and_two_x_centres():
    yy, xx = np.mgrid[:128, :128].astype(np.float32)
    camera = np.stack([.2 + c * .1 + .003 * (xx / 2 - .25) - .002 * (yy / 2 - .25)
                       + .09 * (-1.) ** (xx + yy) for c in range(3)], -1).astype(np.float32)
    x = np.array([18., 25.31, 42.7], np.float32)
    y = np.array([22., 36.12, 31.2], np.float32)
    colour = np.arange(3)
    actual = sample(aperture_coefficients(camera), x, y, colour)
    assert np.allclose(actual, .2 + .1 * colour + .003 * x - .002 * y, atol=2e-7)


def test_inverse_flow_has_correct_sign_and_queries_reference_coordinates():
    yy, xx = np.mgrid[:10, :12].astype(np.float32) * 16 + 7.5
    flow = np.stack((.025 * xx + .3, -.015 * yy - .7), -1)
    x, y = np.array([31., 68., 135.]), np.array([35., 65., 103.])
    rx, ry, good = reference_positions(flow, x, y, (160, 192))
    assert good.all()
    assert np.allclose(rx, (x - .3) / 1.025, atol=2e-6)
    assert np.allclose(ry, (y + .7) / .985, atol=2e-6)


def test_perfect_score_is_one_with_independent_sensor_noise():
    camera, args = case()
    result = measure(camera, **args, global_fit=False, local=False)
    assert result["score"] == pytest.approx(1., abs=.035)
    assert np.all(np.abs(result["scores"][1] - 1) < .05)
    assert result["counts"][1, 1] == 2 * result["counts"][1, 0]


@pytest.mark.parametrize("cfa", ((0, 1, 1, 2), (2, 1, 1, 0), (1, 0, 2, 1), (1, 2, 0, 1)))
def test_per_frame_phase_noise_and_cfa_colours(cfa):
    _, args = case(size=96)
    levels = np.array([.12, .27, .36], np.float32)
    camera = np.broadcast_to(levels, (192, 192, 3))
    y, x = np.mgrid[:96, :96]
    phase = (y % 2) * 2 + x % 2
    alpha = np.linspace(.0001, .0008, 16).reshape(4, 4)
    beta = np.linspace(1e-7, 5e-6, 16).reshape(4, 4)
    mean = levels[np.array(cfa)[phase]]
    variance = alpha[:, phase] * mean + beta[:, phase]
    args.update(cfa=cfa, noise_alpha=alpha, noise_beta=beta,
                raw=(mean + np.sqrt(variance) * np.random.default_rng(23).normal(size=(4, 96, 96))).astype(np.float32),
                guide=np.broadcast_to(levels, (48, 48, 3)),
                regions=np.tile(np.array([0, 0, 1, 1, 2, 2], np.uint8), (6, 1)))
    result = measure(camera, **args, global_fit=False, local=False)
    assert result["score"] == pytest.approx(1., abs=.04)
    assert (result["counts"] > 0).all()
    assert np.all(np.abs(result["scores"] - 1.) < .17)


def test_block_translation_recovers_truth_with_registration_error():
    camera, args = case()
    rng = np.random.default_rng(4)
    errors = rng.uniform(-.32, .32, (4, 8, 8, 2)).astype(np.float32)
    args["flow"] = np.repeat(np.repeat(errors, 16, 1), 16, 2)
    args["flow_direction"] = "source_to_reference"
    uncorrected = measure(camera, **args, global_fit=False, local=False)
    corrected = measure(camera, **args, global_fit=False)
    assert uncorrected["score"] > 4
    assert corrected["score"] == pytest.approx(1., abs=.08)
    assert corrected["shift_rms"] > .12


def test_global_translation_affine_gain_bias_and_blur_are_absorbed():
    shift, affine, gain, bias = (.24, -.19), (.10, -.07, .06, .09), (1.07, .93, 1.04), (.008, -.006, .004)
    camera, args = case(size=160, shift=shift, affine=affine, gain=gain, bias=bias, kernel=.45)
    plain = measure(camera, **args, global_fit=False, local=False)
    fitted = measure(camera, **args, local=False)
    assert plain["score"] > 10
    assert fitted["score"] == pytest.approx(1., abs=.05)
    assert np.allclose(fitted["parameters"][:2], shift, atol=.015)
    assert np.allclose(fitted["parameters"][2:6], affine, atol=.025)
    assert np.allclose(fitted["parameters"][6:9], gain, atol=.015)
    assert np.allclose(fitted["parameters"][9:12], bias, atol=.004)
    assert fitted["parameters"][-1] == pytest.approx(.45, abs=.05)


def test_scoring_blocks_cannot_change_global_parameters():
    camera, args = case(size=96)
    original = measure(camera, **args, local=False)
    y, x = np.mgrid[:96, :96]
    args["raw"] = args["raw"].copy()
    args["raw"][:, ((y // 16 + x // 16) % 2) == 1] += .02
    changed = measure(camera, **args, local=False)
    assert np.array_equal(original["parameters"], changed["parameters"])
    assert changed["score"] > original["score"] + 10


def test_two_guard_rows_never_enter_fitting_or_scoring():
    camera, args = case(size=96)
    original = measure(camera, **args)
    args["raw"][:, np.arange(96) % 16 == 7] += 8
    args["raw"][:, np.arange(96) % 16 == 8] -= 7
    changed = measure(camera, **args)
    assert np.array_equal(original["parameters"], changed["parameters"])
    assert original["score"] == changed["score"]


def test_opposite_halves_do_not_reward_a_noisier_candidate():
    camera, args = case(size=160)
    rng = np.random.default_rng(17)
    noisy = camera + .015 * rng.normal(size=camera.shape).astype(np.float32)
    clean_score = measure(camera, **args, global_fit=False)
    held = measure(noisy, **args, global_fit=False)
    reused = measure(noisy, **args, global_fit=False, crossfit=False)
    assert held["score"] > clean_score["score"] + .3
    assert held["score"] > reused["score"] + .02


def test_irrecoverable_blur_scores_worse_than_truth():
    camera, args = case()
    blurred = ndimage.gaussian_filter(camera, (1.8, 1.8, 0), mode="reflect")
    truth = measure(camera, **args)
    poor = measure(blurred, **args)
    assert truth["score"] < 1.1
    assert poor["score"] > truth["score"] + .2


def test_reliability_static_and_kind_masks_exclude_corruption():
    camera, args = case()
    args["kinds"][:, 32:48, 48:64] = 3
    args["reliability"][:, 24:32, 32:40] = 0
    args["static_mask"][:, 4, 3] = False
    before = measure(camera, **args, global_fit=False, local=False)
    args["raw"][:, 32:48, 48:64] = np.nan
    args["raw"][:, 48:64, 64:80] = 50
    args["raw"][:, 64:80, 48:64] = 60
    after = measure(camera, **args, global_fit=False, local=False)
    assert after["score"] == before["score"]
    assert np.array_equal(after["counts"], before["counts"])


def test_motion_gate_keeps_global_motion_and_rejects_a_moving_object():
    flow = np.zeros((4, 16, 16, 2), np.float32)
    y, x = np.mgrid[:16, :16]
    flow[..., 0] = 2 + .05 * x
    flow[..., 1] = -1 + .03 * y
    flow[:, 6:10, 6:10, 0] += 8
    reliability = np.ones((4, 128, 128), np.float32)
    static = static_blocks(flow, reliability, (256, 256))
    assert static[:, 2:4, 2:4].all()
    assert not static[:, 6:10, 6:10].any()


def test_streamed_batches_and_empty_blocks_preserve_the_same_score():
    camera, args = case(size=96)
    args["static_mask"][:, 1:4] = False
    small = measure(camera, **args, global_fit=False, batch_blocks=1)
    large = measure(camera, **args, global_fit=False, batch_blocks=256)
    assert small["score"] == pytest.approx(large["score"], abs=1e-12)
    assert np.array_equal(small["counts"], large["counts"])
    assert np.array_equal(small["block_sums"], large["block_sums"])


def test_flat_scene_local_prior_keeps_shifts_at_zero():
    camera = np.full((192, 192, 3), .3, np.float32)
    _, args = case(size=96)
    args["raw"] = (.3 + .004 * np.random.default_rng(5).normal(size=(4, 96, 96))).astype(np.float32)
    result = measure(camera, **args, global_fit=False)
    assert result["score"] == pytest.approx(1., abs=.06)
    assert result["shift_rms"] < 1e-5


def test_physical_initial_preserves_colour_constants():
    size = 64
    y, x = np.mgrid[:size, :size]
    levels = np.array([.2, .3, .4], np.float32)
    raw = np.broadcast_to(levels[np.array(CFA)[(y % 2) * 2 + x % 2]], (7, size, size))
    flow = np.zeros((7, 4, 4, 2), np.float32)
    actual = physical_initial(raw, np.zeros(raw.shape, np.uint8), flow, CFA)
    assert np.allclose(actual, levels, atol=2e-6)


def test_strip_unfold_then_full_fill_matches_the_reference_with_odd_pyramid_sizes():
    import torch
    from reference.unfold import unfold, fill
    rng = np.random.default_rng(26)
    raw = rng.uniform(.1, .6, (7, 336, 64)).astype(np.float32)
    kinds = np.zeros(raw.shape, np.uint8)
    flow = rng.uniform(-.4, .4, (7, 21, 4, 2)).astype(np.float32)
    actual = physical_initial(raw, kinds, flow, CFA)
    stats = unfold(torch.from_numpy(raw), torch.from_numpy(kinds), torch.from_numpy(flow), CFA)
    expected = fill(stats["S"], stats["W"]).permute(1, 2, 0).numpy()
    assert np.array_equal(actual, expected)


def test_weak_only_synthetic_degradation_preserves_strong_texture_flat_and_edge():
    truth, candidates, _, _, _ = synthetic_burst(size=144)
    weak = candidates["blur-weak"]
    assert np.array_equal(weak[:, :96], truth[:, :96])
    assert np.array_equal(weak[:, 192:], truth[:, 192:])
    # The known slanted edge crosses native y=110..114 in the middle third.
    assert np.array_equal(weak[208:248, 100:188], truth[208:248, 100:188])
    assert np.mean((weak[64:96, 128:160] - truth[64:96, 128:160]) ** 2) > 1e-8


def test_invalid_noise_and_empty_scoring_support_are_rejected():
    camera, args = case(size=96)
    with pytest.raises(ValueError, match="Noise"):
        measure(camera, **dict(args, noise_beta=0), global_fit=False)
    args["reliability"][:] = 0
    with pytest.raises(ValueError, match="No reliable"):
        measure(camera, **args, global_fit=False)
