"""Known answers and fast representatives run by default (target: <2 minutes).

Heavy numerical optimisations carry @slow and are skipped before fixture setup.
Enable with N7_LOSS_SLOW=1; add -m slow to run only those tests. The complete
measurement CLI also runs them. The environment switch controls only these
loss tests.
"""
import math
import importlib.util
import json
import os

import numpy as np
import pytest
import torch

from measurements.frozen import frozen_file
from measurements.loss_checks import (
    boundary_1d_fixture, boundary_fixture, boundary_flux, boundary_suite, check_boundary,
    _active_root_objective, _compare_starts, camera_matrix_report, check_chroma, check_denoising,
    check_saturated_highlight_chroma, check_step_overshoot_asymmetry, chroma_fixture, denoising_fixture,
    frequency_weights, minimize_boundary, pooling_phase_report, protocol_matrices, verify_main_minimum,
)
from n7.losses import (
    DARK_LIFT_EXPOSURE, DARK_MEDIAN_THRESHOLD, DIAG_GRADIENT_WEIGHT, ENVELOPE_SCALE_SLACK, ENVELOPE_SPAN_SLACK,
    LEVEL_WEIGHTS, LUMA_EDGE_BOOST, PARTIAL_SAT_WEIGHT, PIXEL_SNR_KNEE, PIXEL_SNR_KNEE_LOW,
    LossNormalizers, LossWeights, _display_residual, chroma_gradient_loss, common_display, envelope_loss,
    frame_check_loss, luma_gradient_loss, multiscale_loss, n7_loss, normalization_scale,
)

ALPHA, BETA = 5.552e-4, 1.113e-6
OPTIONS = dict(camera_to_linear=torch.eye(3), alpha=ALPHA, beta=BETA)


def slow(function):
    return pytest.mark.skipif(os.environ.get("N7_LOSS_SLOW") != "1",
                              reason="slow loss optimisation; set N7_LOSS_SLOW=1")(pytest.mark.slow(function))


def test_exact_signed_hdr_target_has_zero_loss_and_detached_scalar_parts():
    target = torch.tensor([-.02, .003, 1.8])[None, :, None, None].expand(2, 3, 19, 23)
    prediction = target.clone().requires_grad_()
    total, parts = n7_loss(prediction, target, weights=LossWeights(chroma_gradient=.3), **OPTIONS)
    assert abs(float(total.detach())) < 1e-7
    assert all(value.shape == () and value.dtype == torch.float32 and not value.requires_grad for value in parts.values())
    total.backward()
    assert torch.count_nonzero(prediction.grad) == 0


@pytest.mark.parametrize("noise", [{"sigma": .002}, {"alpha": ALPHA, "beta": BETA}])
def test_n7_loss_backpropagates_only_through_prediction(noise):
    target = torch.full((2, 3, 2, 2), .004, requires_grad=True)
    prediction = target.detach().clone()
    prediction[:, 0, :, 0] += .004
    prediction.requires_grad_()
    valid = torch.tensor([[[1., 1.], [0., 1.]], [[1., 1.], [1., 1.]]], requires_grad=True)
    supervision = dict(camera_to_linear=torch.eye(3, requires_grad=True), valid=valid,
                       display_exposure=torch.tensor([2., 3.], requires_grad=True),
                       dark=torch.tensor([1., 0.], requires_grad=True),
                       **{name: torch.tensor(value, requires_grad=True) for name, value in noise.items()})
    total, parts = n7_loss(prediction, target, weights=LossWeights(chroma_gradient=.2), **supervision)
    for name in ("main", "chroma", "display_0ev", "display_2ev", "pixel_snr", "chroma_gradient", "luma_gradient", "envelope"):
        assert parts[name] > 0
    total.backward()
    assert torch.isfinite(prediction.grad).all() and torch.count_nonzero(prediction.grad) > 0
    assert all(value.grad is None for value in (target, *supervision.values()))


def test_scale_uses_clean_pointwise_amplitude_and_single_sample_color_noise():
    target = torch.tensor([-.2, 0., .8])[None, :, None, None].expand(1, 3, 2, 2)
    actual = normalization_scale(target, alpha=[.001, .002, .003], beta=[.0001, .0004, .0009])
    expected = torch.tensor([.22, .04, .8 + 2 * math.sqrt(.0033)])[None, :, None, None].expand_as(target)
    torch.testing.assert_close(actual, expected)
    truth = torch.full((1, 3, 32, 64), .002)
    truth[..., 32:] = .8
    scale = normalization_scale(truth, alpha=ALPHA, beta=BETA)
    torch.testing.assert_close(scale[..., 24], scale[..., 8], rtol=0, atol=0)


def test_explicit_sigma_and_alpha_beta_agree():
    target = torch.tensor([-.01, .006, .8])[None, :, None, None].expand(1, 3, 17, 19)
    sigma = (ALPHA * target.clamp_min(0) + BETA).sqrt()
    error = torch.tensor([.001, -.002, .003])[None, :, None, None]
    first, parts_a = n7_loss(target + error, target, **OPTIONS)
    second, parts_b = n7_loss(target + error, target, sigma=sigma, camera_to_linear=torch.eye(3))
    torch.testing.assert_close(first, second)
    for name in parts_a:
        torch.testing.assert_close(parts_a[name], parts_b[name])


@pytest.mark.parametrize("noise", [dict(), dict(sigma=.001, alpha=.001, beta=.001),
                                    dict(alpha=-.001, beta=.001), dict(sigma=-.001),
                                    dict(alpha=.001), dict(sigma=float("nan"))])
def test_invalid_noise_contract_is_rejected(noise):
    target = torch.ones(1, 3, 4, 4)
    with pytest.raises(ValueError):
        n7_loss(target, target, camera_to_linear=torch.eye(3), **noise)


def test_constant_multiscale_is_a_mean_normalized_error():
    """Every block has ratio 1/2, giving sqrt(.25 + .000001) - .001."""
    error = torch.full((1, 1, 1, 2), .2)
    scale = torch.full_like(error, .4)
    assert float(multiscale_loss(error, scale)) == pytest.approx(.499001000, rel=2e-6)


def test_flat_scale_commutes_with_pooling():
    error = torch.randn((2, 3, 31, 35), generator=torch.Generator().manual_seed(11))
    first = multiscale_loss(error, torch.full_like(error, 3.))
    second = multiscale_loss(error / 3, torch.ones_like(error))
    torch.testing.assert_close(first, second)


def test_translating_supervised_image_and_pool_offset_together_is_invariant():
    generator = torch.Generator().manual_seed(7202)
    target = torch.rand((2, 3, 64, 80), generator=generator) * .03
    prediction = target + torch.randn(target.shape, generator=generator) * .001
    valid = torch.zeros_like(target, dtype=torch.bool)
    valid[..., 16:48, 16:64] = True
    valid[1, 0, 21:29, 25:33] = False
    options = dict(OPTIONS, weights=LossWeights(chroma_gradient=.3))
    total, parts = n7_loss(prediction, target, valid=valid, pool_offset=(3, 5), **options)
    # Only unsupervised padding wraps; every known pixel remains in the canvas.
    moved = [torch.roll(value, (7, 3), (-2, -1)) for value in (prediction, target, valid)]
    translated, translated_parts = n7_loss(moved[0], moved[1], valid=moved[2], pool_offset=(10, 8), **options)
    torch.testing.assert_close(total, translated, rtol=2e-6, atol=1e-8)
    for name in parts:
        torch.testing.assert_close(parts[name], translated_parts[name], rtol=2e-6, atol=1e-8)


def test_periodic_phase_bias_disappears_when_pool_offsets_are_averaged():
    result = pooling_phase_report()
    unit = .099004999875 / sum(LEVEL_WEIGHTS)
    w1, w2 = LEVEL_WEIGHTS[0], LEVEL_WEIGHTS[1]
    assert result["fixed"] == pytest.approx([(w1 + w2) * unit, w1 * unit], rel=2e-6)
    assert result["averaged"] == pytest.approx([(w1 + .5 * w2) * unit] * 2, rel=2e-6)
    assert result["fixed_ratio"] == pytest.approx((w1 + w2) / w1, rel=2e-6)
    assert result["averaged_ratio"] == pytest.approx(1., rel=2e-6)


@pytest.mark.parametrize("offset", [(-1, 0), (16, 0), (1, 2, 3), (1.5, 0), (True, 1)])
def test_invalid_pool_offsets_are_rejected(offset):
    target = torch.full((1, 3, 16, 16), .002)
    with pytest.raises(ValueError):
        n7_loss(target, target, pool_offset=offset, **OPTIONS)


@pytest.mark.parametrize("levels", [(2, 3), (3, 4), (1, 4, 2), (1, 2, 2), (True, 2), ()])
def test_pooling_rejects_non_nested_levels(levels):
    error = torch.zeros((1, 1, 2, 3))
    with pytest.raises(ValueError, match="levels"):
        multiscale_loss(error, torch.ones_like(error), levels=levels)


def test_pool_offset_uses_largest_custom_level():
    error = torch.tensor([[[[.2, -.2]]]])
    scale = torch.ones_like(error)
    assert multiscale_loss(error, scale, levels=(3, 6), pool_offset=(0, 5)) == 0
    assert multiscale_loss(error, scale, levels=(3, 6), pool_offset=(0, 1)) == pytest.approx(.1990025)
    with pytest.raises(ValueError, match="pool_offset"):
        multiscale_loss(error, scale, levels=(3, 6), pool_offset=(0, 6))


def test_ratio_of_pools_cancels_equal_signed_camera_errors_at_unequal_scales():
    error = torch.tensor([[[[.02, -.02], [.02, -.02]]]])
    scale = torch.tensor([[[[.005, .8], [.005, .8]]]])
    assert float(multiscale_loss(error, scale, levels=(2,))) == 0
    # Dividing first gives the wrong, nonzero answer despite a zero block sum.
    assert float(multiscale_loss(error / scale, torch.ones_like(scale), levels=(2,))) > 1.9


def test_fixed_pooling_roots_do_not_leak_error_into_the_next_root():
    target = torch.full((1, 3, 16, 32), .002)
    target[..., 16:] = .8
    prediction = target.clone()
    prediction[..., 15] += .02
    prediction.requires_grad_()
    loss, _ = n7_loss(prediction, target, **OPTIONS)
    loss.backward()
    assert prediction.grad[..., :16].abs().sum() > 0
    assert torch.count_nonzero(prediction.grad[..., 16:]) == 0


def test_masked_pooling_excludes_both_error_and_scale_and_counts_valid_sites():
    error = torch.tensor([[[[.3, 100., .1, .1], [100., 100., .1, .1]]]])
    scale = torch.tensor([[[[1., 500., 1., 1.], [500., 500., 1., 1.]]]])
    valid = torch.tensor([[[[1., 0., 1., 1.], [0., 0., 1., 1.]]]])
    expected = .139004333232
    assert float(multiscale_loss(error, scale, valid, levels=(2,))) == pytest.approx(expected, rel=2e-6)


def test_partial_pooling_blocks_have_their_actual_population():
    error = torch.tensor([[[[.1, .1, .2], [.1, .1, .2], [.3, .3, .4]]]])
    expected = .199003286977
    assert float(multiscale_loss(error, torch.ones_like(error), levels=(2,))) == pytest.approx(expected, rel=2e-6)


def test_sparse_noiseless_black_block_is_not_diluted_by_denominator_floor():
    error = torch.zeros(1, 1, 16, 16)
    error[..., 0, 0] = 1e-8
    valid = torch.zeros_like(error)
    valid[..., 0, 0] = 1
    actual = multiscale_loss(error, torch.full_like(error, 1e-8), valid, levels=(16,))
    assert float(actual) == pytest.approx(.9990005, rel=2e-6)


def test_alternating_chroma_has_full_pointwise_weight_and_zero_coarse_means():
    wave = (torch.arange(32) % 2).float() * 2 - 1
    target = torch.full((1, 3, 16, 32), .1)
    error = .01 * wave[None, None, None] * torch.tensor([1., 0., -1.])[None, :, None, None]
    _, parts = n7_loss(target + error, target, camera_to_linear=torch.eye(3), sigma=0.)
    w1 = LEVEL_WEIGHTS[0] / sum(LEVEL_WEIGHTS)
    ch1 = math.sqrt(.01 + 1e-6) - 1e-3
    ch2 = math.sqrt(.04 + 1e-6) - 1e-3
    assert float(parts["main"]) == pytest.approx((2 / 3) * ch1 * w1, rel=2e-6)
    assert float(parts["chroma"]) == pytest.approx(((2 * ch1 + ch2) / 3) * w1, rel=2e-6)
    assert float(parts["pixel_snr"]) == pytest.approx(3.332500112500, rel=2e-6)


def test_equal_variance_clustered_error_costs_more_than_white_noise():
    generator = torch.Generator().manual_seed(29)
    coarse = torch.randn((1, 1, 8, 8), generator=generator).repeat_interleave(8, -2).repeat_interleave(8, -1) * .01
    white = coarse.flatten()[torch.randperm(coarse.numel(), generator=generator)].reshape_as(coarse)
    torch.testing.assert_close(coarse.var(), white.var())
    assert multiscale_loss(coarse, torch.ones_like(coarse)) > 2 * multiscale_loss(white, torch.ones_like(white))
    # Zero-mean 16x16 blotch vs matched-variance white noise approaches the theoretical 80/31 (~2.58x) ratio.
    blotch = torch.randn((1, 1, 8, 8), generator=generator)
    blotch = (blotch - blotch.mean()).repeat_interleave(16, -2).repeat_interleave(16, -1) * .05
    shuffled = blotch.flatten()[torch.randperm(blotch.numel(), generator=generator)].reshape_as(blotch)
    torch.testing.assert_close(blotch.var(), shuffled.var())
    assert multiscale_loss(blotch, torch.ones_like(blotch)) > 2.4 * multiscale_loss(shuffled, torch.ones_like(shuffled))


@pytest.mark.parametrize("name", ["main", "chroma", "display", "pixel_snr", "chroma_gradient", "luma_gradient", "envelope"])
def test_reconstruction_parts_increase_with_their_error_amplitude(name):
    target = torch.full((1, 3, 32, 48), .04)
    wave = torch.sin(torch.arange(48).float() * .39)[None, None, None]
    scale_err = .03 if name == "envelope" else .004
    error = scale_err * wave * torch.tensor([1., .3, -1.])[None, :, None, None]
    values = [float(n7_loss(target + amplitude * error, target, **OPTIONS)[1][name]) for amplitude in (.25, .5, 1.)]
    assert 0 < values[0] < values[1] < values[2]


def test_camera_matrix_maps_neutral_error_to_zero_chroma():
    matrix = torch.diag(torch.tensor([2., 1., .5]))
    target = torch.tensor([.05, .1, .2])[None, :, None, None].expand(1, 3, 16, 16)
    error = torch.tensor([.0005, .001, .002])[None, :, None, None]
    _, parts = n7_loss(target + error, target, camera_to_linear=matrix, sigma=.001)
    assert float(parts["chroma"]) < 1e-8
    _, wrong_matrix = n7_loss(target + error, target, camera_to_linear=torch.eye(3), sigma=.001)
    assert float(wrong_matrix["chroma"]) > .002


def test_chroma_noise_propagation_cancels_shared_green_noise_after_matrix():
    """R-G and B-G have scale Y + .02 = .045696 and error .002; R-B error is 0.

    The per-site penalty sqrt((.002/.045696)**2 + .000001) - .001 on two of the
    three opponents is unchanged by all pooling levels, giving (2/3) * .042778929512.
    """
    # In this matrix R-G=camera R, B-G=camera B, R-B=camera R-B: G covariance cancels in all three.
    matrix = torch.tensor([[1., 1., 0.], [0., 1., 0.], [0., 1., 1.]])
    target = torch.full((1, 3, 1, 1), .02)
    error = torch.tensor([.002, 0., .002])[None, :, None, None]
    _, parts = n7_loss(target + error, target, camera_to_linear=matrix, sigma=.01)
    assert float(parts["chroma"]) == pytest.approx(.042778929512 * 2 / 3, rel=3e-6)


@pytest.mark.parametrize("scene, chroma", [
    ("night", .107397295535), ("scene-1", .115871287882),
    ("scene-2", .118276879191), ("scene-3", .119579479098),
])
def test_protocol_matrices_exercise_all_loss_terms_with_known_opponents(scene, chroma):
    """Two sites share a clean Y; only the first has camera R error .0004.

    Divide the three opponents (R-G, B-G, R-B) by Y (sigma=0). At k=1 (weight
    1.3/5.45), average each penalty with zero. The coarser levels see half the
    error with aggregate weight 4.15/5.45. Average the three opponent penalties.
    """
    matrix = torch.from_numpy(protocol_matrices()[scene])
    target = torch.tensor([.002, .004, .0024]).reshape(1, 3, 1, 1).expand(-1, -1, -1, 2)
    prediction = target.clone()
    prediction[0, 0, 0, 0] += .0004
    prediction.requires_grad_()
    frame = torch.tensor(.2, requires_grad=True)
    total, parts = n7_loss(prediction, target, camera_to_linear=matrix, sigma=0., dark=[True],
                           frame_aux=frame, weights=LossWeights(chroma_gradient=.2))
    assert float(parts["chroma"]) == pytest.approx(chroma, rel=3e-6)
    for name in ("main", "chroma", "display", "display_0ev", "display_2ev", "pixel_snr",
                 "frame", "chroma_gradient", "luma_gradient", "envelope"):
        assert torch.isfinite(parts[name]) and parts[name] > 0
    total.backward()
    assert torch.isfinite(prediction.grad).all() and prediction.grad.abs().sum() > 0
    assert float(frame.grad) == pytest.approx(.2)


def test_camera_matrix_report_flags_outside_components():
    bounds, scenes = camera_matrix_report()
    low, high = bounds["white_balance"]
    np.testing.assert_allclose(low, [1/.62, 1., 1/.68])
    np.testing.assert_allclose(high, [1/.35, 1., 1/.39])
    assert list(scenes) == ["night", "scene-1", "scene-2", "scene-3"]
    for row in scenes.values():
        assert row["outside"]["off_diagonal_energy"].any()
        assert row["outside"]["neutral_gain"].item()


@pytest.fixture(scope="module")
def frozen_display_module():
    path = frozen_file("shadow_quality.py")
    spec = importlib.util.spec_from_file_location("frozen_shadow_quality_loss_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_common_display_matches_frozen_numpy_on_nonnegative_input(frozen_display_module):
    rng = np.random.default_rng(7201)
    linear = np.exp(rng.uniform(np.log(1e-6), np.log(8.), (3, 19, 23, 3))).astype(np.float32)
    linear[:, :2] = 0
    exposure = np.array([.25, 1., 8.4], np.float32)
    expected = np.stack([frozen_display_module.encode(frozen_display_module.display(value, gain))
                         for value, gain in zip(linear, exposure)])
    actual = common_display(torch.from_numpy(linear).permute(0, 3, 1, 2), torch.from_numpy(exposure))
    np.testing.assert_allclose(actual.permute(0, 2, 3, 1).numpy(), expected, rtol=0, atol=1e-6)


def test_display_loss_has_known_rgb_opponent_norm_at_both_exposures():
    """At black the Jacobian is 12.92 times exposure times identity.

    A red error of .0005 produces r = .00646 at +0 EV and r = .05168 at +3 EV
    (8x dark lift), with three opponents (R-G=r, B-G=0, R-B=r) giving squared
    sum 2*r^2. Mean energy is (1 + 1.5*2)/3 = (4/3) times encoded R squared.
    The known values are sqrt(energy + .001**2) - .001.
    """
    target = torch.zeros(1, 3, 1, 1)
    prediction = torch.tensor([.0005, 0., 0.]).reshape_as(target)
    _, parts = n7_loss(prediction, target, camera_to_linear=torch.eye(3), sigma=0., dark=[True])
    assert float(parts["display_0ev"]) == pytest.approx(.006526096819, rel=2e-6)
    expected_lifted = math.sqrt((4 / 3) * (.0005 * 12.92 * DARK_LIFT_EXPOSURE) ** 2 + 1e-6) - .001
    assert float(parts["display_2ev"]) == pytest.approx(expected_lifted, rel=2e-6)
    torch.testing.assert_close(parts["display"], parts["display_0ev"] + parts["display_2ev"])


def test_display_jacobian_matches_fp64_jvp_through_camera_matrix():
    truth = torch.tensor([.23, .42, .11], dtype=torch.float64).reshape(1, 3, 1, 1)
    direction = truth.new_tensor([.04, -.02, .01]).reshape_as(truth)
    matrix = truth.new_tensor([[1.1, -.2, .1], [.2, .9, -.1], [-.1, .2, .9]])
    exposure = truth.new_tensor([1.7])

    def mix(camera):
        return torch.einsum("ij,bjhw->bihw", matrix, camera)

    def render(camera):
        return common_display(mix(camera), exposure, dtype=torch.float64)

    encoded, expected = torch.autograd.functional.jvp(render, truth, direction, strict=True)
    assert ((encoded > .04045) & (encoded < 1.)).all()
    actual = _display_residual(mix(truth), mix(direction), exposure)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-15)


def test_clipped_truth_channel_has_zero_display_gradient_but_retains_main_and_chroma():
    """Pure red gives tone R=4/(1+.2126*4)>1 and no luminance coupling into black G/B."""
    truth = torch.tensor([4., 0., 0.], dtype=torch.float64).reshape(1, 3, 1, 1)
    prediction = (truth * 1.03125).requires_grad_()
    assert float(common_display(truth, dtype=truth.dtype)[0, 0, 0, 0]) == 1.

    for term in ("main", "chroma", "display", "pixel_snr"):
        weights = dict.fromkeys( vars(LossWeights()), 0.) | {term: 1.}
        total, _ = n7_loss(prediction, truth, camera_to_linear=torch.eye(3), sigma=0., dark=[False],
                           weights=weights, white=None, dtype=truth.dtype)
        gradient, = torch.autograd.grad(total, prediction)
        red = float(gradient[0, 0, 0, 0])
        if term == "display":
            assert red == 0.
        else:
            assert red > 0.


def test_display_follower_has_unique_interior_optimum():
    """With encoded G=.01 and B=0, R-dependent energy is a² + 1.5*((a-.01)² + a²) = 4a² - .03a + const."""
    truth = torch.zeros(1, 3, 1, 1, dtype=torch.float64)
    options = dict(OPTIONS, dark=[False], dtype=truth.dtype,
                   weights=LossWeights(main=0., chroma=0., display=1., pixel_snr=0.,
                                       chroma_gradient=0., luma_gradient=0., envelope=0.))
    costs, slopes = [], []
    for encoded_red in (0., .002, .01 * 3 / 8, .006, .01):
        pred = (truth.new_tensor([encoded_red, .01, 0.]).reshape_as(truth) / 12.92).requires_grad_()
        loss, _ = n7_loss(pred, truth, **options)
        gradient, = torch.autograd.grad(loss, pred)
        costs.append(float(loss.detach()))
        slopes.append(float(gradient[0, 0, 0, 0]))
    assert slopes[0] < slopes[1] < 0 < slopes[3] < slopes[4]
    assert slopes[2] == pytest.approx(0., abs=1e-12)
    assert costs[0] > costs[1] > costs[2] < costs[3] < costs[4]


def test_display_residual_favours_shadows_and_colour_noise_and_retains_highlight_gradient():
    options = dict(camera_to_linear=torch.eye(3), sigma=0., dark=[True], dtype=torch.float64,
                   weights=LossWeights(main=0., chroma=0., display=1., pixel_snr=0.,
                                       chroma_gradient=0., luma_gradient=0., envelope=0.))
    dark = torch.full((1, 3, 1, 1), .002, dtype=torch.float64)
    bright = torch.full_like(dark, .8)
    luma = torch.full_like(dark, .0005)
    colour = dark.new_tensor([1., 0., -1.]).reshape_as(dark) * (.0005 * (3 / 2) ** .5)
    bright_prediction = (bright + luma).requires_grad_()
    loss, highlight = n7_loss(bright_prediction, bright, **options)
    gradient, = torch.autograd.grad(loss, bright_prediction)
    assert gradient.sum() > 0
    shadow = n7_loss(dark + luma, dark, **options)[1]
    opponent = n7_loss(dark + colour, dark, **options)[1]
    assert shadow["display_2ev"] > shadow["display_0ev"]
    for term in ("display_0ev", "display_2ev"):
        assert opponent[term] > shadow[term] > highlight[term] > 0


@pytest.mark.parametrize("values", [[-.000001, -.02, -.3], [-.01, .02, .04], [-2., -.4, -.3]])
def test_signed_display_has_nonzero_finite_negative_gradients(values):
    linear = torch.tensor(values)[None, :, None, None].requires_grad_()
    encoded = common_display(linear)
    assert (encoded[linear < 0] < 0).all()
    for channel, value in enumerate(values):
        if value < 0:
            gradient, = torch.autograd.grad(encoded[:, channel].sum(), linear, retain_graph=True)
            assert torch.isfinite(gradient).all()
            assert float(gradient[0, channel, 0, 0]) > 0


def test_signed_display_extension_meets_frozen_toe_at_zero():
    for value in (-1e-8, 0., 1e-8):
        linear = torch.full((1, 3, 1, 1), value, requires_grad=True)
        encoded = common_display(linear)
        assert float(encoded.detach().mean()) == pytest.approx(12.92 * value, abs=1e-12)
        gradient, = torch.autograd.grad(encoded.sum(), linear)
        torch.testing.assert_close(gradient, torch.full_like(gradient, 12.92), atol=2e-5, rtol=0)


@pytest.mark.parametrize("gain", [0., -1., float("nan"), float("inf"), torch.ones(1, 3, 16, 16), [1., 2.]])
def test_display_exposure_rejects_nonpositive_values_and_spatial_or_colour_maps(gain):
    target = torch.full((1, 3, 16, 16), .1)
    with pytest.raises(ValueError):
        n7_loss(target, target, display_exposure=gain, **OPTIONS)


def test_display_exposure_changes_only_display_terms():
    target = torch.full((1, 3, 16, 16), .02)
    first = n7_loss(target + .001, target, display_exposure=1., **OPTIONS)[1]
    second = n7_loss(target + .001, target, display_exposure=4., **OPTIONS)[1]
    for name in ("main", "chroma", "pixel_snr", "chroma_gradient", "luma_gradient", "envelope"):
        torch.testing.assert_close(first[name], second[name], rtol=0, atol=0)
    assert second["display"] > first["display"]


def test_plus_two_ev_applies_only_to_dark_samples_and_preserves_batch_weight():
    target = torch.full((2, 3, 16, 16), .002)
    target[1] = .1
    prediction = target + .001
    _, combined = n7_loss(prediction, target, **OPTIONS)
    _, dark = n7_loss(prediction[:1], target[:1], **OPTIONS)
    _, bright = n7_loss(prediction[1:], target[1:], **OPTIONS)
    assert bright["display_2ev"] == 0
    assert dark["display_2ev"] > dark["display_0ev"] > 0
    torch.testing.assert_close(combined["display_2ev"], dark["display_2ev"] / 2)
    torch.testing.assert_close(combined["display"], (dark["display"] + bright["display"]) / 2)


def test_dark_rule_uses_valid_clean_green_lower_median():
    target = torch.full((1, 3, 4, 4), .02)
    target[..., :2, :] = DARK_MEDIAN_THRESHOLD
    prediction = target + .001
    assert n7_loss(prediction, target, **OPTIONS)[1]["display_2ev"] > 0
    valid = torch.ones_like(target, dtype=torch.bool)
    valid[..., :2, :] = False
    assert n7_loss(prediction, target, valid=valid, **OPTIONS)[1]["display_2ev"] == 0


@pytest.mark.parametrize("level, dark", [(.002, False), (.1, True)])
def test_explicit_dark_label_overrides_sample_heuristic(level, dark):
    target = torch.full((1, 3, 2, 2), level)
    prediction = target + .001
    automatic = n7_loss(prediction, target, **OPTIONS)[1]
    explicit = n7_loss(prediction, target, dark=[dark], **OPTIONS)[1]
    assert bool(automatic["display_2ev"] > 0) is not dark
    assert bool(explicit["display_2ev"] > 0) is dark
    torch.testing.assert_close(explicit["display_0ev"], automatic["display_0ev"], rtol=0, atol=0)


def test_masked_sites_cannot_affect_pooling_color_display_or_gradients():
    generator = torch.Generator().manual_seed(31)
    target = torch.rand((1, 3, 33, 35), generator=generator) * .01
    prediction = (target + torch.randn(target.shape, generator=generator) * .001).requires_grad_()
    valid = torch.ones_like(target)
    valid[..., 8:24, 7:25] = 0
    valid[:, 0, :, :3] = 0
    original, original_parts = n7_loss(prediction, target, valid=valid, weights=LossWeights(chroma_gradient=.2), **OPTIONS)
    changed_p = torch.where(valid.bool(), prediction.detach(), 1000.).requires_grad_()
    changed_t = torch.where(valid.bool(), target, -2000.)
    changed, changed_parts = n7_loss(changed_p, changed_t, valid=valid, weights=LossWeights(chroma_gradient=.2), **OPTIONS)
    torch.testing.assert_close(changed, original, rtol=0, atol=0)
    for name in original_parts:
        torch.testing.assert_close(changed_parts[name], original_parts[name], rtol=0, atol=0)
    changed.backward()
    assert torch.count_nonzero(changed_p.grad[~valid.bool()]) == 0


def test_margin_matches_cropping_before_any_spatial_operation():
    generator = torch.Generator().manual_seed(41)
    target = torch.rand((1, 3, 41, 43), generator=generator) * .01
    prediction = (target + torch.randn(target.shape, generator=generator) * .001).requires_grad_()
    valid = torch.ones_like(target)
    valid[..., 20:30, 20:30] = 0
    actual, parts_a = n7_loss(prediction, target, valid=valid, margin=5, **OPTIONS)
    expected, parts_b = n7_loss(prediction[..., 5:-5, 5:-5], target[..., 5:-5, 5:-5], valid=valid[..., 5:-5, 5:-5], **OPTIONS)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for name in parts_a:
        torch.testing.assert_close(parts_a[name], parts_b[name], rtol=0, atol=0)
    actual.backward()
    assert torch.count_nonzero(prediction.grad[..., :5, :]) == 0
    assert torch.count_nonzero(prediction.grad[..., -5:, :]) == 0
    assert torch.count_nonzero(prediction.grad[..., :, :5]) == 0
    assert torch.count_nonzero(prediction.grad[..., :, -5:]) == 0


def test_margin_discards_nonfinite_placeholders_before_noise_and_display():
    target = torch.full((1, 3, 16, 16), .003)
    target[..., :2, :] = float("nan")
    prediction = target + .001
    actual, _ = n7_loss(prediction, target, margin=2, **OPTIONS)
    expected, _ = n7_loss(prediction[..., 2:-2, 2:-2], target[..., 2:-2, 2:-2], **OPTIONS)
    torch.testing.assert_close(actual, expected)


def test_unknown_color_disables_mixtures_but_retains_other_camera_supervision():
    target = torch.full((1, 3, 16, 16), .003)
    prediction = target.clone()
    prediction[:, 1] += .004
    valid = torch.ones_like(target)
    valid[:, 0] = 0
    _, parts = n7_loss(prediction, target, valid=valid, **OPTIONS)
    assert parts["main"] > 0 and parts["pixel_snr"] > 0 and parts["envelope"] > 0
    assert parts["chroma"] == parts["display"] == parts["chroma_gradient"] == parts["luma_gradient"] == 0


def test_empty_mask_has_differentiable_zero_even_with_invalid_placeholders():
    prediction = torch.full((1, 3, 17, 19), float("nan"), requires_grad=True)
    target = torch.full_like(prediction, float("nan"))
    total, parts = n7_loss(prediction, target, valid=torch.zeros_like(target), **OPTIONS)
    assert all(value == 0 for value in parts.values())
    total.backward()
    assert torch.count_nonzero(prediction.grad) == 0


def test_batch_weights_are_proportional_to_valid_area_not_sample_count():
    target = torch.full((2, 3, 16, 16), .04)
    valid = torch.zeros_like(target, dtype=torch.bool)
    valid[0] = True
    valid[1, :, 7, 9] = True
    prediction = target.clone()
    prediction[1] += .002
    total, parts = n7_loss(prediction, target, valid=valid, **OPTIONS)
    sparse, sparse_parts = n7_loss(prediction[1:], target[1:], valid=valid[1:], **OPTIONS)
    torch.testing.assert_close(total, sparse / 257)
    for name in ("main", "chroma", "display", "pixel_snr", "envelope"):
        torch.testing.assert_close(parts[name], sparse_parts[name] / 257)
    equal = (target + .002).requires_grad_()
    n7_loss(equal, target, valid=valid, **OPTIONS)[0].backward()
    assert float(equal.grad[0].abs().sum() / equal.grad[1].abs().sum()) == pytest.approx(256., rel=3e-6)


def test_empty_sample_does_not_dilute_nonempty_batch_member():
    target = torch.full((2, 3, 16, 16), .003)
    prediction = target + .001
    valid = torch.ones_like(target, dtype=torch.bool)
    valid[1] = False
    target[1] = prediction[1] = float("nan")
    total, parts = n7_loss(prediction, target, valid=valid, **OPTIONS)
    solo, solo_parts = n7_loss(prediction[:1], target[:1], **OPTIONS)
    torch.testing.assert_close(total, solo)
    for name in parts:
        torch.testing.assert_close(parts[name], solo_parts[name])


def test_known_hdr_truth_remains_supervised_even_when_all_input_frames_could_saturate():
    target = torch.full((1, 3, 16, 16), 3.36)
    prediction = (target + .1).requires_grad_()
    total, parts = n7_loss(prediction, target, valid=torch.ones_like(target), **OPTIONS)
    assert parts["main"] > 0 and parts["display"] > 0
    total.backward()
    assert torch.isfinite(prediction.grad).all() and (prediction.grad > 0).all()


@pytest.mark.parametrize("margin", [-1, .5, 8, 9])
def test_invalid_margin_is_rejected(margin):
    target = torch.zeros(1, 3, 16, 16)
    with pytest.raises(ValueError):
        n7_loss(target, target, margin=margin, **OPTIONS)


def test_chroma_gradient_edge_weight_is_one_to_five_and_never_smooths_truth():
    ramp = torch.arange(8).float()[None, None, None].expand(1, 2, 4, -1)
    error = ramp * .1
    scale = torch.ones_like(error)
    plain = chroma_gradient_loss(error, torch.zeros_like(error), scale)
    half = chroma_gradient_loss(error, ramp * .5, scale)
    full = chroma_gradient_loss(error, ramp, scale)
    saturated = chroma_gradient_loss(error, ramp * 4, scale)
    torch.testing.assert_close(half, plain * 3)
    torch.testing.assert_close(full, plain * 5)
    torch.testing.assert_close(saturated, full)
    assert chroma_gradient_loss(torch.zeros_like(error), ramp, scale) == 0


def test_chroma_gradient_requires_both_endpoints_to_be_valid():
    error = torch.zeros(1, 2, 8, 8)
    error[..., 4:] = 100.
    valid = torch.ones_like(error)
    valid[..., 4:] = 0
    assert chroma_gradient_loss(error, torch.zeros_like(error), torch.ones_like(error), valid) == 0


@pytest.mark.parametrize("dark_scale", [.04, 1e-4, 1e-8])
def test_chroma_difference_leakage_uses_both_endpoint_scales(dark_scale):
    amplitude = torch.tensor(.01, requires_grad=True)
    error = torch.zeros(1, 2, 1, 2)
    error[..., 1] = amplitude
    clean = torch.zeros_like(error)
    clean[..., 1] = 1.
    scale = torch.full_like(error, dark_scale)
    scale[..., 1] = .8
    loss = chroma_gradient_loss(error, clean, scale)
    # One horizontal edge, weight 5 and direction average 1/2.
    bound = 5 * .01 / (dark_scale + .8)
    assert 0 < float(loss.detach()) <= bound
    loss.backward()
    assert 0 < float(amplitude.grad) <= 5 / (dark_scale + .8)


def test_auxiliary_bce_and_l1_have_known_answers_and_top_level_weight():
    confidence = torch.full((1, 2, 3, 4, 5), .8, requires_grad=True)
    offset = torch.tensor([.1, -.3])[None, None, :, None, None].expand(1, 2, 2, 4, 5).clone().requires_grad_()
    auxiliary, parts = frame_check_loss(confidence, offset, torch.ones_like(confidence), torch.zeros_like(offset))
    assert float(parts["confidence"]) == pytest.approx(-math.log(.8), rel=1e-6)
    assert float(parts["offset"]) == pytest.approx(.2, rel=1e-6)
    target = torch.full((1, 3, 16, 16), .003)
    total, main_parts = n7_loss(target, target, frame_aux=auxiliary, **OPTIONS)
    torch.testing.assert_close(total, auxiliary * .2)
    assert not main_parts["frame"].requires_grad
    total.backward()
    assert torch.isfinite(confidence.grad).all() and (confidence.grad < 0).all()
    assert torch.isfinite(offset.grad).all()
    assert (offset.grad[:, :, 0] > 0).all() and (offset.grad[:, :, 1] < 0).all()


def test_soft_confidence_attains_label_entropy_with_zero_gradient():
    """sigma=1, b=sqrt(3): c=1/4, with entropy -.25 log(.25) - .75 log(.75)."""
    labels = torch.full((1, 1, 3, 1, 1), .25, requires_grad=True)
    exact = labels.detach().clone().requires_grad_()
    motion = torch.zeros(1, 1, 2, 1, 1)
    total, parts = frame_check_loss(exact, motion, labels, motion)
    assert float(parts["confidence"]) == pytest.approx(.5623351446, rel=1e-6)
    assert parts["offset"] == 0
    total.backward()
    assert torch.count_nonzero(exact.grad) == 0
    assert labels.grad is None
    other, _ = frame_check_loss(torch.full_like(exact, .5), motion, labels, motion)
    assert float(other) == pytest.approx(.6931471806, rel=1e-6)
    assert other > total


def test_auxiliary_parts_are_monotone_for_known_occlusion_and_motion():
    confidence_truth = torch.tensor([0., 1.])[None, :, None, None, None].expand(1, 2, 3, 4, 4)
    offset_truth = torch.zeros(1, 2, 2, 4, 4)
    values = []
    for error in (.1, .2, .4):
        confidence = confidence_truth * (1 - error) + (1 - confidence_truth) * error
        _, parts = frame_check_loss(confidence, offset_truth + error, confidence_truth, offset_truth)
        values.append(parts)
    for key in ("confidence", "offset", "total"):
        assert 0 < values[0][key] < values[1][key] < values[2][key]


def test_auxiliary_masks_and_margin_exclude_unknown_labels():
    confidence = torch.full((1, 2, 3, 8, 8), .9, requires_grad=True)
    offset = torch.full((1, 2, 2, 8, 8), .1, requires_grad=True)
    confidence_truth = torch.ones_like(confidence)
    motion = torch.zeros_like(offset)
    known_c, known_o = torch.ones_like(confidence), torch.ones_like(offset)
    known_c[:, 1] = 0
    known_o[:, 0] = 0
    total, _ = frame_check_loss(confidence, offset, confidence_truth, motion,
                               confidence_valid=known_c, offset_valid=known_o, margin_cells=2)
    total.backward()
    assert torch.count_nonzero(confidence.grad[:, 1]) == 0
    assert torch.count_nonzero(offset.grad[:, 0]) == 0
    assert torch.count_nonzero(confidence.grad[..., :2, :]) == 0
    assert torch.count_nonzero(offset.grad[..., :, -2:]) == 0
    empty, _ = frame_check_loss(confidence, offset, confidence_truth, motion,
                                confidence_valid=known_c * 0, offset_valid=known_o * 0)
    assert empty == 0


def test_frame_margin_is_explicitly_in_packed_cells():
    confidence = torch.full((1, 2, 3, 8, 10), .8)
    offset = torch.rand((1, 2, 2, 8, 10), generator=torch.Generator().manual_seed(7203))
    labels = (torch.ones_like(confidence), torch.zeros_like(offset))
    actual, _ = frame_check_loss(confidence, offset, *labels, margin_cells=1)
    tensors = [value[..., 1:-1, 1:-1] for value in (confidence, offset, *labels)]
    expected, _ = frame_check_loss(*tensors)
    torch.testing.assert_close(actual, expected)
    with pytest.raises(TypeError):
        frame_check_loss(confidence, offset, *labels, margin=4)


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_fp32_under_autocast_and_finite_signed_hdr_gradients_on_backends(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    target = torch.tensor([-.02, .003, 1.8])[None, :, None, None].expand(1, 3, 24, 28).clone()
    prediction = target + torch.tensor([.002, -.001, .01])[None, :, None, None]
    reference, _ = n7_loss(prediction, target, weights=LossWeights(chroma_gradient=.2), **OPTIONS)
    prediction = prediction.to(device).requires_grad_()
    target = target.to(device)
    dtype = torch.bfloat16 if device == "cpu" else torch.float16
    with torch.autocast(device_type=device, dtype=dtype):
        total, parts = n7_loss(prediction, target, camera_to_linear=torch.eye(3, device=device),
                               alpha=ALPHA, beta=BETA, weights=LossWeights(chroma_gradient=.2))
    assert total.dtype == torch.float32
    assert all(value.dtype == torch.float32 for value in parts.values())
    torch.testing.assert_close(total.cpu(), reference, rtol=3e-4, atol=2e-6)
    total.backward()
    assert torch.isfinite(prediction.grad).all()
    assert prediction.grad.abs().sum() > 0


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_frame_check_fp32_and_finite_gradients_on_backends(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    confidence = torch.full((1, 2, 3, 8, 8), .75, device=device, requires_grad=True)
    offset = torch.full((1, 2, 2, 8, 8), .1, device=device, requires_grad=True)
    dtype = torch.bfloat16 if device == "cpu" else torch.float16
    with torch.autocast(device_type=device, dtype=dtype):
        total, parts = frame_check_loss(confidence, offset, torch.ones_like(confidence), torch.zeros_like(offset))
    assert total.dtype == torch.float32
    assert all(value.dtype == torch.float32 and not value.requires_grad for value in parts.values())
    assert float(total.detach().cpu()) == pytest.approx(-math.log(.75) + .1, rel=2e-6)
    total.backward()
    assert torch.isfinite(confidence.grad).all() and torch.isfinite(offset.grad).all()


def test_half_inputs_are_promoted_to_fp32():
    target = torch.full((1, 3, 16, 16), .003, dtype=torch.float16)
    prediction = (target + .0005).requires_grad_()
    total, parts = n7_loss(prediction, target, **OPTIONS)
    assert total.dtype == torch.float32
    assert all(value.dtype == torch.float32 for value in parts.values())
    total.backward()
    assert torch.isfinite(prediction.grad).all()


def test_explicit_fp64_resolves_sub_fp32_errors_in_the_same_loss_terms():
    target = torch.full((1, 3, 1, 2), .125, dtype=torch.float64)
    prediction = target.clone()
    prediction[0, 0, 0, 0] += 1e-9
    prediction.requires_grad_()
    options = dict(camera_to_linear=torch.eye(3), sigma=0., dark=[True],
                   weights=LossWeights(chroma_gradient=.2))
    ordinary, _ = n7_loss(prediction, target, **options)
    assert ordinary.dtype == torch.float32 and ordinary == 0
    precise, parts = n7_loss(prediction, target, dtype=torch.float64, **options)
    assert precise.dtype == torch.float64
    for term in ("main", "chroma", "display_0ev", "display_2ev", "pixel_snr", "chroma_gradient", "luma_gradient"):
        assert parts[term].dtype == torch.float64 and parts[term] > 0
    assert parts["envelope"].dtype == torch.float64 and parts["envelope"] == 0.
    env_outer = envelope_loss(target + .001875 + 1e-9, target, torch.full_like(target, .00375), dtype=torch.float64)
    assert env_outer.dtype == torch.float64 and env_outer > 0.
    expected_main = (LEVEL_WEIGHTS[0] * (16 / 3) + sum(LEVEL_WEIGHTS[1:]) * (8 / 3)) / sum(LEVEL_WEIGHTS) * 1e-15
    assert float(parts["main"]) == pytest.approx(expected_main, rel=2e-6)
    gradient, = torch.autograd.grad(precise, prediction)
    assert torch.isfinite(gradient).all() and gradient[0, 0, 0, 0] > 0


def test_denoising_and_chroma_checks_accept_external_tensors():
    target = torch.full((2, 3, 32, 32), .004)
    flat = torch.ones(2, 32, 32, dtype=torch.bool)
    denoising = check_denoising(target + .001, target, flat, **OPTIONS)
    assert denoising["drop"] == 1.
    assert denoising["after"]["total"] == 0
    assert check_denoising(target, target, flat, **OPTIONS)["passed"] is False

    baseline = target + .0001
    generator = torch.Generator().manual_seed(47)
    coarse = torch.randn(2, 3, 4, 4, generator=generator).repeat_interleave(8, -2).repeat_interleave(8, -1) * .001
    white = coarse.flatten(-2)[..., torch.randperm(1024, generator=generator)].reshape_as(coarse)
    calibrated = LossNormalizers(main=.09, chroma=.11, display=.19, pixel_snr=.49,
                                 chroma_gradient=.55, luma_gradient=.33, envelope=.22)
    chroma = check_chroma(baseline + coarse, target, baseline + white, baseline=baseline,
                          normalizers=calibrated, **OPTIONS)
    reference, _ = n7_loss(baseline, target, normalizers=calibrated, **OPTIONS)
    assert chroma["clean"]["total"] == pytest.approx(float(reference))
    assert chroma["passed"]


@slow
def test_boundary_check_accepts_external_tensors():
    edge = torch.full((1, 3, 16, 32), .002)
    edge[..., 17:] = .8
    prediction = edge.clone()
    prediction[..., 15:17] += .02
    boundary = check_boundary(prediction, edge, edge > .5, copies=16, amplitudes=(0., .0001),
                              probe_positions=((8, 9), (8, 1)), **OPTIONS)
    expected, _ = n7_loss(prediction, edge, **OPTIONS)
    assert boundary["baseline"]["total"] == float(expected)
    assert boundary["passed"]


@pytest.mark.parametrize("weight", [-1., float("inf"), float("nan")])
def test_invalid_loss_weights_are_rejected(weight):
    with pytest.raises(ValueError):
        LossWeights(main=weight)


@pytest.mark.parametrize("value", [0., -1., float("inf"), float("nan"), True, torch.ones(1), torch.ones(2)])
def test_loss_normalizers_must_be_finite_positive_scalars(value):
    with pytest.raises(ValueError):
        LossNormalizers(main=value)
    target = torch.zeros(1, 3, 16, 16)
    with pytest.raises(ValueError):
        n7_loss(target, target, normalizers=dict(display=value), **OPTIONS)


def test_loss_normalizers_load_calibration_and_export_independent_copy(tmp_path):
    record = dict(main=.02, chroma=.03, display=.2, pixel_snr=.05, frame=.5,
                  chroma_gradient=.04, luma_gradient=.06, envelope=.07)
    path = tmp_path / "loss.json"
    path.write_text(json.dumps(dict(normalizers=record, source="synthetic physical initializer")), encoding="utf-8")
    normalizers = LossNormalizers.from_json(path)
    values = normalizers.to_dict()
    assert values == record
    values["display"] = 1.
    assert normalizers.to_dict() == record
    path.write_text(json.dumps(dict(normalizers={"main": 2.})), encoding="utf-8")
    with pytest.raises(ValueError, match="all eight"):
        LossNormalizers.from_json(path)
    stale_seven = {key: value for key, value in record.items() if key != "envelope"}
    path.write_text(json.dumps(dict(normalizers=stale_seven)), encoding="utf-8")
    with pytest.raises(ValueError, match="all eight"):
        LossNormalizers.from_json(path)


def test_raw_normalized_and_weighted_parts_and_total_have_explicit_units():
    target = torch.full((1, 3, 16, 16), .003)
    ramp = torch.arange(16).float()[None, None, None] / 10000
    prediction = target + ramp * torch.tensor([1., .2, -1.])[None, :, None, None]
    weights = LossWeights(chroma_gradient=.2, luma_gradient=.25, envelope=.15)
    normalizers = LossNormalizers(main=2., chroma=3., display=4., pixel_snr=7., frame=5.,
                                  chroma_gradient=6., luma_gradient=8., envelope=9.)
    frame = torch.tensor(.7, requires_grad=True)
    _, baseline = n7_loss(prediction, target, frame_aux=frame, weights=weights, **OPTIONS)
    total, parts = n7_loss(prediction, target, frame_aux=frame, weights=weights, normalizers=vars(normalizers), **OPTIONS)
    expected = 0.
    for name in vars(weights):
        torch.testing.assert_close(parts[name], baseline[name])
        torch.testing.assert_close(parts["normalized_" + name], baseline[name] / getattr(normalizers, name))
        weighted = baseline[name] * getattr(weights, name) / getattr(normalizers, name)
        torch.testing.assert_close(parts["weighted_" + name], weighted)
        expected += float(weighted)
    assert float(total.detach()) == pytest.approx(expected, rel=2e-6)
    total.backward()
    assert float(frame.grad) == pytest.approx(.2 / 5, rel=1e-6)


@pytest.mark.parametrize("as_dict", [False, True])
def test_normalizer_detaches_and_scales_gradients_without_changing_raw_component(as_dict):
    target = torch.full((1, 3, 16, 16), .04)
    prediction = (target + .002).requires_grad_()
    weights = LossWeights(chroma=0, display=0, pixel_snr=0, frame=0, chroma_gradient=0, luma_gradient=0, envelope=0)
    plain, parts = n7_loss(prediction, target, weights=weights, **OPTIONS)
    parameter = torch.tensor(7., requires_grad=True)
    normalizers = dict(main=parameter) if as_dict else LossNormalizers(main=parameter)
    scaled, scaled_parts = n7_loss(prediction, target, weights=weights, normalizers=normalizers, **OPTIONS)
    first, = torch.autograd.grad(plain, prediction, retain_graph=True)
    scaled.backward()
    assert parameter.grad is None
    torch.testing.assert_close(scaled_parts["main"], parts["main"])
    torch.testing.assert_close(prediction.grad, first / 7)


@pytest.fixture(scope="module")
def pretraining_results():
    denoising = {profile: check_denoising(**denoising_fixture(profile=profile)) for profile in ("coverage", "geometry")}
    chroma_input, metadata = chroma_fixture()
    chroma = check_chroma(**chroma_input)
    return denoising, chroma, metadata


@pytest.fixture(scope="module")
def slow_boundaries():
    return boundary_suite(dtype=torch.float64)


@pytest.mark.parametrize("profile", ["coverage", "geometry"])
def test_pretraining_denoising_gate(pretraining_results, profile):
    result = pretraining_results[0][profile]
    assert .20 <= result["flat_fraction"] <= .25
    assert result["passed"], f"flat share/area={result['share_per_area']:.8f}, required >=1"
    assert result["share_per_area"] > result["legacy"]["share_per_area"]


def test_pretraining_chroma_gate(pretraining_results):
    result, metadata = pretraining_results[1:3]
    assert metadata["coarse_code_std"] == pytest.approx([1.26, 1.45], abs=.002)
    assert result["matched_variance"]
    assert result["passed"], f"coarse/white loss increase ratio={result['ratio']:.8f}, required >1"


@pytest.mark.parametrize("scenario", ["one", "two"])
@slow
def test_pretraining_boundary_gate(slow_boundaries, scenario):
    result = slow_boundaries["neutral"][scenario]
    assert result["local_weight_ratio"] == pytest.approx(1., abs=1e-6)
    minimum = result["minima"]["main"]
    assert minimum["converged"]
    assert result["main_verification"]["passed"]
    assert minimum["gradient_inf"] <= 9e-10
    assert minimum["flux"]["free_max"] <= 1e-6
    assert minimum["flux"]["max_root_excess"] <= 1e-5
    assert minimum["flux"]["peak"] <= minimum["flux"]["point_bound"]
    total = result["minima"]["total"]
    assert total["converged"]
    assert total["gradient_inf"] <= 9e-10
    assert total["flux"]["max_source_root_ratio"] <= 1.05
    assert total["flux"]["max_follow_ratio"] <= 1.
    assert total["flux"]["positive_fraction"] <= .02
    assert result["passed"]


@pytest.mark.parametrize("scenario", ["one", "two"])
@slow
def test_ratio_first_negative_control_violates_root_flux(slow_boundaries, scenario):
    control = slow_boundaries["neutral"][scenario]["minima"]["ratio_first"]
    assert control["converged"]
    assert not control["flux"]["passed"]
    assert control["flux"]["max_root_ratio"] > 100


@pytest.mark.parametrize("scenario", ["one", "two"])
@pytest.mark.parametrize("objective", ["main", "total"])
@slow
def test_minima_are_stationary_for_actual_loss_and_keep_fixed_pixels(slow_boundaries, scenario, objective):
    fixture = boundary_1d_fixture() if scenario == "one" else boundary_fixture()
    minimum = slow_boundaries["neutral"][scenario]["minima"][objective]
    free = fixture["bright_mask"].expand_as(fixture["target"])
    prediction = minimum["prediction"].clone().requires_grad_()
    weights = (LossWeights(chroma=0, display=0, pixel_snr=0, frame=0, chroma_gradient=0, luma_gradient=0, envelope=0)
               if objective == "main" else LossWeights())
    loss, _ = n7_loss(prediction, fixture["target"], weights=weights, dtype=prediction.dtype, **OPTIONS)
    gradient, = torch.autograd.grad(loss, prediction)
    assert float(gradient[free].abs().max()) <= 9e-10
    assert float(loss.detach()) == pytest.approx(minimum["objective_value"], abs=1e-7)
    torch.testing.assert_close(prediction[~free], fixture["prediction"][~free].to(prediction.dtype), rtol=0, atol=0)
    assert torch.unique(prediction.detach()[free] - fixture["target"][free]).numel() > 4
    assert minimum["flux"]["passed" if objective == "main" else "no_amplification"]


@slow
def test_ring_scan_is_reported_without_rejecting_its_loss_decrease(slow_boundaries):
    result = slow_boundaries["neutral"]["two"]
    assert min(row["delta"] for row in result["scans"]["ring"]) < 0
    assert result["passed"]


@pytest.mark.parametrize("case", range(4))
@pytest.mark.parametrize("level", range(3))
@slow
def test_coloured_boundary_minima_and_strict_main_theorem(slow_boundaries, case, level):
    scenario = slow_boundaries["coloured"][case]
    result = scenario["levels"][level]
    assert result["local_weight_max_error"] <= 1e-6
    pure = result["minima"]["main"]
    assert pure["converged"]
    assert pure["flux"]["free_max"] <= 1e-6
    assert pure["flux"]["max_root_excess"] <= 1e-5
    assert pure["flux"]["passed"]
    total = result["minima"]["total"]
    assert result["main_verification"]["passed"]
    outcomes = []
    for minimum in result["total_starts"]:
        flux = minimum["flux"]
        converged = minimum["solver_success"] and minimum["gradient_inf"] <= 9e-10
        source = flux["max_source_root_ratio"] <= 1.05
        follow = flux["max_follow_ratio"] <= 1.
        positive = flux["positive_fraction"] <= .02
        assert minimum["converged"] == converged
        assert flux["source_passed"] == source
        assert flux["follow_passed"] == follow
        assert flux["positive_passed"] == positive
        assert flux["no_amplification"] == (source and follow and positive)
        outcomes.append((converged, source, follow, positive))
    assert result["passed"] == all(all(outcome) for outcome in outcomes)
    assert all(all(outcome) for outcome in outcomes)
    assert result["endpoint_delta"] < 1e-6
    control = result["minima"]["ratio_first"]
    assert control["converged"]
    assert control["flux"]["max_source_root_ratio"] > 10
    fixture = boundary_fixture(scenario["brightness"][level], channel=scenario["channel"], phase=scenario["phase"], masked=scenario["masked"])
    free = fixture["bright_mask"].expand_as(fixture["target"]) & fixture["valid"]
    torch.testing.assert_close(total["prediction"][~free], fixture["prediction"][~free].double(), rtol=0, atol=0)


@slow
def test_coloured_out_of_range_rgb_excess_is_separated_from_following(slow_boundaries):
    red = slow_boundaries["coloured"][0]
    high = red["levels"][-1]
    assert red["brightness"] == (.8, 1.6, 3.36, 8.)
    assert not high["assessed"]
    assert high["minima"]["total"]["flux"]["max_rgb_root_ratio"] > 1.05
    assert high["minima"]["total"]["flux"]["max_source_root_ratio"] <= 1.05
    assert high["minima"]["total"]["flux"]["max_follow_ratio"] <= 1.
    assert all(result["passed"] for result in red["levels"][:3])


def test_flux_checker_rejects_local_excess_hidden_by_global_budget():
    target = torch.full((1, 3, 16, 32), .8)
    free = torch.ones_like(target, dtype=torch.bool)
    free[..., 0, (0, 16)] = False
    target[~free] = .002
    baseline = target.clone()
    baseline[~free] += .02
    prediction = baseline.clone()
    prediction[..., 0, 1] -= .03
    prediction[..., 0, 17] -= .005
    result = boundary_flux(prediction, target, baseline, free)
    assert result["negative_flux"] < result["fixed_flux"]
    assert result["max_root_ratio"] == pytest.approx(1.5, abs=1e-5)
    assert not result["passed"]


def _colour_flux_case():
    target = torch.tensor([.4, .8, .48])[None, :, None, None].expand(1, 3, 16, 32).clone()
    baseline = target.clone()
    baseline[:, 0, 0, 0] += .02
    free = torch.ones_like(target, dtype=torch.bool)
    free[..., 0, 0] = False
    return target, baseline, free


def test_full_flux_gate_accepts_equal_fractional_following_despite_rgb_sum():
    target, baseline, free = _colour_flux_case()
    target, baseline = target.double(), baseline.double()
    baseline[0, 0, 0, 0] = target[0, 0, 0, 0] * (33 / 32)
    prediction = baseline.clone()
    prediction[0, :, 0, 1] *= 31 / 32
    accepted = boundary_flux(prediction, target, baseline, free)
    assert accepted["max_source_root_ratio"] == pytest.approx(1., abs=3e-6)
    assert accepted["max_follow_ratio"] == pytest.approx(1., abs=3e-6)
    assert accepted["max_rgb_root_ratio"] == pytest.approx(4.2, abs=1e-5)
    assert all(row["colocated_fraction"] == 1 for row in accepted["follows"])
    assert accepted["no_amplification"]
    assert not accepted["passed"]


def test_full_flux_gate_rejects_source_and_follower_amplification_separately():
    target, baseline, free = _colour_flux_case()
    prediction = baseline.clone()
    prediction[:, 0, 0, 1] -= .0211
    excess = boundary_flux(prediction, target, baseline, free)
    assert not excess["source_passed"] and excess["follow_passed"]
    prediction = baseline.clone()
    prediction[0, :, 0, 1] -= torch.tensor([.02, .041, 0.])
    result = boundary_flux(prediction, target, baseline, free)
    assert result["source_passed"] and not result["follow_passed"]
    assert result["max_follow_ratio"] == pytest.approx(1.025, abs=3e-6)
    assert not result["no_amplification"]


def test_following_compares_fractional_darkening_with_unequal_valid_populations():
    target, baseline, free = _colour_flux_case()
    valid = torch.zeros_like(free)
    valid[0, 0, 0, :2] = True
    valid[0, 1, 0, 1:16] = True
    prediction = baseline.double()
    prediction[0, 0, 0, 1] *= 31 / 32
    prediction[0, 1, 0, 1:16] *= 31 / 32
    result = boundary_flux(prediction, target.double(), baseline.double(), free, valid=valid)
    assert result["max_follow_ratio"] == pytest.approx(1., abs=3e-6)
    assert result["follows"][0]["global_ratio"] == pytest.approx(1., abs=3e-6)
    assert result["no_amplification"]


def test_zero_budget_source_root_accepts_roundoff_and_rejects_nonzero_flux():
    target, baseline, free = _colour_flux_case()
    prediction = baseline.clone()
    prediction[:, 0, 0, 17] -= .000005
    result = boundary_flux(prediction, target, baseline, free)
    assert result["max_source_root_ratio"] == 0
    assert result["source_passed"]
    prediction[:, 0, 0, 17] -= .00002
    result = boundary_flux(prediction, target, baseline, free)
    assert math.isinf(result["max_source_root_ratio"])
    assert not result["source_passed"] and not result["no_amplification"]


def test_following_without_source_dimming_in_the_same_root_is_rejected():
    target, baseline, free = _colour_flux_case()
    prediction = baseline.clone()
    prediction[:, 0, 0, 1] -= .02
    prediction[:, 1, 0, 17] -= .001
    result = boundary_flux(prediction, target, baseline, free)
    assert math.isinf(result["max_follow_ratio"])
    assert not result["no_amplification"]


@pytest.mark.parametrize("channel", [0, 1, 2])
def test_positive_error_limit_is_two_percent_and_reports_its_channel(channel):
    target, baseline, free = _colour_flux_case()
    prediction = baseline.clone()
    prediction[:, channel, 0, 1] += .00039
    result = boundary_flux(prediction, target, baseline, free)
    assert result["positive_channel"] == channel
    assert result["positive_is_follow"] == (channel != 0)
    assert result["no_amplification"]
    prediction[:, channel, 0, 1] += .00002
    rejected = boundary_flux(prediction, target, baseline, free)
    assert not rejected["positive_passed"] and not rejected["no_amplification"]


def test_following_metric_masks_unknown_sites_and_reports_spatial_separation():
    target, baseline, free = _colour_flux_case()
    target, baseline = target.double(), baseline.double()
    prediction = baseline.clone()
    prediction[:, 0, 0, 1] *= 31 / 32
    prediction[:, 1, 0, 2] *= 31 / 32
    valid = torch.ones_like(target, dtype=torch.bool)
    valid[:, 2] = False
    prediction[:, 2] = target[:, 2] = float("nan")
    result = boundary_flux(prediction, target, baseline, free, valid=valid)
    assert result["no_amplification"]
    assert result["max_follow_ratio"] == pytest.approx(1., abs=3e-6)
    assert result["follows"][0]["colocated_fraction"] == 0.


@slow
def test_small_coloured_boundary_optimisation_meets_all_gates():
    fixture = boundary_1d_fixture(rows=4, channel=0)
    result = check_boundary(**fixture, amplitudes=())
    assert result["minima"]["main"]["flux"]["passed"]
    assert result["main_verification"]["passed"]
    assert min(result["main_verification"]["finite_differences"]) >= -result["main_verification"]["rounding"]
    assert [minimum["start"] for minimum in result["total_starts"]] == ["zero", "negative", "positive"]
    for minimum in result["total_starts"]:
        assert minimum["converged"]
        assert minimum["flux"]["source_passed"] and minimum["flux"]["follow_passed"]
        assert minimum["flux"]["positive_passed"] and minimum["flux"]["no_amplification"]
    assert result["minima"]["ratio_first"]["flux"]["max_source_root_ratio"] > 10
    for minimum in result["minima"].values():
        rounding = 2 * float(np.spacing(np.float32(minimum["fit_value"])))
        assert minimum["objective_value"] <= minimum["fit_value"] + rounding
    assert result["passed"]


@slow
def test_small_fp64_boundary_same_minimum_from_all_direct_and_fp32_starts():
    fixture = boundary_1d_fixture(rows=4, channel=1, phase=5)
    fixture.pop("probe_positions")
    target = fixture["target"].double()
    free = fixture["bright_mask"].expand_as(target) & fixture["valid"]
    scale = normalization_scale(target, dtype=target.dtype, alpha=ALPHA, beta=BETA)[free]
    minima = []
    for start in ("zero", "negative", "positive"):
        single = minimize_boundary(**fixture, start=start)
        initial = ((single["prediction"][free].double() - target[free]) / scale).numpy()
        minima.extend(minimize_boundary(**fixture, start=start, initial=seed, dtype=target.dtype)
                      for seed in (None, initial))
    predictions = torch.stack([minimum["prediction"][free] for minimum in minima])
    assert float((predictions.amax(0) - predictions.amin(0)).max()) < 1e-6
    for minimum in minima:
        assert minimum["converged"] and minimum["gradient_inf"] <= 9e-10
        assert minimum["flux"]["max_source_root_ratio"] <= 1.05
        assert minimum["flux"]["max_follow_ratio"] <= 1.
        assert minimum["flux"]["positive_fraction"] <= .02


def test_main_independent_verification_rejects_unoptimized_boundary():
    fixture = boundary_1d_fixture(rows=4, channel=0)
    target = fixture["target"]
    free = fixture["bright_mask"].expand_as(target)
    verified = verify_main_minimum(fixture["prediction"], target, free, amplitude=.02, **OPTIONS)
    assert verified["gradient_inf"] > 1e-6
    assert not verified["passed"]


@pytest.mark.parametrize("dtype, atol", [(torch.float32, 2e-8), (torch.float64, 1e-15)])
def test_active_root_objective_preserves_full_loss_differences_and_gradients(dtype, atol):
    target = torch.full((1, 3, 3, 33), .1, dtype=dtype)
    target[..., :16] = .002
    valid = torch.ones_like(target, dtype=torch.bool)
    valid[:, 2, 1, 20:] = False
    free = torch.zeros_like(valid)
    free[..., :2, 16:21] = True
    free &= valid
    baseline = target.clone()
    baseline[..., 0, 0] += .02
    baseline[..., 0, 16] += .01
    options = dict(OPTIONS, valid=valid, dark=[True], display_exposure=[2.1], camera_to_linear=torch.eye(3)[None], dtype=dtype)
    reduced = _active_root_objective(target, free, "total", options, None)
    prediction = torch.where(free, baseline - .003, baseline).requires_grad_()
    full_value = n7_loss(prediction, target, **options)[0]
    reduced_value = reduced(prediction)
    full_delta = full_value - n7_loss(baseline, target, **options)[0]
    torch.testing.assert_close(reduced_value - reduced(baseline), full_delta, atol=atol, rtol=0)
    full_gradient, = torch.autograd.grad(full_value, prediction)
    reduced_gradient, = torch.autograd.grad(reduced_value, prediction)
    torch.testing.assert_close(reduced_gradient[free], full_gradient[free], atol=5*atol, rtol=0)


@slow
def test_boundary_gate_reports_solver_failure_even_at_a_stationary_point(monkeypatch):
    import measurements.loss_checks as checks

    fixture = boundary_1d_fixture(rows=4, channel=0)
    measured = checks.minimize
    calls = 0

    def failed_status(*args, **kwargs):
        nonlocal calls
        fit = measured(*args, **kwargs)
        calls += 1
        if calls == 3:
            return type(fit)(fit, success=False, status=9, message="test termination")
        return fit

    monkeypatch.setattr(checks, "minimize", failed_status)
    result = check_boundary(**fixture, amplitudes=())
    failed = result["minima"]["total"]
    assert failed["start"] == "zero"
    assert failed["gradient_inf"] <= checks.GRADIENT_TOLERANCE
    assert failed["solver_status"] == 9
    assert not failed["solver_success"] and not result["converged"] and not result["passed"]
    assert result["multiple_stationary_points"]


@pytest.mark.parametrize("converged, ratio, valid", [(False, 100., False), (True, 10., False), (True, 11., True)])
@slow
def test_ratio_first_control_is_reported_without_gating_the_boundary(monkeypatch, capsys, converged, ratio, valid):
    import measurements.loss_checks as checks

    fixture = boundary_1d_fixture(rows=4, channel=0)
    minimize_boundary = checks.minimize_boundary

    def with_control_status(*args, **kwargs):
        result = minimize_boundary(*args, **kwargs)
        if kwargs.get("objective") == "ratio_first":
            result["converged"] = converged
            result["solver_status"] = 0 if converged else 2
            result["solver_message"] = "CONVERGENCE" if converged else "ABNORMAL"
            result["flux"]["max_source_root_ratio"] = ratio
        return result

    monkeypatch.setattr(checks, "minimize_boundary", with_control_status)
    result = check_boundary(**fixture, amplitudes=())
    assert result["converged"] and result["passed"]
    assert result["control_valid"] is valid
    checks._print_boundary("control", result)
    output = capsys.readouterr().out
    assert ("对照有效" if valid else "对照无效") in output
    if not converged:
        assert "status=2" in output and "ABNORMAL" in output


def test_multistart_compares_objective_and_keeps_the_worst_gate():
    def minimum(value, source_ratio):
        return dict(converged=True, objective_value=value,
                    flux=dict(source_passed=source_ratio <= 1.05, follow_passed=True, positive_passed=True,
                              max_source_root_ratio=source_ratio, max_follow_ratio=0., positive_fraction=0.))

    good, bad = minimum(.51, .99), minimum(.5, 1.1)
    worst, span, multiple = _compare_starts((good, bad))
    assert worst is bad
    assert span == pytest.approx(.01960784314)
    assert multiple
    assert _compare_starts((good, minimum(.51, 1.06)))[2]
    assert _compare_starts((good, minimum(.50, .99)))[2]
    assert not _compare_starts((good, minimum(.51001, .99)))[2]


@pytest.mark.parametrize(("dtype", "spread", "passed"), [
    (torch.float64, .75e-6, True), (torch.float64, 1.5e-6, False), (torch.float32, 1.5e-6, True),
])
def test_boundary_gate_compares_all_fp64_endpoints_on_free_valid_pixels(monkeypatch, dtype, spread, passed):
    import measurements.loss_checks as checks

    fixture = boundary_1d_fixture(rows=4, channel=0)
    fixture.pop("copies")
    edge = 65
    fixture["valid"][0, 0, 1, edge + 1] = False
    signs = {"zero": 0, "negative": -1, "positive": 1}

    def solved(prediction, target, bright_mask, *, objective="total", start="zero", **options):
        endpoint = prediction.to(dtype).clone()
        sign = signs[start]
        endpoint[0, 0, 1, edge] += sign * spread / 2
        endpoint[0, 0, 1, edge + 1] += sign
        endpoint[0, 0, 0, edge] += sign
        flux = dict(source_passed=True, follow_passed=True, positive_passed=True, passed=True,
                    max_source_root_ratio=1., max_follow_ratio=0., positive_fraction=0.)
        return dict(prediction=endpoint, objective_value=.01, start=start, converged=True, flux=flux)

    monkeypatch.setattr(checks, "minimize_boundary", solved)
    monkeypatch.setattr(checks, "verify_main_minimum", lambda *args, **kwargs: dict(passed=True))
    result = check_boundary(**fixture, margin=1, dtype=dtype, amplitudes=())
    assert result["converged"] and result["relative_span"] == 0
    if dtype == torch.float64:
        assert result["endpoint_delta"] == pytest.approx(spread, abs=1e-15)
    else:
        assert result["endpoint_delta"] is None
    assert result["passed"] is passed


@slow
def test_white_green_refinement_does_not_jump_to_a_higher_stationary_point(slow_boundaries):
    minimum = slow_boundaries["coloured"][1]["levels"][2]["minima"]["total"]
    assert minimum["converged"]
    assert minimum["objective_value"] <= minimum["fit_value"] + 2 * float(np.spacing(minimum["fit_value"]))


def test_boundary_suite_gates_only_in_range_levels_and_quick_skips_large_windows(monkeypatch):
    import measurements.loss_checks as checks

    seen, precisions, fail_inside = [], [], False

    def measured(**inputs):
        level = float(inputs["target"].max())
        seen.append((level, inputs["target"].shape[-2:]))
        precisions.append(inputs["dtype"])
        # Independent synthetic outcomes exercise suite selection, not the loss.
        passed = level < 4 and not (fail_inside and level > 3)
        ratio = .5 + .5 * (min(level, 3.36) - .8) / 2.56
        return dict(passed=passed, minima={"total": {"flux": {"source_root_ratios": np.full((1, 3, 1, 1), ratio)}}})

    monkeypatch.setattr(checks, "check_boundary", measured)
    full = checks.boundary_suite()
    assert full["passed"]
    assert any(shape == (128, 256) for _, shape in seen)
    assert all(not row["levels"][-1]["assessed"] and not row["levels"][-1]["passed"] for row in full["coloured"])
    assert full["coloured"][0]["source_ratio_changes"][2] > .9
    fail_inside = True
    assert not checks.boundary_suite()["passed"]
    fail_inside = False
    seen.clear()
    assert set(precisions) == {torch.float32}
    precisions.clear()
    quick = checks.boundary_suite(quick=True, dtype=torch.float64)
    assert quick["passed"]
    assert set(precisions) == {torch.float64}
    assert "two" not in quick["neutral"]
    assert all(level < 4 and shape in ((4, 128), (16, 128)) for level, shape in seen)
    assert all(row["brightness"] == (.8, 1.6, 3.36) for row in quick["coloured"])


def test_flux_statistics_follow_the_selected_pool_grid():
    target = torch.full((1, 3, 16, 32), .8)
    baseline = target.clone()
    baseline[..., 16] += .02
    free = torch.ones_like(target, dtype=torch.bool)
    free[..., 16] = False
    prediction = baseline.clone()
    prediction[..., 17] -= .01
    assert boundary_flux(prediction, target, baseline, free)["passed"]
    shifted = boundary_flux(prediction, target, baseline, free, pool_offset=(0, 1))
    assert not shifted["passed"]
    assert shifted["max_root_excess"] == pytest.approx(.16, abs=1e-6)


@pytest.mark.parametrize("bright_level", [.08, 8.])
@slow
def test_boundary_flux_is_not_amplified_by_brightness_ratio(bright_level):
    fixture = boundary_1d_fixture(bright_level)
    fixture.pop("probe_positions")
    minimum = minimize_boundary(**fixture, objective="main")
    assert minimum["converged"]
    assert minimum["flux"]["passed"]
    assert minimum["flux"]["peak"] <= .04


def test_frequency_report_uses_equal_rms_and_covers_the_old_cutoff():
    rows = frequency_weights(side=64)
    assert [row["frequency"] for row in rows] == [.03, .10, .20, .35, .50, .70, .90]
    assert all(row["rms"] == pytest.approx(.005, abs=1e-8) for row in rows)
    assert all(0 < row["main"] <= 1 and row["total"] > 0 for row in rows)
    assert rows[0]["main"] > rows[-1]["main"]
    # Root-interior luma_gradient raises total high-frequency supervision above DC.
    assert rows[-1]["total"] > rows[0]["total"]


def test_multiscale_level_weights_default_equal_and_validate_inputs():
    wave = (torch.arange(32) % 2).float() * 2 - 1
    error = .01 * wave[None, None, None].expand(1, 3, 16, 32)
    scale = torch.full_like(error, .1)
    default = multiscale_loss(error, scale)
    equal = multiscale_loss(error, scale, level_weights=(1., 1., 1., 1., 1.))
    legacy = multiscale_loss(error, scale, level_weights=(1., 2., 4., 8., 16.))
    torch.testing.assert_close(default, equal, rtol=0, atol=0)
    assert float(default / legacy) == pytest.approx(31 / 5, rel=2e-6)
    for bad in ((1., 1.), (1., -1., 1., 1., 1.), (0., 0., 0., 0., 0.),
                (float("nan"), 1., 1., 1., 1.), (True, 1., 1., 1., 1.)):
        with pytest.raises(ValueError, match="level_weights"):
            multiscale_loss(error, scale, level_weights=bad)


def test_pixel_snr_has_known_value_zero_spatial_bleed_and_respects_no_grad():
    target = torch.tensor([.04, .08, .06], dtype=torch.float64)[None, :, None, None].expand(1, 3, 1, 1)
    error = torch.tensor([.002, -.001, .003], dtype=torch.float64)[None, :, None, None]
    sigma = .01
    ch = lambda r: math.sqrt(r * r + 1e-6) - 1e-3
    knee = lambda amp, sig: PIXEL_SNR_KNEE_LOW - (PIXEL_SNR_KNEE_LOW - PIXEL_SNR_KNEE) * (amp / (amp + 6 * sig))
    cam = sum(ch(e / (2 * sigma + knee(t, sigma) * t)) for e, t in zip((.002, -.001, .003), (.04, .08, .06))) / 3
    y_val = .2126 * .04 + .7152 * .08 + .0722 * .06
    c_sig = math.sqrt(2) * sigma
    c_scale = 2 * c_sig + knee(y_val, c_sig) * y_val
    chr_val = (ch(.003 / c_scale) + ch(.004 / c_scale) + ch(-.001 / c_scale)) / 3
    _, parts = n7_loss(target + error, target, camera_to_linear=torch.eye(3, dtype=torch.float64),
                       sigma=sigma, dtype=torch.float64)
    assert float(parts["pixel_snr"]) == pytest.approx(.5 * cam + .5 * chr_val, rel=1e-12)

    # Strictly pointwise: perturbing a dark pixel produces zero pixel_snr gradient on any other pixel.
    boundary = torch.full((1, 3, 16, 32), .002, dtype=torch.float64)
    boundary[..., 16:] = .8
    prediction = boundary.clone()
    prediction[..., 8, 15] += .02
    prediction.requires_grad_()
    only_snr = LossWeights(main=0., chroma=0., display=0., pixel_snr=1., frame=0.,
                           chroma_gradient=0., luma_gradient=0., envelope=0.)
    loss, _ = n7_loss(prediction, boundary, weights=only_snr, dtype=torch.float64, **OPTIONS)
    gradient, = torch.autograd.grad(loss, prediction)
    assert gradient[..., 8, 15].abs().sum() > 0
    gradient[..., 8, 15] = 0
    assert torch.count_nonzero(gradient) == 0

    # Under torch.no_grad(), default pixel_snr, chroma_gradient, luma_gradient and envelope never re-enable autograd.
    pred_ng = (target + error).clone().requires_grad_()
    with torch.no_grad():
        total_ng, _ = n7_loss(pred_ng, target, camera_to_linear=torch.eye(3), sigma=sigma)
    assert not total_ng.requires_grad


def test_day_and_night_flat_fine_noise_balance_and_coarse_priority():
    generator = torch.Generator().manual_seed(7301)
    side = 64
    checker = ((torch.arange(side)[:, None] + torch.arange(side)[None, :]) % 2).float() * 2 - 1
    chroma_pattern = checker[None, None] * torch.tensor([1., 0., -1.])[None, :, None, None]
    for label, level, exposure in (("day", .25, 1.9), ("night", .002, 8.4)):
        target = torch.full((1, 3, side, side), level)
        sigma = (ALPHA * target + BETA).sqrt()
        # 1-sigma matched-RMS checkerboard chroma noise
        fine_err = chroma_pattern * sigma * (1.5 ** .5)
        white = torch.randn((1, 3, side, side), generator=generator) * sigma
        blotch = torch.randn((1, 3, side // 16, side // 16), generator=generator).repeat_interleave(16, -2).repeat_interleave(16, -1)
        blotch = blotch * (white.std((-2, -1), keepdim=True) / blotch.std((-2, -1), keepdim=True))
        opts = dict(camera_to_linear=torch.eye(3), alpha=ALPHA, beta=BETA, display_exposure=exposure)
        total_fine, _ = n7_loss(target + fine_err, target, **opts)
        _, parts_white = n7_loss(target + white, target, **opts)
        _, parts_blotch = n7_loss(target + blotch, target, **opts)
        # Multiscale pooling strictly prioritizes coarse blotches over matched-variance white noise.
        assert float(parts_blotch["main"]) > 1.8 * float(parts_white["main"]) > 0, label
        assert float(parts_blotch["chroma"]) > 1.8 * float(parts_white["chroma"]) > 0, label
        if label == "day":
            day_fine = float(total_fine)
            # Without pixel_snr, gradients or envelope, daytime fine penalty collapses relative to v4 defaults.
            coarse_only, _ = n7_loss(target + fine_err, target,
                                     weights=LossWeights(pixel_snr=0., chroma_gradient=0., luma_gradient=0., envelope=0.), **opts)
            assert day_fine > 4 * float(coarse_only)
        else:
            night_fine = float(total_fine)
    assert night_fine / day_fine < 6.


def test_chroma_gradient_compat_blocks_400x_bright_dark_boundary_leak():
    # Equal scales -> compat=1; 2x scale ratio -> compat=(2*0.1*0.2/(0.01+0.04))^2 = 0.64.
    error = torch.zeros(1, 3, 1, 2, dtype=torch.float64)
    error[..., 1] = .01
    clean = torch.zeros_like(error)
    matched = chroma_gradient_loss(error, clean, torch.full_like(error, .15), dtype=torch.float64)
    ratio_2x_scale = torch.tensor([[[[.1, .2]]]], dtype=torch.float64).expand_as(error)
    ratio_2x = chroma_gradient_loss(error, clean, ratio_2x_scale, dtype=torch.float64)
    assert float(ratio_2x / matched) == pytest.approx(.64, rel=1e-12)

    # 400x scale step (0.002 vs 0.8): compat suppresses boundary edge by ~40,000x.
    step_scale = torch.tensor([[[[.002, .8]]]], dtype=torch.float64).expand_as(error)
    same_pair = torch.full_like(error, .401)
    cross = chroma_gradient_loss(error, clean, step_scale, dtype=torch.float64)
    uniform = chroma_gradient_loss(error, clean, same_pair, dtype=torch.float64)
    expected_compat = (2 * .002 * .8 / (.002 ** 2 + .8 ** 2)) ** 2
    assert float(cross / uniform) == pytest.approx(expected_compat, rel=1e-12)
    assert float(cross / uniform) < 3e-5

    # With active root-interior chroma_gradient=0.35 and luma_gradient=0.25, ALL roots pass no_amplification.
    fixture = boundary_1d_fixture(rows=4, channel=0)
    fixture.pop("probe_positions")
    minimum = minimize_boundary(**fixture, weights=LossWeights(chroma_gradient=.35, luma_gradient=.25),
                                dtype=torch.float64)
    assert minimum["converged"]
    flux = minimum["flux"]
    assert flux["no_amplification"]
    assert flux["max_source_root_ratio"] < .05
    assert flux["max_follow_ratio"] <= 1.
    assert flux["positive_fraction"] < .02


def test_three_opponent_symmetry_eliminates_purple_yellow_deficit():
    target = torch.full((1, 3, 16, 16), .25, dtype=torch.float64)
    luma_r, luma_g, luma_b = .2126, .7152, .0722
    pg = torch.tensor([1., -(luma_r + luma_b) / luma_g, 1.], dtype=torch.float64)
    py = torch.tensor([-luma_b / (luma_r + luma_g), -luma_b / (luma_r + luma_g), 1.], dtype=torch.float64)
    pg = (pg / pg.square().mean().sqrt() * .02)[None, :, None, None]
    py = (py / py.square().mean().sqrt() * .02)[None, :, None, None]
    opts = dict(camera_to_linear=torch.eye(3, dtype=torch.float64), sigma=.004, dtype=torch.float64)
    _, p_pg = n7_loss(target + pg, target, **opts)
    _, p_py = n7_loss(target + py, target, **opts)
    # 3-opponent removes the 1.77x purple-yellow penalty gap on both chroma and display.
    assert .90 <= float(p_py["chroma"] / p_pg["chroma"]) <= 1.25
    assert .90 <= float(p_py["display"] / p_pg["display"]) <= 1.25


def test_luma_gradient_loss_compat_root_seam_and_jaggy_sensitivity():
    # Equal scales -> compat=1; 400x step -> compat < 3e-5 even when diff scale uses SNR scale.
    error = torch.zeros(1, 1, 1, 2, dtype=torch.float64)
    error[..., 1] = .01
    snr_scale = torch.tensor([[[[.004, .028]]]], dtype=torch.float64)
    weber_step = torch.tensor([[[[.002, .8]]]], dtype=torch.float64)
    same_weber = torch.full_like(weber_step, .401)
    cross = luma_gradient_loss(error, snr_scale, compat_scale=weber_step, dtype=torch.float64)
    uniform = luma_gradient_loss(error, snr_scale, compat_scale=same_weber, dtype=torch.float64)
    assert float(cross / uniform) < 3e-5

    # Root-seam masking decouples adjacent 16x16 roots aligned with pool_offset.
    seam_err = torch.zeros(1, 1, 1, 32, dtype=torch.float64)
    seam_err[..., 16:] = .02
    unit = torch.ones_like(seam_err)
    assert float(luma_gradient_loss(seam_err, unit, pool_offset=(0, 0), dtype=torch.float64)) == 0.
    assert float(luma_gradient_loss(seam_err, unit, pool_offset=(0, 1), dtype=torch.float64)) > 0.

    # Full default n7_loss (with chroma_gradient=0.2 and luma_gradient=0.25) has zero cross-root gradient.
    target = torch.full((1, 3, 16, 32), .25, dtype=torch.float64)
    pred = target.clone()
    pred[..., 15] += .02
    pred.requires_grad_()
    loss, _ = n7_loss(pred, target, pool_offset=(0, 0), dtype=torch.float64, **OPTIONS)
    loss.backward()
    assert pred.grad[..., :16].abs().sum() > 0
    assert torch.count_nonzero(pred.grad[..., 16:]) == 0


def test_frame_check_loss_joint_confidence_uses_valid_channel_minimum():
    offset = torch.zeros(1, 2, 2, 2, 2)
    target = torch.tensor([[[[[.8, .8], [.5, .5]], [[.1, .9], [.5, .5]], [[.9, .1], [.5, .5]]]]]).expand(1, 2, 3, 2, 2).clone()
    valid = torch.ones_like(target, dtype=torch.bool)
    valid[:, :, 2, 0, 0] = False  # B invalid at (0,0): valid channels R=.8, G=.1 -> min=.1
    valid[:, :, 0, 0, 1] = False  # R invalid at (0,1)
    valid[:, :, 2, 0, 1] = False  # B invalid at (0,1): only G=.9 valid -> min=.9
    valid[:, :, :, 1, 1] = False  # all channels invalid at (1,1) -> excluded

    conf1 = torch.full((1, 2, 1, 2, 2), .4, requires_grad=True)
    loss1, parts1 = frame_check_loss(conf1, offset, target, offset, confidence_valid=valid)
    conf3 = torch.full((1, 2, 3, 2, 2), .4, requires_grad=True)
    loss3, parts3 = frame_check_loss(conf3, offset, target, offset, confidence_valid=valid, joint_confidence=True)
    torch.testing.assert_close(loss1, loss3)
    torch.testing.assert_close(parts1["confidence"], parts3["confidence"])

    expected_targets = torch.tensor([.1, .9, .5])
    expected_bce = torch.nn.functional.binary_cross_entropy(torch.full_like(expected_targets, .4), expected_targets)
    assert float(parts1["confidence"]) == pytest.approx(float(expected_bce), rel=1e-6)
    loss1.backward()
    assert torch.isfinite(conf1.grad).all()
    assert float(conf1.grad[:, :, :, 1, 1].abs().max()) == 0.
    assert float(conf1.grad[:, :, :, 0, 0].abs().min()) > 0.


def test_m31_saturation_mask_eliminates_fake_magenta_gradient_and_validates_white():
    result = check_saturated_highlight_chroma()
    assert result["passed"]
    assert result["masked_color_loss"] == 0.
    assert result["full_rb_spurious_grad_inf"] == 0.
    assert result["unmasked_color_loss"] > .02
    assert result["neon_collapse_chroma"] > .02
    assert result["neon_collapse_chroma_grad"] > .02
    assert result["neon_collapse_r_grad"] < 0.
    assert result["saturated_bar_luma_grad"] > 1e-4

    # Per-channel white vector: above-white headroom on saturated R has zero chroma loss,
    # downward collapse on saturated R is supervised at PARTIAL_SAT_WEIGHT, and all-3-saturated has zero chroma.
    target = torch.tensor([.85, .5, .4])[None, :, None, None].expand(1, 3, 8, 8).clone()
    pred_hi = target + torch.tensor([.05, 0., 0.])[None, :, None, None]
    _, masked_hi = n7_loss(pred_hi, target, white=[.85, 1., 1.], **OPTIONS)
    _, unmasked_hi = n7_loss(pred_hi, target, white=[1., 1., 1.], **OPTIONS)
    assert float(masked_hi["chroma"]) == 0. and float(masked_hi["chroma_gradient"]) == 0.
    assert float(unmasked_hi["chroma"]) > 0. and float(masked_hi["main"]) > 0.

    pred_drop = target + torch.tensor([-.15, 0., 0.])[None, :, None, None]
    _, masked_drop = n7_loss(pred_drop, target, white=[.85, 1., 1.], **OPTIONS)
    _, unmasked_drop = n7_loss(pred_drop, target, white=[1., 1., 1.], **OPTIONS)
    assert 0. < float(masked_drop["chroma"]) < float(unmasked_drop["chroma"])

    all_sat = torch.tensor([.85, 1., 1.])[None, :, None, None].expand(1, 3, 8, 8).clone()
    _, masked_all = n7_loss(all_sat - .1, all_sat, white=[.85, 1., 1.], **OPTIONS)
    assert float(masked_all["chroma"]) == 0. and float(masked_all["chroma_gradient"]) == 0.

    for bad_white in (0., -1., float("nan"), float("inf"), True, [1., -1., 1.]):
        with pytest.raises(ValueError):
            n7_loss(pred_hi, target, white=bad_white, **OPTIONS)


def test_m32_support_frames_snr_knee_stride2_and_narrow_dark_ridge():
    # 1. Multi-frame sigma_eff = sigma / sqrt(clamp(support, 1, 7)) boosts static 7-frame night edges
    # while 2.0x area boost elevates support <= 1.5 islands in main and chroma.
    target = torch.full((1, 3, 16, 16), .008, dtype=torch.float64)
    error = torch.tensor([.0005, -.0003, .0004], dtype=torch.float64)[None, :, None, None]
    opts = dict(camera_to_linear=torch.eye(3, dtype=torch.float64), alpha=ALPHA, beta=BETA, dtype=torch.float64)
    _, fallback = n7_loss(target + error, target, **opts)
    _, s1 = n7_loss(target + error, target, support_frames=torch.ones(1, 1, 16, 16, dtype=torch.float64), **opts)
    _, s7 = n7_loss(target + error, target, support_frames=torch.full((1, 1, 16, 16), 7., dtype=torch.float64), **opts)
    assert float(s7["pixel_snr"]) > 1.8 * float(s1["pixel_snr"])
    torch.testing.assert_close(s1["pixel_snr"], fallback["pixel_snr"])
    torch.testing.assert_close(s1["main"], 2. * fallback["main"])
    torch.testing.assert_close(s1["chroma"], 2. * fallback["chroma"])
    torch.testing.assert_close(s7["main"], fallback["main"])

    # Out-of-range support_frames clamps cleanly to [1.0, 7.0]; invalid booleans/NaNs reject.
    _, s_hi = n7_loss(target + error, target, support_frames=torch.full((1, 1, 16, 16), 20., dtype=torch.float64), **opts)
    _, s_lo = n7_loss(target + error, target, support_frames=torch.full((1, 1, 16, 16), .2, dtype=torch.float64), **opts)
    torch.testing.assert_close(s_hi["pixel_snr"], s7["pixel_snr"])
    torch.testing.assert_close(s_lo["pixel_snr"], s1["pixel_snr"])
    for bad_sup in (True, float("nan"), torch.ones(1, 2, 16, 16)):
        with pytest.raises(ValueError):
            n7_loss(target, target, support_frames=bad_sup, **opts)

    # 2. Stride-2 difference catches period-4 packed-cell wave [+, +, -, -] (f_2x = 0.25) with zero root leak.
    cell_wave = torch.tensor([1., 1., -1., -1.], dtype=torch.float64).repeat(4)[None, None, None] * .01
    scale = torch.full((1, 1, 4, 16), .1, dtype=torch.float64)
    val_total = float(luma_gradient_loss(cell_wave.expand_as(scale), scale, pool_offset=(0, 0), dtype=torch.float64))
    # Every stride-2 pair across [+,+,-,-] jumps by +/-0.02 (every pair active!), whereas half of stride-1 pairs are 0.
    assert val_total > 0.

    # 3. Narrow <=4-site dark ridge flanked on BOTH sides by bright pixels gets compat >= 0.05 floor,
    # whereas wide (>4-site) monotone step edge keeps ~40,000x suppression!
    bar_clean = torch.full((1, 1, 4, 16), .8, dtype=torch.float64)
    bar_clean[..., 6:9] = .015  # 3-site narrow dark bar flanked by 0.8 inside root [0..15]
    bar_err = torch.zeros_like(bar_clean)
    bar_err[..., 6:9] = .01
    snr_s = torch.full_like(bar_clean, .02)
    narrow_loss = float(luma_gradient_loss(bar_err, snr_s, clean_luma=bar_clean, compat_scale=bar_clean,
                                           pool_offset=(0, 0), dtype=torch.float64))

    wide_clean = torch.full((1, 1, 4, 16), .8, dtype=torch.float64)
    wide_clean[..., :8] = .015  # 8-site wide monotone step edge (only bright on right side)
    wide_err = torch.zeros_like(wide_clean)
    wide_err[..., :8] = .01
    wide_loss = float(luma_gradient_loss(wide_err, snr_s, clean_luma=wide_clean, compat_scale=wide_clean,
                                         pool_offset=(0, 0), dtype=torch.float64))
    assert narrow_loss > 40. * wide_loss


def test_m33_envelope_loss_asymmetry_root_isolation_and_masked_invariance():
    asym = check_step_overshoot_asymmetry()
    assert asym["passed"]
    assert asym["inward_blur_envelope"] == 0.
    assert asym["overshoot_envelope"] > 0.
    assert asym["overshoot_to_blur_ratio"] > 1.01
    assert asym["phase_avg_ratio"] > 1.008

    # Strictly zero penalty anywhere inside [T_min - slack, T_max + slack], positive outside, zero cross-root leak.
    target = torch.full((1, 3, 16, 32), .1, dtype=torch.float64)
    target[..., 8:16] = .5
    target[..., 16:] = .9
    scale = torch.full_like(target, .02)
    inward = target.clone()
    inward[..., 7] = .35
    inward[..., 8] = .25
    assert float(envelope_loss(inward, target, scale, pool_offset=(0, 0), dtype=torch.float64)) == 0.

    # Dead-zone slack eliminates peak shaving on flat/extremum sites within 0.5*scale + 0.02*(t_max - t_min).
    within_slack = target.clone()
    within_slack[..., 4, 4] += .009  # flat site: slack = 0.5 * 0.02 = 0.010
    within_slack[..., 4, 8] += .017  # step site (span 0.4): slack = 0.02*0.4 + 0.01 = 0.018
    assert float(envelope_loss(within_slack, target, scale, pool_offset=(0, 0), dtype=torch.float64)) == 0.

    # Across the x=15|16 root seam, Root 0 does NOT see 0.9 from Root 1!
    seam_over = target.clone()
    seam_over[..., 15] = .6  # exceeds Root 0's T_max+slack = 0.5 + 0.01 = 0.51 even though Root 1 has 0.9!
    seam_over.requires_grad_()
    env_val = envelope_loss(seam_over, target, scale, pool_offset=(0, 0), dtype=torch.float64)
    assert float(env_val.detach()) > 0.
    env_val.backward()
    assert seam_over.grad[..., 15].abs().sum() > 0.
    assert torch.count_nonzero(seam_over.grad[..., 16:]) == 0


def test_v5_l3_diagonal_stride1_catches_quincunx_with_zero_root_leak():
    """Diagonal stride-1 pairs (y+1,x+1)-(y,x) & (y+1,x-1)-(y,x) peak at |H|=2 on f_2x=(+/-0.25, +/-0.25)."""
    yy, xx = torch.meshgrid(torch.arange(16, dtype=torch.float64),
                            torch.arange(16, dtype=torch.float64), indexing="ij")
    for sign in (1., -1.):
        # Pure diagonal quincunx carrier at f_2x = (+0.25, sign*0.25): cos(pi/2 * (y + sign*x))
        wave = torch.cos(.5 * math.pi * (yy + sign * xx))[None, None] * .01
        scale = torch.full_like(wave, .1)
        clean = torch.zeros_like(wave)
        full_l = float(luma_gradient_loss(wave, scale, pool_offset=(0, 0), dtype=torch.float64))
        full_c = float(chroma_gradient_loss(wave.expand(1, 3, 16, 16), clean.expand(1, 3, 16, 16),
                                            scale.expand(1, 3, 16, 16), pool_offset=(0, 0), dtype=torch.float64))
        assert full_l > 0. and full_c > 0.

    # Cross-root diagonal isolation: perturbing (15, 15) in Root (0,0) must not leak into Root (1,1) at (16,16).
    target = torch.full((1, 3, 32, 32), .25, dtype=torch.float64)
    pred = target.clone()
    pred[..., 15, 15] += .02
    pred.requires_grad_()
    loss, _ = n7_loss(pred, target, pool_offset=(0, 0), dtype=torch.float64, **OPTIONS)
    loss.backward()
    assert pred.grad[..., :16, :16].abs().sum() > 0
    assert torch.count_nonzero(pred.grad[..., 16:, :]) == 0
    assert torch.count_nonzero(pred.grad[..., :, 16:]) == 0


def test_v5_l4_and_partial_sat_active_root_parity():
    """Verify +3 EV dark threshold (0.012) and exact FP64 active-root parity with partial saturation."""
    # Dark threshold 0.012: median 0.010 is dark (+3 EV active), median 0.015 is not dark.
    mid_dark = torch.full((1, 3, 8, 8), .010, dtype=torch.float64)
    mid_bright = torch.full((1, 3, 8, 8), .015, dtype=torch.float64)
    _, parts_dark = n7_loss(mid_dark + .001, mid_dark, dtype=torch.float64, **OPTIONS)
    _, parts_bright = n7_loss(mid_bright + .001, mid_bright, dtype=torch.float64, **OPTIONS)
    assert float(parts_dark["display_2ev"]) > float(parts_dark["display_0ev"]) > 0.
    assert float(parts_bright["display_2ev"]) == 0.

    # Active-root FP64 parity with partially-saturated pixels (G>1.0, R/B<1.0) and all-3-saturated pixels.
    target = torch.full((1, 3, 16, 32), .2, dtype=torch.float64)
    target[:, 0, :, 16:24] = .55
    target[:, 1, :, 16:24] = 1.35  # single-G-saturated
    target[:, 2, :, 16:24] = .60
    target[:, :, :, 24:] = 1.8     # all-3-saturated
    valid = torch.ones_like(target, dtype=torch.bool)
    free = torch.zeros_like(valid)
    free[..., 2:14, 16:30] = True
    baseline = target.clone()
    baseline[..., 4, 14] += .02
    options = dict(OPTIONS, valid=valid, dark=[False], white=1., dtype=torch.float64)
    reduced = _active_root_objective(target, free, "total", options, None)
    prediction = torch.where(free, baseline - .05, baseline).requires_grad_()
    full_value = n7_loss(prediction, target, **options)[0]
    reduced_value = reduced(prediction)
    full_delta = full_value - n7_loss(baseline, target, **options)[0]
    torch.testing.assert_close(reduced_value - reduced(baseline), full_delta, atol=1e-15, rtol=0)
    full_grad, = torch.autograd.grad(full_value, prediction)
    reduced_grad, = torch.autograd.grad(reduced_value, prediction)
    torch.testing.assert_close(reduced_grad[free], full_grad[free], atol=5e-15, rtol=0)
