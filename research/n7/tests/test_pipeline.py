"""Trainability, feature semantics, simulator boundary and checkpoint behavior."""
from dataclasses import replace
import json
import math
from pathlib import Path
import random

import numpy as np
import pytest
import torch

from n7.evidence import KEYS, NativeEvidence, to_device, validate
from n7.simulate import N7Simulator, SimulatorConfig
from n7.normalize import FEATURE_LIMIT, WEIGHT_SMOOTHING, apply_residual, network_input, normalize
from n7.pipeline import CONTRACT, N7Pipeline, frame_inputs, load_checkpoint
from n7.unfold import fill, unfold
from reference.unfold import fill as reference_fill
from reference.unfold import unfold as reference_unfold


@pytest.mark.parametrize("frame_check", (False, True))
def test_zero_head_is_bitwise_physical_and_matches_reference(burst_factory, tiny_config, frame_check):
    e = burst_factory(batch=4, height=48, width=64)
    model = N7Pipeline(tiny_config, frame_check=frame_check)
    out = model(e)
    assert torch.equal(out["output"], out["physical"])
    assert torch.equal(out["confidence"][:, 0], torch.ones_like(out["confidence"][:, 0]))
    assert torch.count_nonzero(out["offset"]) == 0
    # Reference parity and linear confidence-convexity hold identically on bursts without mixed kind=1 support clipping
    e_no_upper = dict(e, kinds=torch.where(e["kinds"] == 1, torch.zeros_like(e["kinds"]), e["kinds"]))
    out_no_upper = model(e_no_upper)
    geometric = N7Pipeline(tiny_config, frame_check=False)(e_no_upper)["physical"]
    for b in range(4):
        s = reference_unfold(e_no_upper["raw"][b], e_no_upper["kinds"][b], e_no_upper["flow"][b], e_no_upper["cfa"][b].tolist())
        torch.testing.assert_close(geometric[b], reference_fill(s["S"], s["W"]), atol=1e-6, rtol=0)
    span = e_no_upper["raw"].flatten(1).amax(1).clamp_min(0) - e_no_upper["raw"].flatten(1).amin(1).clamp_max(0)
    bound = (1 - .99 ** 2) * span[:, None, None, None]
    assert bool(((out_no_upper["physical"] - geometric).abs() <= bound + 1e-6).all())
    if frame_check:
        torch.testing.assert_close(out["confidence"][:, 1:], torch.full_like(out["confidence"][:, 1:], .99), atol=1e-7, rtol=0)
    if not frame_check:
        e["reliability"].zero_()
        assert torch.equal(model(e)["physical"], out["physical"])


def test_frame_inputs_hdr_dark_bar_ref_var_avoids_box_base_inflation(burst_factory):
    # M1.2: On an uncensored dark reference pixel (0.015) inside a bright 18x18 window (1.0),
    # ref_var uses min(base, ref + 3*sigma_base) rather than inflated box base, boosting FrameCheck SNR sensitivity.
    e = burst_factory(batch=1, frames=2, height=32, width=32)
    e["kinds"].zero_()
    e["flow"].zero_()
    e["reliability"].fill_(1.0)
    e["noise_alpha"].fill_(1e-3)
    e["noise_beta"].fill_(1e-6)
    e["raw"].fill_(1.0)
    # Single dark cell at center (16:18, 16:18) on reference frame 0, while support frame 1 blooms to 0.25!
    e["raw"][:, 0, 16:18, 16:18] = 0.015
    e["raw"][:, 1, 16:18, 16:18] = 0.25
    diff = frame_inputs(e)["inputs"][0, 1, 8:12, 8, 8]
    # With inflated box base (~0.988), denom would be sqrt(0.000988 + 0.000988) ~ 0.0445 -> diff ~ 5.28;
    # with M1.2 bounded ref_var, denom drops significantly so normalized disagreement exceeds 6.5!
    assert float(diff.min()) > 6.5


def test_offset_switch_and_reference_identity(burst_factory, tiny_config):
    e = burst_factory(batch=1)
    model = N7Pipeline(tiny_config)
    with torch.no_grad():
        model.frame_check.head.bias[-2:].fill_(.4)
    out = model(e)
    assert torch.count_nonzero(out["offset"][:, 0]) == 0
    assert out["offset"][:, 1:].abs().min() > .1
    model.offset_enabled = False
    without = model(e)
    assert torch.count_nonzero(without["offset"]) == 0
    assert (out["physical"] - without["physical"]).abs().max() > 1e-4


def test_pipeline_positions_preserve_forward_and_detach_displacement(burst_factory, tiny_config):
    evidence = burst_factory(batch=1, height=32, width=32)
    model = N7Pipeline(tiny_config)
    head = model.frame_check.head.weight
    default = model(evidence)
    recorded = model(evidence, return_positions=True)
    positions = recorded.pop("positions")
    replay = model(evidence, positions=positions, return_positions=True)
    assert torch.equal(replay.pop("positions"), positions)
    for name in default:
        assert torch.equal(default[name], recorded[name]) and torch.equal(default[name], replay[name])
    gradients = [torch.autograd.grad(result["output"].square().sum(), head)[0]
                 for result in (default, recorded, replay)]
    assert torch.equal(gradients[0], gradients[1])
    assert torch.equal(gradients[0][:-2], gradients[2][:-2])
    assert gradients[0][-2:].count_nonzero() > 0 and gradients[2][-2:].count_nonzero() == 0


def test_frame_inputs_have_known_warp_noise_and_censor_behavior(burst_factory):
    e = burst_factory(batch=1, frames=2, height=32, width=32)
    e["kinds"].zero_()
    e["flow"].zero_()
    e["reliability"].fill_(.8)
    e["noise_alpha"].zero_()
    e["noise_beta"].fill_(.01)
    yy, xx = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
    e["raw"][:, 0] = .2 + .01 * xx + .02 * yy
    # Source is displaced by two native pixels, while its radiance is identical.
    e["raw"][:, 1] = .2 + .01 * (xx - 2) + .02 * yy
    e["flow"][:, 1, ..., 0] = 2
    observations = frame_inputs(e)
    inputs = observations["inputs"]
    torch.testing.assert_close(inputs[:, 1, :4, 2:-2, 2:-2], inputs[:, 1, 4:8, 2:-2, 2:-2], atol=1e-7, rtol=0)
    assert inputs[:, 1, 8:12, 2:-2, 2:-2].abs().max() < 1e-6
    e["raw"][:, 1] += .1
    changed = frame_inputs(e)["inputs"]
    torch.testing.assert_close(changed[:, 1, 8:12, 2:-2, 2:-2], torch.full((1, 4, 12, 12), .1 / (.02 ** .5)), atol=1e-6, rtol=0)
    e["kinds"][:, 1, 8:12, 10:14] = 1
    clipped = frame_inputs(e)
    torch.testing.assert_close(clipped["inputs"][:, 1, 8:12, 4:6, 4:6], torch.full((1, 4, 2, 2), .1 / (.02 ** .5)), atol=1e-6, rtol=0)
    assert clipped["censored"][:, 1, :, 4:6, 4:6].min() == 1
    e["kinds"][:, 1, 8:12, 10:14] = 3
    e["raw"][:, 1, 8:12, 10:14] = 999
    invalid = frame_inputs(e)
    assert torch.count_nonzero(invalid["inputs"][:, 1, :4, 4:6, 4:6]) == 0
    assert invalid["inputs"][:, 1, 12, 4:6, 4:6].max() == 0


def test_frame_inputs_assign_the_same_physical_anomaly_to_its_cfa_colour(burst_factory):
    e = burst_factory(batch=4, frames=2, height=32, width=32)
    e["raw"].fill_(.2)
    e["raw"][:, 1, ::2, ::2] += .1
    e["kinds"].zero_()
    e["flow"].zero_()
    e["noise_alpha"].zero_()
    e["noise_beta"].fill_(.01)
    inputs = frame_inputs(e)["inputs"]
    # Phase 00 is R, G on R's row, G on B's row, B for these four CFAs.
    expected = torch.eye(4) * (.1 / math.sqrt(.02))
    torch.testing.assert_close(inputs[:, 1, 8:12, 8, 8], expected, atol=1e-6, rtol=0)
    torch.testing.assert_close(inputs[:, 1, :4, 8, 8], torch.eye(4) * .25, atol=1e-6, rtol=0)


def test_four_cfas_resampling_one_scene_give_identical_frame_inputs(burst_factory):
    e = burst_factory(batch=4, frames=2, height=64, width=64)
    e["kinds"].zero_()
    e["flow"].zero_()
    e["reliability"].fill_(.8)
    y, x = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
    # An RGB scene constant inside each 2x2 cell avoids a physical sampling-
    # location change masquerading as a CFA-channel change.
    scene = torch.stack((.01 + .0003 * x, .02 + .0002 * y, .03 + .001 * torch.sin(x.float())))
    for b in range(4):
        for p, colour in enumerate(e["cfa"][b].tolist()):
            e["raw"][b, 0, p // 2::2, p % 2::2] = scene[colour]
            e["raw"][b, 1, p // 2::2, p % 2::2] = scene[colour] + .0007 * (colour + 1)
            e["noise_alpha"][b, :, p] = .0001 * (colour + 1)
            e["noise_beta"][b, :, p] = .000001 * (colour + 1)
    inputs = frame_inputs(e)["inputs"]
    torch.testing.assert_close(inputs, inputs[:1].expand_as(inputs), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("scale", (.125, 3., 64.))
def test_frame_inputs_are_invariant_to_exposure_and_noise_rescaling(night_flat_factory, scale):
    e = night_flat_factory(batch=4, height=64, width=64)
    e["flow"][:, 1:] = torch.tensor([.6, .8])
    e["kinds"][:, 1, 20:24, 12:16] = 1
    e["kinds"][:, 2, 30:32, 20:24] = 3
    expected = frame_inputs(e)["inputs"]
    changed = dict(e, raw=e["raw"] * scale, noise_alpha=e["noise_alpha"] * scale,
                   noise_beta=e["noise_beta"] * scale ** 2)
    actual = frame_inputs(changed)["inputs"]
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("shift", ((0., 0.), (.6, .8)))
def test_dark_flat_difference_has_unit_variance_and_visible_feature_scale(night_flat_factory, shift):
    e = night_flat_factory(batch=4)
    e["flow"][:, 1:] = torch.tensor(shift)
    inputs = frame_inputs(e)["inputs"][:, 1:, :, 6:-6, 6:-6]
    differences = inputs[:, :, 8:12].movedim(2, 0).flatten(1)
    mean, variance = differences.mean(1), differences.var(1)
    radiometric_rms = inputs[:, :, :8].square().mean((0, 1, 3, 4)).sqrt()
    print(json.dumps(dict(flat_shift=shift, difference_mean=mean.tolist(), difference_variance=variance.tolist(),
                          radiometric_channel_rms=radiometric_rms.tolist())))
    assert mean.abs().max() < .025
    assert bool(((variance > .96) & (variance < 1.04)).all())
    assert bool(((radiometric_rms > .08) & (radiometric_rms < .6)).all())
    torch.testing.assert_close(inputs[:, :, 12], torch.ones_like(inputs[:, :, 12]), atol=1e-7, rtol=0)


def test_each_interpolation_tap_uses_its_own_lowpass_noise_variance(burst_factory):
    e = burst_factory(batch=1, frames=2, height=48, width=48)
    e["kinds"].zero_()
    e["flow"].zero_()
    e["flow"][:, 1] = torch.tensor([.6, .8])
    e["raw"][:, 0].fill_(.06)
    y, x = torch.meshgrid(torch.arange(48), torch.arange(48), indexing="ij")
    e["raw"][:, 1] = .02 + .002 * x + .001 * y
    e["noise_alpha"][:] = torch.tensor([[[.001] * 4, [.002] * 4]])
    e["noise_beta"][:] = torch.tensor([[[.00001] * 4, [.00002] * 4]])
    # At phase 00 of cell (8,8), the affine lowpasses are exact. Four source
    # values are .068,.072,.070,.074 and the interpolated value is .070.
    weights = torch.tensor([.42, .18, .28, .12])
    source_variances = .002 * torch.tensor([.068, .072, .070, .074]) + .00002
    variance = .001 * .06 + .00001 + float(weights.square() @ source_variances)
    actual = frame_inputs(e)["inputs"][0, 1, 8, 8, 8]
    torch.testing.assert_close(actual, torch.tensor(.01 / math.sqrt(variance)), atol=2e-6, rtol=0)


@pytest.mark.parametrize("reference_kind,support_kind,reference,support", (
    (0, 1, .3, 1.), (1, 0, 1., .3), (1, 1, 1., 1.), (2, 0, 0., .3)))
def test_censor_bounds_retain_their_actual_difference(burst_factory, reference_kind, support_kind, reference, support):
    e = burst_factory(batch=1, frames=2, height=32, width=32)
    e["flow"].zero_()
    e["raw"][:, 0].fill_(reference)
    e["raw"][:, 1].fill_(support)
    e["kinds"][:, 0].fill_(reference_kind)
    e["kinds"][:, 1].fill_(support_kind)
    e["reliability"].fill_(.8)
    e["noise_alpha"].zero_()
    e["noise_beta"].fill_(.01)
    inputs = frame_inputs(e)["inputs"][:, 1]
    torch.testing.assert_close(inputs[:, 8:12], torch.full_like(inputs[:, 8:12], (support - reference) / math.sqrt(.02)),
                               atol=1e-6, rtol=0)
    torch.testing.assert_close(inputs[:, 12], torch.full_like(inputs[:, 12], .8), atol=1e-7, rtol=0)


def test_reliability_counts_paired_phases_and_neutralizes_unpaired_inputs(burst_factory):
    e = burst_factory(batch=1, frames=2, height=32, width=32)
    e["flow"].zero_()
    e["raw"][:, 0].fill_(.3)
    e["raw"][:, 1].fill_(.6)
    e["kinds"].fill_(3)
    e["kinds"][:, 0, ::2, ::2] = 0
    e["kinds"][:, 1, 1::2, 1::2] = 0
    e["reliability"].fill_(.8)
    inputs = frame_inputs(e)["inputs"][:, 1]
    assert torch.count_nonzero(inputs) == 0
    e["kinds"][:, :, ::2, 1::2] = 0
    inputs = frame_inputs(e)["inputs"][:, 1]
    torch.testing.assert_close(inputs[:, 12], torch.full_like(inputs[:, 12], .8 / 4), atol=1e-7, rtol=0)
    assert torch.count_nonzero(inputs[:, (0, 2, 3, 4, 6, 7, 8, 10, 11)]) == 0
    assert inputs[:, 9].min() > 0


@pytest.mark.parametrize("seed", (1, 7, 31))
def test_initialized_s_fusion_preserves_equal_weight_flat_field_variance(night_flat_factory, seed):
    torch.manual_seed(seed)
    e = night_flat_factory()
    model = N7Pipeline("S").eval()
    with torch.no_grad():
        out = model(e)
        stats = unfold(e["raw"], e["kinds"], e["flow"], e["cfa"], confidence=out["confidence"], compute_c=False)
    assert torch.equal(out["output"], out["physical"])
    ratios = []
    for b in range(2):
        for p, colour in enumerate(e["cfa"][b].tolist()):
            y, x = divmod(p, 2)
            weight = stats["W"][b, colour, 2 * y::4, 2 * x::4]
            fused = stats["S"][b, colour, 2 * y::4, 2 * x::4] / weight
            equal = e["raw"][b, :, y::2, x::2].mean(0)
            ratios.append(float(fused.var() / equal.var()))
    print(json.dumps(dict(flat_initialization_seed=seed, per_phase_variance_ratios=ratios,
                          independent_noise_theory=7 * (1 + 6 * .99 ** 2) / (1 + 6 * .99) ** 2)))
    assert max(ratios) <= 1.01


@pytest.mark.parametrize("device", ("cpu", "mps", "cuda"))
@pytest.mark.parametrize("bias", (math.log(99.), 10.))
def test_fp16_frame_nonlinearities_preserve_confidence_head_gradients(burst_factory, tiny_config, device, bias):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = N7Pipeline(tiny_config).to(device)
    e = to_device(burst_factory(batch=1, frames=2, height=32, width=32), device)
    with torch.no_grad():
        model.frame_check.head.bias[:-2].fill_(bias)
    inputs = frame_inputs(e, input_dtype=torch.float16)["inputs"][:, 1]
    with torch.autocast(device_type=device, dtype=torch.float16):
        confidence, offset = model.frame_check(inputs)
    assert confidence.dtype == torch.float32 and offset.dtype == torch.float32
    torch.testing.assert_close(confidence, torch.full_like(confidence, 1 / (1 + math.exp(-bias))), atol=2e-5, rtol=0)
    assert torch.count_nonzero(offset) == 0
    (confidence.sum() + offset.sum()).backward()
    gradient = model.frame_check.head.weight.grad
    assert torch.isfinite(gradient).all()
    assert gradient[:-2].abs().sum() > 0 and gradient[-2:].abs().sum() > 0


def test_normalization_channels_and_noise_defined_amplitude(burst_factory):
    e = burst_factory(batch=4, frames=2, height=32, width=32)
    e["flow"].zero_()
    e["kinds"].fill_(1)
    e["raw"].fill_(.2)
    e["reliability"].fill_(.7)
    e["noise_alpha"].fill_(.001)
    e["noise_beta"].fill_(.000004)
    stats = unfold(e["raw"], e["kinds"], e["flow"], e["cfa"], compute_c=True)
    physical = fill(stats["S"], stats["W"])
    n = normalize(stats, physical, e, frame_inputs(e), torch.ones(4, 2, 3, 16, 16))
    amplitude = .2 + 2 * (.001 * .2 + .000004) ** .5
    torch.testing.assert_close(n["amplitude"], torch.full((4, 1, 16, 16), amplitude), atol=1e-6, rtol=0)
    assert n["statistics"].shape == (4, 18, 64, 64)
    assert n["auxiliary"].shape == (4, 24, 16, 16)
    assert n["statistics"][:, (0, 6, 12)].abs().max() < 1e-6
    assert n["statistics"][:, (1, 7, 13)].abs().max() < 1e-6
    expected_c = stats["W"] / (stats["W"] + WEIGHT_SMOOTHING)
    torch.testing.assert_close(n["statistics"][:, (5, 11, 17)], expected_c, atol=1e-6, rtol=0)
    torch.testing.assert_close(n["auxiliary"][:, 4:8], torch.ones(4, 4, 16, 16), atol=1e-6, rtol=0)
    torch.testing.assert_close(n["auxiliary"][:, 8:11], torch.full((4, 3, 16, 16), 2.), atol=1e-6, rtol=0)
    torch.testing.assert_close(n["auxiliary"][:, 11], torch.full((4, 16, 16), .7), atol=1e-6, rtol=0)
    torch.testing.assert_close(n["auxiliary"][:, 12], torch.full((4, 16, 16), math.log2(amplitude) / 8), atol=1e-6, rtol=0)
    torch.testing.assert_close(n["auxiliary"][:, 13:16], torch.full((4, 3, 16, 16), (.000204 ** .5) / amplitude), atol=1e-6, rtol=0)
    expected_cfa = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])[:, :, None, None].expand(4, 2, 16, 16)
    torch.testing.assert_close(n["auxiliary"][:, 16:18], expected_cfa, atol=0, rtol=0)
    torch.testing.assert_close(n["auxiliary"][:, 18:21], torch.full((4, 3, 16, 16), math.asinh(0.8 / amplitude)), atol=1e-6, rtol=0)
    assert n["auxiliary"][:, 21:24].abs().max() < 1e-6


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_low_weight_features_are_centered_continuous_and_differentiable(burst_factory, dtype):
    e = {key: value.to(dtype) if value.is_floating_point() else value
         for key, value in burst_factory(batch=1, frames=1, height=32, width=32).items()}
    e["raw"].fill_(.25)
    e["kinds"].zero_()
    e["flow"].zero_()
    e["noise_alpha"].zero_()
    e["noise_beta"].fill_(.01)
    physical = torch.full((1, 3, 64, 64), .25, dtype=dtype)
    weights = physical.new_tensor([0., 1e-6, 1e-3, .05, .25, .5, 1., 3., 7., 15.]).requires_grad_()
    weight = weights[torch.arange(64) % len(weights)][None, None, None].expand_as(physical)
    observations = frame_inputs(e)
    confidence = physical.new_ones(1, 1, 3, 16, 16)
    stats_no_c = dict(W=weight, S=weight * .25, MX=torch.zeros_like(weight), MY=torch.zeros_like(weight))
    with pytest.raises(KeyError, match="C"):
        normalize(stats_no_c, physical, e, observations, confidence)
    stats = dict(stats_no_c, C=torch.zeros_like(weight))
    n = normalize(stats, physical, e, observations, confidence)
    assert torch.count_nonzero(n["statistics"][:, (0, 6, 12)]) == 0
    assert torch.count_nonzero(n["statistics"][:, (1, 7, 13)]) == 0
    expected_coverage = physical.new_tensor([0., 1., 2., 3., 4.])
    torch.testing.assert_close(n["statistics"][0, 2, 0, [0, 6, 7, 8, 9]], expected_coverage, atol=1e-6, rtol=0)
    stats.update(S=weight * .375, MX=weight * .5, MY=weight * -.25, C=weight * .75)
    changed = normalize(stats, physical, e, observations, confidence)["statistics"]
    channels = changed[0, (1, 3, 4, 5), 0, :6]
    full_weight = physical.new_tensor([.125 / .45, .5, -.25, .75])
    attenuation = weights[:6] / (weights[:6] + WEIGHT_SMOOTHING)
    torch.testing.assert_close(channels, full_weight[:, None] * attenuation, atol=1e-7, rtol=1e-6)
    assert (channels.abs().diff(dim=-1) > 0).all()
    for channel, scale in zip(channels, full_weight):
        gradient, = torch.autograd.grad(channel.sum(), weights, retain_graph=True)
        assert torch.isfinite(gradient).all()
        torch.testing.assert_close(gradient[0], scale / WEIGHT_SMOOTHING, atol=1e-6, rtol=1e-6)
        assert (gradient.abs() <= abs(float(scale)) / WEIGHT_SMOOTHING + 1e-5).all()


def test_auxiliary_uses_canonical_cfa_order_and_spatial_indicators(burst_factory):
    e = burst_factory(batch=4, frames=2, height=32, width=32)
    e["raw"].fill_(.2)
    e["raw"][:, 0, ::2, ::2] += .1
    e["kinds"].zero_()
    e["kinds"][:, :, ::2, ::2] = 1
    e["flow"].zero_()
    e["noise_alpha"].zero_()
    e["noise_beta"].fill_(.01)
    stats = unfold(e["raw"], e["kinds"], e["flow"], e["cfa"], compute_c=True)
    physical = fill(stats["S"], stats["W"])
    n = normalize(stats, physical, e, frame_inputs(e), torch.ones(4, 2, 3, 16, 16))
    # Phase 00 is R, Gr, Gb, B for the 4 CFAs in burst_factory; reference perturbation and censoring must follow [R,Gr,Gb,B].
    censored = n["auxiliary"][:, 4:8, 8, 8]
    torch.testing.assert_close(censored, torch.eye(4), atol=1e-6, rtol=0)
    ref = n["auxiliary"][:, 0:4, 8, 8]
    assert (ref.diag() > .05).all()
    off_diag = ref - torch.diag(ref.diag())
    assert off_diag.abs().max() < .5 * ref.diag().min()
    expected_pos = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    torch.testing.assert_close(n["auxiliary"][:, 16:18, 8, 8], expected_pos, atol=0, rtol=0)


@pytest.mark.parametrize("scale", (.125, 7.3))
def test_normalization_is_radiometrically_scale_equivariant(burst_factory, scale):
    e = burst_factory(batch=2, frames=3, height=32, width=32, seed=53)
    e["raw"] = e["raw"].abs() + .02
    e["kinds"].zero_()
    e["kinds"][:, 1, 8:16, 8:16] = 1
    e["white"] = torch.ones(2, 3)
    conf = torch.ones(2, 3, 3, 16, 16)
    s0 = unfold(e["raw"], e["kinds"], e["flow"], e["cfa"], compute_c=True)
    p0 = fill(s0["S"], s0["W"])
    n0 = normalize(s0, p0, e, frame_inputs(e), conf)
    scaled = dict(e, raw=e["raw"] * scale, noise_alpha=e["noise_alpha"] * scale,
                  noise_beta=e["noise_beta"] * (scale ** 2), white=e["white"] * scale)
    s1 = unfold(scaled["raw"], scaled["kinds"], scaled["flow"], scaled["cfa"], compute_c=True)
    p1 = fill(s1["S"], s1["W"])
    n1 = normalize(s1, p1, scaled, frame_inputs(scaled), conf)
    torch.testing.assert_close(n1["amplitude"], n0["amplitude"] * scale, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(n1["statistics"], n0["statistics"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(n1["auxiliary"][:, :12], n0["auxiliary"][:, :12], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(n1["auxiliary"][:, 12], n0["auxiliary"][:, 12] + math.log2(scale) / 8, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(n1["auxiliary"][:, 13:], n0["auxiliary"][:, 13:], atol=1e-5, rtol=1e-5)


def test_log_geometric_amplitude_limits_bright_edge_bleed(burst_factory):
    e = burst_factory(batch=1, frames=1, height=64, width=32)
    e["kinds"].zero_()
    e["flow"].zero_()
    e["noise_alpha"].fill_(5e-4)
    e["noise_beta"].fill_(1e-6)
    e["raw"].fill_(.014)
    stats = unfold(e["raw"], e["kinds"], e["flow"], e["cfa"], compute_c=True)
    obs = frame_inputs(e)
    conf = torch.ones(1, 1, 3, 32, 16)
    dark_phys = torch.full((1, 3, 128, 64), .014)
    dark_amp = normalize(stats, dark_phys, e, obs, conf)["amplitude"]
    # 55x bright step in the bottom half (packed row 16 onward, 2x row 64 onward).
    step_phys = dark_phys.clone()
    step_phys[:, :, 64:, :] = .803
    step_amp = normalize(stats, step_phys, e, obs, conf)["amplitude"]
    # Two packed cells above the edge (row 14) must be completely unaffected by the bright region.
    torch.testing.assert_close(step_amp[:, :, 14, 8], dark_amp[:, :, 14, 8], atol=1e-6, rtol=1e-6)
    # One packed cell above the edge (row 15) must stay well below arithmetic bleed (~0.225).
    assert float(step_amp[0, 0, 15, 8]) < .06


@torch.no_grad()
def test_half_grid_scan_bounds_features_and_nonzero_prior_output(burst_factory, tiny_config):
    e = {key: value.double() if value.is_floating_point() else value
         for key, value in burst_factory(batch=1, frames=3, height=16, width=16).items()}
    e["kinds"].zero_()
    e["flow"][0, 1] = e["raw"].new_tensor([.25, .125])
    e["flow"][0, 2] = e["flow"][0, 1]
    e["raw"][0, 2] = 1.05 * e["raw"][0, 1]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        model = N7Pipeline(tiny_config).double()
    model.prior.head.weight.fill_(.005)
    captured = []
    shift = 0.

    def capture(_module, inputs):
        captured.append(inputs[0][0, (1, 3, 4, 7, 9, 10, 13, 15, 16)].reshape(3, 3, -1))

    def displace(_module, _inputs, outputs):
        trust, offset = outputs
        offset = offset.double()
        offset[0, 0] = shift
        offset[1, 0] = -shift
        return trust, offset

    def evaluate(dx):
        nonlocal shift
        shift = dx
        output = model(e)
        assert (output["output"] != output["physical"]).any()
        return captured.pop(), output["output"]

    with model.frame_check.register_forward_hook(displace), model.prior.register_forward_pre_hook(capture):
        center = evaluate(0.)
        limits = e["raw"].new_tensor([40., 40., 40., 2.])
        for step in (1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3):
            sides = []
            for direction in (-1, 1):
                features, output = evaluate(direction * step)
                feature_slopes = (features - center[0]).abs().amax(dim=(0, 2)) / step
                output_slope = (output - center[1]).abs().max() / step
                sides.append(torch.cat((feature_slopes, output_slope[None])))
            low, high = torch.stack(sides).aminmax(dim=0)
            print("half-grid scan", step, [side.tolist() for side in sides])
            assert (high <= limits).all(), (step, high)
            assert (high <= 2 * low).all(), (step, sides)


@torch.no_grad()
@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_nonzero_pipeline_batches_match_single_samples(burst_factory, tiny_config, dtype):
    evidence = {key: value.to(dtype) if value.is_floating_point() else value
                for key, value in burst_factory(batch=3, height=16, width=32).items()}
    model = N7Pipeline(tiny_config).to(dtype)
    model.prior.head.weight.fill_(.005)
    model.prior.refine_2x[-1].weight.fill_(.005)
    model.frame_check.head.bias[-2:].fill_(.1)
    batched = model(evidence)
    assert batched["output"].dtype == dtype
    for sample in range(3):
        single = model({key: value[sample:sample + 1] for key, value in evidence.items()})
        for name in batched:
            torch.testing.assert_close(batched[name][sample:sample + 1], single[name], atol=1e-7, rtol=1e-6)


def test_packed_amplitude_bilinearly_scales_residual_without_block_jumps():
    physical = torch.full((1, 3, 8, 12), .25)
    constant = apply_residual(physical, torch.full((1, 1, 2, 3), 2.), torch.ones_like(physical))
    torch.testing.assert_close(constant, torch.full_like(physical, 2.25), atol=0, rtol=0)
    amplitude = torch.tensor([[[[1., 2., 3.], [4., 5., 6.]]]], requires_grad=True)
    residual = torch.ones_like(physical, requires_grad=True)
    actual = apply_residual(physical, amplitude, residual)
    # Bilinear upsampling (align_corners=False) removes 4x4 block jumps across cell edges.
    top_ramp = torch.tensor([1., 1., 1.125, 1.375, 1.625, 1.875, 2.125, 2.375, 2.625, 2.875, 3., 3.])
    torch.testing.assert_close(actual[0, 0, 0], .25 + top_ramp, atol=1e-6, rtol=0)
    assert (actual[0, 0, 0, 2:10].diff() > 0).all()
    actual.sum().backward()
    assert torch.isfinite(amplitude.grad).all()
    torch.testing.assert_close(amplitude.grad.sum(), torch.tensor(288.), atol=1e-5, rtol=0)
    assert torch.isfinite(residual.grad).all() and residual.grad.min() == 1 and residual.grad.max() == 6


def test_feature_conversion_keeps_normal_values_and_bounds_only_low_precision():
    ordinary = torch.linspace(-20, 20, 257)
    assert torch.equal(network_input(ordinary, torch.float16), ordinary.half())
    extreme = torch.tensor([-1e30, 1e30])
    assert torch.equal(network_input(extreme, torch.float16).float(), torch.tensor([-FEATURE_LIMIT, FEATURE_LIMIT]))
    assert torch.equal(network_input(extreme, torch.float32), extreme)


@pytest.mark.parametrize("device", ("cpu", "mps", "cuda"))
@pytest.mark.parametrize("frame_check", (False, True))
def test_fp16_zero_noise_nonconstant_negative_input_with_nonzero_head_is_finite(burst_factory, tiny_config, device, frame_check):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(72)
    e = burst_factory(batch=1, frames=2, height=32, width=32)
    e["raw"] = -.01 - e["raw"].abs()
    e["kinds"].zero_()
    e["noise_alpha"].zero_()
    e["noise_beta"].zero_()
    model = N7Pipeline(tiny_config, frame_check=frame_check).to(device)
    torch.nn.init.normal_(model.prior.head.weight, std=.03)
    with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.float16):
        out = model(to_device(e, device))
    for value in out.values():
        assert torch.isfinite(value).all()
    assert out["amplitude"].max() < 1e-6
    assert (out["output"] - out["physical"]).abs().max() > 0


def test_phase_noise_and_reference_channels_follow_each_batch_cfa(burst_factory):
    e = burst_factory(batch=4, frames=2, height=32, width=32)
    e["flow"].zero_()
    e["kinds"].zero_()
    e["noise_alpha"][:] = torch.tensor([.0001, .0002, .0003, .0004])
    e["noise_beta"].fill_(.000001)
    colour_levels = torch.tensor([.1, .2, .3])
    for p in range(4):
        e["raw"][:, :, p // 2::2, p % 2::2] = colour_levels[e["cfa"][:, p]][:, None, None, None]
    stats = unfold(e["raw"], e["kinds"], e["flow"], e["cfa"])
    physical = fill(stats["S"], stats["W"])
    n = normalize(stats, physical, e, frame_inputs(e), torch.ones(4, 2, 3, 16, 16))
    assert n["auxiliary"][:, :4].abs().max() < 1e-6
    rgb_alpha = torch.tensor([[.0001, .00025, .0004], [.0002, .00025, .0003],
                              [.0003, .00025, .0002], [.0004, .00025, .0001]])
    amplitude = .2 + 2 * (.00025 * .2 + .000001) ** .5
    expected = (rgb_alpha * colour_levels + .000001).sqrt() / amplitude
    torch.testing.assert_close(n["auxiliary"][:, 13:16, 8, 8], expected, atol=1e-6, rtol=0)


@pytest.mark.parametrize("kind,value,noise", ((0, -.1, 1e-6), (1, 1., 1e-6), (2, -.1, 0.), (3, 5., 0.)))
def test_normalization_and_output_are_finite_in_degenerate_cases(burst_factory, tiny_config, kind, value, noise):
    e = burst_factory(batch=1, frames=2, height=32, width=32)
    e["raw"].fill_(value)
    e["kinds"].fill_(kind)
    e["noise_alpha"].zero_()
    e["noise_beta"].fill_(noise)
    model = N7Pipeline(tiny_config)
    torch.nn.init.normal_(model.prior.head.weight, std=.01)
    for value in model(e).values():
        assert torch.isfinite(value).all()


@pytest.mark.parametrize("gap", (0, 2))
def test_all_layers_and_both_frame_heads_receive_finite_gradients(burst_factory, tiny_config, gap):
    torch.manual_seed(3)
    cfg = replace(tiny_config, encoder=(1, 1, 1, 1), middle=1, decoder=(1, 1, 1, 1), frame_gap=gap)
    model = N7Pipeline(cfg)
    torch.nn.init.normal_(model.prior.head.weight, std=.03)
    torch.nn.init.normal_(model.prior.refine_2x[-1].weight, std=.03)
    # The constant initialization deliberately gives the frame body zero gradient
    # on the first update. Test its trained path with nonzero head weights.
    torch.nn.init.normal_(model.frame_check.head.weight, std=.03)
    e = burst_factory(batch=2, height=64, width=64)
    out = model(e)
    target = torch.linspace(.03, .3, 128)[None, None, None].expand_as(out["output"])
    (out["output"] - target).square().mean().backward()
    for name, parameter in model.prior.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name
    head = model.frame_check.head.weight.grad
    assert torch.isfinite(head).all()
    assert head[:-2].abs().sum() > 0 and head[-2:].abs().sum() > 0
    for name, parameter in model.frame_check.body.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name


def test_frame_inputs_flow_coherence_cues_detect_block_jumps(burst_factory, tiny_config):
    e = burst_factory(batch=1, frames=2, height=96, width=96)
    e["kinds"].zero_()
    e["flow"].zero_()
    # Constant flow -> channels 13, 14, and 15 (H_robust outlier) are strictly zero.
    const_in = frame_inputs(e)["inputs"]
    assert const_in.shape == (1, 2, 17, 48, 48)
    assert torch.count_nonzero(const_in[:, :, 13:16]) == 0
    # Smooth affine flow -> nonzero gradient, zero interior Laplacian, zero H_robust outlier!
    gx = torch.arange(6, dtype=torch.float32)[None, :].expand(6, 6)
    e["flow"][0, 1, :, :, 0] = 0.5 * gx
    affine_in = frame_inputs(e)["inputs"][0, 1]
    torch.testing.assert_close(affine_in[13, 16:32, 16:32],
                               torch.full((16, 16), math.log1p(0.5)), atol=1e-5, rtol=0)
    assert affine_in[14, 16:32, 16:32].abs().max() < 1e-5
    assert affine_in[15, 8:40, 8:40].abs().max() < 1e-4
    # Localized moving object (+6 px on right third, 2/6 cols) -> grad/lap spike at seam AND ch 15 lights up across object!
    e["flow"].zero_()
    e["flow"][0, 1, :, 4:, 1] = 6.0
    jump_in = frame_inputs(e)["inputs"][0, 1]
    assert float(jump_in[13, 24, 32]) > math.log1p(4.0)
    assert float(jump_in[14, 24, 28:36].max()) > math.log1p(4.0)
    assert float(jump_in[15, 24, 40]) > math.log1p(4.0)
    assert float(jump_in[15, 24, 8]) < 0.25
    # z_taylor (ch 16): static sharp edge with 0.3-px residual error has MUCH lower z_taylor than same raw diff on flat!
    e_edge = burst_factory(batch=1, frames=2, height=64, width=64)
    e_edge["kinds"].zero_()
    e_edge["flow"].zero_()
    e_edge["noise_alpha"].zero_()
    e_edge["noise_beta"].fill_(1e-6)  # sigma_noise = 0.001
    yy, xx = torch.meshgrid(torch.arange(64, dtype=torch.float32), torch.arange(64, dtype=torch.float32), indexing="ij")
    # Flat left half, steep linear ramp right half (slope 0.02/nat px)
    e_edge["raw"][0, 0] = torch.where(xx >= 32, 0.2 + 0.02 * (xx - 32), 0.2)
    e_edge["raw"][0, 1] = e_edge["raw"][0, 0] + 0.01  # identical +0.01 disagreement (7 sigma_noise) everywhere!
    zt = frame_inputs(e_edge)["inputs"][0, 1, 16]
    assert float(zt[16, 8]) > math.log1p(5.0)    # flat region: pure noise denom -> high z_taylor
    assert float(zt[16, 24]) < math.log1p(1.5)   # steep edge: Taylor grad denom absorbs sub-pixel jitter!
    # Radiometric scaling preserves all 17 channels including H_robust outlier & z_taylor.
    scaled = dict(e, raw=e["raw"] * 5.0, noise_alpha=e["noise_alpha"] * 5.0, noise_beta=e["noise_beta"] * 25.0)
    torch.testing.assert_close(frame_inputs(scaled)["inputs"], frame_inputs(e)["inputs"], atol=2e-6, rtol=1e-5)
    # Unpaired invalid cells zero out channels 13:17 too.
    e["kinds"][:, 1].fill_(3)
    assert torch.count_nonzero(frame_inputs(e)["inputs"][:, 1, 13:17]) == 0
    # Shared confidence output is bitwise identical across R, G, B even with nonzero weights.
    model = N7Pipeline(tiny_config)
    torch.nn.init.normal_(model.frame_check.head.weight, std=.1)
    out = model(burst_factory(batch=2, frames=3, height=32, width=32))
    assert torch.equal(out["confidence"][:, :, 0], out["confidence"][:, :, 1])
    assert torch.equal(out["confidence"][:, :, 0], out["confidence"][:, :, 2])


def test_checkpoint_roundtrip_retains_configuration_and_output(tmp_path, burst_factory, tiny_config):
    model = N7Pipeline(replace(tiny_config, frame_gap=2), offset=False, fill_levels=3, lowpass_radius=2)
    torch.nn.init.normal_(model.prior.head.weight, std=.02)
    e = burst_factory(batch=1)
    expected = model(e)["output"]
    path = tmp_path / "checkpoint.pt"
    model.save_checkpoint(path, step=123, optimizer={"example": torch.tensor([2.])})
    loaded, state = load_checkpoint(path)
    assert loaded.model_config() == model.model_config() and state["step"] == 123
    assert torch.equal(expected, loaded(e)["output"])
    with pytest.raises(FileExistsError):
        model.save_checkpoint(path)


def test_checkpoint_explicit_model_ema_selection_and_incompatible_encoding(tmp_path, burst_factory, tiny_config):
    model = N7Pipeline(tiny_config)
    ema = {k: v.clone() for k, v in model.state_dict().items()}
    # Opponent head: first 4 biases are dG across 4 phases -> uniform +0.2 across all RGB channels!
    ema["prior.head.bias"][:4].fill_(.2)
    path = tmp_path / "ema.pt"
    model.save_checkpoint(path, ema=ema, step=17)
    e = burst_factory(batch=1, frames=2, height=32, width=32)
    ordinary, state = load_checkpoint(path, weights="model")
    average, _ = load_checkpoint(path, weights="ema")
    with torch.no_grad():
        out, out_ema = ordinary(e), average(e)
    assert torch.equal(out["output"], out["physical"])
    expected = apply_residual(out["physical"], out["amplitude"], torch.full_like(out["output"], .2))
    assert torch.equal(out_ema["output"], expected)
    assert not torch.equal(out_ema["output"], out["output"])
    plain = tmp_path / "plain.pt"
    model.save_checkpoint(plain)
    with pytest.raises(ValueError, match="no ema"):
        load_checkpoint(plain, weights="ema")
    with pytest.raises(ValueError, match="model or ema"):
        load_checkpoint(path, weights="automatic")
    assert state["contract"] == CONTRACT == "n7-camera-linear-2x-v5"
    for legacy in ("n7-camera-linear-2x-v1", "n7-camera-linear-2x-v2", "n7-camera-linear-2x-v3", "n7-camera-linear-2x-v4"):
        state["contract"] = legacy
        old = tmp_path / f"{legacy}.pt"
        torch.save(state, old)
        with pytest.raises(ValueError, match="incompatible"):
            load_checkpoint(old)


def test_checkpoint_training_state_is_weights_only_loadable(tmp_path, tiny_config):
    numpy_rng = np.random.RandomState(19).get_state()
    rng = dict(python=random.Random(19).getstate(), torch=torch.Generator().manual_seed(19).get_state(),
               numpy=(numpy_rng[0], numpy_rng[1].tolist(), int(numpy_rng[2]), int(numpy_rng[3]), float(numpy_rng[4])))
    state = dict(step=5, optimizer={"state": {0: {"step": torch.tensor(5.), "exp_avg": torch.tensor([.2])}},
                 "param_groups": [{"lr": .001, "params": [0], "betas": (.9, .999)}]}, rng=rng,
                 labels=[None, True, b"bytes", "text", 3.5])
    path = tmp_path / "safe.pt"
    N7Pipeline(tiny_config).save_checkpoint(path, **state)
    loaded = torch.load(path, weights_only=True)
    assert loaded["rng"]["python"] == rng["python"] and loaded["rng"]["numpy"] == rng["numpy"]
    assert torch.equal(loaded["rng"]["torch"], rng["torch"])
    assert torch.equal(loaded["optimizer"]["state"][0]["exp_avg"], torch.tensor([.2]))
    assert loaded["labels"] == state["labels"]


@pytest.mark.parametrize("bad", (np.array([1.]), np.float32(.2), Path("rng"), object()))
def test_checkpoint_rejects_unsafe_training_objects_before_writing(tmp_path, tiny_config, bad):
    path = tmp_path / "unsafe.pt"
    with pytest.raises(TypeError, match="tensors and builtin"):
        N7Pipeline(tiny_config).save_checkpoint(path, rng={"nested": [bad]})
    assert not path.exists()


def test_simulator_emits_native_evidence_without_an_adapter(tiny_config):
    config = SimulatorConfig(native_size=32, context=0, registration_provider="ideal")
    source = torch.full((4, 3, config.source_side, config.source_side), .2)
    sample = N7Simulator(config).sample(source, seed=28, source_linear=True)
    evidence = validate({key: sample[key] for key in KEYS})
    assert "target" not in evidence
    assert evidence["flow"].shape == (4, 7, 2, 2, 2)
    assert torch.equal(evidence["flow"], sample["flow_true"])
    assert evidence["raw"] is sample["raw"] and evidence["cfa"] is sample["cfa"]
    model = N7Pipeline(tiny_config)
    assert torch.equal(model(evidence)["output"], model(sample)["output"])


def test_native_reader_is_mapped_windowed_and_preserves_phases():
    directory = Path("/tmp/n7-evidence/night")
    if not (directory / "metadata.json").exists():
        pytest.skip("Native night bundle has not been exported")
    source = NativeEvidence(directory, verify_hashes=False)
    assert all(isinstance(v, np.memmap) and v.mode == "r" for v in source.arrays.values())
    e = source.read_window((128, 256), (32, 48), rebase=True)
    assert e["raw"].shape == (1, 7, 32, 48) and e["raw"].device.type == "cpu"
    assert e["kinds"].dtype == torch.uint8 and e["flow"].shape == (1, 7, 2, 3, 2)
    np.testing.assert_array_equal(e["raw"][0].numpy(), source.arrays["raw"][:, 128:160, 256:304])
    np.testing.assert_array_equal(e["flow"][0].numpy(), source.arrays["flow"][:, 8:10, 16:19])
    metadata = json.loads((directory / "metadata.json").read_text())
    assert e["noise_alpha"][0].tolist() == torch.tensor(metadata["noise_alpha"]).tolist()


def test_single_simulator_batch_can_be_overfit(tiny_config):
    torch.manual_seed(71)
    config = SimulatorConfig(native_size=16, context=0, scene_family="natural", night_probability=0.,
                             hdr_probability=0., occlusion_probability=0., reference_event_probability=0.,
                             nonrigid_probability=0., registration_provider="ideal")
    axis = torch.linspace(0, 1, config.source_side)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    source = torch.stack((.3 + .2 * xx, .25 + .2 * yy, .2 + .1 * torch.sin(8 * xx) * torch.cos(5 * yy)))[None]
    source = torch.cat((source, source.flip(-1) * .7), 0)
    sample = N7Simulator(config).sample(source, seed=28, source_linear=True)
    evidence = {key: sample[key] for key in KEYS}
    cfg = replace(tiny_config, widths=(24, 32, 48, 64, 80), detail_width=24, frame_width=8)
    model = N7Pipeline(cfg, fill_levels=4)
    # Opponent output head (||M^-1||_2 = sqrt(3)) uses lr=.001 to avoid unclipped step-1 Adam overshoot.
    learning_rate = .001
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    curve = []
    steps = 600
    for step in range(steps + 1):
        prediction = model(evidence)["output"]
        loss = ((prediction - sample["target"]).square() + 1e-12).sqrt().mean()
        curve.append(float(loss.detach()))
        if step == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        for group in optimizer.param_groups:
            group["lr"] = learning_rate * (.005 + .995 * (1 + np.cos(np.pi * (step + 1) / steps)) / 2)
    print(json.dumps(dict(overfit_steps=steps, initial=curve[0], final=curve[-1], ratio=curve[-1] / curve[0],
                          curve_every_50=curve[::50])))
    assert np.isfinite(curve).all() and curve[-1] < .05 * curve[0]
