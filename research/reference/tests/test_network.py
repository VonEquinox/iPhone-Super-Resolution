"""Shape and starting-point behaviour of the reference networks."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from network import (AUXILIARY, FRAME_INPUT, FRAME_OUTPUT, OPPONENT_BASIS_M, PACKED_INPUT, REFINE_FEATURES,
                     REFINE_WIDTH, SIZES, STATISTICS, FrameCheck, Prior, icnr_init_, multiply_accumulates,
                     opponent_to_rgb, receptive_radius, rgb_to_opponent_conv)  # noqa: E402


def inputs(batch, cells_h, cells_w, scale=1.):
    generator = torch.Generator().manual_seed(1)
    return (torch.randn(batch, STATISTICS, 4 * cells_h, 4 * cells_w, generator=generator) * scale,
            torch.randn(batch, AUXILIARY, cells_h, cells_w, generator=generator) * scale)


@pytest.mark.parametrize("name", sorted(SIZES))
def test_prior_returns_sixteen_sites_per_cell(name):
    prior = Prior(SIZES[name]).eval()
    with torch.no_grad():
        out = prior(*inputs(1, 32, 48))

    assert out.shape == (1, 3, 128, 192)


def test_untrained_prior_leaves_the_physical_image_unchanged():
    prior = Prior(SIZES["S"]).eval()
    with torch.no_grad():
        out = prior(*inputs(2, 32, 32))

    assert float(out.abs().max()) == 0.


@pytest.mark.parametrize("gap", (0, 2))
def test_frame_check_outputs_are_bounded(gap):
    check = FrameCheck(24, 3, gap).eval()
    with torch.no_grad():
        confidence, offset = check(torch.randn(6, FRAME_INPUT, 40, 56) * 50)

    assert confidence.shape == (6, 3, 40, 56) and offset.shape == (6, 2, 40, 56)
    assert float(confidence.min()) >= 0. and float(confidence.max()) <= 1.
    assert float(offset.abs().max()) <= .5


def frame_check_response(gap):
    """Change the 3x3 cells around (20, 28); return the change of the outputs there and two cells to the right."""
    torch.manual_seed(3)
    check = FrameCheck(24, 3, gap).eval()
    x = torch.randn(2, FRAME_INPUT, 40, 56)
    changed = x.clone()
    changed[:, :, 19:22, 27:30] += 5.
    with torch.no_grad():
        difference = torch.cat(check(x), 1) - torch.cat(check(changed), 1)
    return float(difference[:, :, 20, 28].abs().max()), float(difference[:, :, 20, 30].abs().max())


def test_blind_frame_check_never_sees_the_cells_it_weights():
    at_the_cell, two_cells_away = frame_check_response(gap=2)

    assert at_the_cell == 0.
    assert two_cells_away > 0


def test_plain_frame_check_sees_the_cells_it_weights():
    at_the_cell, _ = frame_check_response(gap=0)

    assert at_the_cell > 0


def test_cost_scales_with_area_and_grows_with_size():
    def cost(name, cells):
        return multiply_accumulates(Prior(SIZES[name]), (1, STATISTICS, 4 * cells, 4 * cells), (1, AUXILIARY, cells, cells))

    assert cost("S", 64) == 4 * cost("S", 32)
    assert cost("S", 32) < cost("M", 32) < cost("L", 32)


def test_coarse_levels_carry_distant_context_to_the_centre():
    cfg = SIZES["S"]
    prior = Prior(cfg).eval()
    torch.nn.init.normal_(prior.head.weight, std=.1)
    assert receptive_radius(cfg) >= 64
    statistics, auxiliary = inputs(1, 64, 64, scale=0.)
    changed = auxiliary.clone()
    changed[..., :4, :4] = 5.                # only a far corner changes, about 40 cells from the centre

    with torch.no_grad():
        difference = (prior(statistics, auxiliary) - prior(statistics, changed)).abs()

    assert float(difference[..., 4 * 30:4 * 34, 4 * 30:4 * 34].max()) > 0


def test_v5_channel_contract_native_evidence_film_support_and_refine_2x():
    assert STATISTICS == 18
    assert AUXILIARY == 24
    assert PACKED_INPUT == 312
    assert FRAME_INPUT == 17
    assert FRAME_OUTPUT == 3
    assert REFINE_FEATURES == 11
    assert REFINE_WIDTH == 16
    assert SIZES["M"].widths == (64, 96, 128, 192, 256)
    prior = Prior(SIZES["M"])
    assert prior.stem.in_channels == 312 and prior.stem.padding == (0, 0)
    assert prior.evidence.in_channels == 72
    assert prior.gate.in_channels == SIZES["M"].detail_width == 32
    assert prior.head.out_channels == 12
    assert prior.middle_film.in_channels == 4 and prior.middle_film.out_channels == 2 * SIZES["M"].widths[4]
    assert prior.detail_film.in_channels == 4 and prior.detail_film.out_channels == 2 * SIZES["M"].detail_width
    assert len(prior.support_proj) == 3
    for idx, level in enumerate((1, 2, 3)):
        proj = prior.support_proj[idx]
        assert proj.in_channels == 3 and proj.out_channels == SIZES["M"].widths[level] and proj.kernel_size == (1, 1)
        assert torch.count_nonzero(proj.weight) == 0 and torch.count_nonzero(proj.bias) == 0
    assert torch.count_nonzero(prior.middle_film.weight) == 0 and torch.count_nonzero(prior.middle_film.bias) == 0
    assert torch.count_nonzero(prior.detail_film.weight) == 0 and torch.count_nonzero(prior.detail_film.bias) == 0
    assert prior.to_2x.in_channels == 32 and prior.to_2x.out_channels == 44 and prior.to_2x.kernel_size == (1, 1)
    assert prior.refine_2x[0].in_channels == 32 and prior.refine_2x[0].out_channels == 16 and prior.refine_2x[0].padding == (0, 0)
    assert prior.refine_2x[0].kernel_size == (3, 3) and prior.refine_2x[0].groups == 1
    assert prior.refine_2x[2].in_channels == 16 and prior.refine_2x[2].out_channels == 3 and prior.refine_2x[2].padding == (0, 0)
    assert prior.refine_2x[2].kernel_size == (3, 3) and prior.refine_2x[2].groups == 1
    assert torch.count_nonzero(prior.refine_2x[2].weight) == 0
    assert torch.count_nonzero(prior.refine_2x[2].bias) == 0
    check = FrameCheck(SIZES["M"].frame_width, SIZES["M"].frame_layers, SIZES["M"].frame_gap)
    assert len(prior.state_dict()) + len(check.state_dict()) == 184


@pytest.mark.parametrize("gap", (0, 2))
def test_frame_check_broadcasts_shared_confidence(gap):
    torch.manual_seed(11)
    check = FrameCheck(24, 3, gap).eval()
    assert check.head.out_channels == FRAME_OUTPUT == 3
    with torch.no_grad():
        confidence, offset = check(torch.randn(4, FRAME_INPUT, 24, 32))
    assert confidence.shape == (4, 3, 24, 32) and offset.shape == (4, 2, 24, 32)
    assert torch.equal(confidence[:, 0], confidence[:, 1])
    assert torch.equal(confidence[:, 0], confidence[:, 2])


def test_refine_2x_is_additive_zero_init_and_receptive_extent():
    torch.manual_seed(23)
    prior = Prior(SIZES["S"]).eval()
    torch.nn.init.normal_(prior.head.weight, std=.05)
    statistics, auxiliary = inputs(1, 16, 16)
    with torch.no_grad():
        # With refine_2x[-1] zero-initialized, output must match base head residual bitwise.
        out = prior(statistics, auxiliary)
        # Re-run trunk explicitly to check bitwise step-0 identity with opponent-reconstructed head output.
        captured = {}
        hook = prior.head.register_forward_hook(
            lambda _m, _i, y: captured.update(base=opponent_to_rgb(torch.nn.functional.pixel_shuffle(y, 2)))
        )
        try:
            out2 = prior(statistics, auxiliary)
        finally:
            hook.remove()
    assert torch.equal(out, captured["base"])
    assert torch.equal(out2, captured["base"])

    # Direct 2x statistics path through 2-layer refine_2x has exact +/-2 2x-site extent.
    torch.nn.init.normal_(prior.refine_2x[2].weight, std=.05)
    for layer in (prior.stem, prior.to_native, prior.evidence, prior.head, prior.to_2x):
        torch.nn.init.zeros_(layer.weight)
        torch.nn.init.zeros_(layer.bias)
    zeros_s, zeros_a = inputs(1, 16, 16, scale=0.)
    changed = zeros_s.clone()
    changed[0, :, 32, 36] = 3.
    with torch.no_grad():
        diff = (prior(zeros_s, zeros_a) - prior(changed, zeros_a)).abs().sum(1)[0]
    rows, cols = torch.nonzero(diff, as_tuple=True)
    assert len(rows) > 0
    assert int(rows.min()) >= 30 and int(rows.max()) <= 34
    assert int(cols.min()) >= 34 and int(cols.max()) <= 38


def test_evidence_reaches_the_output_at_its_own_position():
    prior = Prior(SIZES["S"]).eval()
    torch.nn.init.normal_(prior.head.weight, std=.1)
    for layer in (prior.stem, prior.to_native):              # leave only the native-resolution evidence path
        torch.nn.init.zeros_(layer.weight)
        torch.nn.init.zeros_(layer.bias)
    statistics, auxiliary = inputs(1, 32, 32, scale=0.)
    changed = statistics.clone()
    changed[0, :, 60, 68] = 3.               # one 2x site

    with torch.no_grad():
        difference = (prior(statistics, auxiliary) - prior(changed, auxiliary)).abs().sum(1)[0]

    rows, columns = torch.nonzero(difference, as_tuple=True)
    assert len(rows) > 0
    assert int(rows.min()) >= 60 - 8 and int(rows.max()) <= 60 + 9
    assert int(columns.min()) >= 68 - 8 and int(columns.max()) <= 68 + 9


def test_native_gate_modulates_the_evidence_branch():
    prior = Prior(SIZES["S"]).eval()
    torch.nn.init.normal_(prior.head.weight, std=.1)
    for layer in (prior.stem, prior.to_native):
        torch.nn.init.zeros_(layer.weight)
        torch.nn.init.zeros_(layer.bias)
    statistics, auxiliary = inputs(1, 32, 32, scale=0.)
    changed = statistics.clone()
    changed[0, :, 60, 68] = 3.

    with torch.no_grad():
        prior.gate.weight.zero_()
        prior.gate.bias.fill_(20.)
        opened = float((prior(statistics, auxiliary) - prior(changed, auxiliary)).abs().max())
        prior.gate.bias.fill_(-20.)
        closed = float((prior(statistics, auxiliary) - prior(changed, auxiliary)).abs().max())

    assert opened > 1e-4
    assert closed < 1e-6 * opened


@pytest.mark.parametrize("name", ("S", "M", "L"))
def test_prior_preserves_activation_scale_across_unet_levels(name):
    torch.manual_seed(17)
    prior = Prior(SIZES[name]).eval()
    stds = {}
    hooks = [
        prior.stem.register_forward_hook(lambda _m, _i, out: stds.update(stem=float(out.std()))),
        prior.middle.register_forward_hook(lambda _m, _i, out: stds.update(middle=float(out.std()))),
        prior.decode[0].register_forward_hook(lambda _m, _i, out: stds.update(decode0=float(out.std()))),
    ]
    try:
        with torch.no_grad():
            prior(*inputs(1, 32, 32))
    finally:
        for hook in hooks:
            hook.remove()
    assert 0.5 * stds["stem"] < stds["middle"] < 3.0 * stds["stem"]
    assert 0.5 * stds["stem"] < stds["decode0"] < 3.0 * stds["stem"]


@pytest.mark.parametrize("gap", (0, 2))
def test_frame_check_body_preserves_feature_scale_at_init(gap):
    torch.manual_seed(19)
    check = FrameCheck(32, 3, gap).eval()
    x = torch.randn(4, FRAME_INPUT, 32, 32, generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        feat_std = float(check.features(x).std())
    assert 0.25 < feat_std < 3.0


def test_icnr_init_balances_subpixel_phases_for_conv_and_tensor():
    torch.manual_seed(29)
    prior = Prior(SIZES["M"]).eval()
    # Constant spatial input through to_native and to_2x -> pixel_shuffle must have near-zero 2x2 checkerboard
    with torch.no_grad():
        const_in = torch.ones(1, prior.to_native.in_channels, 8, 8)
        shuffled_native = torch.nn.functional.pixel_shuffle(prior.to_native(const_in), 2)
        phase_spread_native = float((shuffled_native[..., ::2, ::2] - shuffled_native[..., 1::2, 1::2]).abs().max())
        const_det = torch.ones(1, prior.to_2x.in_channels, 8, 8)
        shuffled_2x = torch.nn.functional.pixel_shuffle(prior.to_2x(const_det), 2)
        phase_spread_2x = float((shuffled_2x[..., ::2, ::2] - shuffled_2x[..., 1::2, 1::2]).abs().max())
    assert phase_spread_native == 0.0
    assert phase_spread_2x == 0.0
    assert torch.count_nonzero(prior.to_native.bias) == 0
    assert torch.count_nonzero(prior.to_2x.bias) == 0

    # Zero-jitter tensor mode gives exact subpixel replication; jitter>0 keeps zero-mean phase sum
    raw_w = torch.empty(44, 32, 1, 1)
    icnr_init_(raw_w, scale=2, jitter=0.0)
    grouped_exact = raw_w.view(11, 4, 32, 1, 1)
    assert torch.equal(grouped_exact[:, 0], grouped_exact[:, 1])
    assert torch.equal(grouped_exact[:, 0], grouped_exact[:, 2])
    assert torch.equal(grouped_exact[:, 0], grouped_exact[:, 3])

    icnr_init_(raw_w, scale=2, jitter=1e-3)
    grouped_jit = raw_w.view(11, 4, 32, 1, 1)
    # Distinct phases (symmetry broken) while deviations from phase mean sum to 0
    assert not torch.equal(grouped_jit[:, 0], grouped_jit[:, 1])
    phase_dev = grouped_jit - grouped_jit.mean(dim=1, keepdim=True)
    torch.testing.assert_close(phase_dev.sum(dim=1), torch.zeros_like(grouped_jit[:, 0]), atol=5e-7, rtol=0)

    # Meta-device construction (used by smoke._require_reference) must never call .item()
    with torch.device("meta"):
        meta_prior = Prior(SIZES["S"])
    assert meta_prior.to_2x.weight.is_meta and meta_prior.to_native.weight.is_meta


def test_v5_opponent_basis_transform_film_support_and_replicate_border():
    torch.manual_seed(73)
    # 1. Exact invertibility of RGB -> Opponent -> RGB for both scale=1 (refine_2x.2) and scale=2 (head)
    assert round(abs(float(torch.linalg.det(OPPONENT_BASIS_M)))) == 1
    for scale in (1, 2):
        r2 = scale * scale
        conv_rgb = torch.nn.Conv2d(8, 3 * r2, 3, padding=1)
        x = torch.randn(2, 8, 12, 14)
        with torch.no_grad():
            y_rgb = torch.nn.functional.pixel_shuffle(conv_rgb(x), scale) if scale > 1 else conv_rgb(x)
            w_opp, b_opp = rgb_to_opponent_conv(conv_rgb.weight, conv_rgb.bias, scale=scale)
            conv_opp = torch.nn.Conv2d(8, 3 * r2, 3, padding=1)
            conv_opp.weight.copy_(w_opp)
            conv_opp.bias.copy_(b_opp)
            raw_opp = torch.nn.functional.pixel_shuffle(conv_opp(x), scale) if scale > 1 else conv_opp(x)
            y_rec = opponent_to_rgb(raw_opp)
        torch.testing.assert_close(y_rec, y_rgb, atol=1e-6, rtol=1e-6)

    # 2. FiLM and support_proj modulate output cleanly and remain finite under extreme conditioning (Apple Metal safe)
    prior = Prior(SIZES["S"]).eval()
    torch.nn.init.normal_(prior.head.weight, std=0.05)
    stats, aux = inputs(1, 16, 16)
    with torch.no_grad():
        base_out = prior(stats, aux)
        prior.middle_film.weight.fill_(1e3)
        prior.detail_film.weight.fill_(1e3)
        for proj in prior.support_proj:
            torch.nn.init.normal_(proj.weight, std=0.1)
        mod_out = prior(stats, aux)
    assert torch.isfinite(mod_out).all()
    assert float((mod_out - base_out).abs().max()) > 1e-3

    # 3. Explicit replicate padding on stem & refine_2x keeps constant spatial inputs spatially uniform right up to the border
    p_const = Prior(SIZES["S"]).eval()
    torch.nn.init.normal_(p_const.refine_2x[2].weight, std=0.05)
    for layer in (p_const.stem, p_const.to_native, p_const.evidence, p_const.head, p_const.to_2x):
        torch.nn.init.zeros_(layer.weight)
        torch.nn.init.zeros_(layer.bias)
    const_s = torch.full((1, STATISTICS, 64, 64), 0.7)
    const_a = torch.full((1, AUXILIARY, 16, 16), 0.3)
    with torch.no_grad():
        out_c = p_const(const_s, const_a)
    # Interior vs outermost border columns/rows must match exactly (zero zero-padding edge artifact!)
    torch.testing.assert_close(out_c[..., :, -1], out_c[..., :, 32], atol=1e-6, rtol=0)
    torch.testing.assert_close(out_c[..., -1, :], out_c[..., 32, :], atol=1e-6, rtol=0)

