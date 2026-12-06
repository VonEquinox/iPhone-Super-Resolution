"""Behavioral tests for edge-preserving compat_lowpass, soft -4*sigma apply_residual, and scale equivariance."""
import math
import pytest
import torch
import torch.nn.functional as F

from n7.normalize import apply_residual, compat_lowpass, gaussian_lowpass, normalize, radiometric_scale
from n7.pipeline import N7Pipeline, frame_inputs
from n7.unfold import fill, unfold


def test_compat_lowpass_matches_gaussian_on_uniform_scale_and_blocks_hdr_bar_bleed():
    # Uniform amplitude -> compat == 1 everywhere -> identical to separable binomial Gaussian lowpass on r=0,1
    # (and identical on interior 2:-2 for r=2 where iterative 1-cell replicate border doesn't touch).
    g = torch.Generator().manual_seed(17)
    field = torch.rand(2, 3, 16, 20, generator=g) * 0.2 + 0.1
    uniform_amp = torch.full((2, 1, 16, 20), 0.25)
    for radius in (0, 1):
        actual = compat_lowpass(field, uniform_amp, radius=radius)
        expected = gaussian_lowpass(field, radius=radius)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        compat_lowpass(field, uniform_amp, radius=2)[..., 2:-2, 2:-2],
        gaussian_lowpass(field, radius=2)[..., 2:-2, 2:-2],
        atol=1e-6, rtol=1e-6,
    )

    # 1-packed-cell dark security bar (G=0.015) silhouetted inside a G=1.0 bright lit window:
    # arithmetic gaussian_lowpass bleeds base to >0.50; compat_lowpass keeps dark bar near 0.015!
    hdr = torch.ones(1, 3, 16, 16)
    hdr[..., :, 8] = 0.015
    lum = torch.tensor([0.25, 0.5, 0.25]).view(1, 3, 1, 1)
    amp = radiometric_scale((hdr * lum).sum(1, keepdim=True), torch.tensor(5.55e-4), torch.tensor(1.11e-6))
    arith_base = gaussian_lowpass(hdr, radius=1)
    edge_base = compat_lowpass(hdr, amp, radius=1)
    assert float(arith_base[0, 1, 8, 8]) > 0.50
    assert float(edge_base[0, 1, 8, 8]) < 0.025

    # Step edge (0.014 dark sky -> 0.80 bright roof): dark cell adjacent to bright edge does not bleed
    step = torch.full((1, 3, 16, 16), 0.014)
    step[..., 8:, :] = 0.80
    amp_step = radiometric_scale((step * lum).sum(1, keepdim=True), torch.tensor(5e-4), torch.tensor(1e-6))
    base_step = compat_lowpass(step, amp_step, radius=1)
    base_2x = F.interpolate(base_step, size=(64, 64), mode="bilinear", align_corners=False)
    assert float(base_step[0, 1, 7, 8]) < 0.016
    assert float(base_2x[0, 1, 29, 32]) < 0.016


def test_apply_residual_soft_lower_clamp_asymptote_slope_smoothness_and_zero_noise_bias():
    sigma = torch.full((1, 3, 4, 4), 0.01)
    amplitude = torch.full((1, 1, 4, 4), 0.02)
    physical = torch.zeros(1, 3, 16, 16)

    # 1. Exact bitwise identity at zero residual (even when physical itself is negative)
    neg_phys = torch.linspace(-0.2, 0.2, 16 * 16 * 3).reshape(1, 3, 16, 16)
    zero_res = torch.zeros_like(neg_phys)
    assert torch.equal(apply_residual(neg_phys, amplitude, zero_res, sigma=sigma), neg_phys)

    # 2. Exact slope 1 at 0 and throughout [-3*sigma, +inf)
    r_probe = torch.tensor(0.0, requires_grad=True)
    y0 = apply_residual(physical, amplitude, zero_res + r_probe, sigma=sigma)
    grad0, = torch.autograd.grad(y0.mean(), r_probe)
    torch.testing.assert_close(grad0, torch.tensor(0.02), atol=1e-7, rtol=0)

    # Continuity and C1 smoothness across the -3*sigma knee (raw_out = -0.03 -> residual = -1.5)
    eps = 1e-4
    for r_val in (-1.5 - eps, -1.5, -1.5 + eps):
        rv = torch.tensor(r_val, requires_grad=True)
        yv = apply_residual(physical, amplitude, zero_res + rv, sigma=sigma)
        gv, = torch.autograd.grad(yv.mean(), rv)
        torch.testing.assert_close(gv, torch.tensor(0.02), atol=1e-6, rtol=1e-5)

    # 3. Strict -4*sigma asymptote under extreme negative undershoot, with nonzero finite gradient
    huge_neg = torch.full_like(physical, -200.0, requires_grad=True)
    clamped = apply_residual(physical, amplitude, huge_neg, sigma=sigma)
    assert float(clamped.detach().min()) > -4.0 * 0.01 - 1e-7
    torch.testing.assert_close(clamped.detach(), torch.full_like(clamped, -4.0 * 0.01), atol=2e-6, rtol=0)
    clamped.sum().backward()
    assert torch.isfinite(huge_neg.grad).all() and float(huge_neg.grad.min()) > 0.0

    # 4. Near-zero clamp bias on zero-mean flat Gaussian noise
    g = torch.Generator().manual_seed(91)
    sigma_flat = torch.full((1, 3, 32, 32), 0.005)
    amp_flat = 2.0 * sigma_flat[:, :1]
    phys_zero = torch.zeros(1, 3, 128, 128)
    res_noise = torch.randn(1, 3, 128, 128, generator=g) * 0.5
    unclamped = phys_zero + res_noise * F.interpolate(amp_flat, size=(128, 128), mode="bilinear", align_corners=False)
    out_noise = apply_residual(phys_zero, amp_flat, res_noise, sigma=sigma_flat)
    clamp_bias = float((out_noise - unclamped).mean().abs())
    assert clamp_bias < 5e-4 * 0.005


@pytest.mark.parametrize("scale", (0.125, 3.7, 32.0))
def test_normalize_and_soft_clamp_are_strictly_scale_equivariant(burst_factory, tiny_config, scale):
    torch.manual_seed(404)
    e = burst_factory(batch=2, frames=3, height=32, width=32, seed=61)
    e["raw"] = e["raw"].abs() * 0.2 + 0.001
    e["kinds"].zero_()
    # High-contrast 40x step exercises compat_lowpass; strong negative residual exercises -4*sigma soft clamp!
    e["raw"][:, :, 16:, :] *= 40.0
    e["white"] = torch.ones(2, 3)
    conf = torch.full((2, 3, 3, 16, 16), 0.9)
    s0 = unfold(e["raw"], e["kinds"], e["flow"], e["cfa"], confidence=conf, compute_c=True)
    p0 = fill(s0["S"], s0["W"])
    n0 = normalize(s0, p0, e, frame_inputs(e), conf)

    scaled = dict(e, raw=e["raw"] * scale, noise_alpha=e["noise_alpha"] * scale,
                  noise_beta=e["noise_beta"] * (scale ** 2), white=e["white"] * scale)
    s1 = unfold(scaled["raw"], scaled["kinds"], scaled["flow"], scaled["cfa"], confidence=conf, compute_c=True)
    p1 = fill(s1["S"], s1["W"])
    n1 = normalize(s1, p1, scaled, frame_inputs(scaled), conf)

    torch.testing.assert_close(n1["lowpass"], n0["lowpass"] * scale, atol=1e-6 * scale, rtol=1e-5)
    torch.testing.assert_close(n1["sigma"], n0["sigma"] * scale, atol=1e-6 * scale, rtol=1e-5)
    torch.testing.assert_close(n1["sigma_read"], n0["sigma_read"] * scale, atol=1e-6 * scale, rtol=1e-5)
    torch.testing.assert_close(n1["statistics"], n0["statistics"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(n1["auxiliary"][:, :12], n0["auxiliary"][:, :12], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(n1["auxiliary"][:, 12], n0["auxiliary"][:, 12] + math.log2(scale) / 8, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(n1["auxiliary"][:, 13:], n0["auxiliary"][:, 13:], atol=1e-5, rtol=1e-5)

    res = torch.linspace(-6.0, 6.0, p0.numel(), dtype=p0.dtype).reshape_as(p0)
    y0 = apply_residual(p0, n0["amplitude"], res, sigma=n0["sigma"], sigma_read=n0["sigma_read"],
                        white=n0["white"], uncensored_mask=n0["uncensored_cell"])
    y1 = apply_residual(p1, n1["amplitude"], res, sigma=n1["sigma"], sigma_read=n1["sigma_read"],
                        white=n1["white"], uncensored_mask=n1["uncensored_cell"])
    rel_err = float((y1 - y0 * scale).abs().max() / (y0.abs().max() * scale))
    assert rel_err < 1e-5

    # Full pipeline with absolute log2(A) indicator (auxiliary channel 12) zero-weighted is also scale-equivariant
    model = N7Pipeline(tiny_config).eval()
    torch.nn.init.normal_(model.prior.head.weight, std=0.05)
    torch.nn.init.normal_(model.prior.middle_film.weight, std=0.05)
    torch.nn.init.normal_(model.prior.detail_film.weight, std=0.05)
    with torch.no_grad():
        model.prior.stem.weight[:, 16 * 18 + 12].zero_()
        model.prior.middle_film.weight[:, 0].zero_()
        model.prior.detail_film.weight[:, 0].zero_()
        model.prior.head.bias.fill_(-2.5)
        out0 = model(e)["output"]
        out1 = model(scaled)["output"]
    pipe_rel = float((out1 - out0 * scale).abs().max() / (out0.abs().max() * scale))
    assert pipe_rel < 1e-5


def test_v5_apply_residual_read_noise_floor_and_packed_cell_uncensored_ceiling():
    # Bright neon edge: shot noise sigma_2x = 0.020 (19x larger than read noise sigma_read = 0.00105)
    sigma_shot = torch.full((1, 3, 4, 4), 0.020)
    sigma_read = torch.full((1, 3, 1, 1), 0.00105)
    amplitude = torch.full((1, 1, 4, 4), 0.50)
    physical = torch.full((1, 3, 16, 16), 0.40)
    white = torch.ones((1, 3, 1, 1))
    # Uncensored mask: left half uncensored (e.g. night/g03-04 uncensored G), right half censored (e.g. s2/roi-05 clipped G)
    uncens_cell = torch.zeros((1, 3, 4, 4), dtype=torch.bool)
    uncens_cell[:, :, :, :2] = True

    # 1. Read-noise lower floor strictly caps -0.50 crash near -4*sigma_read (~-0.0042), NOT -4*sigma_shot (-0.080)!
    crash_res = torch.full_like(physical, -2.0)  # raw_out = 0.40 - 1.00 = -0.60
    y_lo = apply_residual(physical, amplitude, crash_res, sigma=sigma_shot, sigma_read=sigma_read,
                          white=white, uncensored_mask=uncens_cell)
    assert float(y_lo.min()) > -4.0 * 0.00105 - 1e-6
    assert float(y_lo.max()) < -3.0 * 0.00105

    # 2. Packed-cell uncensored upper soft clamp caps G=1.90 on uncensored half <= white + 3*sigma_shot = 1.06,
    #    while leaving censored half (sunlit concrete headroom) completely uncapped at 1.90!
    spike_res = torch.full_like(physical, 3.0, requires_grad=True)  # raw_out = 0.40 + 1.50 = 1.90
    y_hi = apply_residual(physical, amplitude, spike_res, sigma=sigma_shot, sigma_read=sigma_read,
                          white=white, uncensored_mask=uncens_cell)
    uncens_out = y_hi[:, :, :, :8]
    cens_out = y_hi[:, :, :, 8:]
    assert float(uncens_out.detach().max()) <= 1.0 + 3.0 * 0.020 + 1e-6
    assert float(uncens_out.detach().min()) >= 1.0 + 2.0 * 0.020
    torch.testing.assert_close(cens_out.detach(), torch.full_like(cens_out, 1.90), atol=1e-6, rtol=0)
    # Nonzero finite gradient through the soft upper clamp
    uncens_out.sum().backward()
    assert torch.isfinite(spike_res.grad).all() and float(spike_res.grad[:, :, :, :8].min()) > 0.0

    # 3. C1 continuity across upper knee white + 2*sigma_shot (raw_out = 1.04 -> residual = 1.28)
    for r_val in (1.28 - 1e-4, 1.28, 1.28 + 1e-4):
        rv = torch.tensor(r_val, requires_grad=True)
        yv = apply_residual(physical, amplitude, torch.zeros_like(physical) + rv,
                            sigma=sigma_shot, sigma_read=sigma_read, white=white, uncensored_mask=uncens_cell)
        gv, = torch.autograd.grad(yv[:, :, :, :8].mean(), rv)
        torch.testing.assert_close(gv, torch.tensor(0.50), atol=2e-4, rtol=1e-3)

    # 4. Exact bitwise identity at zero residual even if physical exceeds white + 2*sigma
    super_phys = torch.full_like(physical, 1.50)
    assert torch.equal(
        apply_residual(super_phys, amplitude, torch.zeros_like(physical),
                       sigma=sigma_shot, sigma_read=sigma_read, white=white, uncensored_mask=uncens_cell),
        super_phys,
    )


def test_v5_auxiliary_white_headroom_and_green_plane_features(burst_factory):
    e = burst_factory(batch=1, frames=2, height=32, width=32)
    e["kinds"].zero_()
    e["flow"].zero_()
    e["noise_alpha"].fill_(1e-4)
    e["noise_beta"].fill_(1e-6)
    e["raw"].fill_(0.25)
    e["white"] = torch.tensor([[1.0, 0.8, 1.2]])
    stats = unfold(e["raw"], e["kinds"], e["flow"], e["cfa"], compute_c=True)
    obs = frame_inputs(e)
    conf = torch.ones(1, 2, 3, 16, 16)

    # Linear plane G(y, x) = 0.25 + 0.01*x - 0.02*y on 2x grid: exact slopes recovered, zero plane residual!
    yy, xx = torch.meshgrid(torch.arange(64, dtype=torch.float32), torch.arange(64, dtype=torch.float32), indexing="ij")
    phys_ramp = torch.full((1, 3, 64, 64), 0.25)
    phys_ramp[:, 1] = 0.25 + 0.01 * (xx - 32.0) - 0.02 * (yy - 32.0)
    n_ramp = normalize(stats, phys_ramp, e, obs, conf)
    amp = n_ramp["amplitude"]
    base = n_ramp["lowpass"]
    expected_headroom = torch.asinh((e["white"][:, :, None, None] - base).clamp_min(0.0) / amp)
    torch.testing.assert_close(n_ramp["auxiliary"][:, 18:21], expected_headroom, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(n_ramp["auxiliary"][:, 21:22, 4:-4, 4:-4], 0.01 / amp[:, :, 4:-4, 4:-4], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(n_ramp["auxiliary"][:, 22:23, 4:-4, 4:-4], -0.02 / amp[:, :, 4:-4, 4:-4], atol=1e-5, rtol=1e-5)
    assert float(n_ramp["auxiliary"][:, 23, 4:-4, 4:-4].abs().max()) < 1e-6

    # High-frequency 2x checkerboard inside each cell -> plane residual energy lights up strongly!
    phys_chk = torch.full((1, 3, 64, 64), 0.25)
    phys_chk[:, 1] += 0.05 * (((xx.long() + yy.long()) % 2).float() * 2.0 - 1.0)
    n_chk = normalize(stats, phys_chk, e, obs, conf)
    assert float(n_chk["auxiliary"][:, 23, 4:-4, 4:-4].min()) > 3.0
