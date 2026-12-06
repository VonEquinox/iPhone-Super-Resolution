"""Behaviour of the reference measurement stage on cases with a known answer."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unfold import FIELDS, fill, unfold  # noqa: E402

CFA = (2, 1, 1, 0)                       # B, G, G, R as delivered by the frozen front end
FRAMES, HEIGHT, WIDTH = 7, 96, 128


@pytest.fixture()
def burst():
    generator = torch.Generator().manual_seed(11)
    flow = torch.zeros(FRAMES, HEIGHT // 16, WIDTH // 16, 2)
    flow[1:] = torch.rand(FRAMES - 1, 1, 1, 2, generator=generator) * 6 - 3
    kinds = torch.zeros(FRAMES, HEIGHT, WIDTH, dtype=torch.uint8)
    yy, xx = torch.meshgrid(torch.arange(HEIGHT), torch.arange(WIDTH), indexing="ij")
    colour = torch.tensor(CFA)[(yy % 2) * 2 + (xx % 2)]
    return flow, kinds, colour, xx.float(), yy.float()


def interior(tensor, margin=24):
    return tensor[..., margin:-margin, margin:-margin]


def test_each_colour_keeps_its_own_constant(burst):
    flow, kinds, colour, _, _ = burst
    levels = torch.tensor([.2, .5, .3])
    out = unfold(levels[colour][None].repeat(FRAMES, 1, 1), kinds, flow, CFA)

    mean = out["S"] / out["W"].clamp_min(1e-9)
    supported = out["W"] > 1e-4
    assert supported.any(dim=(1, 2)).all()
    assert float(((mean - levels[:, None, None]).abs() * supported).max()) < 1e-6


def test_every_sample_is_counted_exactly_once(burst):
    flow, kinds, colour, _, _ = burst
    out = unfold(torch.ones(FRAMES, HEIGHT, WIDTH), kinds, flow, CFA)

    # Seven frames, one sample per native pixel, four 2x sites per native pixel.
    per_site = interior(out["W"].sum(0)).mean()
    assert float(per_site) == pytest.approx(FRAMES / 4, rel=1e-3)
    green_share = interior(out["W"][1]).sum() / interior(out["W"].sum(0)).sum()
    assert float(green_share) == pytest.approx(.5, rel=1e-3)


def test_mean_of_a_ramp_sits_at_the_evidence_centroid(burst):
    flow, kinds, _, xx, yy = burst
    slope_x, slope_y = .003, -.002

    def scene(x, y):
        return .4 + slope_x * x + slope_y * y

    raw = torch.stack([scene(xx - flow[f, 0, 0, 0], yy - flow[f, 0, 0, 1]) for f in range(FRAMES)])
    out = unfold(raw, kinds, flow, CFA)
    weight = out["W"].clamp_min(1e-9)
    jy, jx = torch.meshgrid(torch.arange(2 * HEIGHT).float() / 2 - .25, torch.arange(2 * WIDTH).float() / 2 - .25, indexing="ij")
    at_site = scene(jx, jy)[None]
    at_centroid = at_site + slope_x * out["MX"] / weight / 2 + slope_y * out["MY"] / weight / 2
    supported = interior(out["W"] > 1e-3)

    assert float(interior(out["S"] / weight - at_centroid).abs()[supported].max()) < 1e-5
    assert float(interior(out["S"] / weight - at_site).abs()[supported].max()) > 1e-4


def test_invalid_samples_leave_no_trace(burst):
    flow, kinds, colour, _, _ = burst
    raw = torch.full((FRAMES, HEIGHT, WIDTH), .25)
    spoiled = raw.clone()
    marked = kinds.clone()
    spoiled[3, 40:56, 60:76] = 9.
    marked[3, 40:56, 60:76] = 3

    out = unfold(spoiled, marked, flow, CFA)
    clean = unfold(raw, kinds, flow, CFA)

    supported = out["W"] > 1e-4
    assert float(((out["S"] / out["W"].clamp_min(1e-9) - .25).abs() * supported).max()) < 1e-6
    assert float(out["W"].sum()) < float(clean["W"].sum())
    assert float(out["C"].abs().max()) == 0.


def test_a_clipped_highlight_stays_at_white(burst):
    flow, kinds, colour, xx, yy = burst
    white, surround = 1., .08
    still = torch.zeros_like(flow)                               # the window is at the same place in every frame
    window = (yy >= 32) & (yy < 64) & (xx >= 48) & (xx < 88)
    raw = torch.where(window, white, surround)[None].repeat(FRAMES, 1, 1)
    marked = torch.where(window, 1, 0).to(torch.uint8)[None].repeat(FRAMES, 1, 1)

    out = unfold(raw, marked, still, CFA)
    image = fill(out["S"], out["W"])
    counted = unfold(raw, torch.zeros_like(marked), still, CFA)

    deep_inside = (slice(None), slice(2 * 40, 2 * 56), slice(2 * 56, 2 * 80))
    far_outside = (slice(None), slice(0, 2 * 16), slice(0, 2 * 32))
    assert float((image[deep_inside] - white).abs().max()) < 1e-5            # not pulled towards the dark surround
    assert torch.allclose(out["C"][deep_inside], out["W"][deep_inside])
    assert float(out["C"][far_outside].abs().max()) == 0.
    assert torch.allclose(out["W"], counted["W"]) and torch.allclose(out["S"], counted["S"])


def test_censored_share_tells_bounds_from_measurements(burst):
    flow, kinds, colour, _, _ = burst
    measured, white = .97, 1.
    raw = torch.full((FRAMES, HEIGHT, WIDTH), measured)
    marked = kinds.clone()
    raw[2, 24:72, 40:104] = white                                # one frame reads the white level here
    marked[2, 24:72, 40:104] = 1

    out = unfold(raw, marked, flow, CFA)

    assert bool((out["C"] <= out["W"] + 1e-6).all()) and float(out["C"].max()) > .1
    assert torch.allclose(out["S"], measured * (out["W"] - out["C"]) + white * out["C"], atol=1e-5)


def test_confidence_scales_one_frame_and_one_colour_only(burst):
    flow, kinds, colour, _, _ = burst
    raw = torch.rand(FRAMES, HEIGHT, WIDTH, generator=torch.Generator().manual_seed(5))
    confidence = torch.ones(FRAMES, 3, HEIGHT // 2, WIDTH // 2)
    confidence[2, 0] = 0.

    weighted = unfold(raw, kinds, flow, CFA, confidence=confidence)
    without_frame = unfold(raw, kinds, flow, CFA, frames=[f for f in range(FRAMES) if f != 2])
    full = unfold(raw, kinds, flow, CFA)

    assert torch.allclose(weighted["S"][0], without_frame["S"][0], atol=1e-6)
    assert torch.allclose(weighted["W"][0], without_frame["W"][0], atol=1e-6)
    for c in (1, 2):
        assert torch.allclose(weighted["S"][c], full["S"][c], atol=1e-6)


def test_half_grid_tent_has_zero_displacement_gradient():
    raw = torch.ones(1, 4, 4)
    kinds = torch.zeros_like(raw, dtype=torch.uint8)
    for dx, weight, slope in ((.75, 0., 0.), (.625, .25, -2.)):
        flow = torch.tensor([[[[dx, .25]]]], requires_grad=True)
        tap = unfold(raw, kinds, flow, CFA)["W"][:, 2, 2].sum()
        assert tap.item() == weight
        assert torch.equal(torch.autograd.grad(tap, flow)[0].flatten(), torch.tensor([slope, 0.]))


def test_window_matches_the_same_region_of_a_full_run(burst):
    flow, kinds, _, _, _ = burst
    raw = torch.rand(FRAMES, HEIGHT, WIDTH, generator=torch.Generator().manual_seed(9))
    marked = kinds.clone()
    marked[:, 30:44, 50:70] = 1
    full = unfold(raw, marked, flow, CFA)
    part = unfold(raw, marked, flow, CFA, origin=(32, 48), size=(24, 40))

    assert float(part["C"].max()) > 0
    for name in FIELDS:
        assert torch.allclose(part[name], full[name][:, 64:112, 96:176], atol=1e-6)


def test_fill_has_no_holes_and_keeps_constants():
    generator = torch.Generator().manual_seed(2)
    weight = (torch.rand(3, 64, 80, generator=generator) > .6).float()
    weight[:, 20:36, 30:50] = 0                                  # a hole wider than one site
    level = torch.tensor([.1, .4, .7])[:, None, None]

    image = fill(level * weight, weight)

    assert torch.isfinite(image).all()
    assert float((image - level).abs().max()) < 1e-5


def test_fill_keeps_well_supported_sites_untouched():
    generator = torch.Generator().manual_seed(4)
    values = torch.rand(3, 32, 32, generator=generator)
    weight = torch.ones(3, 32, 32) * 2.

    assert torch.allclose(fill(values * weight, weight), values, atol=1e-6)


def test_fill_trust_endpoint_derivatives():
    for mass, sample, expected, slope in ((0., 0., 2., -3.), (1., .5, .5, -.5)):
        weight = torch.zeros(1, 4, 4, dtype=torch.float64)
        signal = torch.zeros_like(weight)
        weight[0, 0, :2] = torch.tensor([mass, 2.])
        signal[0, 0, :2] = torch.tensor([sample, 4.])
        pixel = fill(signal, weight.requires_grad_(), levels=1)[0, 0, 0]
        assert pixel.item() == expected
        adjoint, = torch.autograd.grad(pixel, weight)
        assert adjoint[0, 0, 0].item() == slope


def test_sparse_coarse_fill_matches_product():
    from n7.unfold import fill as product_fill

    weight = torch.zeros(3, 4, 4)
    weight[:, 0, 0] = .0005
    signal = .25 * weight
    result = fill(signal, weight)
    assert result[0, 0, 0].item() == pytest.approx(.1250625)
    assert torch.equal(result, product_fill(signal[None], weight[None])[0])
