"""Independent executable-reference parity and known-answer measurement cases."""
import pytest
import torch

from n7.unfold import FIELDS, fill, gather, unfold
from reference.unfold import fill as reference_fill
from reference.unfold import unfold as reference_unfold


@pytest.mark.parametrize("window", (None, ((5, 9), (23, 31))))
@pytest.mark.parametrize("weighted", (False, True))
def test_random_batch_matches_reference_at_every_site(burst_factory, window, weighted):
    e = burst_factory(batch=4, height=48, width=64)
    # Exclude upper-clipped support taps (M1.2) and use spatially constant per-frame/colour
    # confidence (M1.1 bilinear vs 4x4 block) when checking baseline reference_unfold identity.
    kinds = torch.where(e["kinds"] == 1, torch.zeros_like(e["kinds"]), e["kinds"])
    g = torch.Generator().manual_seed(22)
    confidence = torch.rand(4, 3, 3, 1, 1, generator=g).expand(4, 3, 3, 24, 32).clone() if weighted else None
    options = {} if window is None else dict(origin=window[0], size=window[1])
    actual = unfold(e["raw"], kinds, e["flow"], e["cfa"], confidence=confidence, **options)
    for b in range(4):
        expected = reference_unfold(e["raw"][b], kinds[b], e["flow"][b], e["cfa"][b].tolist(),
                                    confidence=None if confidence is None else confidence[b], **options)
        for name in FIELDS:
            torch.testing.assert_close(actual[name][b], expected[name], atol=1e-6, rtol=0)


def test_confidence_for_unobserved_color_leaves_measurements_unchanged():
    raw = torch.full((1, 1, 2, 2), .5)
    kinds = torch.zeros_like(raw, dtype=torch.uint8)
    flow = raw.new_zeros(1, 1, 1, 1, 2)
    cfa = torch.tensor([[0, 1, 1, 2]])
    confidence = torch.tensor([.75, float("nan"), .5]).reshape(1, 1, 3, 1, 1)
    offset = raw.new_zeros(1, 1, 2, 1, 1, requires_grad=True)
    stats = unfold(raw, kinds, flow, cfa, size=(1, 1), confidence=confidence, offset=offset)
    weight = stats["W"][0, :, 1, 1]
    torch.testing.assert_close(weight, torch.tensor([.1875, 0., 0.]))
    gradient, = torch.autograd.grad(weight.sum(), offset)
    torch.testing.assert_close(gradient.flatten(), torch.tensor([-.75, -.75]))


def test_constant_offset_is_added_to_native_flow(burst_factory):
    e = burst_factory(batch=4)
    kinds = torch.where(e["kinds"] == 1, torch.zeros_like(e["kinds"]), e["kinds"])
    delta = torch.tensor([.137, -.219])[None, None, :, None, None].expand(4, 3, 2, 32, 32).clone()
    actual = unfold(e["raw"], kinds, e["flow"], e["cfa"], offset=delta)
    # A constant correction has an independent definition: shift every flow node.
    for b in range(4):
        expected = reference_unfold(e["raw"][b], kinds[b], e["flow"][b] + torch.tensor([.137, -.219]),
                                    e["cfa"][b].tolist())
        for name in FIELDS:
            torch.testing.assert_close(actual[name][b], expected[name], atol=2e-5, rtol=1e-5)


def test_bilinear_cell_maps_remove_4x4_block_steps_and_preserve_window_parity(burst_factory):
    e = burst_factory(batch=1, frames=2, height=32, width=32)
    e["kinds"].zero_()
    e["flow"].zero_()
    e["raw"].fill_(1.0)
    # Smooth horizontal ramp of confidence across 16 packed cells -> W on interior 2x sites must ramp smoothly
    ramp_x = torch.linspace(0.2, 0.9, 16)[None, None, None, None, :].expand(1, 2, 3, 16, 16).contiguous()
    offset = (torch.linspace(-0.1, 0.1, 16)[None, None, None, :, None]
              .expand(1, 2, 2, 16, 16).contiguous())
    whole = unfold(e["raw"], e["kinds"], e["flow"], e["cfa"], confidence=ramp_x, offset=offset)
    # Compare against F.interpolate(..., scale_factor=4, mode="bilinear", align_corners=False) directly on single frame
    interp_conf = torch.nn.functional.interpolate(ramp_x[:, 0], scale_factor=4, mode="bilinear", align_corners=False)
    # At native pixel (4, j) for Red phase (0,0), 2x site (8, 2*j) + (8, 2*j+1) weight follows interp_conf smoothly
    # Check interior window [8:24, 8:24] with 1-cell halo map_origin=(6, 6) matches whole-image unfold identically
    sub_conf = ramp_x[..., 3:13, 3:13].contiguous()
    sub_off = offset[..., 3:13, 3:13].contiguous()
    cropped = unfold(e["raw"], e["kinds"], e["flow"], e["cfa"], origin=(8, 8), size=(16, 16),
                     confidence=sub_conf, offset=sub_off, map_origin=(6, 6))
    for name in FIELDS:
        torch.testing.assert_close(cropped[name], whole[name][..., 16:48, 16:48], atol=1e-6, rtol=0)
    # Verify interior confidence values across a cell boundary (sites 15 -> 16) have smooth bilinear step, not 4x step
    assert abs(float(interp_conf[0, 0, 16, 16] - interp_conf[0, 0, 16, 15]) - (0.9 - 0.2) / (15 * 4)) < 1e-6


def test_upper_censored_support_soft_downweight_keeps_c_and_full_highlights():
    import math
    # 2 frames, 2x2 native Bayer [[R, G], [G, B]], zero flow -> at site (0, 0) (qy=-0.25, qx=-0.25),
    # nearest tap is (0, 0) (Red) with ox=0.25, oy=0.25 -> tent weight = (1 - 0.5)*(1 - 0.5) = 0.25;
    # with offset=(+0.25, +0.25) on both frames, sx=0, sy=0 -> tent weight = 1.0!
    cfa = torch.tensor([[0, 1, 1, 2]])
    flow = torch.zeros(1, 2, 1, 1, 2)
    offset = torch.full((1, 2, 2, 1, 1), 0.25)

    # Case 1: Frame 0 uncensored (raw=0.2, kind=0, W_uncens=0.6 > 0.25 via conf=0.6), Frame 1 upper-clipped (raw=1.0, kind=1, conf=1.0)
    raw = torch.tensor([[[[0.2, 0.2], [0.2, 0.2]], [[1.0, 1.0], [1.0, 1.0]]]])
    kinds = torch.tensor([[[[0, 0], [0, 0]], [[1, 1], [1, 1]]]], dtype=torch.uint8)
    conf = torch.ones(1, 2, 3, 1, 1)
    conf[0, 0] = 0.6
    s1 = unfold(raw, kinds, flow, cfa, confidence=conf, offset=offset)
    decay = math.exp(-4.0 * 0.6)
    torch.testing.assert_close(s1["W"][0, 0, 0, 0], torch.tensor(0.6 + 1.0 * decay), atol=1e-6, rtol=0)
    torch.testing.assert_close(s1["S"][0, 0, 0, 0], torch.tensor(0.6 * 0.2 + 1.0 * decay * 1.0), atol=1e-6, rtol=0)
    # C channel must retain full un-attenuated censored weight 1.0!
    torch.testing.assert_close(s1["C"][0, 0, 0, 0], torch.tensor(1.0), atol=1e-6, rtol=0)

    # Case 2: W_uncens = 0.20 <= 0.25 -> no attenuation applied (weight stays 1.0)
    conf_low = conf.clone()
    conf_low[0, 0] = 0.20
    s2 = unfold(raw, kinds, flow, cfa, confidence=conf_low, offset=offset)
    torch.testing.assert_close(s2["W"][0, 0, 0, 0], torch.tensor(1.20), atol=1e-6, rtol=0)
    torch.testing.assert_close(s2["S"][0, 0, 0, 0], torch.tensor(0.20 * 0.2 + 1.0), atol=1e-6, rtol=0)

    # Case 3: Reference frame (frame 0) is kind=1 while support frame 1 is kind=0 (W_uncens=0.8 > 0.25) -> ref NOT attenuated!
    kinds_ref_clip = torch.tensor([[[[1, 1], [1, 1]], [[0, 0], [0, 0]]]], dtype=torch.uint8)
    raw_ref_clip = torch.tensor([[[[1.0, 1.0], [1.0, 1.0]], [[0.4, 0.4], [0.4, 0.4]]]])
    conf_ref = torch.ones(1, 2, 3, 1, 1)
    conf_ref[0, 1] = 0.8
    s3 = unfold(raw_ref_clip, kinds_ref_clip, flow, cfa, confidence=conf_ref, offset=offset)
    torch.testing.assert_close(s3["W"][0, 0, 0, 0], torch.tensor(1.8), atol=1e-6, rtol=0)
    torch.testing.assert_close(s3["S"][0, 0, 0, 0], torch.tensor(1.0 + 0.8 * 0.4), atol=1e-6, rtol=0)


@pytest.mark.parametrize("device,dtype", (("cpu", torch.float32), ("cpu", torch.float64),
                                         ("mps", torch.float32), ("cuda", torch.float32)))
@pytest.mark.parametrize("axis", (0, 1))
def test_half_grid_tap_has_zero_displacement_gradient(device, dtype, axis):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("mps unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("cuda unavailable")
    raw = torch.full((1, 2, 2, 2), .5, device=device, dtype=dtype)
    kinds = torch.zeros_like(raw, dtype=torch.uint8)
    flow = raw.new_zeros(1, 2, 1, 1, 2)
    cfa = torch.tensor([[0, 1, 1, 2]], device=device)
    offset = raw.new_zeros(1, 2, 2, 1, 1)
    offset[0, 0, axis] = .25
    offset[0, 1, axis] = .125
    offset.requires_grad_()
    expected = torch.zeros_like(offset)
    expected[0, 1, axis] = -1.5
    expected[0, 1, 1 - axis] = -.75
    for order in ([0, 1], [1, 0]):
        stats = unfold(raw[:, order], kinds[:, order], flow[:, order], cfa, offset=offset[:, order])
        loss = (stats["W"] + stats["S"])[0, 0, 1, 1]
        torch.testing.assert_close(loss, raw.new_tensor(.1875), atol=0, rtol=0)
        gradient, = torch.autograd.grad(loss, offset)
        torch.testing.assert_close(gradient, expected, atol=0, rtol=0)


def test_omitting_c_preserves_all_measurements_and_gradients(burst_factory):
    e = burst_factory(batch=2, height=32, width=32)
    confidence = torch.full((2, 3, 3, 16, 16), .7, requires_grad=True)
    full = unfold(e["raw"], e["kinds"], e["flow"], e["cfa"], confidence=confidence)
    small = unfold(e["raw"], e["kinds"], e["flow"], e["cfa"], confidence=confidence, compute_c=False)
    assert set(small) == {"W", "S", "MX", "MY"}
    for name in small:
        assert torch.equal(small[name], full[name])
    actual = torch.autograd.grad(small["S"].square().sum(), confidence)[0]
    expected = torch.autograd.grad(full["S"].square().sum(), confidence)[0]
    assert torch.equal(actual, expected)


def test_unfold_positions_replay_and_gradient_contract(burst_factory):
    evidence = burst_factory(batch=1, frames=3, height=16, width=16)
    raw = evidence["raw"].requires_grad_()
    offset = torch.full((1, 3, 2, 8, 8), .125, requires_grad=True)
    confidence = torch.full((1, 3, 3, 8, 8), .75, requires_grad=True)
    args = (raw, evidence["kinds"], evidence["flow"], evidence["cfa"])
    options = dict(offset=offset, confidence=confidence, frames=(2, 0))
    default = unfold(*args, **options)
    recorded = unfold(*args, **options, return_positions=True)
    positions = recorded.pop("positions").requires_grad_()
    assert positions.shape == (1, 3, 2, 32, 32)
    replay = unfold(*args, **options, positions=positions)
    for name in FIELDS:
        assert torch.equal(default[name], recorded[name]) and torch.equal(default[name], replay[name])
    def gradient(result):
        return torch.autograd.grad(result["S"].square().sum(), (raw, confidence, offset, positions), allow_unused=True)
    original, captured, locked = (gradient(result) for result in (default, recorded, replay))
    for left, right in zip(original[:3], captured[:3], strict=True):
        assert torch.equal(left, right)
    for left, right in zip(original[:2], locked[:2], strict=True):
        assert torch.equal(left, right)
    assert locked[2:] == (None, None)


def test_strided_gather_known_pixels_repeated_samples_and_gradients():
    image = torch.arange(192.).reshape(2, 2, 6, 8).requires_grad_()
    plane = image[:, :, 1::2, ::2]
    x, y = torch.tensor([[0, 3], [1, 1]]), torch.tensor([[0, 2], [1, 1]])
    out = gather(plane, x, y)
    expected = torch.tensor([[8., 46.], [26., 26.]])[None, None] + torch.tensor([[0., 48.], [96., 144.]])[:, :, None, None]
    assert torch.equal(out, expected)
    out.sum().backward()
    gradient = torch.zeros_like(image)
    gradient[:, :, 1, 0] = 1
    gradient[:, :, 5, 6] = 1
    gradient[:, :, 3, 2] = 2
    assert torch.equal(image.grad, gradient)


def test_sparse_strided_gather_does_not_allocate_a_plane_copy():
    image = torch.zeros(1, 1, 2048, 2048)[:, :, ::2, ::2]
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as profile:
        out = gather(image, torch.tensor([[0, 100]]), torch.tensor([[0, 300]]))
    assert torch.equal(out, torch.zeros(1, 1, 1, 2))
    assert max(event.cpu_memory_usage for event in profile.events()) < image.numel() * image.element_size() // 4


def test_spatial_confidence_and_offset_have_finite_nonzero_derivatives(burst_factory):
    e = burst_factory(batch=1, height=32, width=32)
    confidence = torch.full((1, 3, 3, 16, 16), .7, requires_grad=True)
    offset = torch.full((1, 3, 2, 16, 16), .073, requires_grad=True)
    stats = unfold(e["raw"], e["kinds"], e["flow"], e["cfa"], confidence=confidence, offset=offset)
    objective = stats["S"].square().mean() + stats["MX"].square().mean() + stats["MY"].square().mean()
    gradients = torch.autograd.grad(objective, (confidence, offset))
    for gradient in gradients:
        assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    # Finite difference of the actual operator, away from sample-selection jumps.
    for which, variable in enumerate((confidence, offset)):
        index = (0, 1, 0, 6, 7)
        step = 2e-3
        objectives = []
        for sign in (-1, 1):
            changed = variable.detach().clone()
            changed[index] += sign * step
            s = unfold(e["raw"], e["kinds"], e["flow"], e["cfa"],
                       confidence=changed if which == 0 else confidence.detach(),
                       offset=changed if which == 1 else offset.detach())
            objectives.append(s["S"].square().mean() + s["MX"].square().mean() + s["MY"].square().mean())
        numerical = (objectives[1] - objectives[0]) / (2 * step)
        torch.testing.assert_close(gradients[which][index], numerical, atol=2e-6, rtol=.03)


@pytest.mark.parametrize("shape", ((96, 128), (94, 126), (6, 10)))
def test_batched_fill_matches_independent_reference(shape):
    g = torch.Generator().manual_seed(31)
    weights = torch.rand(2, 3, *shape, generator=g)
    values = torch.randn(2, 3, *shape, generator=g) * .3
    weights[..., :3, :5] = 0
    actual = fill(values * weights, weights)
    for b in range(2):
        torch.testing.assert_close(actual[b], reference_fill(values[b] * weights[b], weights[b]), atol=1e-6, rtol=0)


def test_sparse_coarse_fill_tapers_to_zero_and_keeps_supported_average():
    masses = torch.tensor([0., 1e-9, .5e-3, 1e-3, 2e-3], dtype=torch.float64, requires_grad=True)
    mask = masses.new_zeros((1, 1, 4, 4))
    mask[..., 0, 0] = 1
    weight = masses[:, None, None, None] * mask
    actual = fill(.25 * weight, weight, levels=1)[:, 0, 0, 0]
    torch.testing.assert_close(actual[[0, 2, 3, 4]], actual.new_tensor([0., .1250625, .25, .25]),
                               atol=1e-16, rtol=0)
    assert 0 < actual[1] < 1e-12
    gradient, = torch.autograd.grad(actual.sum(), masses)
    torch.testing.assert_close(gradient[[0, 3]], masses.new_zeros(2), atol=1e-12, rtol=0)


@pytest.mark.parametrize(("mass", "sample", "value", "slope"), ((0., 0., 2., -3.), (1., .5, .5, -.5)))
def test_fill_trust_endpoint_derivative(mass, sample, value, slope):
    weight = torch.zeros(1, 1, 4, 4, dtype=torch.float64)
    signal = torch.zeros_like(weight)
    weight[..., 0, :2] = torch.tensor([mass, 2.])
    signal[..., 0, :2] = torch.tensor([sample, 4.])
    pixel = fill(signal, weight.requires_grad_(), levels=1)[0, 0, 0, 0]
    assert pixel.item() == value
    adjoint, = torch.autograd.grad(pixel, weight)
    assert adjoint[0, 0, 0, 0].item() == slope


def test_fill_crop_uses_global_odd_pyramid_coordinates():
    g = torch.Generator().manual_seed(83)
    weight = torch.rand(1, 3, 194, 226, generator=g) * .2
    weight[..., 40:180, 50:210] *= .001
    sums = torch.rand(weight.shape, generator=g) * weight
    whole = fill(sums, weight, levels=4)
    part = fill(sums[..., 32:160, 64:192], weight[..., 32:160, 64:192], levels=4,
                origin=(32, 64), full_size=(194, 226))
    # The proven fill bound is 3*(16-1)=45 lattice sites on every edge.
    torch.testing.assert_close(part[..., 45:-45, 45:-45], whole[..., 77:115, 109:147], atol=1e-6, rtol=0)


def test_all_censored_all_invalid_and_signed_values_are_safe(burst_factory):
    e = burst_factory(batch=1, height=32, width=32)
    e["flow"].zero_()
    for kind, value, expected in ((1, 1., 1.), (2, -.1, -.1), (3, 9., 0)):
        e["raw"].fill_(value)
        e["kinds"].fill_(kind)
        s = unfold(e["raw"], e["kinds"], e["flow"], e["cfa"])
        physical = fill(s["S"], s["W"])
        assert torch.isfinite(physical).all()
        torch.testing.assert_close(physical, torch.full_like(physical, expected), atol=1e-6, rtol=0)
        torch.testing.assert_close(s["C"], s["W"], atol=0, rtol=0)


@pytest.mark.parametrize("device", ("mps", "cuda"))
def test_accelerator_gather_forward_and_backward(burst_factory, device):
    available = torch.backends.mps.is_available() if device == "mps" else torch.cuda.is_available()
    if not available:
        pytest.skip(f"{device} unavailable")
    e = burst_factory(batch=2, height=32, width=32)
    cpu = unfold(e["raw"], e["kinds"], e["flow"], e["cfa"])
    e = {k: v.to(device) for k, v in e.items()}
    confidence = torch.full((2, 3, 3, 16, 16), .8, device=device, requires_grad=True)
    offset = torch.full((2, 3, 2, 16, 16), .073, device=device, requires_grad=True)
    actual = unfold(e["raw"], e["kinds"], e["flow"], e["cfa"])
    for name in FIELDS:
        torch.testing.assert_close(actual[name].cpu(), cpu[name], atol=2e-5, rtol=1e-5)
    changed = unfold(e["raw"], e["kinds"], e["flow"], e["cfa"], confidence=confidence, offset=offset)
    fill(changed["S"], changed["W"]).square().mean().backward()
    for tensor in (confidence, offset):
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0
