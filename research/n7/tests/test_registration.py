"""Distributional and coordinate checks for the calibrated registration model."""
import json
from pathlib import Path
import shutil
import sys
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from n7.registration import (
    SAMPLER_VERSION, SCHEMA, block_structure, counter_bits, features_from_primitives, load_calibration,
    local_white, mix64, model_registration,
    raw_primitives, raw_structure, sample_registration, validate_calibration, visible_registration,
)
from measurements import registration_error as registration


def v2_parameters():
    return dict(schema=SCHEMA, sampler_version=SAMPLER_VERSION,
                local=dict(enabled=False, variance=[[.04, .49]]*6, anisotropy=[[.4, .4]]*6,
                           tail_probability=[.17]*6),
                spatial=dict(enabled=False, sides=[2, 4, 8, 16], weights=[0., 0., 0., 1., 0.]),
                bias=dict(enabled=False, mean=[[.1, -.2]]*6, shared_sd=[0., 0.], frame_sd=[0., 0.]),
                frame=dict(enabled=False, probability=[0.]*16, vectors=[[3., 0.]]),
                region=dict(enabled=False, rates=[0.]*8, slots=1, regions=[[2., 2., 3., 0.]], phase_probability=0.),
                confidence=dict(enabled=False, state_cdf=[[0., 1., 1.]]*120,
                                cell_cdf=[[[.2, .2, .2, .2, .2, .5, .5, .5, .5, 1.]]*3]*120))


def v2_fixture(batch=1, side=8):
    flow = torch.zeros(batch, 7, side, side, 2)
    structure = uniform_structure(.7, batch=batch, height=side, width=side)
    features = dict(mismatch=torch.zeros_like(flow[..., 0]),
                    periodic_score=torch.zeros_like(flow[:, 0, ..., 0]),
                    period_vector=torch.zeros_like(flow[:, 0]),
                    translation=torch.zeros(batch, 7, 2), jump=torch.zeros(batch, 7, dtype=torch.bool),
                    edge=torch.zeros(batch, side, side, dtype=torch.bool))
    return flow, structure, features


def test_v2_switches_and_frame_conditions():
    flow, structure, features = v2_fixture()
    parameters = v2_parameters()

    def draw():
        return sample_registration(flow, structure, parameters=parameters, features=features, seed=27)

    result = draw()
    assert torch.equal(result["flow"], flow)
    assert torch.all(result["reliability"] == 1)
    parameters["bias"]["enabled"] = True
    assert torch.allclose(draw()["flow"][:, 1:], torch.tensor((.1, -.2)))
    parameters["frame"].update(enabled=True)
    parameters["frame"]["probability"][7] = 1.
    features["translation"][0, 2] = torch.tensor((0., 7.))
    features["jump"][0, 2] = True
    result = draw()
    assert torch.allclose(result["flow"][0, 2], torch.tensor((0., 3.)))
    assert torch.allclose(result["flow"][0, 3], torch.tensor((.1, -.2)))
    assert torch.count_nonzero(result["flow"][:, 0]) == 0
    parameters["confidence"]["enabled"] = True
    rel = draw()["reliability"][:, 1:]
    assert (rel == 0).float().mean().item() == pytest.approx(.2, abs=.02)
    assert (rel == 1).float().mean().item() == pytest.approx(.5, abs=.02)
    continuous = rel[(rel > 0) & (rel < 1)]
    assert continuous.min() >= .5 and continuous.max() < .625


def test_v2_regions_and_period_lock_are_coherent():
    flow, structure, features = v2_fixture()
    parameters = v2_parameters()
    parameters["region"].update(enabled=True, rates=[.02]*8)
    ordinary = sample_registration(flow, structure, seed=201, parameters=parameters, features=features)["error"]
    for frame in ordinary[0, 1:]:
        assert set(frame[..., 0].flatten().tolist()) <= {0., 3.}
    assert torch.count_nonzero(ordinary) > 0
    features["periodic_score"].fill_(.95)
    features["period_vector"][..., 1] = 8.
    parameters["region"]["phase_probability"] = 1.
    periodic = sample_registration(flow, structure, seed=201, parameters=parameters, features=features)["error"]
    assert torch.equal(ordinary[..., 0] != 0, periodic[..., 1] != 0)
    assert set(periodic[..., 1].flatten().abs().tolist()) == {0., 8.}
    assert torch.count_nonzero(periodic[..., 0]) == 0


def test_observed_period_is_in_native_pixels():
    axis = torch.arange(128, dtype=torch.float32)
    stripe = (.4+.25*torch.cos(2*torch.pi*axis/16)).expand(1, 7, 128, 128)
    capture = dict(raw=stripe, kinds=torch.zeros_like(stripe, dtype=torch.uint8), cfa=torch.tensor([[0, 1, 1, 2]]),
                   flow_true=torch.zeros(1, 7, 8, 8, 2),
                   noise_alpha=torch.zeros(1, 7, 4), noise_beta=torch.full((1, 7, 4), 1e-6))
    def features(data):
        visible = visible_registration(data, full_size=(128, 128), source_origin=(0, 0))
        return features_from_primitives(raw_primitives(visible), visible.flow_true,
                                        torch.zeros(1, 8, 8, dtype=torch.bool))

    _, observed = features(capture)
    assert observed["periodic_score"][0, 4, 4] > .95
    assert observed["period_vector"][0, 4, 4, 0] == 16
    assert observed["mismatch"].abs().max() < 1e-5
    _, flat = features(dict(capture, raw=torch.full_like(stripe, .4)))
    assert flat["periodic_score"].max() < .05
    missing, unusable = features(dict(capture, kinds=torch.ones_like(capture["kinds"])))
    assert not missing["estimable"].any()
    assert (missing["strength"] == -1).all() and (unusable["mismatch"] == -1).all()
    assert (unusable["periodic_score"] == 0).all()


def test_debiased_raw_structure_matches_analytic_ramp_with_known_noise():
    y, x = torch.meshgrid(torch.arange(24)*2, torch.arange(24)*2, indexing="ij")
    clean = (.3+.002*x+.001*y)[None, None, None]
    noise_sd = .01
    noise = torch.randn((512, 1, 2, 24, 24), generator=torch.Generator().manual_seed(731))*noise_sd
    green = clean+noise
    moments = raw_structure(green, torch.ones_like(green, dtype=torch.bool), torch.full_like(green, noise_sd**2))
    raw = moments["raw_j"][:, 0, 1, 1].mean(0)
    corrected = moments["debiased_j"][:, 0, 1, 1].mean(0)
    truth = torch.tensor([4e-6, 2e-6, 1e-6])
    torch.testing.assert_close(raw-truth, torch.tensor([1.25e-5, 0., 1.25e-5]), atol=5e-7, rtol=0)
    torch.testing.assert_close(corrected, truth, atol=5e-7, rtol=0)
    assert (moments["gradient_count"][:, :, 1, 1] == 128).all()


def test_v2_spatial_and_burst_shared_components():
    flow, structure, features = v2_fixture(batch=12, side=24)
    parameters = v2_parameters()
    parameters["local"].update(enabled=True, tail_probability=[0.]*6)
    parameters["spatial"]["enabled"] = True

    def spatial(parameters):
        error = sample_registration(flow, structure, parameters=parameters, features=features,
                                    seed=500, return_reliability=False)["error"]
        return [float(torch.corrcoef(torch.stack((error[..., :-lag, 0].flatten(),
                                                 error[..., lag:, 0].flatten())))[0, 1]) for lag in (1, 2, 4)]

    assert spatial(parameters) == pytest.approx([.875, .75, .5], abs=.075)
    parameters["spatial"]["enabled"] = False
    assert spatial(parameters) == pytest.approx([0., 0., 0.], abs=.04)
    parameters["local"]["enabled"] = False
    parameters["bias"].update(enabled=True, shared_sd=[.15, .15], mean=[[0., 0.]]*6)
    error = sample_registration(flow, structure, parameters=parameters, features=features,
                                seed=500, return_reliability=False)["error"]
    assert torch.equal(error[:, 1], error[:, 6])
    assert (error[:, 1, 0, 0].std(0) > .07).all()


def test_v2_observational_counterfactual_and_addressing():
    flow, structure, features = v2_fixture(batch=2, side=4)
    raw = torch.rand(2, 7, 64, 64, generator=torch.Generator().manual_seed(721))
    kinds = torch.zeros_like(raw, dtype=torch.uint8)
    kinds[..., :32, :32] = 1
    capture = dict(raw=raw, kinds=kinds, flow_true=flow, structure=structure, cfa=torch.tensor([[0, 1, 1, 2]]*2),
                   noise_alpha=torch.full((2, 7, 4), .0001), noise_beta=torch.full((2, 7, 4), .000001),
                   clean_raw=raw.clone(), occlusion_alpha=torch.zeros_like(raw),
                   flow_true_halo=torch.zeros(2, 7, 6, 6, 2), labels={"night": torch.ones(2, dtype=torch.bool)})
    conditions = dict(window_translation=features["translation"], jump_frames=features["jump"],
                      local_motion_rms=features["mismatch"].clone(), occlusion_fraction=features["mismatch"].clone())
    parameters = v2_parameters()
    parameters["local"]["enabled"] = True
    parameters["local"]["variance"] = [[.04*(index+1), .49*(index+1)] for index in range(6)]
    parameters["confidence"]["enabled"] = True
    parameters["region"].update(enabled=True, rates=[.04]*8)
    parameters["frame"].update(enabled=True, probability=[0., 0., 0., 0., 0., 0., 0., 1.]*2)

    def draw(capture, conditions, ids, motion=None):
        return model_registration(capture, parameters=parameters, seed=ids, full_size=(160, 160),
                                  source_origin=(32, 32), motion=motion, conditions=conditions)

    first = draw(capture, conditions, [200, 123])
    allowed = {"raw", "kinds", "flow_true", "cfa", "noise_alpha", "noise_beta"}
    garbage = {key: value if key in allowed else object() for key, value in capture.items()}
    for other in (
        draw(dict(capture, structure=dict(structure, strength=structure["strength"]*10_000)), conditions, [200, 123]),
        draw(capture, dict(conditions, window_translation=conditions["window_translation"]+12), [200, 123]),
        draw(garbage, object(), [200, 123], motion=object()),
    ):
        for key in first:
            assert torch.equal(first[key], other[key])
    reversed_capture = {key: (value.flip(0) if isinstance(value, torch.Tensor) else
                        {name: tensor.flip(0) for name, tensor in value.items()}) for key, value in capture.items()}
    reversed_conditions = {key: value.flip(0) for key, value in conditions.items()}
    reordered = draw(reversed_capture, reversed_conditions, [123, 200])
    single_capture = {key: (value[:1] if isinstance(value, torch.Tensor) else
                      {name: tensor[:1] for name, tensor in value.items()}) for key, value in capture.items()}
    single = draw(single_capture, {key: value[:1] for key, value in conditions.items()}, [200])
    for key in first:
        assert torch.equal(first[key], reordered[key].flip(0))
        assert torch.equal(first[key][:1], single[key])
    assert not torch.equal(first["error"][0], first["error"][1])


def test_registration_sample_ids_keep_the_last_63_bit_address():
    flow, structure, features = v2_fixture(batch=1, side=4)
    parameters = v2_parameters()
    parameters["local"]["enabled"] = True

    def draw(seed):
        return sample_registration(flow, structure, seed=seed, parameters=parameters, features=features)["error"]

    assert not torch.equal(draw(0), draw(2**63-1))
    assert torch.equal(draw(-1), draw(2**63-1))
    assert not torch.equal(draw(91100), draw(4611686018457405092))


def test_counter_known_answers():
    words = mix64(torch.tensor([0, 1, -1, -(2**63)], dtype=torch.int64))
    assert [value % 2**64 for value in words.tolist()] == [
        0x0, 0x5692161D100B05E5, 0xB4D055FCF2CBBD7B, 0x25C26EA579CEA98A]
    ids = torch.tensor([0, 91100, 4611686018457405092, 2**63-1])
    bits = counter_bits(ids, 1, 4, 2, -3, 7, 19)
    assert [value % 2**64 for value in bits.tolist()] == [
        0xD7F405069AA1C740, 0x773C75E2EF07375F, 0xE1D897E4658FC98F, 0xCB71A68F3A56B8D1]


def test_counter_global_blocks_and_component_isolation():
    flow, structure, features = v2_fixture(batch=3, side=12)
    parameters = v2_parameters()
    parameters["local"]["enabled"] = parameters["spatial"]["enabled"] = True
    parameters["frame"].update(enabled=True, probability=[.35]*16, vectors=[[8., 0.]])
    parameters["confidence"]["enabled"] = True
    origin = (48, 64)
    large = local_white(flow[:, 1:], [17, 18, 19], origin)
    small = local_white(flow[:, 1:, :6, :6], [17, 18, 19], (80, 112))
    assert torch.equal(large[:, :, 2:8, 3:9], small)
    coarse = local_white(flow[:, 1:], [17, 18, 19], origin, side=8, layer=8)
    small_coarse = local_white(flow[:, 1:, :6, :6], [17, 18, 19], (80, 112), side=8, layer=8)
    assert torch.equal(coarse[:, :, 2:15, 3:16], small_coarse)

    def draw(seed=17):
        return sample_registration(flow, structure, seed=seed, source_origin=origin,
                                   parameters=parameters, features=features)

    initial = draw()
    for key, value in draw([17, 18, 19]).items():
        assert torch.equal(initial[key], value)
    failed = initial["error"][:, 1:, 0, 0, 0] == 8.
    assert failed.any() and (~failed).any()
    parameters["bias"].update(enabled=True, shared_sd=[.05, .09], frame_sd=[.05, .05])
    bias = draw()
    assert torch.equal(failed, bias["error"][:, 1:, 0, 0, 0] == 8.)
    assert torch.equal(initial["error"][:, 1:][failed], bias["error"][:, 1:][failed])
    parameters["confidence"]["enabled"] = False
    assert torch.equal(bias["error"], draw()["error"])


def test_counter_local_regions_and_phase_keep_their_addresses():
    flow, structure, features = v2_fixture(side=12)
    parameters = v2_parameters()
    parameters["local"]["enabled"] = True

    def draw():
        return sample_registration(flow, structure, seed=221, parameters=parameters, features=features)["error"]

    local = draw()
    parameters["region"].update(enabled=True, rates=[.11]*8)
    combined = draw()
    parameters["local"]["enabled"] = False
    regions = draw()
    assert regions.abs().max() == 3
    assert torch.equal(combined, local+regions)
    parameters["region"]["phase_probability"] = 1.
    features["period_vector"][..., 0] = 7.
    assert torch.equal(regions, draw())
    features["periodic_score"].fill_(1.)
    phase = draw()
    assert torch.equal(phase[..., 0] != 0, regions[..., 0] != 0)
    assert torch.equal(phase[..., 0].abs(), (regions[..., 0] != 0)*7.)


def test_confidence_atoms_preserve_drawn_state_on_physical_support():
    flow, structure, features = v2_fixture(side=4)
    flow[:, 1:, ..., 0] = 5
    origin, full_size = (0, 0), (64, 64)
    parameters = v2_parameters()
    parameters["confidence"].update(enabled=True, state_cdf=[[0., 0., 1.]]*120,
        atom_catalogs=[[[[.1, .1]], [[.1, .5]], [[.04, .95]]] for _ in range(120)])
    reliability = sample_registration(flow, structure, seed=17, source_origin=origin, full_size=full_size,
                                      parameters=parameters, features=features)["reliability"][0].numpy()
    _, valid = registration.boundary_masks(flow[0], origin, full_size)
    cells, mask = map(registration.block_cells, (reliability, valid))
    assert np.any(~mask) and np.all(cells[~mask] == 0)
    count = mask[1:].sum(-1)
    one = (cells[1:] == 1).sum(-1)
    assert np.all(one[count > 0]/count[count > 0] >= .95)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_counter_integer_stream():
    ids = torch.tensor([0, 91100, 4611686018457405092, 2**63-1])[:, None, None]
    grid = torch.arange(-24, 64)
    bits = counter_bits(ids, 17, 32, 5, grid[:, None], grid, 61)
    actual = counter_bits(ids.cuda(), 17, 32, 5, grid.cuda()[:, None], grid.cuda(), 61)
    assert torch.equal(bits, actual.cpu())
    flow = torch.empty(4, 6, 12, 16, 2)
    white = local_white(flow, ids.flatten(), (16, 48))
    cuda = local_white(flow.cuda(), ids.flatten().cuda(), (16, 48)).cpu()
    torch.testing.assert_close(white, cuda, atol=4e-6, rtol=2e-6)


@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize(("side", "batch"), [(288, 16), (544, 8)])
def test_cuda_registration_latency(side, batch):
    import os
    from time import perf_counter

    device = "cuda"
    shape = (batch, 7, side, side)
    truth = torch.zeros(batch, 7, side//16, side//16, 2, device=device)
    raw = .03*torch.rand(shape, device=device)
    capture = dict(raw=raw, kinds=torch.zeros(shape, dtype=torch.uint8, device=device), flow_true=truth,
                   cfa=torch.tensor([0, 1, 1, 2], device=device).expand(batch, -1),
                   noise_alpha=raw.new_full((batch, 7, 4), .002), noise_beta=raw.new_full((batch, 7, 4), .00001))
    path = os.environ.get("N7_REGISTRATION_BENCH_CALIBRATION")
    parameters = load_calibration(path) if path else v2_parameters()
    if not path:
        for group in ("local", "spatial", "bias", "frame", "region", "confidence"):
            parameters[group]["enabled"] = True
    ids = torch.arange(batch, device=device)

    def draw():
        return model_registration(capture, seed=ids, parameters=parameters, full_size=(3024, 4032),
                                  source_origin=(64, 96), motion=None)

    for _ in range(4):
        draw()
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(20):
        draw()
    torch.cuda.synchronize()
    elapsed = 1000*(perf_counter()-start)/(20*batch)
    print(f"registration_native={side} batch={batch} ms_per_sample={elapsed:.4f}")
    assert elapsed <= 5.


def test_aligned_mismatch_uses_the_local_truth_vector():
    x = torch.arange(128, dtype=torch.float32)[None, :].expand(64, -1)/128
    raw = torch.stack((x, x.roll(4, -1)), 0)[None]
    flow = torch.zeros(1, 2, 4, 8, 2)
    flow[:, 1, :, :4, 0] = 4
    capture = dict(raw=raw, kinds=torch.zeros_like(raw, dtype=torch.uint8), cfa=torch.tensor([[0, 1, 1, 2]]),
                   flow_true=flow, noise_alpha=torch.zeros(1, 2, 4), noise_beta=torch.full((1, 2, 4), 1e-5))
    stats = raw_primitives(visible_registration(capture, full_size=(64, 128), source_origin=(0, 0)))
    assert stats["aligned_difference"][0, 1, 2, 2].item() == pytest.approx(0., abs=1e-6)
    assert stats["aligned_difference"][0, 1, 2, 6].item() == pytest.approx(-4/128)


def test_registration_fit_recovers_generated_mixture_and_atom():
    pytest.importorskip("scipy")
    flow, structure, features = v2_fixture(side=12)
    parameters = v2_parameters()
    parameters["local"]["enabled"] = True
    parameters["confidence"]["enabled"] = True
    arrays = {key: value[0].numpy() for key, value in (structure | features).items()}
    arrays.update(truth=flow[0].numpy(), physical_edge=arrays["edge"], window_edge=arrays["edge"],
                  window_translation=arrays["translation"], jump_frames=arrays["jump"])

    def records():
        for seed in range(40):
            result = sample_registration(flow, structure, features=features, seed=seed, parameters=parameters)
            confidence = registration.confidence_record(result["reliability"][0].numpy(),
                                                            np.ones((7, 96, 96), dtype=bool))
            yield dict(arrays, flow=result["flow"][0].numpy(), **confidence)

    modeled, report = registration.fit_records(records)
    assert report["bursts"] == 40
    assert modeled["local"]["tail_probability"][2] == pytest.approx(.17, abs=.045)
    assert modeled["local"]["variance"][2] == pytest.approx([.04, .49], rel=.25)
    assert modeled["local"]["anisotropy"][2] == pytest.approx([.4, .4], abs=.16)
    assert not modeled["frame"]["enabled"] and not modeled["region"]["enabled"]
    out = sample_registration(flow, structure, features=features, seed=407, parameters=modeled)["reliability"][:, 1:]
    assert (out == 1).float().mean().item() == pytest.approx(.5, abs=.04)
    assert (out == 0).float().mean().item() == pytest.approx(.2, abs=.04)


def closure_records(blocks, parameters, count, start):
    flow, structure, features = v2_fixture(side=blocks)
    flow[:, 1::2, ..., 0] = 1.
    features["translation"][:, 1::2, 0] = 1.
    right = blocks//2
    features["periodic_score"][..., right:] = .95
    features["period_vector"][..., right:, 1] = 8.
    arrays = {key: value[0].numpy() for key, value in (structure | features).items()}
    arrays.update(truth=flow[0].numpy(), physical_edge=arrays["edge"], window_edge=arrays["edge"],
                  window_translation=arrays["translation"], jump_frames=arrays["jump"])
    for seed in range(start, start+count):
        result = sample_registration(flow, structure, features=features, seed=seed, parameters=parameters,
                                     source_origin=(64, 96))
        rel = result["reliability"][0].numpy()
        yield dict(arrays, flow=result["flow"][0].numpy(), **registration.confidence_record(
            rel, np.ones_like(rel, dtype=bool)))


def closure_metrics(records):
    rows = [registration.residual_record(record) for record in records]
    clean = [raw-np.nan_to_num(centre)[:, None, None] for raw, _, _, _, centre, _, _ in rows]
    lag_stats = registration.LagMoments((2, 8, 16))
    for residual, row in zip(clean, rows):
        lag_stats.update(residual, row[5])
    residual = np.concatenate([row[mask] for row, (_, _, _, _, _, mask, _) in zip(clean, rows)])
    failed = np.array([row[3] for row in rows])
    failures = [error[mask]-centre[mask, None, None] for error, _, _, mask, centre, _, _ in rows if mask.any()]
    sizes = [radius for row in rows for _, _, radius, _, _, _ in row[-1]]
    locked = [event[-1] for row in rows for event in row[-1]]
    counts = np.stack([row["counts"][1:] for row in records])/64
    left, right = counts[..., :-1, 0].ravel(), counts[..., 1:, 0].ravel()
    lags = [float(value) if value is not None else 0. for value in lag_stats.values()]
    return dict(local_rms=float(np.square(residual).mean()**.5), bias=np.nanmean(
        [np.where(row[3][:, None], np.nan, row[4]) for row in rows], axis=(0, 1)),
        lag=lags, failed_frames=float(failed.mean()), multiple_failures=float((failed.sum(1) >= 2).mean()),
        failure_rms=float(np.square(np.concatenate(failures)).mean()**.5) if failures else 0.,
        regions=len(sizes)/len(rows), radius=float(np.median(sizes)) if sizes else 0.,
        phase=float(np.mean(locked)) if locked else 0., atoms=counts.mean(axis=(0, 1, 2, 3)),
        zero_lag=float(np.corrcoef(left, right)[0, 1]) if left.std() > 0 and right.std() > 0 else 0.)


def run_components_closure(blocks, count):
    pytest.importorskip("scipy")
    parameters = v2_parameters()
    parameters["local"].update(enabled=True, tail_probability=[.07]*6, variance=[[.025, .11]]*6)
    parameters["bias"].update(enabled=True, mean=[[.2, -.16]]*6, shared_sd=[.04, .08], frame_sd=[.035, .05])
    parameters["spatial"].update(enabled=True, sides=[4, 8, 16, 32], weights=[.5, .1, .2, .15, .05])
    parameters["frame"].update(enabled=True, probability=[.2]*16, vectors=[[6., 1.]],
                               shared_probability=.3, residual_scale=1.4)
    parameters["region"].update(enabled=True, rates=[.004]*8, regions=[[1, 1, 4., 0.]],
                                phase_probability=.65, phase_radii=[[2, 2]])
    parameters["confidence"].update(enabled=True, adjacent_share=.55)
    parameters["confidence"]["atom_catalogs"] = [
        [[[.2, 0.]], [[.1, .625], [.4, .5]], [[0., 1.]]] for _ in range(120)]
    fitted, report = registration.fit_records(lambda: closure_records(blocks, parameters, count, 0))
    fitted = validate_calibration(fitted)
    assert fitted["frame"]["enabled"] and fitted["region"]["enabled"]
    assert fitted["frame"]["shared_probability"] > 0.
    assert fitted["region"]["phase_probability"] > 0.
    assert len(fitted["fallback"]["confidence"]) == 120
    assert any(row["sparse"] for row in fitted["fallback"]["frame"])
    assert report["detectable_phase_candidates"] >= report["phase_matches"] >= 10
    expected = closure_metrics(list(closure_records(blocks, parameters, count, 800)))
    actual = closure_metrics(list(closure_records(blocks, fitted, count, 800)))
    differences = {key: float(np.max(np.abs(np.asarray(value)-expected[key]))) for key, value in actual.items()}
    print(f"closure_side={16*blocks} bursts={count} differences={json.dumps(differences, sort_keys=True)}")
    for key, tolerance in dict(local_rms=.07, bias=.09, lag=.15, failed_frames=.11, multiple_failures=.14,
                                failure_rms=.13, regions=max(1., expected["regions"]*.55), radius=1.,
                                phase=.28, atoms=.08, zero_lag=.19).items():
        assert differences[key] <= tolerance, (key, differences[key], expected[key], actual[key])


def test_fit_components_small_closed_loop():
    run_components_closure(14, 55)


@pytest.mark.slow
@pytest.mark.parametrize("blocks", (18, 34, 64))
def test_fit_components_geometry_closed_loop(blocks):
    run_components_closure(blocks, 36)


def test_equivalence_bootstrap_with_sources_and_paired_bursts():
    rows = [(f"source-{index//2}", ((.10, 1), (.11, 1)), 128, 6, index) for index in range(8)]
    passed = registration.equivalent_metric(rows, 0., .02)
    assert passed["status"] == "pass" and passed["sources"] == 4
    assert passed["interval90"] == pytest.approx([.01, .01])
    assert registration.equivalent_metric(rows, 0., .005)["status"] == "fail"
    assert registration.equivalent_metric(rows[:6], 0., .02)["status"] == "undetermined"
    spread = [(source, ((.1, 1), (.14 if case < 4 else .08, 1)), blocks, frames, case)
              for source, _, blocks, frames, case in rows]
    ambiguous = registration.equivalent_metric(spread, 0., .02)
    assert ambiguous["status"] == "undetermined" and ambiguous["additional_bursts"] > 0
    assert ambiguous["interval90"][0] < .02 < ambiguous["interval90"][1]
    beyond = registration.equivalent_metric(spread, 0., .005)
    assert beyond["status"] == "undetermined" and beyond["delta"] > .005
    assert beyond["additional_bursts"] > 1
    joint = registration.joint_equivalent_metrics(dict(lag2=(rows, 0, .02), lag8=(rows, 0, .02)))
    assert joint["status"] == "pass"
    assert joint["components"]["lag2"]["interval90"] == pytest.approx([.01, .01])
    assert registration.joint_equivalent_metrics(dict(lag2=(rows, 0, .02),
                                                       lag8=(rows, 0, .005)))["status"] == "fail"


def test_simultaneous_signed_intervals_distinguish_noise_from_failure():
    rng = np.random.default_rng(10)
    noisy = rng.normal(size=(25, 6))
    noisy -= noisy.mean(0)
    components = {}
    for index, values in enumerate(noisy.T):
        rows = [(f"scene-{case}", ((0., 1), (value, 1)), 128, 6, case)
                for case, value in enumerate(values)]
        components[str(index)] = (rows, 0., .03)
    ambiguous = registration.joint_equivalent_metrics(components)
    assert ambiguous["status"] == "undetermined"
    for row in ambiguous["components"].values():
        assert row["delta"] == pytest.approx(0., abs=1e-10)
        assert row["interval90"][0] < -.03 < .03 < row["interval90"][1]
    constant = [(f"scene-{case}", ((.3, 1), (.1, 1)), 128, 6, case) for case in range(8)]
    missing = registration.joint_equivalent_metrics(dict(strong=(constant, 0., .06), sparse=([], 0., .06)))
    assert missing["status"] == "fail"
    assert missing["components"]["strong"]["interval90"] == pytest.approx([-.2, -.2])
    assert missing["components"]["sparse"]["interval90"] is None


def test_framecheck_continuous_drift_fails_with_unchanged_atoms_and_sparse_conditions():
    flow, structure, features = v2_fixture(side=6)
    parameters = v2_parameters()
    confidence = parameters["confidence"]
    confidence.update(enabled=True, atom_catalogs=[[[[.25, 0]], [[.25, .5]], [[0, 1]]]]*120)
    core_shape = (1, 6, 1, 48, 48)
    support = torch.ones(core_shape, dtype=torch.bool)
    labels = support.expand(-1, -1, 3, -1, -1)
    evidence = dict(raw=torch.full((1, 7, 96, 96), .2), kinds=torch.zeros(1, 7, 96, 96, dtype=torch.uint8),
                    cfa=torch.tensor([[0, 1, 1, 2]]), flow=flow, noise_alpha=torch.zeros(1, 7, 4),
                    noise_beta=torch.full((1, 7, 4), .01), offset_target=torch.zeros(1, 7, 2, 48, 48),
                    confidence_target=torch.ones(1, 7, 3, 48, 48))
    left, right = [], []
    for bin_index, rows in ((1, left), (6, right)):
        confidence["cell_cdf"] = [[[.25] + [.25]*bin_index + [.5]*(8-bin_index) + [1.]]*3]*120
        for seed in range(8):
            reliability = sample_registration(flow, structure, features=features, parameters=parameters,
                                              seed=seed)["reliability"]
            stats = registration.framecheck_confidence(dict(evidence, reliability=reliability), support, labels)
            rows.append((reliability[:, 1:], stats))
    paired = []
    for case, ((front, a), (model, b)) in enumerate(zip(left, right)):
        assert torch.equal(front == 0, model == 0) and torch.equal(front == 1, model == 1)
        assert (model-front).mean().item() == pytest.approx(.15625)
        paired.append((f"scene-{case//2}", dict(framecheck=a), dict(framecheck=b), case))
    joint = registration.joint_equivalent_metrics(registration.framecheck_components(paired, 256))
    status = joint["components"]
    assert status["256/all/le_0.5"]["interval90"] == pytest.approx([-.25, -.25])
    assert status["256/continuous/le_0.5"]["interval90"] == pytest.approx([-1., -1.])
    assert status["256/label_ge_05/le_0.5"]["status"] == "fail"
    assert status["256/epe_gt_2/le_0.5"]["status"] == "undetermined"
    assert joint["status"] == "fail"


def test_framecheck_unit_atom_with_noninteger_bilinear_roundoff():
    from n7.pipeline import frame_inputs

    flow = torch.zeros(1, 7, 4, 4, 2)
    flow[:, 1:] = torch.tensor([.40142822265625, .98065185546875])
    perturbed = flow.clone()
    perturbed[:, 1:, :, :, 0] += 2**-14
    raw = torch.full((1, 7, 64, 64), .2)
    first = dict(raw=raw, kinds=torch.zeros_like(raw, dtype=torch.uint8), cfa=torch.tensor([[0, 1, 1, 2]]),
                 flow=flow, source_origin=(640, 928), full_size=(3024, 4032), reliability=torch.ones(1, 7, 32, 32),
                 noise_alpha=torch.zeros(1, 7, 4), noise_beta=torch.full((1, 7, 4), .01),
                 offset_target=torch.zeros(1, 7, 2, 32, 32), confidence_target=torch.ones(1, 7, 3, 32, 32),
                 confidence_valid=torch.ones(1, 7, 3, 32, 32, dtype=torch.bool))
    second = dict(first, flow=perturbed)
    core = np.zeros((32, 32), dtype=bool)
    core[6:-6, 6:-6] = True
    content, labels, _ = registration.common_replay_support([first, second], core, np.ones((7, 32, 32), bool))
    raw_channels = [frame_inputs(sample)["inputs"][0, 1:, 12][content[0, :, 0]] for sample in (first, second)]
    assert [int((channel < 1).sum()) for channel in raw_channels] == [2400, 0]
    assert (raw_channels[0]-raw_channels[1]).abs().max().item() == 2**-24

    def results(left, right):
        rows = [(f"scene-{case}", dict(framecheck=left), dict(framecheck=right), case) for case in range(12)]
        components = registration.framecheck_components(rows, 256)
        return registration.joint_equivalent_metrics({"lt_1": components["256/all/lt_1"]})

    left, right = (registration.framecheck_confidence(sample, content, labels) for sample in (first, second))
    assert results(left, right)["status"] == "pass"
    assert results(left, right)["components"]["lt_1"]["interval90"] == [0., 0.]
    lower = dict(second, reliability=torch.full_like(second["reliability"], .9999))
    kinds = second["kinds"].clone()
    kinds[:, 1:] = 3
    for sample in (lower, dict(second, kinds=kinds)):
        real_drift = registration.framecheck_confidence(sample, content, labels)
        drift = results(left, real_drift)
        assert drift["status"] == "fail"
        assert drift["components"]["lt_1"]["interval90"] == [1., 1.]


def test_framecheck_conditional_drift_is_visible_with_equal_marginals():
    side = 64
    grid = torch.arange(side).reshape(1, 1, 1, -1).expand(1, 7, side, side)
    low = grid < side//2
    evidence = dict(raw=torch.full((1, 7, 2*side, 2*side), .2),
                    kinds=torch.zeros(1, 7, 2*side, 2*side, dtype=torch.uint8),
                    cfa=torch.tensor([[0, 1, 1, 2]]), flow=torch.zeros(1, 7, side//8, side//8, 2),
                    noise_alpha=torch.zeros(1, 7, 4), noise_beta=torch.full((1, 7, 4), .01),
                    offset_target=low[:, :, None].float().expand(-1, -1, 2, -1, -1)*3.,
                    confidence_target=low[:, :, None].float().expand(-1, -1, 3, -1, -1))
    mask = torch.ones((1, 6, 1, side, side), dtype=torch.bool)
    labels = mask.expand(-1, -1, 3, -1, -1)
    left = registration.framecheck_confidence(dict(evidence, reliability=torch.where(low, .1875, .8125)), mask, labels)
    right = registration.framecheck_confidence(dict(evidence, reliability=torch.where(low, .8125, .1875)), mask, labels)
    rows = [(f"source-{case//2}", dict(framecheck=left), dict(framecheck=right), case) for case in range(8)]
    metrics = registration.joint_equivalent_metrics(registration.framecheck_components(rows, 512))["components"]
    assert metrics["512/all/le_0.5"]["status"] == "pass"
    assert metrics["512/epe_gt_2/le_0.5"]["interval90"] == pytest.approx([-1., -1.])
    assert metrics["512/label_lt_05/le_0.5"]["interval90"] == pytest.approx([1., 1.])


def test_ordinary_envelope_requires_support_and_handles_uncertain_point():
    constant = [(f"natural-{case//2}", .8) for case in range(8)]
    assert registration.ordinary_envelope(constant[:7], (.5, 1.))["status"] == "undetermined"
    assert registration.ordinary_envelope(constant, (.5, 1.))["status"] == "pass"
    assert registration.ordinary_envelope(constant, (0., .5))["status"] == "fail"
    noisy = [(f"natural-{case}", float(case % 2)) for case in range(12)]
    row = registration.ordinary_envelope(noisy, (.45, .55))
    assert row["simulated"] == pytest.approx(.5)
    assert row["interval90"][0] < .45 < .55 < row["interval90"][1]
    assert row["status"] == "undetermined"


@pytest.mark.parametrize("size", [288, 544])
def test_replay_geometry_keeps_sensor_edge_and_trims_nonphysical_ends(size):
    capture = dict(raw=torch.empty(size, size), source_origin=(0, 32), full_size=(2048, 2048),
                   metadata=dict(core_origin=(16, 16), core_size=size-32))
    qualified = registration.downstream_core(capture, (1024, 1024), (0, 32))
    assert qualified[8, 32] and not qualified[8, 31]
    assert not qualified[7].any()
    assert qualified.sum() == (size//2-16)*(size//2-40)
    edge = registration.reference_core((64, 64), (0, 32), (0, 32), (1024, 1024), (2048, 2048), step=16)
    assert edge[0, 4] and not edge[0, 3] and not edge[0, 60]


def test_b2_histogram_reconstructs_content_without_reclassifying_window_zero():
    flow = np.zeros((7, 4, 4, 2), np.float32)
    flow[1:, ..., 0] = -4
    origin, full_size = (32, 0), (128, 128)
    window, physical = registration.boundary_masks(flow, origin, full_size)
    assert not window[1, 0, 0] and not physical[1, 0, 0]
    reliability = np.where(window, .1875, 0.).astype(np.float32)
    arrays = dict(truth=flow, in_window_hist=registration.confidence_record(reliability, window)["hist"],
                  window_bounds=np.packbits(window, axis=-1), physical_bounds=np.packbits(physical, axis=-1),
                  zero_map=np.packbits(reliability == 0, axis=-1), one_map=np.packbits(reliability == 1, axis=-1))
    stored, losses = registration.content_confidence(arrays)
    direct, _ = registration.content_confidence(arrays, reliability=reliability, flow=flow,
                                               origin=origin, full_size=full_size)
    assert not stored[..., 0].any()
    np.testing.assert_array_equal(stored, direct)
    opposite = flow.copy()
    opposite[1:, ..., 0] = 6.
    modeled, model_losses = registration.content_confidence(
        arrays, reliability=np.full_like(reliability, .8125), flow=opposite, origin=origin, full_size=full_size)
    assert losses["censored_blocks"] == 0
    assert model_losses["censored_blocks"] > 0
    assert modeled[1, 1, -1].sum() == 0 and stored[1, 1, -1].sum() == 64


def test_b2_ambiguous_histogram_recovers_only_from_the_bound_frontend_result(tmp_path):
    reliability = np.full((7, 8, 8), .1875, np.float32)
    reliability[0] = 1.
    reliability[1:, 0, 0] = .8125
    physical = np.ones_like(reliability, dtype=bool)
    physical[1:, 0, 0] = False
    truth = np.zeros((7, 1, 1, 2), np.float32)
    arrays = dict(truth=truth,
                  in_window_hist=registration.confidence_record(reliability, np.ones_like(physical))["hist"],
                  window_bounds=np.full((7, 8, 1), 255, np.uint8),
                  physical_bounds=np.packbits(physical, axis=-1),
                  zero_map=np.packbits(reliability == 0, axis=-1), one_map=np.packbits(reliability == 1, axis=-1))
    identity = dict(case=123, plan_sha256="a"*64, frontend_build="b"*64)
    record_path = tmp_path/"123.npz"
    registration.save_record(record_path, dict(identity, source_origin=(0, 0), full_size=(16, 16), native_size=16,
                             frontend_sha256=dict(reliability=registration.array_sha(reliability))), arrays)
    results = tmp_path/"results"
    results.mkdir()
    result_path = results/record_path.name
    header = dict(identity, schema=registration.PACKAGE_SCHEMA, kind="result", probe=False)
    payload = dict(flow=truth, reliability=reliability)
    registration.save_record(result_path, header, payload)
    _, lost, _ = registration.read_record(record_path)
    assert lost["content_support"]["unavailable_histogram_blocks"] == 6
    assert not lost["content_hist"][1:].any()
    _, recovered, _ = registration.read_record(record_path, results=results)
    assert recovered["content_support"]["recovered_histogram_blocks"] == 6
    assert (recovered["content_hist"][1:, 0, 0, 2] == 63).all()
    uint32 = reliability.view(np.uint32)
    assert registration.array_sha(uint32) == registration.array_sha(reliability)
    for corrupt in (dict(payload, reliability=uint32), dict(payload, flow=truth[:, 0]), dict(reliability=reliability)):
        rewrite_package(result_path, header, corrupt)
        with pytest.raises(ValueError, match="Invalid frontend output geometry|Unexpected frontend output fields"):
            registration.read_record(record_path, results=results)
    changed = reliability.copy()
    changed[1:] *= .5
    rewrite_package(result_path, header, dict(payload, reliability=changed))
    with pytest.raises(ValueError, match="differs from B2 record"):
        registration.read_record(record_path, results=results)


def test_sparse_confidence_state_and_continuous_use_supported_donors():
    from collections import defaultdict

    shape = (registration.CONFIDENCE_CLASSES, registration.STATES)
    states = np.zeros(shape)
    hist = np.zeros((*shape, registration.CONFIDENCE_BINS+2))
    bursts = np.zeros(shape, dtype=int)
    continuous = np.zeros(shape, dtype=int)
    atoms = defaultdict(list, {6: [[0., 0.]], 7: [[.25, .5]], 10: [[0., .625]], 11: [[0., 1.]]})
    states[2] = (1, 40, 0)
    states[3] = (0, 50, 1)
    bursts[2] = (1, 4, 0)
    bursts[3] = (0, 4, 1)
    continuous[2, 1], continuous[3, 1] = 1, 50
    hist[2, 1, 2], hist[3, 1, 7] = 8, 1600
    tables, _, report = registration.confidence_tables(
        states, hist, atoms, bursts, continuous, np.minimum(bursts, continuous),
        lambda rows, default, maximum: rows[:maximum] or default)
    assert tables["state_cdf"][2] == [0., 1., 1.]
    assert tables["state_cdf"][3] == [0., 1., 1.]
    assert tables["atom_target"][2][1] == 2
    assert tables["continuous_target"][2][1] == 3
    assert next(row for row in report if row["condition"] == 2 and row["state"] == 1
                and row["kind"] == "continuous")["target"] == 3
    flow, structure, features = v2_fixture(side=4)
    params = v2_parameters()
    params["confidence"] = tables
    confidence = sample_registration(flow, structure, features=features, parameters=params, seed=1)["reliability"][:, 1:]
    assert set(confidence.unique().tolist()) == {0., .8125, 1.}


def test_large_confidence_table_with_empty_last_bin_validates():
    from collections import defaultdict

    values = [882292, 1866735, 1136811, 2259612, 8827833, 4851773, 2104061, 5555962, 6217833, 0]
    frames = 526_608
    assert sum(values) == 64*frames
    shape = (registration.CONFIDENCE_CLASSES, registration.STATES)
    states = np.zeros(shape)
    cells = np.zeros((*shape, registration.CONFIDENCE_BINS+2))
    bursts = np.zeros(shape, dtype=int)
    states[0, 0], cells[0, 0], bursts[0, 0] = frames, values, 160
    confidence, fallback, _ = registration.confidence_tables(
        states, cells, defaultdict(list), bursts, states.astype(int), bursts,
        lambda rows, default, maximum: rows[:maximum] or default)
    parameters = validate_calibration(dict(v2_parameters(), confidence=confidence, fallback=dict(confidence=fallback)))
    curve = parameters["confidence"]["cell_cdf"][0][0]
    assert curve[-1] == 1.
    assert curve[-2] == pytest.approx(1., abs=1e-15)
    assert all(0. <= left <= right <= 1. for left, right in zip(curve, curve[1:]))


def test_primary_lag_removes_frame_bias_and_excludes_frame_failures():
    pytest.importorskip("scipy")
    side = 12
    truth = np.zeros((7, side, side, 2), dtype=np.float32)
    flow = truth.copy()
    checker = (np.indices((side, side)).sum(0) % 2)*.5-.25
    flow[1:6, ..., 0] = checker + np.arange(5)[:, None, None]*.25
    flow[6, ..., 0] = 8.
    mask = np.zeros((side, side), dtype=bool)
    arrays = dict(truth=truth, physical_edge=mask, window_edge=mask)
    failed, lags = registration.comparison_lags(arrays, flow, np.ones_like(mask, dtype=float))
    assert failed.tolist() == [False]*5 + [True]
    assert lags[1] == pytest.approx(-1.)
    assert lags[2] == lags[8] == pytest.approx(1.)
    assert lags[16] is None


def test_compare_statistics_known_answers():
    pytest.importorskip("scipy")
    metrics = registration.BlockMetrics()
    metrics.update(np.array([0., 2., 3., 4.]), np.array([0., 2., 3., 4.]), np.zeros(4),
                   np.array([[64, 0], [0, 64], [32, 32], [0, 64]]))
    values = metrics.values()
    assert values["normal_sd"] == pytest.approx(np.sqrt(2.1875))
    assert values["tangent_sd"] == 0
    assert [values[key] for key in ("p50", "p95", "p99")] == pytest.approx([2.5, 3.85, 3.97])
    assert [values[key] for key in ("confidence_zero", "confidence_one", "joint_one_epe_gt2")] == [.375, .625, .375]
    error = np.zeros((2, 6, 6, 2))
    error[0, ..., 0] = 3.
    error[1, :2, :3, 0] = 3.
    error[1, 5, 5, 1] = 4.
    keep = np.ones((6, 6), dtype=bool)
    failed, areas = registration.failure_areas(error, keep)
    assert failed.tolist() == [True, False]
    assert areas == [6, 1]
    space = registration.SpatialMetrics()
    space.update(error, keep)
    row = space.values()
    assert row["frame_failure"] == .5
    assert row["region_area"] == pytest.approx(7/36)
    assert row["region_median"] == 3.5
    assert not registration.agreement(.2, .3, relative=.2, absolute=.01)["passed"]


def test_record_roundtrip_and_resume(tmp_path):
    cases = list(registration.schedule("fit", repeats=1))[:3]
    touched = []

    def acquire(case):
        touched.append(case["case"])
        data = dict(truth=np.array([1., 2.], dtype=np.float32))
        tree = dict(raw=torch.arange(4).reshape(2, 2), source_origin=(32, 64), local=None)
        return dict(case, seed=case["case"], capture=registration.pack_tree(tree, data)), data

    assert registration.run_shards(tmp_path, cases, acquire, limit=1) == 1
    assert registration.run_shards(tmp_path, cases, acquire, limit=2) == 2
    assert registration.run_shards(tmp_path, cases, acquire) == 0
    assert touched == [case["case"] for case in cases]
    metadata, arrays, capture = registration.read_record(tmp_path/f"{touched[0]}.npz")
    assert metadata["seed"] == touched[0]
    assert arrays["truth"].dtype == np.float32
    assert arrays["truth"].tolist() == [1., 2.]
    assert capture["source_origin"] == (32, 64) and capture["local"] is None
    assert torch.equal(capture["raw"], torch.tensor([[0, 1], [2, 3]]))


def test_schedule_seed_and_stratum_coverage():
    fit = list(registration.schedule("fit"))
    compare = list(registration.schedule("compare"))
    valid = list(registration.schedule("valid", repeats=2))
    assert [len(group) for group in (fit, compare, valid)] == [400, 528, 100]
    assert max(case["case"]+1023 for case in fit) < min(case["case"] for case in compare)
    assert max(case["case"]+1023 for case in compare) < min(case["case"] for case in valid)
    assert sum(case["downstream"] for case in compare) == 100
    assert sum(case["motion"] == "ordinary" and case["light"] == "night" for case in compare) == 64


def test_default_plan_is_explicit_deterministic_and_balanced(tmp_path):
    catalog = registration.trusted_div2k(registration.TRUSTED_DIV2K)
    groups = registration.source_groups(catalog)
    paths = {split: [Path(row["path"]) for row in rows] for split, rows in groups.items()}
    plan = registration.build_plan(paths, catalog)
    assert plan == registration.build_plan(paths, catalog)
    cases = plan["cases"]
    registration.validate_plan(cases, groups)
    assert len(cases) == 928
    assert len({case["seed"] for case in cases}) == 928
    assert sum(case["edge"] is not None for case in cases) == 200
    assert sum("large_crop_origin" in case for case in cases) == 100
    assert registration.pending_bytes(cases) == 20_336_000_000
    planned = plan["acceptance"]["planned_bursts"]
    for light in registration.LIGHTS:
        assert [planned[f"physical_edge/{light}/{risk}"] for risk in ("small", "wide_rigid", "nonrigid")] == [18, 24, 8]
        assert planned[f"ordinary/{light}"] == 64
        assert all(planned[f"interior/{light}/{motion}"] == (16 if motion.startswith("nonrigid") else 24)
                   for motion in registration.MOTIONS)
    supplement = registration.supplement_plan({"physical_edge/day/nonrigid": 3}, 0, groups)
    assert {case["edge"] for case in supplement["cases"]} == {"top", "left", "right"}
    assert all(case["seed"] >= registration.SUPPLEMENT_START and case["split"] == "compare"
               and "physical_edge/day/nonrigid" in registration.planned_bins(case) for case in supplement["cases"])
    with pytest.raises(ValueError, match="1100 burst budget"):
        registration.supplement_plan({"physical_edge/day/nonrigid": 173}, 0, groups)
    registration.write_json(tmp_path/"plan.json", plan)
    supplement_path = tmp_path/"request.json"
    registration.write_json(supplement_path, {"round": "edge-1", "counts": {"physical_edge/day/nonrigid": 3}})
    args = SimpleNamespace(catalog=registration.TRUSTED_DIV2K, device="cpu", pilot=False, supplement=supplement_path)
    manifest, combined, digests = registration.prepare_plan(args, tmp_path)
    assert len(combined) == 931 and len(digests) == 2
    assert len({row["seed"] for row in combined}) == 931
    assert registration.prepare_plan(args, tmp_path)[2] == digests
    registration.write_json(tmp_path/"plan.json", dict(plan, cases=cases[:-1]))
    with pytest.raises(ValueError, match="code-generated formal base plan"):
        registration.check_formal_plan(tmp_path, manifest)
    for split in ("fit", "compare"):
        strata = {}
        for case in cases:
            if case["split"] == split and case["motion"] != "ordinary":
                key = tuple(case[key] for key in ("recipe", "light", "motion", "family"))
                strata.setdefault(key, []).append(case)
        assert len(strata) == 100
        assert all({(case["occlusion"], case["foreground"]) for case in rows} ==
                   {(False, False), (False, True), (True, False), (True, True)} for rows in strata.values())
        assert all(sum(case["edge"] is not None for case in rows) == 1 for rows in strata.values())
    pilot = registration.pilot_cases(cases)
    assert len(pilot) == 36 and any(case["downstream"] for case in pilot)
    assert {case["light"] for case in pilot if case["motion"] == "ordinary"} == {"night", "day"}
    assert {case["edge"] for case in pilot} == {None, "top", "left", "right"}
    assert {case["family"] for case in pilot} == {"flat", "natural", "analytic"}
    assert max(row["id"] for row in groups["valid"]) == 850


def test_cross_partition_content_hash_is_rejected():
    with pytest.raises(ValueError, match="overlaps fit and valid"):
        registration.check_source_sets({"fit": [{"sha256": "a"*64}], "compare": [{"sha256": "b"*64}],
                                        "valid": [{"sha256": "a"*64}]})


def test_source_decodes_only_the_trusted_bytes(tmp_path):
    from PIL import Image

    path = tmp_path/"0001.png"
    Image.new("RGB", (8, 8), (40, 90, 160)).save(path)
    digest = registration.sha(path)
    source, _ = registration.source_image(path, 8, "cpu", digest)
    assert source[0, :, 0, 0].tolist() == [40, 90, 160]
    Image.new("RGB", (8, 8), (30, 90, 160)).save(path)
    with pytest.raises(ValueError, match="trusted SHA-256"):
        registration.source_image(path, 8, "cpu", digest)


@pytest.mark.parametrize("side", [13, 31, 47, 59, 90])
def test_portable_div2k_crop_matches_previous_rgb8_bicubic(tmp_path, side):
    from PIL import Image

    rgb = np.random.default_rng(8).integers(0, 256, (37, 47, 3), dtype=np.uint8)
    image = Image.fromarray(rgb)
    path = tmp_path/"0801.png"
    image.save(path)
    actual, meta = registration.source_image(path, side, "cpu", registration.sha(path))
    size = min(side, 37)
    left, top = (47-size)//2, (37-size)//2
    expected = image.crop((left, top, left+size, top+size)).resize((side, side), Image.Resampling.BICUBIC)
    np.testing.assert_array_equal(actual[0].permute(1, 2, 0), np.asarray(expected))
    assert meta["source_crop"] == (top, left, size)


@pytest.mark.parametrize("failure", ("flip", "truncate", "hash"))
def test_committed_shard_damage_fails_resume(tmp_path, failure):
    case = next(registration.schedule("fit"))
    def acquire(row):
        return row, {"payload": np.arange(32)}

    registration.run_shards(tmp_path, [case], acquire)
    path = tmp_path/f"{case['case']}.npz"
    if failure == "hash":
        registration.write_json(path.with_suffix(".sha256"), dict(sha256="b"*64, bytes=path.stat().st_size))
    else:
        payload = bytearray(path.read_bytes())
        if failure == "flip":
            payload[len(payload)//2] ^= 1
        else:
            del payload[-31:]
        path.write_bytes(payload)
    with pytest.raises(ValueError, match="size or SHA-256"):
        registration.run_shards(tmp_path, [case], lambda _: pytest.fail("Committed damage must be reported"))


def test_interrupted_shard_resumes_and_preflight_rejects_low_space(tmp_path, monkeypatch, capsys):
    case = next(registration.schedule("fit"))
    stem = str(case["case"])
    (tmp_path/(stem+".partial")).write_bytes(b"partial")
    (tmp_path/(stem+".sha256")).write_text("{}")
    registration.run_shards(tmp_path, [case], lambda row: (row, {"value": np.ones(1)}))
    assert "Removed interrupted writes" in capsys.readouterr().out
    assert not (tmp_path/(stem+".partial")).exists()
    registration.check_shard(tmp_path/(stem+".npz"))
    monkeypatch.setattr(registration.shutil, "disk_usage", lambda path: SimpleNamespace(free=8))
    with pytest.raises(OSError, match="Insufficient space"):
        registration.preflight_space(tmp_path, tmp_path, 1000)


def test_physical_and_window_bounds_dx4_and_edge_distances():
    flow = torch.zeros(7, 4, 4, 2)
    flow[1:, ..., 0] = 4
    window, physical = registration.boundary_masks(flow, (32, 32), (128, 128))
    assert (~window).sum() == 768 and (~physical).sum() == 0
    _, physical_edge = registration.boundary_masks(flow, (32, 64), (128, 128))
    assert np.array_equal(window, physical_edge)
    distance = registration.edge_distances((4, 4), (32, 64), (128, 128))
    assert distance[0, 0].tolist() == [32, 80, 64, 48]
    assert distance[-1, -1].tolist() == [80, 32, 112, 0]


def test_boundary_probe_reports_shared_geometry():
    big = dict(flow=np.zeros((7, 8, 8, 2), np.float32), reliability=np.ones((7, 64, 64), np.float32))
    small = dict(flow=np.zeros((7, 6, 6, 2), np.float32), reliability=np.ones((7, 48, 48), np.float32))
    small["flow"][1:, 0, :, 0] = 2.
    small["reliability"][1:, :8] = .25
    rows = registration.boundary_probe(big, small, big["flow"])["bands"]
    assert rows[0]["lo"] == 0 and rows[0]["blocks"] == 6*20
    assert rows[0]["flow_p50"] == 0 and rows[0]["flow_p95"] == 2.
    assert rows[0]["confidence_gt_005"] == .3
    assert all(row["flow_p95"] == row["confidence_gt_005"] == 0 for row in rows[1:])


def boundary_fixture():
    truth = np.zeros((7, 8, 8, 2), np.float32)
    truth[1:, ..., 0] = 4.
    big = dict(flow=truth.copy(), reliability=np.ones((7, 64, 64), np.float32))
    small = dict(flow=truth[:, 1:-1, 1:-1].copy(), reliability=np.ones((7, 48, 48), np.float32))
    return big, small, truth


def boundary_burst(case, probe, *, family="natural", motion="spread", light="day"):
    return dict(case=case, family=family, motion=motion, light=light, **probe)


def test_boundary_summary_identical_bursts_clear_zero_inset():
    probe = registration.boundary_probe(*boundary_fixture())
    assert probe["failed_frames_large"] == probe["failed_frames_small"] == 0
    assert probe["frames"][0]["median_large_xy"] == [4., 0.]
    assert probe["frames"][0]["median_delta_small_minus_large_xy"] == [0., 0.]
    bursts = [boundary_burst(1, probe), boundary_burst(2, probe, light="night")]
    report = registration.boundary_summary(bursts, 2)
    assert report["suggested_inset"] == report["suggested_inset_100pct"] == 0
    assert report["bands"][0]["passing_at_or_beyond"] == 2
    assert report["bands"][0]["flow_p95"] == dict(median=0., p90=0., max=0.)
    incomplete = registration.boundary_summary(bursts, 3)
    assert incomplete["status"] == "incomplete"
    assert incomplete["suggested_inset"] is incomplete["suggested_inset_100pct"] is None


def test_boundary_summary_excludes_global_changes_with_or_without_frame_failure():
    stable = registration.boundary_probe(*boundary_fixture())
    big, small, truth = boundary_fixture()
    big["flow"][1, ..., 0] += 1.75
    small["flow"][1, ..., 0] += 2.25
    small["flow"][2, ..., 1] += 1.5
    big["flow"][3, ..., 0] += 10.
    small["flow"][3, ..., 0] += 20.
    probe = registration.boundary_probe(big, small, truth)
    assert probe["failed_frames_large"] == 1 and probe["failed_frames_small"] == 2
    assert probe["failure_disagrees_frames"] == [1]
    assert probe["frames"][0]["median_shift_px"] == .5
    assert probe["frames"][1]["median_shift_px"] == 1.5
    assert not probe["frames"][1]["failed_large"] and not probe["frames"][1]["failed_small"]
    assert probe["frames"][2]["failed_large"] and probe["frames"][2]["failed_small"]
    big, small, truth = boundary_fixture()
    small["flow"][2, ..., 1] += 1.5
    stable_status = registration.boundary_probe(big, small, truth)
    assert stable_status["failure_disagrees_frames"] == [] and stable_status["size_sensitive"]
    bursts = [boundary_burst(1, stable), boundary_burst(2, probe, family="analytic", motion="jump7"),
              boundary_burst(3, stable_status, family="analytic", motion="jump7")]
    report = registration.boundary_summary(bursts, 3)
    assert report["eligible_bursts"] == 1 and report["size_sensitive_cases"] == [2, 3]
    assert report["strata"][0] == dict(family="analytic", motion="jump7", bursts=2, size_sensitive=2, eligible=0)
    assert report["suggested_inset"] == report["suggested_inset_100pct"] == 0
    excluded = registration.boundary_summary(bursts[1:], 2)
    assert excluded["status"] == "no_eligible_bursts" and excluded["suggested_inset"] is None


def test_boundary_summary_requires_the_same_bursts_to_clear_deeper_bands():
    big, small, truth = boundary_fixture()
    small["flow"][1:, 0, :, 0] += .25
    small["reliability"][1:, :8] = .75
    shallow = registration.boundary_probe(big, small, truth)
    assert not shallow["size_sensitive"] and not shallow["bands"][0]["passed"]
    small["flow"][1:, 1, 1:-1, 0] += .25
    deeper = registration.boundary_probe(big, small, truth)
    bursts = [boundary_burst(case, shallow) for case in range(9)]+[boundary_burst(9, deeper, family="analytic")]
    report = registration.boundary_summary(bursts, 10)
    assert report["bands"][1]["passing_at_or_beyond"] == 9
    assert report["bands"][1]["flow_p95"]["max"] == .25
    assert report["suggested_inset"] == 16 and report["suggested_inset_100pct"] == 32
    small["reliability"][1:, 16:32, 16:32] = .75
    persistent = boundary_burst(9, registration.boundary_probe(big, small, truth), family="analytic")
    report = registration.boundary_summary(bursts[:-1]+[persistent], 10)
    assert report["suggested_inset"] == 16 and report["suggested_inset_100pct"] is None
    assert report["deepest_band_failures"][0]["family"] == "analytic"
    assert report["deepest_band_failures"][0]["failed_limits"] == ["confidence_gt_005"]
    obstructed = registration.boundary_summary(bursts[:-2]+[persistent, dict(persistent, case=8)], 10)
    assert obstructed["status"] == "no_90pct_inset"
    assert obstructed["suggested_inset"] is None


def test_pack_includes_only_receipted_shards_and_aggregate_summary(tmp_path):
    records = tmp_path/"records"
    rows = []
    for split in ("fit", "compare"):
        row = next(case for case in registration.schedule(split) if case["family"] == "analytic")
        rows.append(dict(row, seed=row["case"], source=None, source_origin=[64, 64], full_size=[3024, 4032],
                         crop_origin=[96, 96], occlusion=False, foreground=False, native_size=1024, edge=None))
        (records/split).mkdir(parents=True)
    plan = records/"plan.json"
    registration.write_json(plan, dict(schema=registration.PLAN_SCHEMA, cases=rows))
    plan_sha = registration.sha(plan)
    manifest = dict(schema=registration.RECORD_SCHEMA, intervals=registration.INTERVALS, sources={},
                    plans=["plan.json"], base_plan_sha256=plan_sha, pilot=False, device="cpu", torch="unit",
                    build="7"*64)
    registration.write_json(records/"manifest.json", manifest)
    for row in rows:
        registration.save_record(records/row["split"]/f"{row['case']}.npz",
                                 dict(row, plan_sha256=plan_sha, generation_device="cpu", torch="unit",
                                      frontend_build="7"*64, record_schema=registration.RECORD_SCHEMA),
                                 {"fixture": np.arange(8)})
    registration.complete_receipt(records, rows, {"plan.json": plan_sha})
    with pytest.raises(ValueError, match="complete trusted DIV2K"):
        registration.record_paths(records, "fit")
    receipt_path = records/"complete.json"
    receipt = json.loads(receipt_path.read_text())
    for complete in (None, 1, "true"):
        registration.write_json(receipt_path, dict(receipt, complete=complete))
        with pytest.raises(ValueError, match="incomplete"):
            registration.verified_receipt(records, manifest)
    registration.write_json(receipt_path, receipt)
    (records/"unrelated-raw.f32").write_bytes(b"private")
    names = ("night", "scene-1", "scene-2", "scene-3")
    summary = tmp_path/"summary.json"
    registration.write_json(summary, dict(schema="n7-registration-real-v2", scenes={
        name: dict.fromkeys(registration.REGISTRATION_KEYS, .5) for name in names}, intervals={
        light: {key: [.25, .75] for key in registration.REGISTRATION_KEYS} for light in registration.LIGHTS}, evidence={
        name: dict.fromkeys(("flow.f32", "metadata.json", "reliability.f32"), "a"*64) for name in names}))
    output = tmp_path/"payload.tar"
    registration.pack_command(SimpleNamespace(records=records, real_summary=summary, output=output))
    with tarfile.open(output) as archive:
        expected = {"records/manifest.json", "records/plan.json", "records/complete.json", "real-summary.json"}
        expected.update(f"records/{row['split']}/{row['case']}.{suffix}" for row in rows for suffix in ("npz", "sha256"))
        assert set(archive.getnames()) == expected


@pytest.mark.parametrize("invalid", ("schema", "weights", "cdf", "radius", "probability", "nonfinite"))
def test_calibration_rejects_invalid_tables(tmp_path, invalid):
    parameters = v2_parameters()
    if invalid == "schema":
        parameters["schema"] = "future-schema"
    elif invalid == "weights":
        parameters["spatial"]["weights"][0] = .5
    elif invalid == "cdf":
        parameters["confidence"]["state_cdf"][0] = [.5, .1, 1.]
    elif invalid == "radius":
        parameters["region"]["regions"][0][0] = 0
    elif invalid == "probability":
        parameters["frame"]["probability"][0] = 1.1
    else:
        parameters["bias"]["shared_sd"][0] = float("nan")
    path = tmp_path/"invalid.json"
    path.write_text(json.dumps(parameters))
    with pytest.raises(ValueError, match="registration calibration"):
        load_calibration(path)


def test_sampler_version_rejected_by_reader_and_training_provider(tmp_path):
    path = tmp_path/"registration.json"
    parameters = dict(v2_parameters(), sampler_version="obsolete")
    registration.write_json(path, parameters)
    with pytest.raises(ValueError, match="sampler version"):
        load_calibration(path)
    flow, structure, features = v2_fixture()
    with pytest.raises(ValueError, match="sampler version"):
        sample_registration(flow, structure, features=features, seed=1, parameters=parameters)


@pytest.mark.parametrize(("status", "diagnostic", "published"), [
    ("pass", False, True), ("fail", False, False), ("undetermined", False, False), ("pass", True, False),
])
def test_comparison_publication_contract(tmp_path, status, diagnostic, published):
    parameters = dict(v2_parameters(), partial=False, fit_receipt_sha256="b"*64)
    identities = dict(input_calibration_sha256="a"*64, completion_receipt_sha256="b"*64,
                      real_summary_sha256="c"*64, frontend_build="d"*64)
    gate = dict(status=status, passed=status == "pass")
    assert registration.publish_comparison(tmp_path, parameters, identities, {"gate": gate}, [gate],
                                           diagnostic=diagnostic) is published
    report = tmp_path/"comparison.json"
    data = json.loads(report.read_text())
    assert data["acceptance_status"] == status and data["passed"] is published
    path = tmp_path/"registration-accepted.json"
    assert path.exists() is published
    if published:
        accepted = registration.accepted_parameters(path, registration.sha(path))
        assert accepted["acceptance"]["report_sha256"] == registration.sha(report)
        assert accepted["frontend_build"] == identities["frontend_build"]
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            registration.accepted_parameters(path, "0"*64)
        with pytest.raises(ValueError, match="current acquisition"):
            registration.validate_accepted_calibration(accepted, acquisition_calibration={"camera.json": "f"*64})
        accepted["acceptance"]["criteria"] = "n7-registration-criteria-b2"
        with pytest.raises(ValueError, match="formally accepted"):
            registration.validate_accepted_calibration(accepted)


def test_production_comparison_serializes_periodic_counts_and_joint_results(tmp_path, capsys):
    pytest.importorskip("scipy")
    frontend, model = registration.SpatialMetrics(), registration.SpatialMetrics()
    error = np.zeros((6, 8, 8, 2), dtype=np.float32)
    error[:, 2:4, 2:4, 0] = 4.
    period = np.zeros((8, 8, 2), dtype=np.float32)
    period[..., 0] = 4.
    for _ in range(2):
        for stats in (frontend, model):
            stats.update(error, np.ones((8, 8), dtype=bool), np.ones((8, 8), dtype=np.float32), period)
    spatial = registration.spatial_agreement(frontend, model)

    block_support = np.ones((6, 56, 56), dtype=bool)
    blocks = block_support.sum()
    frames = block_support.any(axis=(1, 2)).sum()

    def rows(value, count):
        return [(f"source-{case//2}", ((.5, 1), (value, 1)), blocks, frames, case) for case in range(count)]

    passing = {"256/physical_mse": (rows(.5, 100), 0., .06)}
    components = {**passing, "256/offset_valid": (rows(.75, 8), 0., .06),
                  "256/confidence_target_mean": (rows(.5, 4), 0., .06)}
    joint = registration.joint_equivalent_metrics(components)
    primary = {"default/day": {"downstream_both_geometries": joint}}
    supplement = registration.replay_supplement(primary, {("default/day", 256): [None]*100})
    parameters = dict(v2_parameters(), partial=False, fit_receipt_sha256="b"*64)
    identities = dict(frontend_build="d"*64)
    output = dict(records=100, spatial={"day/rotation": spatial}, primary=primary, downstream_supplement=supplement)
    failed = tmp_path/"failed"
    assert not registration.publish_comparison(failed, parameters, identities, output, [joint], diagnostic=False)
    parsed = json.loads((failed/"comparison.json").read_bytes())
    phase_matches = parsed["spatial"]["day/rotation"]["frontend"]["phase_matches"]
    assert type(phase_matches) is int and phase_matches == 12
    replay = parsed["primary"]["default/day"]["downstream_both_geometries"]
    assert replay["status"] == "fail" and replay["passed"] is False
    passed = replay["components"]["256/physical_mse"]
    assert passed["status"] == "pass" and passed["passed"] is True
    assert type(passed["blocks"]) is int and passed["blocks"] == 1_881_600
    assert type(passed["frames"]) is int and passed["frames"] == 600
    assert replay["components"]["256/offset_valid"]["interval90"] == [.25, .25]
    assert replay["components"]["256/confidence_target_mean"]["status"] == "undetermined"
    group = parsed["downstream_supplement"]["default/day/288"]["conditions"]["confidence_target_mean"]
    assert type(group["observed_min_side_blocks"]) is int and group["observed_min_side_blocks"] == 75_264
    assert group["additional_bursts"] == 4
    assert not (failed/"registration-accepted.json").exists()
    assert "100 bursts evaluated, status=fail, gates pass=0 fail=1 undetermined=0" in capsys.readouterr().out

    accepted_dir = tmp_path/"accepted"
    accepted_gate = registration.joint_equivalent_metrics(passing)
    accepted_output = dict(records=100, spatial=output["spatial"],
                           primary={"default/day": {"downstream_both_geometries": accepted_gate}})
    assert registration.publish_comparison(
        accepted_dir, parameters, identities, accepted_output, [accepted_gate], diagnostic=False)
    path = accepted_dir/"registration-accepted.json"
    accepted = registration.accepted_parameters(path, registration.sha(path))
    assert accepted["acceptance"]["report_sha256"] == registration.sha(accepted_dir/"comparison.json")
    assert accepted["acceptance"]["criteria"] == "n7-registration-criteria-b4"


@pytest.mark.parametrize("value", [np.float32(np.nan), np.float32(np.inf), float("-inf")])
def test_nonfinite_comparison_fails_after_printing_summary(tmp_path, capsys, value):
    parameters = dict(v2_parameters(), partial=False, fit_receipt_sha256="b"*64)
    with pytest.raises(ValueError, match="Out of range float values"):
        registration.publish_comparison(tmp_path, parameters, {"frontend_build": "d"*64},
                                        {"records": 528, "metric": {"value": value}},
                                        [{"passed": True}], diagnostic=False)
    assert "528 bursts evaluated, status=pass, gates pass=1 fail=0 undetermined=0" in capsys.readouterr().out
    assert not (tmp_path/"comparison.json").exists()
    assert not (tmp_path/"registration-accepted.json").exists()


def test_json_numeric_scalar_types_and_native_bytes():
    value = {"nested": [np.int64(-3), np.uint64(2**63+1), np.float32(.125), np.bool_(False)]}
    native = b'{\n  "nested": [\n    -3,\n    9223372036854775809,\n    0.125,\n    false\n  ]\n}\n'
    assert registration.json_bytes(value) == native
    assert registration.json_bytes(json.loads(native)) == native
    for invalid in (object(), np.array([1]), np.complex64(1), np.timedelta64(1, "D")):
        with pytest.raises(TypeError, match="not JSON serializable"):
            registration.json_bytes({"unsupported": invalid})


@pytest.mark.parametrize("partial", [0, None, True])
def test_publication_rejects_nonformal_calibration_even_if_gates_pass(tmp_path, partial):
    parameters = dict(v2_parameters(), partial=partial, fit_receipt_sha256="b"*64)
    identities = dict(frontend_build="d"*64)
    with pytest.raises(ValueError, match="formally accepted"):
        registration.publish_comparison(tmp_path, parameters, identities, {}, [{"passed": True}], diagnostic=False)
    assert not (tmp_path/"registration-accepted.json").exists()
    assert not (tmp_path/"comparison.json").exists()


def test_valset_rejects_unaccepted_calibration_before_acquisition(tmp_path):
    path = tmp_path/"registration.json"
    registration.write_json(path, dict(v2_parameters(), partial=False))
    with pytest.raises(ValueError, match="formally accepted"):
        registration.extract_valset_command(SimpleNamespace(parameters=path, parameters_sha256=registration.sha(path)))


@pytest.fixture
def registration_exchange(tmp_path, monkeypatch):
    monkeypatch.setattr(registration, "SIZE", 96)
    monkeypatch.setattr(registration, "PROBE_SIZE", 64)
    monkeypatch.setattr(registration, "CORE", 32)
    monkeypatch.setattr(registration, "LARGE_CORE", 64)
    monkeypatch.setattr(registration, "check_formal_plan", lambda directory, manifest: None)
    rows = []
    for split in ("fit", "compare"):
        row = next(case for case in registration.schedule(split) if case["family"] == "analytic")
        rows.append(dict(row, seed=row["case"], source=None, source_origin=[32, 32], full_size=[192, 192],
                         crop_origin=[64, 64], occlusion=False, foreground=False, native_size=96,
                         edge=None, downstream=split == "compare"))
    rows[-1]["large_crop_origin"] = [32, 32]
    args = SimpleNamespace(**{key: tmp_path/key for key in
                           ("captures", "spool", "results", "work", "records", "sources", "build", "catalog")},
                           limit=None, plan_only=False, plan=None, pilot=False, split="both", device="cpu",
                           boundary_probe=True, consume=False)
    args.input = args.spool
    for name in ("captures", "spool", "results", "work", "records", "build"):
        getattr(args, name).mkdir()
    registration.write_json(args.catalog, dict(schema="route-b-div2k-sources-v1", entries=[]))
    registration.write_json(args.build/"build.json", {"fixture": True})
    plan = dict(schema=registration.PLAN_SCHEMA, cases=rows)
    registration.write_json(args.captures/"plan.json", plan)
    calls = []

    def frontend(arrays, directory, build, *, timing):
        assert arrays["raw"].dtype == np.float32
        side = arrays["raw"].shape[-1]
        calls.append(side)
        flow = np.zeros((7, side//16, side//16, 2), np.float32)
        flow[1:] = -.25 if side == 96 else .25
        trust = np.ones((7, side//2, side//2), np.float32)
        trust[1:, :, :3] = .375
        return dict(flow=flow, reliability=trust), {}, ""

    return args, plan, rows, frontend, calls


def test_portable_registration_matches_integrated_measure_and_resumes(registration_exchange, monkeypatch):
    args, plan, rows, frontend, calls = registration_exchange
    args.limit = 1
    registration.generate_command(args)
    first = args.spool/f"{rows[0]['case']}.npz"
    first_capture = args.captures/first.name
    original = registration.check_shard(first)
    first_capture.unlink()
    (args.captures/"complete.json").unlink()
    first_capture.with_suffix(".partial").write_bytes(b"interrupted")
    registration.generate_command(args)
    assert registration.check_shard(first) == original
    assert not first_capture.with_suffix(".partial").exists()
    args.limit = None
    registration.generate_command(args)
    for directory in (args.spool, args.captures):
        receipt = json.loads((directory/"complete.json").read_text())
        assert receipt["complete"] and receipt["package_count"] == 2
        assert receipt["total_bytes"] == sum(row["bytes"] for row in receipt["packages"])
    assert registration.frontend_packages(args, runner=frontend) == 0
    assert calls == [96, 64, 96, 64]
    assert registration.frontend_packages(args, runner=frontend) == 0
    assert calls == [96, 64, 96, 64]
    assert registration.extract_command(args) == 0
    split_sets = [registration.record_paths(args.records, row["split"])[0][0] for row in rows]
    assert registration.extract_command(args) == 0

    smoke = SimpleNamespace(**vars(args))
    smoke.records = args.records.parent/"integrated"
    registration.write_json(smoke.records/"plan.json", plan)
    smoke.limit, smoke.pilot = 2, True
    assert registration.measure_locked(smoke, runner=frontend) == 0
    for path, row in zip(split_sets, rows):
        actual = smoke.records/row["split"]/path.name
        assert registration.check_shard(actual) == registration.check_shard(path)
    record, arrays, capture = registration.read_record(split_sets[-1], inset=16)
    assert capture["raw"].shape == (1, 7, 64, 64)
    assert record["boundary_probe"]["bands"][0]["flow_p95"] == pytest.approx(np.sqrt(.5))
    np.testing.assert_array_equal(arrays["crop_flow"][1:], -.25)
    assert record["capture_sha256"] == registration.sha(args.captures/split_sets[-1].name)
    _, large, large_capture = registration.read_record(split_sets[-1], inset=16, crop_core=64)
    assert large_capture["raw"].shape == (1, 7, 96, 96)
    assert large_capture["source_origin"] == (32, 32)
    torch.testing.assert_close(large_capture["raw"][..., 32:96, 32:96], capture["raw"], rtol=0, atol=0)
    assert large["large_crop_flow"].shape == (7, 6, 6, 2)
    assert large["large_crop_reliability"].shape == (7, 48, 48)

    monkeypatch.setattr(registration, "acquisition", lambda *args: pytest.fail("A completed case was regenerated"))
    registration.generate_command(args)
    args.consume = True
    sentinel = args.input/"keep.txt"
    sentinel.write_text("preserve")
    registration.frontend_packages(args, runner=lambda *args, **kwargs: pytest.fail("Frontend reran"))
    assert sentinel.read_text() == "preserve"
    assert not list(args.input.glob("*.npz")) and not list(args.input.glob("*.sha256"))
    args.boundary_probe = False
    with pytest.raises(ValueError, match="settings changed"):
        registration.frontend_packages(args, runner=frontend)
    args.boundary_probe = True
    registration.write_json(args.build/"build.json", {"fixture": False})
    with pytest.raises(ValueError, match="settings changed"):
        registration.frontend_packages(args, runner=frontend)


def rewrite_package(path, metadata, arrays):
    path.unlink()
    registration.save_record(path, metadata, arrays)


@pytest.mark.parametrize("damage", ["truncate", "flip", "fp32", "duplicate"])
def test_frontend_refuses_damaged_input_without_running_or_consuming(registration_exchange, damage):
    args, _, rows, _, _ = registration_exchange
    args.limit = 1
    registration.generate_command(args)
    path = args.spool/f"{rows[0]['case']}.npz"
    message = "size or SHA-256"
    if damage == "fp32":
        meta, arrays, _ = registration.read_package(path, "input")
        rewrite_package(path, dict(meta, raw_fp32_sha256="0"*64), arrays)
        message = "FP32 SHA-256"
    elif damage == "duplicate":
        shutil.copyfile(path, path.with_name("0"+path.name))
        message = "duplicate package"
    else:
        payload = bytearray(path.read_bytes())
        if damage == "truncate":
            del payload[-17:]
        else:
            payload[len(payload)//2] ^= 1
        path.write_bytes(payload)
    args.consume = True
    with pytest.raises(ValueError, match=message):
        registration.frontend_packages(args, runner=lambda *args, **kwargs: pytest.fail("Frontend ran on bad input"))
    assert path.exists() and path.with_suffix(".sha256").exists()
    assert not list(args.results.glob("*.npz"))


@pytest.mark.parametrize("damage", ["missing", "pair", "case", "plan", "sha", "capture", "probe", "build"])
def test_extract_reports_incomplete_and_formal_fit_rejects(registration_exchange, damage):
    args, _, rows, frontend, _ = registration_exchange
    registration.generate_command(args)
    registration.frontend_packages(args, runner=frontend)
    path = args.results/f"{rows[-1]['case']}.npz"
    if damage == "missing":
        original = path.read_bytes()
        path.unlink()
    elif damage in ("sha", "capture"):
        if damage == "capture":
            path = args.captures/path.name
        payload = bytearray(path.read_bytes())
        payload[len(payload)//2] ^= 1
        path.write_bytes(payload)
    else:
        meta, arrays, _ = registration.read_package(path, "result")
        key, value = {"pair": ("input_sha256", "a"*64), "case": ("case", rows[0]["case"]),
                      "plan": ("plan_sha256", "a"*64), "probe": ("probe", False),
                      "build": ("frontend_build", "a"*64)}[damage]
        rewrite_package(path, dict(meta, **{key: value}), arrays)
    assert registration.extract_command(args) == 1
    receipt = json.loads((args.records/"complete.json").read_text())
    assert receipt["complete"] is False and receipt["shard_count"] == 1
    assert receipt["issues"][0]["case"] == rows[-1]["case"]
    message = {"case": "case or plan identity", "plan": "pairing identity", "pair": "pairing identity",
               "sha": "size or SHA", "capture": "size or SHA", "probe": "pairing identity",
               "build": "pairing identity"}
    if damage == "missing":
        assert receipt["issues"][0]["missing"] == ["frontend result"]
    else:
        assert message[damage] in receipt["issues"][0]["error"]
    with pytest.raises(ValueError, match="Record set is incomplete"):
        registration.fit_command(SimpleNamespace(records=args.records, allow_partial=False))
    assert len(registration.record_paths(args.records, "fit", allow_partial=True)[0]) == 1
    if damage == "missing":
        path.write_bytes(original)
        assert registration.extract_command(args) == 0
        assert len(registration.record_paths(args.records, "compare")[0]) == 1


def test_extract_rejects_rehashed_changed_capture_on_resume(registration_exchange):
    args, _, rows, frontend, _ = registration_exchange
    registration.generate_command(args)
    registration.frontend_packages(args, runner=frontend)
    assert registration.extract_command(args) == 0
    path = args.captures/f"{rows[-1]['case']}.npz"
    meta, arrays, _ = registration.read_package(path, "capture")
    arrays["truth"][1, 0, 0, 0] += 1
    rewrite_package(path, meta, arrays)
    assert registration.extract_command(args) == 1
    receipt = json.loads((args.records/"complete.json").read_text())
    assert [issue["case"] for issue in receipt["issues"]] == [rows[-1]["case"]]


def test_new_pilot_requires_probe_on_every_result(registration_exchange):
    args, _, _, frontend, _ = registration_exchange
    args.pilot = True
    args.boundary_probe = False
    registration.generate_command(args)
    registration.frontend_packages(args, runner=frontend)
    with pytest.raises(ValueError, match="requires the boundary probe"):
        registration.extract_command(args)
    assert json.loads((args.records/"complete.json").read_text())["complete"] is False


def test_extract_replays_pre_b1_pilot_without_a_policy_file(registration_exchange):
    args, plan, rows, frontend, _ = registration_exchange
    rows[-1].pop("large_crop_origin")
    registration.write_json(args.captures/"plan.json", plan)
    args.pilot = True
    registration.generate_command(args)
    registration.frontend_packages(args, runner=frontend)
    policy_path = args.results/"frontend-policy.json"
    policy_path.unlink()
    with pytest.raises(FileNotFoundError, match="frontend-policy.json"):
        registration.extract_command(args)
    manifest_path = args.captures/"manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["calibration"] = {Path(key).stem: value for key, value in manifest["calibration"].items()}
    registration.write_json(manifest_path, manifest)
    for case in rows:
        path = args.captures/f"{case['case']}.npz"
        meta, arrays, _ = registration.read_package(path, "capture")
        meta["record"].pop("motion_truth")
        arrays = {key: value for key, value in arrays.items()
                  if key != "truth_halo" and not key.startswith("motion_truth/")}
        rewrite_package(path, meta, arrays)
    assert registration.extract_command(args) == 0
    output = json.loads((args.records/"pilot.json").read_text())
    report = output["boundary_probe"]
    assert report["observed_bursts"] == 2
    assert {burst["case"] for burst in report["bursts"]} == {row["case"] for row in rows}
    assert not policy_path.exists()
    path = args.results/f"{rows[-1]['case']}.npz"
    meta, arrays, _ = registration.read_package(path, "result")
    rewrite_package(path, dict(meta, frontend_build="9"*64), arrays)
    assert registration.extract_command(args) == 1
    report = json.loads((args.records/"pilot.json").read_text())["boundary_probe"]
    assert report["status"] == "incomplete" and report["observed_bursts"] == 1
    assert report["suggested_inset"] is None


def test_compare_cli_chain_uses_production_uint8_atoms(registration_exchange, monkeypatch):
    pytest.importorskip("scipy")
    from measurements.simulation_checks import REGIMES, distribution_interval

    args, _, rows, frontend, _ = registration_exchange
    monkeypatch.setattr(registration, "REFERENCE_INSET", 16)
    registration.generate_command(args)
    registration.frontend_packages(args, runner=frontend)
    assert registration.extract_command(args) == 0
    path = args.records/"compare"/f"{rows[-1]['case']}.npz"
    assert registration.read_record(path)[1]["counts"].dtype == np.uint8
    args.parameters = args.work/"registration.json"
    args.real_summary = args.work/"real-summary.json"
    args.output = args.work/"comparison"
    args.inset, args.allow_partial, args.no_offset = 16, True, False
    registration.write_json(args.parameters, dict(v2_parameters(), partial=True, inset=16,
                            record_manifest_sha256=registration.sha(args.records/"manifest.json")))
    scenes = {name: dict.fromkeys(registration.REGISTRATION_KEYS, .5) for names in REGIMES.values() for name in names}
    registration.write_json(args.real_summary, dict(schema="n7-registration-real-v2", scenes=scenes,
                            intervals={light: dict.fromkeys(registration.REGISTRATION_KEYS,
                                                           distribution_interval([.5], light)) for light in REGIMES}))
    calls = []
    assemble = registration.assemble_crop

    def trace(capture, flow, reliability, *args, **kwargs):
        calls.append((capture["raw"].shape[-1], flow is None))
        return assemble(capture, flow, reliability, *args, **kwargs)

    monkeypatch.setattr(registration, "assemble_crop", trace)
    assert registration.compare_command(args) == 1
    assert calls == [(64, False), (64, True), (96, False), (96, True)]
    report = json.loads((args.output/"comparison.json").read_text())
    coverage = report["coverage"][f"interior/{rows[-1]['light']}/{rows[-1]['motion']}"]
    assert coverage["bursts"] == 1 and coverage["metrics"]["confidence_one"]["frontend"] == 1
    assert coverage["status"] == "undetermined"
    assert len(report["confidence_support"]["default/night"]) == registration.CONFIDENCE_CLASSES*3
    assert len(report["primary"]["default/day"]) == 12
    assert all(not row["required"] for row in report["primary"]["stress/day"].values())
    assert all(row["required"] and row["status"] == "undetermined" for row in report["real_distribution"])
    assert len(report["real_distribution"]) == 24
    for light in ("day", "night"):
        assert report["coverage"][f"ordinary/{light}"]["passed"] is False
    assert not (args.output/"registration-accepted.json").exists()


@pytest.mark.parametrize(("partial", "expected", "evidence", "message"), [
    (False, None, True, "requires --real-summary-sha256"),
    (False, "wrong", True, "Real summary SHA-256 mismatch"),
    (False, "matching", False, "four scenes and evidence"),
    (0, "matching", True, "requires calibration partial=false"),
])
def test_formal_compare_cli_requires_independent_summary_and_nonpartial_fit(
        tmp_path, monkeypatch, partial, expected, evidence, message):
    from measurements.simulation_checks import REGIMES, distribution_interval

    records = tmp_path/"records"
    manifest = records/"manifest.json"
    registration.write_json(manifest, {})
    parameters = tmp_path/"registration.json"
    registration.write_json(parameters, dict(v2_parameters(), partial=partial, inset=64,
                                                record_manifest_sha256=registration.sha(manifest)))
    real = tmp_path/"real-summary.json"
    scenes = {name: dict.fromkeys(registration.REGISTRATION_KEYS, .5) for names in REGIMES.values() for name in names}
    summary = dict(schema="n7-registration-real-v2", scenes=scenes,
                   intervals={light: dict.fromkeys(registration.REGISTRATION_KEYS, distribution_interval([.5], light))
                              for light in REGIMES})
    if evidence:
        summary["evidence"] = {name: dict.fromkeys(("metadata.json", "flow.f32", "reliability.f32"), "a"*64)
                               for name in scenes}
    registration.write_json(real, summary)
    output = tmp_path/"comparison"
    argv = ["registration_error", "compare", "--records", str(records), "--parameters", str(parameters),
            "--real-summary", str(real), "--output", str(output)]
    if expected is not None:
        argv.extend(("--real-summary-sha256", registration.sha(real) if expected == "matching" else "0"*64))
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.delenv("N7_CHECK_OUTPUT", raising=False)
    with pytest.raises(ValueError, match=message):
        registration.main()
    assert not output.exists()


def test_full_real_summary_uses_one_read_for_validation_and_digest(tmp_path, monkeypatch):
    from measurements.simulation_checks import GATE_KEYS, REAL_RULES, SCENES, real_intervals

    scenes = {name: dict.fromkeys(GATE_KEYS, .5) for name in SCENES}
    summary = dict(schema="n7-real-summary-v1", scenes=scenes, intervals=real_intervals(scenes), size=256,
                   rules=REAL_RULES, coverage_windows={}, noise={},
                   evidence={name: dict(metadata_sha256="a"*64, flow_sha256="b"*64) for name in SCENES})
    path = tmp_path/"real-summary.json"
    registration.write_json(path, summary)
    expected = registration.sha(path)
    read_bytes = Path.read_bytes
    reads = []

    def replace_after_read(file):
        contents = read_bytes(file)
        reads.append(file)
        file.write_text("{}")
        return contents

    monkeypatch.setattr(Path, "read_bytes", replace_after_read)
    parsed, _, digest = registration.read_real_registration_summary(path, expected_sha256=expected, allow_full=True)
    assert reads == [path] and digest == expected
    assert parsed == summary
    ordinary = dict.fromkeys(registration.LIGHTS, [])
    assert len(registration.evaluate_real(parsed, ordinary)) == 24


def test_exchange_preflight_rejects_insufficient_space(registration_exchange, monkeypatch):
    args, _, _, _, _ = registration_exchange
    monkeypatch.setattr(registration.shutil, "disk_usage", lambda path: SimpleNamespace(free=1))
    with pytest.raises(OSError, match="Insufficient space"):
        registration.generate_command(args)
    assert not list(args.spool.glob("*.npz"))


def test_validation_exchange_publishes_real_paired_samples(registration_exchange):
    from PIL import Image
    from n7.registered import pairs

    args, _, _, frontend, _ = registration_exchange
    args.sources = args.sources/"DIV2K_valid_HR"
    args.sources.mkdir(parents=True)
    path = args.sources/"0801.png"
    Image.fromarray(np.random.default_rng(8).integers(0, 256, (256, 256, 3), dtype=np.uint8)).save(path)
    source = dict(id=801, partition="valid", sha256=registration.sha(path))
    registration.write_json(args.catalog, dict(schema="route-b-div2k-sources-v1",
                                               entries=[dict(source, path="DIV2K_valid_HR/0801.png")]))
    case = next(case for case in registration.schedule("valid", repeats=2) if case["family"] == "natural")
    case.update(seed=case["case"], source=dict(source, file=path.name), source_origin=[32, 32], full_size=[192, 192],
                crop_origin=[64, 64], native_size=96, edge=None)
    generated = dict(case, case=case["case"]+1024, seed=case["case"]+1024, source=None, family="analytic")
    args.repeats = 2
    registration.write_json(args.captures/"plan.json", dict(schema=registration.PLAN_SCHEMA, repeats=2, cases=[case, generated]))
    assert registration.generate_valset_command(args) == 0
    assert registration.frontend_packages(args, runner=frontend) == 0
    parameters = dict(v2_parameters(), partial=False,
                      fit_receipt_sha256="c"*64, acquisition_calibration=registration.calibration_hashes(),
                      trusted_div2k_sha256=registration.sha(args.catalog))

    def publish(name, build):
        directory = args.work/name
        gate = registration.ordinary_envelope([(f"source-{case//2}", .5) for case in range(8)], (.4, .6))
        assert registration.publish_comparison(directory, parameters, dict(
            frontend_build=build, acquisition_calibration=parameters["acquisition_calibration"]),
            {"gate": gate}, [gate], diagnostic=False)
        args.parameters = directory/"registration-accepted.json"
        args.parameters_sha256 = registration.sha(args.parameters)
        accepted = registration.accepted_parameters(args.parameters, args.parameters_sha256)
        assert accepted["acceptance"]["report_sha256"] == registration.sha(directory/"comparison.json")

    publish("different-build", "0"*64)
    args.output = args.work.parent/"valset"
    with pytest.raises(ValueError, match="Validation frontend build differs"):
        registration.extract_valset_command(args)
    build = registration.sha(args.build/"build.json")
    publish("comparison", build)
    source_path = args.captures/"generated-sources.json"
    trusted = json.loads(source_path.read_text())
    [entry] = trusted["entries"]
    assert entry["capture_sha256"] == registration.sha(args.captures/f"{generated['case']}.npz")
    registration.write_json(source_path, dict(trusted, entries=[dict(entry, capture_sha256="0"*64)]))
    assert registration.extract_valset_command(args) == 1
    assert not args.output.exists()
    registration.write_json(source_path, trusted)
    assert registration.extract_valset_command(args) == 0
    [(actual_frontend, actual_model), (generated_frontend, _)] = pairs(args.output, partition="valid")
    assert actual_frontend["metadata"]["registration"] == "frontend"
    assert actual_frontend["metadata"]["source"]["sha256"] == source["sha256"]
    assert actual_frontend["capture_sha256"] == actual_model["capture_sha256"] == registration.sha(
        args.captures/f"{case['case']}.npz")
    assert actual_model["metadata"]["registration"] == "model"
    assert torch.equal(actual_frontend["raw"], actual_model["raw"])
    assert actual_frontend["raw"].shape == (1, 7, 64, 64)
    assert actual_frontend["source_origin"] == actual_model["source_origin"] == (64, 64)
    assert generated_frontend["metadata"]["source"] == {
        "family": "generated", **{key: entry[key] for key in ("id", "scene", "sha256", "partition")}}
    assert generated_frontend["capture_sha256"] == entry["capture_sha256"]
    assert args.output.with_suffix(".generated-sources.json").read_bytes() == source_path.read_bytes()
    assert actual_frontend["metadata"]["calibration_hashes"] == actual_model["metadata"]["calibration_hashes"] == (
        registration.calibration_hashes() | {"registration.json": args.parameters_sha256, "frontend_build": build})


@pytest.mark.parametrize("split, expected", [("fit", "reciprocal"), ("valid", "divide")])
def test_adc_exchange_handles_reciprocal_rounding_and_registered_cpu_format(split, expected):
    adc = np.tile(np.arange(2843, 3099, dtype=np.uint16).reshape(1, 16, 16), (7, 1, 1))
    white = np.array([.5, 1., 1.25], np.float32)
    cfa = np.array([0, 1, 1, 2])
    unscaled = (adc.astype("f4")-2112)*np.float32(1/14268)
    scale = white[cfa].reshape(2, 2)
    raw = unscaled*np.tile(scale, (8, 8))
    capture = dict(raw=torch.from_numpy(raw)[None], white=torch.from_numpy(white)[None],
                   cfa=torch.from_numpy(cfa)[None], kinds=torch.zeros((1, 7, 16, 16), dtype=torch.uint8),
                   noise_alpha=torch.ones(1, 7, 4), noise_beta=torch.zeros(1, 7, 4),
                   metadata=dict(native_black=2112, native_white=16380))
    meta, arrays = registration.input_package(capture, dict(case=1, plan_sha256="a"*64, split=split),
                                              dict(device="cuda", torch="fixture"))
    assert meta["normalization"] == expected
    np.testing.assert_array_equal(arrays["adc"], adc)
    reconstructed = registration.decode_input(meta, arrays, size=16)["raw"]
    np.testing.assert_array_equal(reconstructed, capture["raw"][0])
    if split == "fit":
        np.testing.assert_array_equal(reconstructed, raw)
    else:
        expected_raw = ((torch.from_numpy(adc).float()-2112)/14268)*torch.from_numpy(np.tile(scale, (8, 8)))
        np.testing.assert_array_equal(reconstructed, expected_raw)


def test_cropped_capture_assembles_and_saves_registered_pair(tmp_path):
    from n7.registered import check_pair, load_sample, save_sample
    from n7.simulate import N7Simulator, SimulatorConfig

    config = SimulatorConfig(native_size=96, context=0, source_origin=(32, 32), full_size=(160, 160),
                             registration_provider="ideal", motion_mode="spread", scene_family="analytic")
    simulator = N7Simulator(config)
    source = torch.zeros(1, 3, config.source_side, config.source_side, dtype=torch.uint8)
    capture = simulator.capture(source, seed=[519])
    parameters = v2_parameters()
    parameters["local"]["enabled"] = parameters["confidence"]["enabled"] = True
    simulator.registration_calibration = parameters
    using_provider = simulator.assemble(capture, provider=model_registration)
    metadata = dict(seed=519, source_origin=(32, 32), full_size=(160, 160), motion="spread", downstream=False)
    arrays = registration.record_arrays(capture, dict(flow=capture["flow_true"][0].numpy(),
                                         reliability=np.ones((7, 48, 48), np.float32)), metadata)
    path = tmp_path / "record.npz"
    registration.save_record(path, metadata, arrays)
    row, loaded, _ = registration.read_record(path)
    replayed = registration.simulate_record(loaded, row, parameters)
    for key in ("flow", "reliability"):
        np.testing.assert_array_equal(replayed[key], using_provider[key][0].numpy())

    cropped = registration.crop_capture(capture, (64, 64), core=32, context=16)
    ideal = capture["flow_true"][0]
    reliability = torch.ones_like(capture["raw"][0, :, ::2, ::2])
    frontend, trust = registration.crop_registration(ideal, reliability, (32, 32), (64, 64), 64)
    np.testing.assert_array_equal(frontend, ideal[:, 2:6, 2:6])
    first = registration.assemble_crop(cropped, frontend, trust, "default")
    perturbed = frontend.clone()
    perturbed[1:] += .2
    second = registration.assemble_crop(cropped, perturbed, trust, "default")
    no_offset = registration.assemble_crop(cropped, perturbed, trust, "default", offset_correction=False)
    assert not no_offset["offset_valid"].any()
    assert torch.equal(first["raw"], capture["raw"][..., 32:96, 32:96])
    assert first["full_size"] == (160, 160) and first["source_origin"] == (64, 64)
    assert first["target_valid"].sum() == 3*64*64
    samples = []
    for name, sample in (("frontend", first), ("model", second)):
        path = tmp_path/f"{name}.npz"
        save_sample(path, registration.registered_payload(sample, capture_sha256="a"*64))
        samples.append(load_sample(path))
    check_pair(*samples, "test")
    from n7.pipeline import N7Pipeline

    stats = registration.downstream_stats(first, N7Pipeline(frame_check=False).eval())
    assert 0 <= stats["physical_mse"] < .1
    assert 0 <= stats["confidence_target_mean"] <= 1


def test_edge_pair_uses_small_roi_and_keeps_core_supervision(tmp_path):
    from n7.registered import pairs, publish_set
    from n7.simulate import N7Simulator, SimulatorConfig

    config = SimulatorConfig(native_size=96, context=0, source_origin=(0, 64), full_size=(160, 160),
                             motion_mode="zero", scene_family="analytic")
    simulator = N7Simulator(config)
    source = torch.zeros(1, 3, config.source_side, config.source_side, dtype=torch.uint8)
    capture = simulator.capture(source, seed=[519])
    capture["metadata"].update(native_black=config.native_black, native_white=config.native_white)
    crop_origin = (0, 96)
    cropped = registration.crop_capture(capture, crop_origin, core=32, context=16)
    parameters = v2_parameters()
    parameters["frame"].update(enabled=True, probability=[1.]*16, vectors=[[40., 0.]])
    digest = "a"*64
    native_flow = capture["flow_true"][0]
    native_reliability = torch.ones(7, 48, 48)
    flow, reliability = registration.crop_registration(native_flow, native_reliability, (0, 64), crop_origin, 64)
    frontend = registration.assemble_crop(cropped, flow, reliability, "default", parameters=parameters, parameter_sha=digest)
    modeled = registration.assemble_crop(cropped, None, None, "default", parameters=parameters, parameter_sha=digest)
    assert (modeled["flow"][:, 1:, ..., 0] == 40).all()
    assert (modeled["reliability"][:, 1:, :, -8:] == 0).all()
    assert (frontend["reliability"] == 1).all()
    assert not modeled["confidence_valid"][:, 1:, :, 8:24, -9:-8].any()
    assert torch.equal(frontend["raw"], modeled["raw"])
    samples = []
    for name, sample in (("frontend", frontend), ("model", modeled)):
        samples.append(registration.registered_payload(sample, sample_id=name, pair="edge", registration=name,
                       capture_sha256=digest,
                       light="night" if bool(sample["labels"]["night"][0]) else "day",
                       scene_family="analytic", motion="zero", native_size=32, recipe="default",
                       calibration_hashes=registration.calibration_hashes() | {
                           "registration.json": digest, "frontend_build": digest}, source={
                           "family": "div2k", "id": "801", "scene": "801", "partition": "valid", "sha256": digest}))
    output = tmp_path/"published"
    publish_set(output, samples, partition="valid")
    [(first, second)] = pairs(output, partition="valid")
    assert first["source_origin"] == second["source_origin"] == crop_origin
    assert torch.equal(first["raw"], second["raw"])


@pytest.fixture(scope="module", autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def parameters():
    calibration = load_calibration()
    if calibration["schema"] == SCHEMA:
        pytest.skip("Installed calibration is v2; v1 moment fixtures are no longer available")
    return calibration


def uniform_structure(strength, *, coherence=1., angle=0., batch=12, height=64, width=64, device="cpu"):
    scalar = torch.full((batch, height, width), strength, device=device)
    normal = torch.tensor([torch.cos(torch.tensor(angle)), torch.sin(torch.tensor(angle))], device=device)
    return dict(strength=scalar, coherence=torch.full_like(scalar, coherence),
                normal=normal.expand(batch, height, width, 2))


@pytest.mark.parametrize("index", range(6))
def test_conditional_standard_deviation_and_neighbours(parameters, index):
    expected = parameters["moments_at_knots"][index]
    structure = uniform_structure(expected["strength"])
    true = torch.zeros(12, 7, 64, 64, 2)
    error = sample_registration(true, structure, seed=1341 + index, parameters=parameters,
                                return_reliability=False)["error"][:, 1:].double()
    sigma = error.reshape(-1, 2).std(0)
    assert float(sigma[0]) == pytest.approx(expected["sigma_normal"], rel=.06)
    assert float(sigma[1]) == pytest.approx(expected["sigma_tangent"], rel=.06)
    assert bool((error.mean((0, 1, 2, 3)).abs() < .025 * sigma).all())
    for a, b in ((error[..., :-1, :], error[..., 1:, :]), (error[:, :, :-1], error[:, :, 1:])):
        a = a - a.mean((2, 3), keepdim=True)
        b = b - b.mean((2, 3), keepdim=True)
        neighbour = (a * b).sum() / (a.square().sum() * b.square().sum()).sqrt()
        assert float(neighbour) == pytest.approx(expected["neighbour"], abs=.02)


def test_normal_tangent_anisotropy_rotates(parameters):
    expected = parameters["moments_at_knots"][3]
    structure = uniform_structure(expected["strength"], angle=.73)
    true = torch.zeros(12, 7, 64, 64, 2)
    result = sample_registration(true, structure, seed=924, parameters=parameters, return_reliability=False)
    normal = structure["normal"][:, None]
    en = (result["error"][:, 1:] * normal).sum(-1)
    et = result["error"][:, 1:, ..., 1] * normal[..., 0] - result["error"][:, 1:, ..., 0] * normal[..., 1]
    assert float(en.std()) == pytest.approx(expected["sigma_normal"], rel=.07)
    assert float(et.std()) == pytest.approx(expected["sigma_tangent"], rel=.07)
    assert et.std() > en.std()
    flipped = dict(structure, normal=-structure["normal"])
    other = sample_registration(true, flipped, seed=924, parameters=parameters, return_reliability=False)
    assert torch.equal(result["flow"], other["flow"])


def test_flat_blocks_are_isotropic(parameters):
    structure = uniform_structure(0., coherence=0.)
    rotated = uniform_structure(0., coherence=0., angle=1.19)
    true = torch.zeros(12, 7, 64, 64, 2)
    first = sample_registration(true, structure, seed=24, parameters=parameters, return_reliability=False)
    second = sample_registration(true, rotated, seed=24, parameters=parameters, return_reliability=False)
    assert torch.equal(first["flow"], second["flow"])
    sigma = first["error"][:, 1:].reshape(-1, 2).std(0)
    expected = parameters["moments_at_knots"][0]["isotropic_sigma"]
    assert torch.allclose(sigma, torch.full_like(sigma, expected), rtol=.06, atol=0.)


@pytest.mark.parametrize("index", range(6))
def test_confidence_atom_and_bounds(parameters, index):
    expected = parameters["moments_at_knots"][index]
    structure = uniform_structure(expected["strength"], batch=4, height=24, width=24)
    true = torch.zeros(4, 7, 24, 24, 2)
    confidence = sample_registration(true, structure, seed=47 + index, parameters=parameters)["reliability"]
    assert confidence.shape == (4, 7, 192, 192)
    assert bool(torch.isfinite(confidence).all())
    assert bool(((confidence >= 0) & (confidence <= 1)).all())
    assert bool((confidence[:, 0] == 1).all())
    assert float((confidence[:, 1:] == 1).float().mean()) == pytest.approx(expected["confidence_one"], abs=.015)
    assert bool(((confidence[:, 1:] > 0) & (confidence[:, 1:] < 1)).any())


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_reference_reproducibility_and_input_preservation(parameters, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("No CUDA device in the local calibration environment")
    structure = uniform_structure(.3, batch=2, height=10, width=12, device=device)
    structure["strength"] = torch.linspace(0, 100, 240, device=device).reshape(2, 10, 12)
    generator = torch.Generator(device=device).manual_seed(325)
    true = torch.randn((2, 7, 10, 12, 2), generator=generator, device=device)
    true[:, 0] = 0
    copies = {key: value.clone() for key, value in structure.items()}
    original, rng_state = true.clone(), torch.random.get_rng_state().clone()
    first = sample_registration(true, structure, seed=800, parameters=parameters)
    second = sample_registration(true, structure, seed=800, parameters=parameters)
    changed = sample_registration(true, structure, seed=801, parameters=parameters)
    assert torch.equal(torch.random.get_rng_state(), rng_state)
    assert torch.equal(true, original)
    assert all(torch.equal(value, copies[key]) for key, value in structure.items())
    assert torch.equal(first["flow"], second["flow"])
    assert torch.equal(first["reliability"], second["reliability"])
    assert not torch.equal(first["flow"][:, 1:], changed["flow"][:, 1:])
    assert torch.equal(first["flow"][:, 0], true[:, 0])
    assert torch.count_nonzero(first["error"][:, 0]) == 0
    assert torch.allclose(first["flow"], true + first["error"])


def test_known_linear_radiance_structure():
    y, x = torch.meshgrid(torch.arange(64, dtype=torch.float64) * 2,
                         torch.arange(64, dtype=torch.float64) * 2 + 1, indexing="ij")
    green = (.1 + .002 * x + .001 * y)[None]
    structure = block_structure(green, 0., 1e-6)
    inner = (slice(None), slice(1, -1), slice(1, -1))
    assert torch.allclose(structure["strength"][inner], torch.tensor(5., dtype=torch.float64), atol=1e-9, rtol=0.)
    assert torch.allclose(structure["coherence"][inner], torch.tensor(1., dtype=torch.float64), atol=1e-12, rtol=0.)
    expected = torch.tensor([2., 1.], dtype=torch.float64) / 5 ** .5
    assert torch.allclose(structure["normal"][inner], expected, atol=1e-12, rtol=0.)
    noisier = block_structure(green, 0., 4e-6)
    assert torch.allclose(noisier["strength"], structure["strength"] / 4)
    assert torch.equal(noisier["normal"], structure["normal"])


def test_constant_radiance_and_invalid_shapes():
    structure = block_structure(torch.full((2, 32, 32), .01), torch.tensor([1e-4, 5e-4]), 1e-6)
    assert torch.count_nonzero(structure["strength"]) == 0
    assert torch.count_nonzero(structure["coherence"]) == 0
    assert bool(torch.isfinite(structure["normal"]).all())
    with pytest.raises(ValueError):
        block_structure(torch.zeros(2, 31, 32), 1e-4, 1e-6)
    with pytest.raises(ValueError):
        block_structure(torch.zeros(2, 32, 32), torch.ones(3), 1e-6)


def test_single_frame_identity(parameters):
    structure = uniform_structure(.3, batch=2, height=4, width=5)
    true = torch.zeros(2, 1, 4, 5, 2)
    result = sample_registration(true, structure, seed=1, parameters=parameters)
    assert torch.equal(result["flow"], true)
    assert torch.count_nonzero(result["error"]) == 0
    assert bool((result["reliability"] == 1).all())


def test_acquisition_stays_float32_under_autocast(parameters):
    structure = uniform_structure(.3, batch=2, height=4, width=5)
    true = torch.zeros(2, 7, 4, 5, 2)
    expected = sample_registration(true, structure, seed=13, parameters=parameters)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = sample_registration(true, structure, seed=13, parameters=parameters)
    assert actual["flow"].dtype == torch.float32
    assert torch.equal(actual["flow"], expected["flow"])
    assert torch.equal(actual["reliability"], expected["reliability"])
