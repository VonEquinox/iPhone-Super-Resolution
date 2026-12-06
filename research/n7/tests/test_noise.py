"""Behavioural noise checks: regimes, metadata, directions, temporal moments and ADC."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from measurements.noise_statistics import (COLORS, COLUMN, CORRELATIONS, FIT_CORRELATIONS, ROW,
    METHOD, METRICS, HOLDOUT, NATIVE_STEP, code_spacing, difference_moments, fit_profile, higher_summary, measure_pair, phase_order,
    summarize, temporal_cumulants)
from n7.noise import CFA_PATTERNS, REGIMES, correlate_white, sensor_noise

ROOT = Path(__file__).resolve().parents[2]
CFA = (2, 1, 1, 0)


@pytest.fixture(scope="module")
def calibration():
    return json.loads((ROOT/"n7/calibration/noise.json").read_text())


@pytest.fixture(scope="module")
def identity(calibration):
    result = deepcopy(calibration)
    delta = np.zeros((5, 5))
    delta[2, 2] = 1
    for profile in result["profiles"].values():
        profile["fit"].update(kernels={c: delta.tolist() for c in COLORS}, green_coupling=0.,
            variance_scale=dict.fromkeys(COLORS, 1.), row_ratio=dict.fromkeys(COLORS, 0.),
            column_ratio=dict.fromkeys(COLORS, 0.), effective_code_step=dict.fromkeys(COLORS, NATIVE_STEP),
            default_jitter=dict.fromkeys(COLORS, [1., 1.]))
    return result


@pytest.mark.parametrize("regime", REGIMES)
def test_kernels_have_unit_energy_and_central_symmetry(calibration, regime):
    for kernel in calibration["profiles"][regime]["fit"]["kernels"].values():
        k = np.asarray(kernel)
        assert k.shape == (5, 5)
        assert np.sum(k*k) == pytest.approx(1., abs=2e-14)
        np.testing.assert_array_equal(k, np.rot90(k, 2))
        yy, xx = np.mgrid[-2:3, -2:3]
        assert not np.any(k[~np.isin(yy*yy+xx*xx, [0, 1, 2, 4])])


@pytest.mark.parametrize("regime", REGIMES)
@pytest.mark.parametrize("first_column", [0, 1])
def test_unit_variance_at_edges_and_cross_green(calibration, regime, first_column):
    fit = calibration["profiles"][regime]["fit"]
    white = torch.randn(192, 4, 70, 70, generator=torch.Generator().manual_seed(17))
    out = correlate_white(white, fit, torch.full((192,), first_column))
    assert out.shape == (192, 4, 64, 64)
    torch.testing.assert_close(out.var((0, 2, 3)), torch.ones(4), atol=.009, rtol=0)
    edge = torch.ones(64, 64, dtype=torch.bool)
    edge[2:-2, 2:-2] = False
    torch.testing.assert_close(out[:, :, edge].var((0, 2)), torch.ones(4), atol=.025, rtol=0)
    cfa = (1, 0, 2, 1) if first_column == 0 else CFA
    measured = [difference_moments(image, cfa) for image in out.numpy()]
    statistics = summarize([m for m, _ in measured], [g for _, g in measured])
    assert statistics["green_cross"] == pytest.approx(fit["latent_target_correlations"]["green_cross"], abs=.010)


@pytest.fixture(scope="module", params=[
    ("night", "cpu"), ("day", "cpu"),
    pytest.param(("night", "mps"), marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")),
    pytest.param(("day", "mps"), marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")),
    pytest.param(("night", "cuda"), marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    pytest.param(("day", "cuda"), marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
])
def flat_observations(request, calibration):
    regime, device = request.param
    alpha, beta, level = ((5.55e-4, 1.113e-6, .005) if regime == "night" else (1.03e-4, 2.74e-7, .16))
    clean = torch.full((96, 4, 128, 128), level, device=device)
    # Exercise the default jitter path, not a special nominal-only invocation.
    result = sensor_noise(clean, CFA, alpha, beta, calibration, regime=regime, seed=911)
    return result, alpha, beta, level, regime


def test_default_noise_statistics_and_declared_denominator(flat_observations, calibration):
    observation, alpha, beta, _, regime = flat_observations
    fit = calibration["profiles"][regime]["fit"]
    raw, kinds = observation["raw"].cpu().numpy(), observation["kind"].cpu().numpy()
    declared = observation["noise_declared"].cpu().numpy()
    np.testing.assert_array_equal(declared[..., 0], np.full(declared.shape[:-1], alpha, np.float32))
    np.testing.assert_array_equal(declared[..., 1], np.full(declared.shape[:-1], beta, np.float32))
    moments, cross = [], []
    for b in range(len(raw)):
        for y in (0, 64):
            for x in (0, 64):
                area = (slice(y, y+64), slice(x, x+64))
                for f in (1, 2, 3):
                    m, g, _ = measure_pair(raw[b, 0][area], raw[b, f][area], declared[b, [0, f], :, 0],
                                           declared[b, [0, f], :, 1], CFA, kinds[b, [0, f], area[0], area[1]])
                    moments.append(m)
                    cross.append(g)
    measured = summarize(moments, cross)
    actual_scale = observation["alpha_scale"].cpu().numpy().mean((0, 1))
    for color, p in zip(COLORS, phase_order(CFA)):
        r = measured["colors"][color]
        assert r["variance_ratio"] == pytest.approx(actual_scale[p], abs=.025)
        np.testing.assert_allclose([r[k] for k in FIT_CORRELATIONS],
                                   [fit["target_correlations"][color][k] for k in FIT_CORRELATIONS], atol=.016, rtol=0)
    assert measured["green_cross"] == pytest.approx(fit["target_correlations"]["green_cross"], abs=.008)


def test_flat_mean_is_unbiased(flat_observations):
    observation, _, _, level, _ = flat_observations
    assert not observation["kind"].any()
    for p in range(4):
        # Independent burst means include correlation and shared jitter.
        means = observation["raw"][..., p//2::2, p%2::2].mean((1, 2, 3)).cpu().double()
        error = means.std()/len(means)**.5
        assert abs(means.mean()-level) < 5*error


def test_default_jitter_is_centered_on_each_calibration(calibration):
    count = 4096
    regimes = torch.arange(count) % 2
    clean = torch.full((count, 1, 2, 2), .03)
    observation = sensor_noise(clean, CFA, .0002, .000002, calibration, regime=regimes, seed=831)
    for index, regime in enumerate(REGIMES):
        fit = calibration["profiles"][regime]["fit"]
        take = regimes == index
        for c, p in zip(COLORS, phase_order(CFA)):
            factors = observation["jitter_factor"][take, 0, p]
            lo, hi = fit["default_jitter"][c]
            assert bool(((factors >= lo) & (factors <= hi)).all())
            assert factors.mean().item() == pytest.approx(1., abs=.005)
            torch.testing.assert_close(observation["alpha_scale"][take, 0, p], factors*fit["variance_scale"][c])
    assert torch.equal(observation["noise"], observation["noise_declared"])
    assert not torch.equal(observation["noise_actual"], observation["noise_declared"])


def test_day_jitter_covers_all_three_measured_scenes(calibration):
    fit = calibration["profiles"]["day"]["fit"]
    for color in COLORS:
        lo, hi = np.array(fit["default_jitter"][color])*fit["variance_scale"][color]
        for name in ("scene-1", "scene-2", "scene-3"):
            value = calibration["scenes"][name]["colors"][color]["variance_ratio"]
            assert lo <= value <= hi


def test_signed_line_estimates_are_pooled_before_constraints():
    scenes = {}
    # Hand-specified equal-weight estimates: .06-.04-.05 gives mean -.01,
    # so the physical row component must be zero, not the positive part / 3.
    for name, row in zip(("scene-1", "scene-2", "scene-3"), (.06, -.04, -.05)):
        colors = {c: dict.fromkeys((*METRICS, *HOLDOUT), 0.) for c in COLORS}
        intervals = {c: {k: [-.01, .01] for k in (*METRICS, *HOLDOUT)} for c in COLORS}
        for color in COLORS:
            colors[color].update(pixel_variance_ratio=1., variance_ratio=1.01+max(row, 0),
                                  row_excess_signed=row, column_excess_signed=.01)
            intervals[color]["variance_ratio"] = [1., 1.09]
        draws = np.zeros((METHOD["bootstrap_replicates"], 4, 4+len(CORRELATIONS)))
        draws[:, :, 0], draws[:, :, ROW], draws[:, :, COLUMN] = 1., row, .01
        scenes[name] = dict(colors=colors, bootstrap_95=intervals, cfa=CFA, green_cross=0.,
            code_spacing=dict(colors={c: dict(effective_step=NATIVE_STEP) for c in COLORS}),
            noise_alpha=np.zeros((7, 4)).tolist(), noise_beta=np.ones((7, 4)).tolist(),
            _levels=np.ones((1, 4)), _bootstrap_moments=draws)
    fit = fit_profile(scenes, "day")["fit"]
    for c in COLORS:
        assert fit["row_ratio"][c] == 0
        assert fit["line_fit"][c]["row"]["signed_mean"] == pytest.approx(-.01)
        assert fit["column_ratio"][c] == pytest.approx(.1, abs=1e-8)
        assert fit["variance_scale"][c] == pytest.approx(1.01)


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS unavailable")), pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_seed_mixed_regimes_and_mixed_cfa(calibration, device):
    clean = torch.full((4, 2, 48, 64), .05, device=device)
    cfa = torch.tensor(CFA_PATTERNS, device=device)
    before = torch.random.get_rng_state().clone()
    regimes = ["night", "day", "night", "day"]
    first = sensor_noise(clean, cfa, 2e-4, 2e-6, calibration, regime=regimes, seed=193)
    second = sensor_noise(clean, cfa, 2e-4, 2e-6, calibration, regime=regimes, seed=193)
    third = sensor_noise(clean, cfa, 2e-4, 2e-6, calibration, regime=regimes, seed=194)
    for key in first:
        assert torch.equal(first[key], second[key])
    assert not torch.equal(first["raw"], third["raw"])
    assert torch.equal(before, torch.random.get_rng_state())
    assert first["raw"].device.type == device


def test_mixed_regimes_select_the_correct_spatial_filter(identity):
    custom = deepcopy(identity)
    k = np.zeros((5, 5))
    k[2, 1:4] = [.5, 1., .5]
    k /= np.sqrt(1.5)
    custom["profiles"]["day"]["fit"]["kernels"] = {c: k.tolist() for c in COLORS}
    regimes = torch.arange(48) % 2
    clean = torch.full((48, 2, 128, 128), .2)
    out = sensor_noise(clean, CFA, 0., .0001, custom, regime=regimes, seed=91,
                       quantize=False, shot_model="gaussian")["raw"].numpy()
    values = {0: [], 1: []}
    for b in range(len(out)):
        d = (out[b, 1, ::2, ::2]-out[b, 0, ::2, ::2])/np.sqrt(.0002)
        values[b % 2].append(np.mean(d[:, :-1]*d[:, 1:])/np.mean(d*d))
    assert np.mean(values[0]) == pytest.approx(0., abs=.025)
    assert np.mean(values[1]) == pytest.approx(2/3, abs=.025)


def test_variance_multiplier_follows_filtering(calibration):
    clean = torch.full((192, 2, 32, 32), .001)
    clean[..., 16:] = .3
    out = sensor_noise(clean, CFA, .001, 1e-6, calibration, regime="night", seed=51,
                       jitter=(1, 1), quantize=False, shot_model="gaussian")
    expected = torch.empty_like(clean)
    for c, p in zip(COLORS, phase_order(CFA)):
        expected[..., p//2::2, p%2::2] = (.001*clean[..., p//2::2, p%2::2]+1e-6)*calibration["profiles"]["night"]["fit"]["variance_scale"][c]
    standardized = (out["raw"]-clean)/expected.sqrt()
    for band in (slice(0, 2), slice(14, 16), slice(16, 18), slice(30, 32)):
        assert standardized[..., band].square().mean().item() == pytest.approx(1., abs=.025)


def test_declared_and_actual_coefficients_in_physical_phase_order(calibration):
    clean = torch.full((4, 2, 48, 48), .04)
    alpha = torch.tensor([1e-4, 2e-4, 3e-4, 4e-4])
    beta = torch.tensor([1e-6, 2e-6, 3e-6, 4e-6])
    regimes = ["night", "day", "night", "day"]
    result = sensor_noise(clean, CFA_PATTERNS, alpha, beta, calibration, regime=regimes, seed=12,
                          jitter=(1, 1), quantize=False)
    for b, cfa in enumerate(CFA_PATTERNS):
        for color, p in zip(COLORS, phase_order(cfa)):
            scale = calibration["profiles"][regimes[b]]["fit"]["variance_scale"][color]
            torch.testing.assert_close(result["noise_actual"][b, :, p, 0], (alpha[p]*scale).expand(2))
            torch.testing.assert_close(result["noise_actual"][b, :, p, 1], (beta[p]*scale).expand(2))
    assert torch.equal(result["noise_declared"], torch.stack((alpha, beta), -1).expand(4, 2, 4, 2))
    assert torch.equal(result["noise"], result["noise_declared"])


def test_measurement_annihilates_rows_and_columns():
    rng = np.random.default_rng(17)
    white = rng.normal(size=(4, 32, 32))
    rows, columns = rng.normal(size=(4, 32, 1))*20, rng.normal(size=(4, 1, 32))*30
    ordinary, g1 = difference_moments(white, CFA)
    spoiled, g2 = difference_moments(white+rows+columns, CFA)
    np.testing.assert_allclose(spoiled[:, :1+len(CORRELATIONS)], ordinary[:, :1+len(CORRELATIONS)], atol=2e-14)
    assert g1 == pytest.approx(g2, abs=2e-14)


def test_directional_estimator_known_answer():
    rng = np.random.default_rng(31)
    moments = []
    for _ in range(512):
        white = rng.normal(size=(4, 32, 33))
        field = (white[:, :, 1:]+white[:, :, :-1])/np.sqrt(2)
        field += .2*rng.normal(size=(4, 32, 1)) + .15*rng.normal(size=(4, 1, 32))
        moments.append(difference_moments(field, CFA)[0])
    measured = summarize(moments, np.zeros(len(moments)))
    for r in measured["colors"].values():
        assert r["pixel_variance_ratio"] == pytest.approx(1., abs=.018)
        assert r["variance_ratio"] == pytest.approx(1+.2**2+.15**2, abs=.022)
        assert r["row_ratio"] == pytest.approx(.2, abs=.023)
        assert r["column_ratio"] == pytest.approx(.15, abs=.023)
        np.testing.assert_allclose([r[k] for k in FIT_CORRELATIONS], [.5, 0, 0, 0, 0], atol=.015)


@pytest.mark.parametrize("distribution", ["poisson", "binary"])
def test_four_frame_cumulants_known_distributions(distribution):
    rng = np.random.default_rng(71)
    if distribution == "poisson":
        raw = rng.poisson(2., size=(4, 640, 640)).astype(float)
        variance, skew, excess = 2., 1/np.sqrt(2), .5
    else:
        raw = 2*rng.integers(0, 2, size=(4, 640, 640)).astype(float)-1
        variance, skew, excess = 1., 0., -2.
    values = temporal_cumulants(raw, np.full(4, variance), CFA)
    fixed_pattern = rng.normal(size=(640, 640))*10
    shifted = temporal_cumulants(raw+fixed_pattern[None], np.full(4, variance), CFA)
    np.testing.assert_allclose(values, shifted, atol=1e-12)
    for row in higher_summary([values]).values():
        assert row["temporal_variance"] == pytest.approx(1., abs=.015)
        assert row["skewness"] == pytest.approx(skew, abs=.03)
        assert row["excess_kurtosis"] == pytest.approx(excess, abs=.12)


def test_coarse_code_detection_despite_sparse_fine_codes():
    rng = np.random.default_rng(97)
    raw = rng.normal(.03, .003, (4, 128, 128))
    for p in (0, 3):
        plane = raw[:, p//2::2, p%2::2]
        plane[:] = np.round(plane/(14*NATIVE_STEP))*(14*NATIVE_STEP)
        plane += rng.integers(-1, 2, plane.shape)*NATIVE_STEP
    raw = np.round(raw/NATIVE_STEP)*NATIVE_STEP
    measured = code_spacing(raw, np.full(4, .003**2), CFA)
    for i in (0, 3):
        assert measured[i, 0] == pytest.approx(NATIVE_STEP, rel=.001)
        assert measured[i, 3] == pytest.approx(14*NATIVE_STEP, rel=.03)
        assert measured[i, 2] > .8
    for i in (1, 2):
        assert measured[i, 3] == NATIVE_STEP
        assert measured[i, 2] < .15


def test_poisson_limit(identity):
    clean = torch.full((64, 2, 64, 64), .02)
    out = sensor_noise(clean, CFA, .01, 0., identity, regime="night", seed=77, quantize=False)["raw"]
    assert out.mean().item() == pytest.approx(.02, abs=.00012)
    assert out.var().item() == pytest.approx(.0002, abs=.000003)
    assert torch.max(torch.abs(out/.01-(out/.01).round())) < 2e-5


def test_adc_known_answers_and_variance_metadata(identity):
    clean = torch.tensor([[0., .0625, .1875, .99], [1., 1.5, .5, .75]])[None, None]
    out = sensor_noise(clean, CFA, 0., 0., identity, regime="night", seed=5, black=4, white=12,
                       beta_includes_quantization=False)
    expected = torch.tensor([[0., 0., .25, 1.], [1., 1., .5, .75]])[None, None]
    expected_kind = torch.tensor([[0, 0, 0, 1], [1, 1, 0, 0]], dtype=torch.uint8)[None, None]
    torch.testing.assert_close(out["raw"], expected, atol=0, rtol=0)
    assert torch.equal(out["kind"], expected_kind)
    floor = sensor_noise(torch.zeros(1, 1, 2, 2), CFA, 0., 0., identity, regime="day", seed=5,
                         black=0, white=12, beta_includes_quantization=False)
    assert torch.all(floor["kind"] == 2)
    q = 1/(12*8**2)
    with_adc = sensor_noise(torch.full((1, 1, 4, 4), .4), CFA, 0., 2*q, identity, regime="night", seed=5,
                            black=4, white=12)
    torch.testing.assert_close(with_adc["noise_actual"][..., 1], torch.full((1, 1, 4), 2*q))
    torch.testing.assert_close(out["noise_actual"][..., 1], torch.full((1, 1, 4), q))
    assert torch.all(out["noise_declared"] == 0)


def test_effective_quantization_uses_one_native_integer_grid(calibration):
    out = sensor_noise(torch.full((2, 4, 64, 64), .03), CFA, .00055, .0000011, calibration,
                       regime=["night", "day"], seed=25)
    steps = out["quantization_step"]*(16380-2112)
    torch.testing.assert_close(steps, steps.round(), atol=2e-6, rtol=0)
    codes = (out["raw"]*(16380-2112)).round().long()
    for p in range(4):
        period = steps[:, :, p].round().long()[:, :, None, None]
        assert torch.all(codes[..., p//2::2, p%2::2].remainder(period) == 0)


def test_signed_ordinary_observations(identity):
    out = sensor_noise(torch.zeros(2, 2, 64, 64), CFA, 0., .0004, identity, regime="day", seed=22)
    negative = out["raw"] < 0
    assert negative.any()
    assert torch.all(out["kind"][negative] == 0)


@pytest.mark.parametrize("kind", [1, 2, 3, 255])
def test_measurement_rejects_censored_and_invalid_samples(kind):
    marked = np.zeros((2, 64, 64), np.uint8)
    marked[1, 4, 7] = kind
    with pytest.raises(ValueError, match="censored or invalid"):
        measure_pair(np.ones((64, 64)), np.ones((64, 64)), np.ones((2, 4)), np.zeros((2, 4)), CFA, marked)


def test_bad_sensor_inputs(identity):
    with pytest.raises(ValueError, match="CFA"):
        sensor_noise(torch.ones(1, 1, 32, 32), [1, 1, 1, 1], .001, .001, identity, regime="day", seed=1)
    with pytest.raises(ValueError, match="finite and nonnegative"):
        sensor_noise(torch.ones(1, 1, 32, 32), CFA, -.001, .001, identity, regime="night", seed=1)
    with pytest.raises(ValueError, match="regime"):
        sensor_noise(torch.ones(1, 1, 32, 32), CFA, .001, .001, identity, regime=[2], seed=1)


@pytest.mark.parametrize("device", ("cpu", "mps"))
def test_sensor_noise_mixed_regime_fast_path_and_cache_mutation_safety(calibration, device):
    from copy import deepcopy

    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    dev = torch.device(device)
    clean = torch.linspace(0., .6, 4 * 3 * 32 * 32, device=dev).reshape(4, 3, 32, 32)
    clean[0, 0] = 0.  # exercise zero-rate branch alongside positive rates
    cfa = torch.tensor(CFA_PATTERNS, device=dev)
    alpha = torch.full((4, 3, 4), .0004, device=dev)
    beta = torch.full((4, 3, 4), .00001, device=dev)
    regime = torch.tensor([0, 1, 0, 1], device=dev)
    seeds = [101, 202, 303, 404]

    checked = sensor_noise(clean, cfa, alpha, beta, calibration, regime=regime, seed=seeds, _validate_inputs=True)
    unchecked = sensor_noise(clean, cfa, alpha, beta, calibration, regime=regime, seed=seeds, _validate_inputs=False)
    for key in ("raw", "kind", "noise_declared", "noise_actual", "quantization_step"):
        assert torch.equal(checked[key], unchecked[key]), key

    # Batched mixed-regime result matches individual single-regime streams bit-for-bit.
    for slot in range(4):
        single = sensor_noise(clean[slot:slot + 1], cfa[slot:slot + 1], alpha[slot:slot + 1], beta[slot:slot + 1],
                              calibration, regime=regime[slot:slot + 1], seed=[seeds[slot]])
        for key in ("raw", "kind", "noise_declared", "noise_actual"):
            assert torch.equal(checked[key][slot:slot + 1], single[key]), (slot, key)

    # Mutating a copied calibration must never return stale cached profile tensors.
    mutated = deepcopy(calibration)
    mutated["profiles"]["day"]["fit"]["variance_scale"] = {c: 2.5 for c in ("R", "G1", "G2", "B")}
    mutated["profiles"]["night"]["fit"]["green_coupling"] = 0.0
    alt = sensor_noise(clean, cfa, alpha, beta, mutated, regime=regime, seed=seeds)
    assert not torch.equal(checked["raw"], alt["raw"])
    assert not torch.equal(checked["noise_actual"], alt["noise_actual"])

    # Exact zero rate (clean=0, beta=0, unquantized) yields exact zero without NaNs.
    zero_out = sensor_noise(torch.zeros(2, 2, 16, 16, device=dev), cfa[:2], alpha[:2, :2],
                            torch.zeros(2, 2, 4, device=dev), calibration, regime=regime[:2],
                            seed=[7, 8], quantize=False)
    assert torch.isfinite(zero_out["raw"]).all()
    assert torch.equal(zero_out["raw"], torch.zeros_like(zero_out["raw"]))

