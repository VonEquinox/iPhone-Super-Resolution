"""Known radiance/geometry answers and acquisition/registration boundaries."""
from dataclasses import replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from n7.evidence import validate
from n7.noise import CFA_PATTERNS
from n7.pipeline import N7Pipeline
from n7.simulate import (REGISTRATION_STAGE, SENSOR_NOISE_STAGE, N7Simulator, SimulatorConfig,
                         assemble_sample, frontend_bounds, generate_observations, motion_at,
                         render_bayer, roi_origin, stage_seed, stage_seeds)


def quiet(**options):
    defaults = dict(native_size=32, context=0, render_margin=16, scene_family="natural",
                    camera_response=False, exposure_ev=0., night_probability=0., hdr_probability=0.,
                    deep_dark_probability=0., occlusion_probability=0., reference_event_probability=0.,
                    nonrigid_probability=0., coherent_jump_probability=0., motion_mode="zero", rotation_max=0.,
                    psf_sigma=(0., 0.), colour_shift_std=0., smear=False,
                    noise=False, quantize=False, registration_provider="ideal")
    defaults.update(options)
    return SimulatorConfig(**defaults)


def source(config, batch=1, value=.2, device="cpu"):
    return torch.full((batch, 3, config.source_side, config.source_side), value, device=device)


def same(a, b, path=""):
    if isinstance(a, torch.Tensor):
        assert a.shape == b.shape and a.dtype == b.dtype, path
        assert a.detach().cpu().numpy().tobytes() == b.detach().cpu().numpy().tobytes(), path
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            same(a[key], b[key], path+"/"+key)
    else:
        assert a == b


def close_partition(a, b, path=""):
    if isinstance(a, torch.Tensor):
        assert a.shape == b.shape and a.dtype == b.dtype, path
        if not a.is_floating_point():
            assert torch.equal(a, b), path
            return
        atol = {"/raw": 2e-3, "/clean_raw": 3e-6, "/confidence_target": 1e-4, "/support_frames": 2e-4,
                "/offset_directional_snr": 1e-4, "/registration_conditions/structure/normal": 1e-4,
                "/structure/normal": 1e-4}.get(path, 3e-6)
        torch.testing.assert_close(a, b, atol=atol, rtol=3e-6, msg=path)
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for key in a:
            close_partition(a[key], b[key], path+"/"+key)
    else:
        assert a == b, path


def test_sample_is_native_evidence_with_complete_supervision_and_context():
    config = SimulatorConfig(native_size=32, context=8)
    sample = N7Simulator(config).sample(source(config, 4), seed=9, source_linear=True)
    assert validate(sample) is sample
    assert sample["raw"].shape == (4, 7, 48, 48)
    assert sample["target"].shape == (4, 3, 96, 96)
    assert sample["flow_true"].shape == (4, 7, 3, 3, 2)
    assert sample["flow_true_cells"].shape == (4, 7, 24, 24, 2)
    assert sample["confidence_target"].shape == (4, 7, 3, 24, 24)
    assert sample["offset_target"].shape == (4, 7, 2, 24, 24)
    assert sample["target_valid"][..., 16:-16, 16:-16].all()
    assert not sample["target_valid"][..., :16, :].any()
    assert sample["metadata"]["optics"]["calibrated"] is True
    assert torch.equal(sample["noise_alpha"], sample["noise_declared"][..., 0])
    assert torch.equal(sample["noise_beta"], sample["noise_declared"][..., 1])
    assert (sample["noise_actual"] != sample["noise_declared"]).any()
    assert sample["sigma_alpha"].shape == sample["sigma_beta"].shape == (4, 3)
    assert torch.count_nonzero(sample["flow_true"][:, 0]) == 0
    assert torch.isfinite(sample["raw"]).all()


@pytest.fixture
def strict_determinism():
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=False)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_strict_determinism_lower_median_and_probability_cdf(strict_determinism, device):
    from n7.scenes import lower_median, probability_cdf

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    for values, expected in (([8., 1., 6., 3., 5.], 5.), ([9., 1., 5., 2.], 2.),
                             ([6., 3., 1., 3., 3., 5.], 3.)):
        result = lower_median(torch.tensor([values, values[::-1]], device=device))
        assert result.tolist() == [expected, expected]
    weights = torch.tensor([.25, 0., .125, .125, 0., .25, .25], device=device)
    assert probability_cdf(weights).tolist() == [.25, .25, .375, .5, .5, .75, 1.]


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("recipe", ("default", "stress"))
def test_strict_determinism_capture_assemble_and_sample(strict_determinism, device, recipe):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    config = SimulatorConfig(native_size=16, context=8, source_origin=(736, 992),
                             recipe=recipe, scene_family="natural", nonrigid_probability=1.,
                             night_probability=1., deep_dark_probability=1., hdr_probability=0.)
    calibration = None
    if recipe == "stress":
        from n7.tests.test_registration import v2_parameters

        calibration = v2_parameters()
        calibration["local"]["enabled"] = calibration["confidence"]["enabled"] = True
        calibration["frame"]["enabled"] = True
        calibration["region"].update(enabled=True, rates=[.5]*8)
    simulator = N7Simulator(config, registration_calibration=calibration)
    rgb = source(config, 2, device=device).requires_grad_()
    capture = simulator.capture(rgb, seed=42, source_linear=True)
    assembled = simulator.assemble(capture, provider="model")
    sampled = simulator.sample(rgb, seed=42, source_linear=True)
    for name, channels in (("confidence_target", 3), ("offset_target_limited", 2)):
        target = assembled[name]
        cells = config.observed_size//2
        assert target.shape == (2, 7, channels, cells, cells)
        assert target.dtype == torch.float32 and torch.isfinite(target).all()
        assert not target.requires_grad
    assert assembled["labels"]["nonrigid"].all()
    same(assembled, sampled)
    if recipe == "stress":
        assert sampled["flow"].shape == (2, 7, 2, 2, 2)
        assert sampled["reliability"].shape == (2, 7, 16, 16)
        assert sampled["flow"].dtype == sampled["reliability"].dtype == torch.float32
        assert not torch.equal(sampled["flow"], capture["flow_true"])
        assert ((sampled["reliability"] > 0) & (sampled["reliability"] < 1)).any()
        assert sampled["registration_metadata"]["provider"] == "model"
        assert sampled["metadata"]["registration_model"] == calibration["schema"]
        for slot, sample_id in enumerate((42, 43)):
            single = simulator.sample(rgb[slot:slot+1], seed=[sample_id], source_linear=True)
            if device == "cpu":
                close_partition(sample_slice(sampled, slot, 2), single)
            else:
                for name in ("flow", "reliability"):
                    same(sampled[name][slot:slot+1], single[name])


def test_model_provider_v1_matches_legacy_sampler():
    from n7.registration import SCHEMA, sample_registration

    config = quiet(source_origin=(320, 576), motion_mode="spread", registration_provider="model")
    simulator = N7Simulator(config)
    if simulator.registration_calibration.get("schema") == SCHEMA:
        pytest.skip("Installed calibration is v2")
    ids = [42, 519]
    capture = simulator.capture(source(config, 2), seed=ids, source_linear=True)
    actual = simulator.assemble(capture)
    expected = sample_registration(capture["flow_true"], capture["structure"],
                                   seed=[stage_seed(value, REGISTRATION_STAGE) for value in ids],
                                   parameters=simulator.registration_calibration)
    assert (expected["reliability"][:, 1:] > 0).any()
    for name in ("flow", "reliability"):
        same(actual[name], expected[name])


def legacy_upsample_x(image):
    taps = torch.arange(-7, 9, device=image.device, dtype=torch.float32)
    distance = .5-taps
    kernel = torch.sinc(distance)*torch.sinc(distance/8)*(distance.abs() < 8)
    kernel = kernel/kernel.sum()
    moment = .5-(kernel*taps).sum()
    kernel[7] -= moment
    kernel[8] += moment
    width = image.shape[-1]
    padded = F.pad(image, (7, 8, 0, 0), mode="replicate")
    result = image.clone()
    for tap in range(16):
        result += kernel[tap]*(padded[..., tap:tap+width]-image)
    return torch.stack((image, result), -1).flatten(-2)


def legacy_cubic(image, x, y, colour=None, *, layer=None, **_kwargs):
    batch, channels, height, width = image.shape
    x, y = x.clamp(0, width-1), y.clamp(0, height-1)
    ix, iy = x.floor().long(), y.floor().long()

    def weights(phase):
        cubic = phase**3
        return torch.stack((-.5*phase+phase*phase-.5*cubic, 1-2.5*phase*phase+1.5*cubic,
                            .5*phase+2*phase*phase-1.5*cubic, -.5*phase*phase+.5*cubic), -1)

    wx, wy = weights(x-ix), weights(y-iy)
    flat = image.flatten(2)
    offset = 0
    if colour is not None:
        offset = colour*height*width
        flat, channels = image.reshape(batch, 1, -1), 1

    def read(address):
        return flat.gather(2, address.reshape(batch, 1, -1).expand(-1, channels, -1)).reshape(
            batch, channels, *address.shape[1:])

    centre = read(iy*width+ix+offset)
    columns = (ix[..., None]+torch.arange(-1, 3, device=image.device)).clamp(0, width-1)
    result = centre.clone()
    for row in range(4):
        address = (iy+row-1).clamp(0, height-1)*width+offset
        taps = read(address[..., None]+columns)
        result += ((taps-centre[..., None])*wx[:, None]).sum(-1)*wy[:, None, ..., row]
    if layer is not None:
        return torch.where(layer[:, None], result[:, 3:], result[:, :3])
    return result


def legacy_filter_optics(image, sigma, shift, stride=2, *, kernels=None):
    horizontal, vertical = kernels
    height, width = image.shape[-2]-15, image.shape[-1]-15
    centre = image[..., 7:7+width:stride]
    row = centre.clone()
    for tap in range(16):
        row += horizontal[..., tap, None, None]*(image[..., tap:tap+width:stride]-centre)
    centre = row[..., 7:7+height:stride, :]
    result = centre.clone()
    for tap in range(16):
        result += vertical[..., tap, None, None]*(row[..., tap:tap+height:stride, :]-centre)
    return result


@pytest.mark.parametrize("family,night", (("natural", False), ("analytic", True), ("flat", False), ("bright_window", True)))
def test_native_sampling_and_upsampling_against_legacy(family, night, strict_determinism):
    import n7.simulate as simulation
    from n7.tests.test_registration import v2_parameters

    config = SimulatorConfig(native_size=32, context=0, source_origin=(736, 992), scene_family=family,
                             night_probability=float(night), nonrigid_probability=.5,
                             reference_event_probability=.5, stripe_rows=8)
    parameters = v2_parameters()
    parameters["bias"]["enabled"] = True
    simulator = N7Simulator(config, registration_calibration=parameters)
    side = config.source_side
    rgb = .2+.5*torch.rand((2, 3, side, side), generator=torch.Generator().manual_seed(37))
    options = dict(seed=[71053, 10000], source_linear=True, provider="model")
    def legacy_kernels(sigma, shift):
        return tuple(simulation._optical_kernel(sigma, shift[..., axis]) for axis in range(2))

    with (patch.object(simulation, "_sample_cubic", legacy_cubic),
          patch.object(simulation, "_upsample_x", legacy_upsample_x),
          patch.object(simulation, "_optics_kernels", legacy_kernels),
          patch.object(simulation, "_filter_optics", legacy_filter_optics)):
        before = simulator.sample(rgb, **options)
    after = simulator.sample(rgb, **options)
    limits = dict(clean_raw=(1e-5, 1e-6), target=(0, 0), flow=(0, 0),
                  flow_true=(0, 0), offset_target=(0, 0), offset_target_limited=(0, 0),
                  confidence_target=(4e-4, 1e-5))
    for key, (peak, rms) in limits.items():
        difference = (after[key]-before[key]).double()
        measured = float(difference.abs().max()), float(difference.square().mean().sqrt())
        print(f"{family}/{night} {key} max={measured[0]:.9g} rms={measured[1]:.9g}")
        assert measured[0] <= peak and measured[1] <= rms, (key, measured)
    # torch.poisson uses PTRS acceptance-rejection, so a 1-ULP clean_raw rounding
    # difference can flip a single pixel's rejection branch and smear over its 7x7
    # correlated-noise kernel (<0.5% of pixels); the remaining >99.5% stay <= 2e-3.
    raw_diff = (after["raw"] - before["raw"]).double().abs()
    raw_outliers = float((raw_diff > 2e-3).float().mean())
    raw_rms = float(raw_diff.square().mean().sqrt())
    assert raw_outliers <= 5e-3 and raw_rms <= 5e-4 and float(raw_diff.max()) <= 2e-2, (
        raw_outliers, raw_rms, float(raw_diff.max()))
    snr_diff = (after["offset_directional_snr"] - before["offset_directional_snr"]).double().abs()
    snr_limit = .1 + 1e-4 * before["offset_directional_snr"].double().abs()
    snr_rms = float(snr_diff.square().mean().sqrt())
    assert bool((snr_diff <= snr_limit).all()) and snr_rms <= 1e-2, (
        float((snr_diff - snr_limit).max()), snr_rms)
    for key in ("kinds", "cfa", "confidence_valid"):
        same(after[key], before[key])
    ov_diff = after["offset_valid"] != before["offset_valid"]
    if bool(ov_diff.any()):
        # A 1-ULP clean_raw rounding difference can move a cell across the hard snr > 4 cutoff.
        assert float(ov_diff.float().mean()) <= 1e-3
        assert bool(((before["offset_directional_snr"][ov_diff] - 4.).abs() < 1e-3).all())


def test_benchmark_profile_reports_substages_and_counts_host_device_traffic():
    from measurements.simulation_checks import benchmark_stages, benchmark_trace_counts

    config = quiet(native_size=16, registration_provider="model")
    simulator = N7Simulator(config)
    stages = benchmark_stages(simulator, source(config), True, 42, torch.device("cpu"), profile=True)
    assert 0 < stages["model_registration"] <= stages["assemble"] <= stages["sample"]
    assert 0 < stages["render.sample_scene"] <= stages["render_bayer"]
    assert 0 < stages["labels.select_observations"] <= stages["radiometric_targets"]
    counts = benchmark_trace_counts([
        dict(cat="hip_runtime", name="hipStreamSynchronize"),
        dict(cat="hip_runtime", name="hipMemcpyAsync"),
        dict(cat="hip_runtime", name="hipMemcpy"),
        dict(cat="gpu_memcpy", name="Memcpy HtoD (Pageable -> Device)", args={"bytes": 144}),
        dict(cat="gpu_memcpy", name="Memcpy DtoH (Device -> Pinned)", args={"Bytes": 16}),
        dict(cat="gpu_memcpy", name="Memcpy DtoH (Device -> Pinned)"),
        dict(cat="gpu_memcpy", name="Memcpy DtoD", args={"bytes": 1000}),
    ])
    assert counts["runtime_sync_calls"] == counts["blocking_memcpy_api_calls"] == 1
    assert counts["host_device_copies"] == {
        "h2d": dict(calls=1, bytes=144, calls_without_byte_count=0),
        "d2h": dict(calls=2, bytes=16, calls_without_byte_count=1),
    }


def test_benchmark_times_unaccepted_v2_and_training_boundary(tmp_path, monkeypatch):
    from PIL import Image
    from measurements.simulation_checks import main
    from n7.tests.test_registration import v2_parameters

    config = SimulatorConfig(native_size=16)
    Image.new("RGB", (config.source_side, config.source_side), (123, 87, 65)).save(tmp_path/"source.png")
    calibration = tmp_path/"v2.json"
    calibration.write_text(json.dumps(v2_parameters()))
    report = tmp_path/"timing.json"
    monkeypatch.delenv("N7_CHECK_OUTPUT", raising=False)
    monkeypatch.setattr(sys, "argv", ["simulation_checks", "benchmark", "--profile", "--size", "16",
                                    "--batch", "1", "--repeats", "1", "--strict-determinism", "--sources", str(tmp_path),
                                    "--render-stripe-rows", "8", "--label-stripe-cells", "4",
                                    "--timing-registration-calibration", str(calibration), "--report", str(report)])
    assert main() == 0
    row, = json.loads(report.read_text())
    assert row["timing_only"] and not row["acceptance_evidence"]
    assert row["deterministic_algorithms"]
    assert row["registration_model"] == v2_parameters()["schema"]
    assert row["registration_calibration_sha256"] == sha256(calibration.read_bytes()).hexdigest()
    assert 0 < row["stages"]["period_lags"] <= row["stages"]["raw_primitives"]
    assert (row["render_stripe_rows"], row["label_stripe_cells"]) == (8, 4)
    timings = row["training_assemble"]
    assert timings["synchronized_seconds"] >= sum(timings["host_enqueue_seconds"].values())
    assert timings["source_transfers"] == 0


def test_reference_query_elision_requires_zero_reference_residual():
    import n7.simulate as simulation

    config = quiet(native_size=16, smear=True)
    simulator = N7Simulator(config)
    capture = simulator.capture(source(config), seed=41, source_linear=True)
    ideal = simulator.assemble(capture)
    flow = ideal["flow"].clone()
    flow[:, 0, ..., 0] = .25
    for delivery, groups in ((ideal["flow"], 25), (flow, 28)):
        with patch.object(simulation, "_reference_queries", wraps=simulation._reference_queries) as query:
            assembled = simulator.assemble(capture, provider="external", flow=delivery, reliability=ideal["reliability"])
        assert query.call_count == 1
        assert query.call_args.args[1].numel() == 2*groups*(2*config.native_size)**2
        if groups == 25:
            same(assembled["confidence_target"], ideal["confidence_target"])
            same(assembled["offset_directional_snr"], ideal["offset_directional_snr"])


def test_benchmark_png_selection_skips_small_images_without_changing_crop_addresses(tmp_path):
    from types import SimpleNamespace
    from PIL import Image
    from measurements.simulation_checks import PngSources, benchmark_sources

    Image.new("RGB", (23, 24), "red").save(tmp_path/"a.png")
    Image.new("RGB", (15, 24), "green").save(tmp_path/"b.png")
    Image.new("RGB", (24, 21), "blue").save(tmp_path/"c.png")
    args = SimpleNamespace(data=None, sources=tmp_path, seed=17)
    dataset, indices, skipped = benchmark_sources(args, 16, 3)
    assert indices == [0, 2, 3]
    assert skipped == [dict(file="b.png", width=15, height=24, required_side=16)]
    original = PngSources(tmp_path, 16, args.seed)
    for address in indices:
        same(dataset[address], original[address])
    assert benchmark_sources(args, 32, 3)[1] == []


@pytest.mark.parametrize("coloured", (False, True))
@pytest.mark.parametrize("cartesian", (False, True))
def test_cubic_benchmark_candidates_preserve_fp32_interpolation(coloured, cartesian):
    from functools import partial
    from measurements.simulation_checks import (cubic_gather16, cubic_neighbourhoods, cubic_rows_nhwc,
                                                cubic_separable, cubic_unfolded)
    from n7.simulate import _sample_cubic

    image = torch.rand((3, 3, 9, 11), generator=torch.Generator().manual_seed(19))*1.7-.2
    x = torch.tensor([-1.75, .35, 4.5, 9.75, 12.25])[None, None, :].expand(3, 6, 5).clone()
    y = torch.tensor([-2.25, 2.25, 8.5, -1.25, 5.125, 10.5])[None, :, None].expand_as(x).clone()
    if not cartesian:
        x += y*.16
        y -= x*.12
    colour = torch.arange(x.numel()).reshape_as(x) % 3 if coloured else None
    expected = _sample_cubic(image, x, y, colour)
    corner = image[..., 0, 0]
    if coloured:
        corner = corner.gather(1, colour[:, 0, :1])
    torch.testing.assert_close(expected[..., 0, 0], corner, atol=0, rtol=0)
    nhwc = lambda rgb: rgb.permute(0, 2, 3, 1).contiguous()
    candidates = [
        (lambda rgb: rgb, partial(cubic_gather16, int32=False)),
        (lambda rgb: rgb, cubic_gather16),
        (nhwc, partial(cubic_gather16, nhwc=True)),
        (nhwc, cubic_rows_nhwc),
        (cubic_neighbourhoods, cubic_unfolded),
    ]
    if cartesian:
        candidates.append((lambda rgb: rgb, partial(cubic_separable, groups=2)))
    tolerance = 2e-6*float(expected.abs().max())
    order = [2, 0, 1]
    for prepare, interpolate in candidates:
        actual = interpolate(prepare(image), x, y, colour)
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=0)
        same(actual, interpolate(prepare(image), x, y, colour))
        for index in range(3):
            selection = slice(index, index+1)
            band = None if colour is None else colour[selection]
            same(actual[selection], interpolate(prepare(image[selection]), x[selection], y[selection], band))
        band = None if colour is None else colour[order]
        same(actual[order], interpolate(prepare(image[order]), x[order], y[order], band))


def test_registration_calibration_binds_file_bytes_or_caller_verified_digest(tmp_path):
    import hashlib
    import json

    from n7.registration import SCHEMA, model_registration
    from n7.simulate import CALIBRATION, model_registration as compatibility_provider
    from n7.tests.test_registration import v2_parameters

    assert compatibility_provider is model_registration
    default = N7Simulator(quiet())
    assert default.registration_calibration_sha256 == hashlib.sha256((CALIBRATION/"registration.json").read_bytes()).hexdigest()

    parameters = v2_parameters()
    path = tmp_path/"registration.json"
    path.write_bytes((json.dumps(parameters, indent=2)+"\n").encode())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    config = quiet(native_size=16)
    from_path = N7Simulator(config, registration_calibration=path, registration_calibration_sha256=digest)
    from_dict = N7Simulator(config, registration_calibration=parameters, registration_calibration_sha256=digest.upper())
    unhashed = N7Simulator(config, registration_calibration=parameters)
    assert unhashed.registration_calibration_sha256 is None

    path.write_bytes(json.dumps(parameters).encode())
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        N7Simulator(config, registration_calibration=path, registration_calibration_sha256=digest)
    parameters["schema"] = "caller mutation"
    capture = from_path.capture(source(config), seed=19, source_linear=True)
    assert capture["metadata"]["registration_model"] == SCHEMA
    assert capture["metadata"]["registration_calibration_sha256"] == digest
    expected = from_path.assemble(capture, provider="model")
    actual = from_dict.assemble(capture, provider="model")
    same(actual, expected)
    for key in ("metadata", "registration_metadata"):
        assert actual[key]["registration_model"] == SCHEMA
        assert actual[key]["registration_calibration_sha256"] == digest
    from_path.registration_calibration = default.registration_calibration
    reassembled = from_path.assemble(capture)
    for key in ("metadata", "registration_metadata"):
        assert reassembled[key]["registration_calibration_sha256"] is None
        assert reassembled[key]["registration_model"] == default.registration_calibration["schema"]


@pytest.mark.parametrize("schema", (None, "n7-registration-error-v2", "unknown"))
def test_registration_calibration_rejects_missing_and_unknown_schema(schema):
    calibration = {} if schema is None else {"schema": schema}
    with pytest.raises(ValueError, match="unsupported registration calibration schema"):
        N7Simulator(quiet(), registration_calibration=calibration)


def test_lower_median_rejects_nan_in_any_row():
    from n7.scenes import lower_median

    values = torch.tensor([[1., 2., 3.], [1., 2., float("nan")]])
    with pytest.raises(ValueError, match="NaN"):
        lower_median(values)


def test_zero_motion_noise_aperture_known_answer_and_mixed_cfa():
    config = quiet()
    rgb = source(config, 16)
    # The four subpixel midpoints have the independent known average .30.
    # Colours scale it to .30/.45/.60; no renderer is used as the oracle.
    for y, x, level in ((0, 0, .1), (0, 1, .2), (1, 0, .3), (1, 1, .6)):
        rgb[..., y::2, x::2] = level*torch.tensor([1., 1.5, 2.])[None, :, None, None]
    # Keep the source contract [0,1] while retaining different CFA values.
    rgb[:, 2] *= .75
    sample = N7Simulator(config).sample(rgb, seed=21, source_linear=True)
    assert torch.unique(sample["cfa"], dim=0).shape[0] == 4
    expected = torch.tensor([.30, .45, .45])
    for phase in range(4):
        answer = expected[sample["cfa"][:, phase]][:, None, None, None]
        torch.testing.assert_close(sample["raw"][..., phase//2::2, phase%2::2],
                                   answer.expand(16, 7, 16, 16), atol=1.5e-7, rtol=0)
    m = 2*config.render_margin
    assert torch.equal(sample["target"], rgb[..., m:-m, m:-m])
    assert not sample["kinds"].any()


def planar_scene(size=64, context=16, batch=1):
    axis = torch.arange(2*size+4*context)/2-.25-context
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack((.2+.004*xx, .2+.004*yy, .2+.002*xx+.002*yy))[None].expand(batch, -1, -1, -1).clone()


def known_motion(batch=1, size=64):
    translation = torch.zeros(batch, 7, 2)
    translation[:, 1:] = torch.tensor([.75, -.375])
    return dict(translation=translation, affine=torch.eye(2)[None, None].expand(batch, 7, 2, 2).clone(),
                pivot=((size-1)/2, (size-1)/2))


@pytest.mark.parametrize("dense", (False, True))
def test_known_translation_and_pixelwise_field_render_to_1e4_native_pixel(dense):
    size, context = 64, 16
    motion = known_motion(batch=4, size=size)
    cfa = torch.tensor(CFA_PATTERNS)
    if dense:
        yy, xx = torch.meshgrid(torch.arange(-16, 80).float(), torch.arange(-16, 80).float(), indexing="ij")
        local = torch.stack((.025*xx, -.02*yy))[None, None].expand(4, 7, -1, -1, -1).clone()
        local[:, 0] = 0
        motion.update(local=local, local_origin=(-16, -16), local_step=1.)
    rendered = render_bayer(planar_scene(size, context, 4), motion, cfa, native_size=size, context=context)
    y, x = torch.meshgrid(torch.arange(size).float(), torch.arange(size).float(), indexing="ij")
    rx, ry = (x-.75)/(1.025 if dense else 1), (y+.375)/(.98 if dense else 1)
    answer = torch.stack((.2+.004*rx, .2+.004*ry, .2+.002*rx+.002*ry))
    error_native = 0.
    for b in range(4):
        for phase in range(4):
            colour = int(cfa[b, phase])
            expected = answer[colour, phase//2::2, phase%2::2][2:-2, 2:-2]
            actual = rendered[b, 1:, phase//2::2, phase%2::2][..., 2:-2, 2:-2]
            error_native = max(error_native, float((actual-expected).abs().max())/.004)
    assert error_native < 1e-4
    for step, offset in ((16, 7.5), (2, .5)):
        y, x = torch.meshgrid(torch.arange(size//step)*step+offset, torch.arange(size//step)*step+offset, indexing="ij")
        truth = motion_at(motion, x, y)
        expected = torch.stack((.75+(.025*x if dense else torch.zeros_like(x)),
                                -.375+(-.02*y if dense else torch.zeros_like(y))), -1)
        torch.testing.assert_close(truth[:, 1:], expected[None, None].expand_as(truth[:, 1:]), atol=1e-6, rtol=0)


def test_capture_true_nodes_use_reference_to_source_affine_not_an_area_average():
    config = quiet(native_size=64, full_size=(64, 64), motion_mode="spread", rotation_max=.0035)
    sample = N7Simulator(config).capture(planar_scene(64), seed=82, source_linear=True)
    motion = sample["motion"]
    t, a, pivot = motion["translation"], motion["affine"], 31.5
    yy, xx = torch.meshgrid(torch.arange(4)*16+7.5, torch.arange(4)*16+7.5, indexing="ij")
    points = torch.stack((xx, yy), -1)
    expected = torch.einsum("bfij,hwj->bfhwi", a, points-pivot)+pivot+t[:, :, None, None]-points
    torch.testing.assert_close(sample["flow_true"], expected, atol=5e-6, rtol=0)
    # An independent matrix inverse gives the radiance of every observed CFA site.
    yy, xx = torch.meshgrid(torch.arange(64).float(), torch.arange(64).float(), indexing="ij")
    points = torch.stack((xx, yy), -1)
    inverse = torch.linalg.inv(a)
    ref = torch.einsum("bfij,bfhwj->bfhwi", inverse, points[None, None]-pivot-t[:, :, None, None])+pivot
    answer = torch.stack((.2+.004*ref[..., 0], .2+.004*ref[..., 1], .2+.002*ref[..., 0]+.002*ref[..., 1]), 2)
    for phase in range(4):
        expected = answer[:, :, sample["cfa"][0, phase], phase//2::2, phase%2::2]
        assert float((sample["clean_raw"][..., phase//2::2, phase%2::2]-expected).abs().max())/.004 < 1e-4


def test_relocating_an_identical_scene_to_an_interior_crop_preserves_subpixel_samples():
    motion = known_motion(batch=4)
    cfa = torch.tensor(CFA_PATTERNS)
    rgb = planar_scene(batch=4)
    first = render_bayer(rgb, motion, cfa, native_size=64, context=16)
    relocated = dict(motion, pivot=(motion["pivot"][0]+2048, motion["pivot"][1]+1024))
    second = render_bayer(rgb, relocated, cfa, native_size=64, context=16, source_origin=(1024, 2048))
    assert torch.equal(first, second)


def test_small_translation_in_a_large_sensor_corner_keeps_native_precision():
    motion = known_motion()
    motion["pivot"] = (2015.5, 1511.5)
    motion["translation"][:, 1:] = torch.tensor([.123456, -.234567])
    raw = render_bayer(planar_scene(), motion, torch.tensor([CFA_PATTERNS[0]]), native_size=64, context=16)
    y, x = torch.meshgrid(torch.arange(64).float(), torch.arange(64).float(), indexing="ij")
    expected = .2+.004*(x-.123456)
    error = float((raw[:, 1:, 0::2, 0::2]-expected[0::2, 0::2]).abs().max())/.004
    print("large-sensor corner linear-ramp displacement error", error)
    assert error < 1e-4


def test_insufficient_clean_context_includes_the_optical_footprint_in_validity():
    motion = known_motion(size=16)
    motion["translation"][:, 1:, 0] = 2.
    motion["translation"][:, 1:, 1] = 0.
    _, valid = render_bayer(planar_scene(16, 2), motion, torch.tensor([CFA_PATTERNS[0]]),
                            native_size=16, context=2, psf_sigma=torch.full((1, 3), .5), return_valid=True)
    # Four native pixels of optical taps plus four of scene interpolation
    # context exceed this deliberately insufficient two-pixel source margin.
    expected = torch.zeros_like(valid)
    expected[:, 0, 6:10, 6:10] = True
    expected[:, 1:, 6:10, 8:12] = True
    assert torch.equal(valid, expected)


def test_strong_local_motion_retains_static_background_and_pixel_scale_deformation():
    from n7.simulate import _local_at

    config = quiet(native_size=96, source_origin=(736, 992), motion_mode="spread", nonrigid_probability=1.)
    simulator = N7Simulator(config)
    # A deliberate stress configuration, without editing the calibrated file.
    simulator.motion_calibration["nonrigid"]["strong_probability"] = 1.
    sample = simulator.sample(source(config, 4), seed=617, source_linear=True)
    assert sample["labels"]["strong_nonrigid"].all()
    moving = sample["local_motion_mask"][:, 1:]
    y, x = torch.meshgrid(*(torch.arange(7.5, length, 16) for length in config.sensor_size), indexing="ij")
    ux, uy = _local_at(sample["motion"], x.expand(4, 7, -1, -1), y.expand(4, 7, -1, -1))
    magnitude = (ux[:, 1:].square()+uy[:, 1:].square()).sqrt()
    over_one = (magnitude > 1).float().mean()
    static = (magnitude <= .05).float().mean()
    print(f"strong local motion: blocks>1px={float(over_one):.5f}, static_background={float(static):.5f}")
    assert .2 < over_one < .6
    assert static > .15 and moving.any()
    assert not sample["frame_trust"][:, 1:].permute(0, 1, 3, 4, 2)[moving].any()


def test_reference_truth_excludes_support_occluders_and_trust_matches_each_colour():
    config = quiet(native_size=64, occlusion_probability=1., hard_occlusion_probability=1.)
    sample = N7Simulator(config).sample(source(config, 4), seed=73, source_linear=True)
    torch.testing.assert_close(sample["target"], torch.full_like(sample["target"], .2), atol=1e-7, rtol=0)
    assert (sample["occlusion_alpha"][:, 1:] > 0).any()
    assert not sample["occlusion_alpha"][:, 0].any()
    blocked = F.pixel_unshuffle(sample["occlusion_alpha"].flatten(0, 1)[:, None], 2).reshape(4, 7, 4, 32, 32).bool()
    for colour in range(3):
        expected = ~torch.any(blocked & (sample["cfa"] == colour)[:, None, :, None, None], 2)
        assert torch.equal(sample["frame_trust"][:, :, colour], expected)
    assert not sample["offset_target"].any()


def test_reference_foreground_belongs_to_target_and_absent_supports_are_untrusted():
    config = quiet(native_size=64, reference_event_probability=1.)
    sample = N7Simulator(config).sample(source(config, 2), seed=17, source_linear=True)
    mask = sample["reference_mask"].expand_as(sample["target"])
    assert mask.any() and (sample["target"][mask]-.2).abs().max() > .02
    cells = F.max_pool2d(sample["reference_mask"].float(), 4, stride=4).bool()[:, 0]
    for b in range(2):
        absent = ~sample["reference_presence"][b]
        present = sample["reference_presence"][b]
        assert torch.equal(sample["clean_raw"][b, present], sample["clean_raw"][b, :1].expand(int(present.sum()), -1, -1))
        torch.testing.assert_close(sample["clean_raw"][b, absent], torch.full_like(sample["clean_raw"][b, absent], .2), atol=1e-7, rtol=0)
        assert not sample["frame_trust"][b][absent][:, :, cells[b]].any()
    assert sample["frame_trust"][:, 0].all()


def test_per_colour_white_clamp_preserves_saturated_supervision_and_kinds():
    config = quiet(exposure_ev=1., white_level=(.7, 1., 1.3))
    rgb = source(config, 4)
    rgb[:] = torch.tensor([.2, .6, .8])[None, :, None, None]
    sample = N7Simulator(config).sample(rgb, seed=4, source_linear=True)
    expected = torch.tensor([.4, 1., 1.3])
    torch.testing.assert_close(sample["target"], expected[None, :, None, None].expand_as(sample["target"]), atol=1e-7, rtol=0)
    assert sample["target_valid"].all()
    for phase in range(4):
        colour = sample["cfa"][:, phase]
        torch.testing.assert_close(sample["raw"][..., phase//2::2, phase%2::2],
                                   expected[colour][:, None, None, None].expand(4, 7, 16, 16), atol=1e-7, rtol=0)
        assert torch.equal(sample["kinds"][..., phase//2::2, phase%2::2], (colour != 0).to(torch.uint8)[:, None, None, None].expand(4, 7, 16, 16))


def test_independent_chroma_is_red_blue_opponent_and_green_constant():
    config = quiet(native_size=64, scene_family="analytic", chroma_probability=1.)
    sample = N7Simulator(config).sample(source(config, 4), seed=31, source_linear=True)
    rgb = sample["target"]
    centered = rgb-rgb.mean((-1, -2), keepdim=True)
    assert sample["labels"]["independent_chroma"].all()
    assert centered[:, 0].std() > .005
    assert centered[:, 1].abs().max() < 1e-7
    assert (centered[:, 0]+centered[:, 2]).abs().max() < 1e-7


def test_partial_clipping_has_both_sides_for_all_sampled_edge_directions():
    config = quiet(scene_family="analytic", chroma_probability=0., partial_clip_probability=1.)
    sample = N7Simulator(config).sample(source(config, 32), seed=73, source_linear=True)
    assert sample["labels"]["partial_clip"].all()
    assert (sample["target"] == 1).flatten(1).any(1).all()
    assert (sample["target"] < .05).flatten(1).any(1).all()


def test_deep_dark_median_uses_the_observed_window_and_reacquires_noise():
    config = quiet(night_probability=1., deep_dark_probability=1., noise=True, quantize=True)
    rgb = source(config, 8, value=.01)
    m = 2*config.render_margin
    rgb[..., m:-m, m:-m] = .4
    sample = N7Simulator(config).sample(rgb, seed=21, source_linear=True)
    after, requested = sample["metadata"]["green_median_after"], sample["metadata"]["green_requested"]
    torch.testing.assert_close(after, requested, atol=1e-8, rtol=0)
    assert ((after >= .0005) & (after <= .006)).all()
    # Read noise remains at the night sensor's scale; scaling a noisy bright
    # acquisition down would make this variance hundreds of times smaller.
    error = sample["raw"][:, 0]-after[:, None, None]
    assert error.var() > 4e-7


def test_seed_reproducibility_two_steps_and_functional_api_do_not_change_rng():
    config = SimulatorConfig(native_size=32, context=0)
    simulator = N7Simulator(config)
    rgb = source(config, 3)
    before = torch.random.get_rng_state().clone()
    first = simulator.sample(rgb, seed=318, source_linear=True)
    capture = generate_observations(rgb, config=config, seed=318, source_linear=True)
    second = assemble_sample(capture, config=config)
    same(first, second)
    assert torch.equal(before, torch.random.get_rng_state())
    assert torch.equal(rgb, source(config, 3))
    other = simulator.sample(rgb, seed=319, source_linear=True)
    assert not torch.equal(first["raw"], other["raw"])
    assert not torch.equal(first["flow"], other["flow"])


def test_external_arrays_are_authoritative_and_residual_is_truth_minus_delivered():
    config = quiet()
    simulator = N7Simulator(config)
    capture = simulator.capture(source(config), seed=44, source_linear=True)
    flow = torch.zeros_like(capture["flow_true"])
    flow[:, 1:, ..., 0] = 100.
    reliability = torch.linspace(0, 1, 7*16*16).reshape(1, 7, 16, 16)
    raw_before = capture["raw"].clone()
    sample = simulator.assemble(capture, provider="external", flow=flow, reliability=reliability)
    assert sample["flow"] is flow and sample["reliability"] is reliability
    assert torch.equal(sample["raw"], raw_before)
    assert not sample["offset_target"][:, 0].any()
    assert (sample["offset_target"][:, 1:, 0] == -100).all()
    assert not sample["offset_target"][:, :, 1].any()
    assert not sample["frame_trust"][:, 1:].any()
    again = simulator.assemble(capture, provider="external", flow=flow.numpy(), reliability=reliability.numpy())
    assert torch.equal(again["flow"], flow) and torch.equal(again["reliability"], reliability)


def test_frontend_boundary_is_block_lookup_then_five_by_five_minimum():
    flow = torch.zeros(1, 7, 2, 2, 2)
    flow[:, 1:, ..., 0] = 7
    full = frontend_bounds(flow, source_origin=(0, 0), full_size=(32, 32), shape=(32, 32))
    assert full[:, 0].all()
    assert full[:, 1:, :, :11].all()
    assert not full[:, 1:, :, 11:].any()
    interior = frontend_bounds(flow, source_origin=(32, 32), full_size=(128, 128), shape=(32, 32))
    assert interior.all()


def test_replaceable_provider_receives_physical_frame_and_crop_context():
    config = quiet(source_origin=(32, 64), full_size=(2048, 2048))
    simulator = N7Simulator(config)
    capture = simulator.capture(source(config), seed=30, source_linear=True)
    seen = {}
    def provider(observed, **options):
        seen.update(options)
        return dict(flow=observed["flow_true"], reliability=torch.ones(1, 7, 16, 16))
    sample = simulator.assemble(capture, provider=provider)
    assert seen["full_size"] == (2048, 2048) and seen["source_origin"] == (32, 64)
    assert seen["motion"] is capture["motion"]
    assert sample["reliability"].min() == 1


def test_stripe_rendering_preserves_acquisition_within_roundoff():
    config = SimulatorConfig(native_size=32, context=0, nonrigid_probability=1., stripe_rows=8, label_stripe_cells=4)
    rgb = source(config, 2)
    first = N7Simulator(config).sample(rgb, seed=45, source_linear=True)
    second = N7Simulator(replace(config, stripe_rows=64, label_stripe_cells=32)).sample(rgb, seed=45, source_linear=True)
    close_partition(first, second)


@pytest.mark.parametrize("device", ("cpu", "mps", "cuda"))
def test_acquisition_is_fp32_under_autocast_on_available_devices(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    config = SimulatorConfig(native_size=32, context=0, nonrigid_probability=1.)
    simulator = N7Simulator(config)
    rgb = source(config, 2, device=device)
    baseline = simulator.sample(rgb, seed=94, source_linear=True)
    dtype = torch.bfloat16 if device == "cpu" else torch.float16
    with torch.autocast(device_type=device, dtype=dtype):
        observed = simulator.sample(rgb, seed=94, source_linear=True)
    same(baseline, observed)
    for key in ("raw", "target", "flow", "reliability", "noise_alpha", "noise_actual", "offset_target"):
        assert observed[key].dtype == torch.float32


def test_mixed_uint8_srgb_and_float_linear_encoding():
    config = quiet()
    simulator = N7Simulator(config)
    u8 = torch.full((2, 3, config.source_side, config.source_side), 128, dtype=torch.uint8)
    encoded = simulator.sample(u8, seed=3)
    expected = ((128/255+.055)/1.055)**2.4
    torch.testing.assert_close(encoded["target"], torch.full_like(encoded["target"], expected), atol=1e-7, rtol=0)
    rgb = u8.float()/255
    sample = simulator.sample(rgb, seed=3, source_linear=torch.tensor([False, True]))
    torch.testing.assert_close(sample["target"][0], encoded["target"][0], atol=0, rtol=0)
    torch.testing.assert_close(sample["target"][1], torch.full_like(sample["target"][1], 128/255), atol=0, rtol=0)
    with pytest.raises(ValueError):
        simulator.sample(u8, seed=3, source_linear=True)


def test_global_default_double_precision_does_not_change_acquisition_precision():
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        config = SimulatorConfig(native_size=32, context=0, nonrigid_probability=1.)
        sample = N7Simulator(config).sample(source(config, 2), seed=94, source_linear=True)
        for key in ("raw", "target", "flow", "noise_alpha", "noise_actual", "camera_to_linear", "offset_target"):
            assert sample[key].dtype == torch.float32, key
    finally:
        torch.set_default_dtype(previous)


def test_training_import_and_acquisition_do_not_require_preparation_libraries():
    program = '''
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('scipy', 'h5py', 'tifffile'):
            raise ImportError('preparation-only dependency forbidden: '+fullname)
sys.meta_path.insert(0, Block())
import torch
from n7.simulate import N7Simulator, SimulatorConfig
torch.set_num_threads(2)
c = SimulatorConfig(native_size=16, context=0)
s = N7Simulator(c).sample(torch.full((1,3,c.source_side,c.source_side),.2), seed=13, source_linear=True)
assert s['raw'].shape == (1,7,16,16)
print('torch-only acquisition passed')
'''
    result = subprocess.run([sys.executable, "-B", "-c", program], cwd=Path(__file__).resolve().parents[2],
                            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), capture_output=True, text=True)
    assert result.returncode == 0, result.stdout+result.stderr
    assert "torch-only acquisition passed" in result.stdout


def test_cpu_training_batch_timing_is_reported():
    config = SimulatorConfig(native_size=256, context=16)
    simulator = N7Simulator(config)
    rgb = source(config, 2)
    start = time.perf_counter()
    sample = simulator.sample(rgb, seed=19, source_linear=True)
    seconds = time.perf_counter()-start
    print(f"CPU training acquisition B=2 core=256 context=16 raw={tuple(sample['raw'].shape)} seconds={seconds:.4f}")
    assert validate(sample) is sample


def test_pipeline_consumes_only_observed_fields_from_a_complete_sample(tiny_config):
    from n7.pipeline import frame_inputs

    config = SimulatorConfig(native_size=32, context=0, source_origin=(320, 576))
    sample = N7Simulator(config).sample(source(config, 2), seed=42, source_linear=True)
    model = N7Pipeline(tiny_config)
    with torch.no_grad():
        model.frame_check.head.weight.fill_(.01)
        model.frame_check.head.bias[3:].fill_(.2)
    baseline = model(sample)
    changed = dict(sample, target=torch.full_like(sample["target"], 1000.),
                   clean_raw=torch.zeros_like(sample["clean_raw"]),
                   noise_actual=torch.full_like(sample["noise_actual"], 99.),
                   flow_true=torch.full_like(sample["flow_true"], 999.),
                   confidence_target=torch.zeros_like(sample["confidence_target"]),
                   offset_target_limited=torch.ones_like(sample["offset_target_limited"]),
                   registration_conditions={})
    result = model(changed)
    assert baseline["offset"][:, 1:].abs().max() > 0
    for key in ("physical", "confidence", "offset", "output"):
        assert torch.equal(baseline[key], result[key])
    assert torch.equal(frame_inputs(sample)["inputs"], frame_inputs(changed)["inputs"])


def test_review_three_pixel_mismatch_is_rejected_but_flat_is_identifiable_as_flat():
    config = quiet(native_size=64)
    simulator = N7Simulator(config)
    axis = torch.arange(config.source_side)/2-.25-config.render_margin
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    rgb = (.3+.09*torch.sin(.83*xx)+.07*torch.cos(1.13*yy))[None, None].expand(1, 3, -1, -1).clone()
    capture = simulator.capture(rgb, seed=17, source_linear=True)
    flow = capture["flow_true"].clone()
    flow[:, 1:, ..., 0] += 3
    sample = simulator.assemble(capture, provider="external", flow=flow, reliability=torch.ones(1, 7, 32, 32))
    confidence = sample["confidence_target"][:, 1:, :, 6:-6, 6:-6]
    print("+3px texture: confidence mean/max", float(confidence.mean()), float(confidence.max()),
          "raw residual", sample["offset_target"][0, 1, :, 10, 10].tolist())
    assert confidence.mean() < .05
    assert sample["offset_target"].abs().max() == 3
    assert sample["offset_target_limited"].abs().max() < 1
    assert sample["offset_target_limited"][:, 1:, 0].eq(-sample["offset_limit"]).all()
    assert sample["offset_target_limited"][:, :, 1].eq(0).all()
    flat_capture = simulator.capture(source(config), seed=17, source_linear=True)
    flat = simulator.assemble(flat_capture, provider="external", flow=flow, reliability=torch.ones(1, 7, 32, 32))
    assert flat["confidence_target"][:, 1:, :, 6:-6, 6:-6].eq(1).all()
    assert not flat["offset_valid"].any()


def test_review_disappearing_foreground_optical_fringe_is_rejected():
    config = quiet(native_size=64, reference_event_probability=1., psf_sigma=(.58, .58))
    sample = N7Simulator(config).sample(source(config, 4), seed=17, source_linear=True)
    packed = F.pixel_unshuffle(sample["clean_raw"].flatten(0, 1)[:, None], 2).reshape(4, 7, 4, 32, 32)
    difference = (packed-packed[:, :1]).abs()
    colour_error = torch.stack([(difference*(sample["cfa"] == c)[:, None, :, None, None]).amax(2) for c in range(3)], 2)
    fringe = sample["frame_trust"][:, 1:] & (colour_error[:, 1:] > 1e-4)
    wrongly_trusted = fringe & (sample["confidence_target"][:, 1:] > .5)
    print("disappearing foreground: geometric fringe", int(fringe.sum()), "still trusted", int(wrongly_trusted.sum()),
          "max optical disagreement", float(colour_error[:, 1:][sample["frame_trust"][:, 1:]].max()))
    assert fringe.any()
    assert not wrongly_trusted.any()


@pytest.mark.parametrize("direction", ((1., 0.), (0., 1.), (2**-.5, 2**-.5)))
@pytest.mark.parametrize("frequency,tolerance", ((.25, .01), (.5, .02), (.7, .04)))
def test_review_phase_stable_continuous_aperture_mtf(direction, frequency, tolerance):
    h, margin = 96, 16
    axis = torch.arange(2*h+4*margin)/2-.25-margin
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    carrier = 2*math.pi*frequency*(xx*direction[0]+yy*direction[1])+.37
    scene = torch.stack((.3+.1*carrier.sin(), .3+.1*carrier.cos()))[:, None].expand(2, 3, -1, -1).contiguous()
    phases = torch.tensor([0., .125, .25, .375, .5])
    translation = (phases[:, None]*torch.tensor(direction))[None].expand(2, -1, -1).clone()
    motion = dict(translation=translation, affine=torch.eye(2)[None, None].expand(2, 5, 2, 2), pivot=(0., 0.))
    raw = render_bayer(scene, motion, torch.tensor([CFA_PATTERNS[0]]*2), native_size=h, context=margin)
    y, x = np.meshgrid(np.arange(8, h-8), np.arange(8, h-8), indexing="ij")
    gains = []
    for frame, phase in enumerate(phases.tolist()):
        argument = 2*np.pi*frequency*(x*direction[0]+y*direction[1]-phase)+.37
        wave = np.stack((np.sin(argument), np.cos(argument)))
        values = (raw[:, frame, 8:-8, 8:-8].numpy()-.3)/.1
        gains.append(float(np.sum(values*wave)/np.sum(wave*wave)))
    analytic = float(np.sinc(frequency*direction[0])*np.sinc(frequency*direction[1]))
    relative = np.asarray(gains)/analytic
    print(f"MTF f={frequency} direction={direction} square={analytic:.8f} phases={gains} error={np.max(np.abs(relative-1)):.7f} ripple={np.ptp(relative):.7f}")
    assert np.max(np.abs(relative-1)) <= tolerance
    assert np.ptp(relative) <= tolerance


def test_review_psf_stays_in_sensor_coordinates_under_twenty_percent_deformation():
    h, margin = 128, 16
    axis = torch.arange(2*h+4*margin)/2-.25-margin
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    scene = (.3+.1*torch.sin(2*math.pi*.5*xx+.37))[None, None].expand(1, 3, -1, -1).contiguous()
    motion = dict(translation=torch.zeros(1, 1, 2), affine=torch.tensor([[[[1.2, 0.], [0., 1.]]]]), pivot=(0., 0.))
    cfa = torch.tensor([CFA_PATTERNS[0]])
    clean = render_bayer(scene, motion, cfa, native_size=h, context=margin)
    blurred = render_bayer(scene, motion, cfa, native_size=h, context=margin, psf_sigma=torch.full((1, 3), .58))
    a, b = clean[..., 12:-12, 12:-12]-.3, blurred[..., 12:-12, 12:-12]-.3
    measured = float((a*b).sum()/a.square().sum())
    expected = math.exp(-2*math.pi**2*.58**2*(.5/1.2)**2)
    print("sensor PSF under 1.2x deformation: measured/analytic", measured, expected)
    assert abs(measured/expected-1) < .03


def test_review_support_occluders_are_blurred_before_sensor_sampling():
    config = quiet(native_size=64, occlusion_probability=1., hard_occlusion_probability=1., psf_sigma=(.58, .58))
    sample = N7Simulator(config).sample(source(config, 4), seed=73, source_linear=True)
    outside = sample["occlusion_alpha"] == 0
    affected = outside & ((sample["clean_raw"]-.2).abs() > 1e-4)
    print("support occlusion optical fringe pixels", int(affected[:, 1:].sum()))
    assert affected[:, 1:].any()


def test_review_frontend_boundary_halo_matches_full_frame_crop():
    flow = torch.zeros(1, 7, 4, 4, 2)
    flow[:, 1:, ..., 0] = -16
    full = frontend_bounds(flow, source_origin=(0, 0), full_size=(64, 64), shape=(64, 64))
    cropped = frontend_bounds(flow[:, :, 1:3, 1:3], source_origin=(16, 16), full_size=(64, 64), shape=(32, 32))
    wrong = (cropped != full[..., 8:24, 8:24]).sum((-1, -2))
    print("halo mismatched cells by frame", wrong.tolist())
    assert not wrong.any()


def test_review_registration_provider_receives_event_conditions():
    config = quiet(native_size=64, motion_mode="spread", occlusion_probability=1., reference_event_probability=1., nonrigid_probability=1.)
    simulator = N7Simulator(config)
    capture = simulator.capture(source(config, 2), seed=73, source_linear=True)
    seen = {}
    def provider(observed, **options):
        seen.update(options)
        return dict(flow=observed["flow_true"], reliability=torch.ones(2, 7, 32, 32))
    simulator.assemble(capture, provider=provider)
    conditions = seen["conditions"]
    for key in ("occlusion_fraction", "foreground_fraction", "local_motion_rms"):
        assert conditions[key].shape == (2, 7, 4, 4)
        assert conditions[key][:, 1:].max() > 0
    assert conditions["global_translation"].shape == (2, 7, 2)
    assert conditions["jump_frames"].shape == (2, 7)
    assert conditions["structure"] is capture["structure"]


def test_review_frontend_gate_rejects_wrong_sign_and_half_pixel_conventions():
    from measurements import simulation_checks as checks
    truth = np.zeros((7, 8, 8, 2), np.float32)
    truth[1:, ..., 0], truth[1:, ..., 1] = 1.25, -.75
    selected = np.ones((8, 8), bool)
    good = checks.frontend_accuracy(truth, truth, selected, nonrigid=False)
    wrong_sign = checks.frontend_accuracy(-truth, truth, selected, nonrigid=False)
    half = truth.copy()
    half[1:] += .5
    wrong_origin = checks.frontend_accuracy(half, truth, selected, nonrigid=False)
    print("frontend gate: correct/wrong sign/half pixel", good, wrong_sign, wrong_origin)
    assert good["passed"]
    assert not wrong_sign["passed"] and not wrong_origin["passed"]


def test_review_named_recipes_and_sampled_censoring_fractions():
    default = SimulatorConfig(recipe="default", native_size=32, context=0)
    stress = SimulatorConfig(recipe="stress", native_size=32, context=0)
    assert (default.analytic_probability, default.flat_probability, default.bright_probability) == (.25, .05, .03)
    assert default.deep_dark_probability == .35 and stress.deep_dark_probability == .85
    assert default.occlusion_probability == .14 and stress.occlusion_probability == .18
    config = quiet(scene_family="flat", flat_level=(1.4, 0., .2), quantize=True, native_black=0)
    sample = N7Simulator(config).capture(source(config), seed=82, source_linear=True)
    fractions = sample["censoring_fraction"]
    assert fractions.shape == (1, 7, 3)
    torch.testing.assert_close(fractions, torch.tensor([.25, .50, 0.]).expand_as(fractions), rtol=0, atol=0)


def test_review_motion_labels_describe_actual_corner_displacements():
    config = quiet(native_size=64, full_size=(3024, 4032), motion_mode="tiny", rotation_max=.0035)
    sample = N7Simulator(config).capture(source(config, 16), seed=42, source_linear=True)
    p90 = torch.quantile(sample["flow_true_cells"][:, 1:].norm(dim=-1).flatten(), .9)
    print("tiny full-frame corner P90", float(p90), "max translation", float(sample["motion"]["translation"].abs().max()))
    assert p90 < .21
    assert not sample["labels"]["rotation"].any()


def sample_slice(value, index, batch):
    if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == batch:
        return value[index:index+1]
    if isinstance(value, dict):
        return {key: sample_slice(item, index, batch) for key, item in value.items()}
    return value


@pytest.mark.parametrize("device", ("cpu", "mps", "cuda"))
def test_review_seeds_address_samples_independently_of_batch_partition(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    config = SimulatorConfig(native_size=32, context=0, scene_family="natural", nonrigid_probability=1.,
                             reference_event_probability=.5, motion_mode="spread")
    simulator = N7Simulator(config)
    axis = torch.arange(config.source_side, device=device, dtype=torch.float32)/2
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    seeds = [42, 99, 1234, 1, 7, 8, 45, 65]
    batch = len(seeds)
    rgb = (.3+.08*torch.sin(x*.9)*torch.cos(y*.7))[None, None].expand(batch, 3, -1, -1).clone()
    together = simulator.sample(rgb, seed=seeds, source_linear=True)
    for index, seed in enumerate(seeds):
        individual = simulator.sample(rgb[index:index+1], seed=[seed], source_linear=True)
        close_partition(sample_slice(together, index, batch), individual)
    scalar = simulator.sample(rgb, seed=42, source_linear=True)
    single = simulator.sample(rgb[:1], seed=42, source_linear=True)
    close_partition(sample_slice(scalar, 0, batch), single)
    same(together, simulator.sample(rgb, seed=torch.tensor(seeds), source_linear=True))
    print(device+": B=8 versus eight B=1 within tolerance; same-batch seed encodings byte-identical")


def test_review_rigid_rendering_does_not_query_zero_local_fields():
    import n7.simulate as simulation
    motion = known_motion(batch=2)
    motion.update(local=torch.zeros(2, 7, 2, 4, 4), local_origin=(-16, -16), local_step=32.)
    with patch.object(simulation, "_local_at", wraps=simulation._local_at) as query:
        result = render_bayer(planar_scene(batch=2), motion, torch.tensor(CFA_PATTERNS[:2]), native_size=64, context=16)
    print("rigid zero-field local queries", query.call_count)
    assert query.call_count == 0
    assert torch.isfinite(result).all()


def test_zero_error_zero_noise_confidence_is_one_even_with_optics():
    config = quiet(native_size=64, psf_sigma=(.18, .58))
    axis = torch.arange(config.source_side)/2-.25-config.render_margin
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    rgb = (.3+.08*torch.sin(xx*.9)*torch.cos(yy*.7))[None, None].expand(2, 3, -1, -1).clone()
    sample = N7Simulator(config).sample(rgb, seed=[42, 19], source_linear=True)
    assert sample["confidence_target"].eq(1).all()
    assert not sample["offset_valid"].any()


def test_soft_confidence_uses_actual_variance_and_known_optical_bias():
    config = quiet(native_size=32, noise=True, noise_jitter=(1., 1.), prnu_std=0., occlusion_probability=1.)
    class FullForeground(N7Simulator):
        def parameters(self, *args, **kwargs):
            p = super().parameters(*args, **kwargs)
            p["occlusion_centre"].fill_(.5)
            p["occlusion_extent"].fill_(128.)
            p["occlusion_tint"].fill_(.22)
            p["occlusion_dark"].zero_()
            p["hard"].fill_(True)
            return p
    sample = FullForeground(config).sample(source(config, 4), seed=[73, 81, 42, 17], source_linear=True)
    for colour in range(3):
        mask = (sample["cfa"] == colour)[:, None]
        variance = sample["noise_actual"][..., 0]*.22+sample["noise_actual"][..., 1]
        expected_variance = (variance*mask).sum(-1)/mask.sum(-1)
        expected = expected_variance/(expected_variance+.02**2)
        actual = sample["confidence_target"][:, 1:, colour]
        torch.testing.assert_close(actual, expected[:, 1:, None, None].expand_as(actual), rtol=2e-5, atol=1e-7)
        assert ((actual > 0) & (actual < 1)).all()
    assert not sample["offset_valid"].any()
    from n7.losses import frame_check_loss
    prediction = torch.full_like(sample["confidence_target"], .75, requires_grad=True)
    loss, terms = frame_check_loss(prediction, torch.zeros_like(sample["offset_target"]),
                                   sample["confidence_target"], sample["offset_target_limited"],
                                   confidence_valid=sample["confidence_valid"], offset_valid=sample["offset_valid"])
    loss.backward()
    assert torch.isfinite(prediction.grad).all() and terms["offset"] == 0


def test_reference_optical_interpolation_against_exact_per_sample_rerenders():
    from n7.simulate import _reference_queries, _upsample_x
    config = quiet(native_size=64, psf_sigma=(.3, .3))
    axis = torch.arange(config.source_side)/2-.25-config.render_margin
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    # One smooth Fourier scene and one optically softened high-contrast edge.
    scenes = torch.stack((.3+.09*torch.sin(2*math.pi*.27*xx)*torch.cos(2*math.pi*.12*yy),
                          torch.where(xx+.23*yy > 30, .7, .08)))[:, None].expand(2, 3, -1, -1).clone()
    simulator = N7Simulator(config)
    capture = simulator.capture(scenes, seed=[12, 14], source_linear=True)
    y, x = torch.meshgrid(torch.arange(64).float(), torch.arange(64).float(), indexing="ij")
    maximum, square = [], []
    for i in range(2):
        for dx, dy in ((.125, -.375), (.31, .27), (2.5, 0.)):
            motion = dict(translation=torch.tensor([[[dx, dy]]]), affine=torch.eye(2)[None, None], pivot=(0., 0.))
            exact = render_bayer(scenes[i:i+1], motion, capture["cfa"][i:i+1], native_size=64, context=16,
                                 psf_sigma=torch.full((1, 3), .3))[0, 0]
            approximation = _reference_queries(_upsample_x(capture["reference_optical"][i:i+1]), (x-dx)[None], (y-dy)[None])[0]
            for phase in range(4):
                colour = capture["cfa"][i, phase]
                error = (approximation[colour, phase//2::2, phase%2::2]-exact[phase//2::2, phase%2::2])[4:-4, 4:-4]
                maximum.append(float(error.abs().max()))
                square.append(float(error.square().mean()))
    print("reference optical interpolation: exact per-sample rerenders RMSE/max", math.sqrt(sum(square)/len(square)), max(maximum))
    assert math.sqrt(sum(square)/len(square)) < .0015
    assert max(maximum) < .008


def test_oracle_reachable_head_improves_unfolding_over_equal_and_geometric_weights(tiny_config):
    config = quiet(native_size=64, motion_mode="spread", noise=True, noise_jitter=(.1, .1),
                   psf_sigma=(.3, .3), occlusion_probability=.4, reference_event_probability=1.)
    simulator = N7Simulator(config)
    axis = torch.arange(config.source_side)/2-.25-config.render_margin
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    rgb = (.3+.10*torch.sin(xx*.6)*torch.cos(yy*.4))[None, None].expand(1, 3, -1, -1).clone()
    capture = simulator.capture(rgb, seed=[81], source_linear=True)
    flow = capture["flow_true"].clone()
    flow[:, 1:3, ..., 0] += 3
    flow[:, 3:, ..., 0] += .35
    flow[:, 3:, ..., 1] -= .2
    sample = simulator.assemble(capture, provider="external", flow=flow, reliability=torch.ones(1, 7, 32, 32))
    class Oracle(torch.nn.Module):
        def __init__(self, confidence, offset):
            super().__init__()
            self.confidence, self.offset = confidence[:, 1:].flatten(0, 1), offset[:, 1:].flatten(0, 1)
        def forward(self, values):
            return self.confidence, self.offset
    model = N7Pipeline(tiny_config)
    errors = {}
    for name, confidence in (("equal", torch.ones_like(sample["confidence_target"])),
                             ("geometric", sample["frame_trust"].float()), ("soft", sample["confidence_target"])):
        model.frame_check = Oracle(confidence, sample["offset_target_limited"])
        image = model(sample)["physical"]
        error = (image-sample["target"])[..., 16:-16, 16:-16]
        errors[name] = float(error.square().mean().sqrt())
    print("oracle reachable offsets, physical RMSE", errors)
    assert errors["soft"] <= errors["equal"] and errors["soft"] <= errors["geometric"]


def test_distribution_intervals_allow_real_uncertainty_but_edge_fails_gate():
    from measurements.simulation_checks import comparison_row, distribution_interval, within_interval
    assert distribution_interval([.006], "night") == (.003, .012)
    assert distribution_interval([.03, .06, .12], "day") == (.02, .18)
    assert distribution_interval([-.125, -.25], "night") == (-.5, -.0625)
    assert within_interval(.02, .02, .18)
    assert within_interval(.02*(1-5e-14), .02, .18)
    assert not within_interval(.02*(1-5e-7), .02, .18)
    result = comparison_row("day", "confidence_zero", .375, .125, [0., .25], 16)
    assert result["status"] == "edge" and not result["passed"]
    assert result["additional_samples"] == 49
    assert result["depends_on"] == "registration_model"


def test_bias_zero_standard_error_has_explicit_z_and_signal_ratio(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace
    from measurements import simulation_checks as checks

    np.testing.assert_array_equal(checks.standardized_bias([0., 1., -1., 2.], [0., 0., 0., 2.]),
                                  [0., np.inf, -np.inf, 1.])
    monkeypatch.setattr(checks.N7Simulator, "sample", lambda self, source, **options: dict(
        target=torch.zeros(len(source), 3, 1, 1), sigma_alpha=torch.ones(len(source), 3)))
    monkeypatch.setattr(N7Pipeline, "forward", lambda self, sample: dict(
        physical=torch.tensor([0., .125, -.125])[None, :, None, None].expand_as(sample["target"])))
    path = tmp_path/"bias.json"
    assert checks.bias_command(SimpleNamespace(device="cpu", size=16, bursts=2, batch=2, seed=1, report=path)) == 1
    red, green, blue = json.loads(path.read_text())[:3]
    assert (red["z"], green["z"], blue["z"]) == (0., "inf", "-inf")
    assert (red["passed"], green["passed"], blue["passed"]) == (True, False, False)
    assert (red["abs_bias_over_signal"], green["abs_bias_over_signal"], blue["abs_bias_over_signal"]) == (0., 250., 250.)


@pytest.fixture
def check_real_evidence(tmp_path, monkeypatch):
    import hashlib
    import json
    from measurements import simulation_checks as checks

    windows = {}
    noise_scenes = {}
    rng = np.random.default_rng(730)
    for index, name in enumerate(("night", "scene-1", "scene-2", "scene-3"), 1):
        folder = tmp_path/name
        folder.mkdir()
        raw = rng.uniform(0, .1, (7, 64, 64)).astype("<f4")
        kinds = np.zeros(raw.shape, "u1")
        kinds[1, :, :32] = 1
        flow = rng.normal(0, index*.25, (7, 4, 4, 2)).astype("<f4")
        flow[0] = 0
        raw.tofile(folder/"raw.f32")
        kinds.tofile(folder/"kinds.u8")
        flow.tofile(folder/"flow.f32")
        np.ones((7, 32, 32), "<f4").tofile(folder/"reliability.f32")
        meta = dict(height=64, width=64, cfa=[0, 1, 1, 2], noise_alpha=[[.001]*4]*7, noise_beta=[[1e-5]*4]*7)
        (folder/"metadata.json").write_text(json.dumps(meta))
        noise_scenes[name] = dict(
            colors={"R": {"variance_ratio": 1.}}, green_cross=.2,
            bootstrap_95={"R": {"variance_ratio": [.8, 1.1]}, "green_cross": [.19, .22]},
            signal_histogram=[{"weight": 1., "mean": [.02]*4}],
            evidence=dict(metadata_sha256=hashlib.sha256((folder/"metadata.json").read_bytes()).hexdigest(),
                          arrays={"flow": {"sha256": hashlib.sha256(flow.tobytes()).hexdigest()}}))
        windows[name] = {"center": (16, 16)}
    noise = tmp_path/"noise.json"
    noise.write_text(json.dumps(dict(scenes=noise_scenes, profiles={"day": {"scenes": ["scene-1", "scene-2", "scene-3"]},
                                                                  "night": {"scenes": ["night"]}})))
    monkeypatch.setattr(checks.burst_tools(), "WINDOWS", windows)
    monkeypatch.setattr(checks, "NOISE", noise)
    return tmp_path


def test_check_real_summary_round_trip_matches_direct_evidence(check_real_evidence, monkeypatch):
    from types import SimpleNamespace
    from measurements import simulation_checks as checks

    output = check_real_evidence/"output"
    monkeypatch.setenv("N7_CHECK_OUTPUT", str(output))
    monkeypatch.setattr(sys, "argv", ["simulation_checks", "real-summary", "--evidence", str(check_real_evidence),
                                    "--write", "real-summary.json", "--size", "16"])
    assert checks.main() == 0
    direct = checks.resolve_real_summary(SimpleNamespace(evidence=check_real_evidence, size=16, remeasure_noise=False))
    monkeypatch.setenv("N7_CHECK_INPUTS", str(output))
    staged = checks.resolve_real_summary(SimpleNamespace(evidence=None, real_summary=None, size=None))
    assert staged == direct
    assert staged["intervals"]["night"]["high_censored"] == [1/28, 1/7]
    assert staged["intervals"]["day"]["high_censored"] == [1/21, 3/28]
    assert staged["noise"]["real_intervals"]["night"]["R"]["variance_ratio"] == pytest.approx([.8, 1.2])
    assert staged["noise"]["real_intervals"]["day"]["R"]["variance_ratio"] == [.8, 1.1]
    assert len(staged["evidence"]["night"]["flow_sha256"]) == 64
    with pytest.raises(ValueError, match="输出文件必须位于"):
        checks.artifact_path("../escape.json", output, "default.json")


def test_check_distribution_runs_small_batch_from_summary(check_real_evidence):
    from measurements import simulation_checks as checks

    summary = checks.build_real_summary(check_real_evidence, 16)
    config = checks.distribution_config(16)
    rgb = planar_scene(config.observed_size, config.render_margin)[0].clamp(0, 1)
    simulator = N7Simulator(config)
    checks.apply_motion_overrides(simulator, {"night_prototype_spatial_scale": 3.})
    sources = {index: dict(rgb=rgb, source_linear=True)
               for index in checks.distribution_indices(simulator, 0, 2, 71053, batch=2)}
    result = checks.distribution(summary, device="cpu", sources=sources, count=0, ordinary_min=2,
                                 seed=71053, batch=2, overrides={"night_prototype_spatial_scale": 3.})
    assert result["samples"]["night"]["ordinary"] == result["samples"]["day"]["ordinary"] == 2
    rows = {(row["regime"], row["name"]): row for row in result["rows"]}
    assert rows["day", "spread"]["standard_error"] >= 0
    assert rows["night", "confidence_one"]["depends_on"] == "registration_model"
    assert not result["passed"] and rows["night", "high_censored"]["status"] == "fail"
    assert len(result["delivered_coverage"]) == 10
    assert all(row["depends_on"] == "registration_model" for row in result["delivered_coverage"])
    for regime in ("day", "night"):
        assert all(row["source_origin"] == roi_origin(71053+row["sample_index"]//2, config)
                   for row in result["simulated"][regime])


def test_nonrigid_probes_keep_zeros_and_reuse_field_in_both_sizes_and_roi_classes():
    from measurements.simulation_checks import local_motion_statistics, nonrigid_probes

    motion = known_motion(size=16)
    motion.update(translation=torch.full((1, 7, 2), 20.),
                  local=torch.zeros(1, 7, 2, 2, 2), local_origin=(0, 0), local_step=4096.)
    motion["local"][0, 1:4, 0] = 2.
    records = nonrigid_probes(dict(full_size=(3024, 4032), motion=motion), 0, 53, 1)
    assert set(records) == {(256, "edge"), (256, "interior"), (512, "edge"), (512, "interior")}
    for (size, _), amplitudes in records.items():
        row = local_motion_statistics([amplitudes])
        assert row["sites"] == 6*(size//16)**2 and row["samples"] == 1
        assert row["area_over_005"] == row["area_over_1"] == .5
        assert row["amplitude_p50"] == pytest.approx(1.)
        assert row["amplitude_p90"] == row["amplitude_p99"] == pytest.approx(2.)


def test_distribution_reports_paired_nonrigid_strata(check_real_evidence, monkeypatch):
    from measurements import simulation_checks as checks

    summary = checks.build_real_summary(check_real_evidence, 16)
    base = checks.distribution_config

    def deformed_config(size):
        return replace(base(size), scene_family="natural", motion_mode="spread",
                       nonrigid_probability=1., registration_provider="ideal")

    monkeypatch.setattr(checks, "distribution_config", deformed_config)
    rgb = source(deformed_config(16))[0]
    result = checks.distribution(summary, device="cpu", sources={0: dict(rgb=rgb, source_linear=True)},
                                 count=1, ordinary_min=0, seed=71053, batch=1)
    rows = result["nonrigid_stratified"]
    assert len(rows) == 4 and result["nonrigid_stratification"]["report_only"]
    assert all(row["samples"] == 1 and row["sites"] == 6*(row["size"]//16)**2 for row in rows)
    assert all(sum(item["samples"] for item in row["by_strength"].values()) == 1 for row in rows)


def test_check_sweep_overrides_change_only_night_empirical_motion():
    from measurements.simulation_checks import apply_motion_overrides, parse_sweep

    config = quiet(motion_mode="empirical", night_probability=.5)
    simulator = N7Simulator(config)
    first = simulator.parameters(16, seed=71053)
    grid = parse_sweep(["night_prototype_spatial_scale=0,5", "night_prototype_jitter_std=.05,.35"])
    assert len(grid) == 4 and grid[-1] == {"night_prototype_spatial_scale": 5., "night_prototype_jitter_std": .35}
    apply_motion_overrides(simulator, {"night_prototype_spatial_scale": 0.})
    second = simulator.parameters(16, seed=71053)
    night = first["labels"]["night"]
    assert night.any() and (~night).any()
    assert torch.equal(first["translation"], second["translation"])
    assert torch.equal(first["affine"][~night], second["affine"][~night])
    expected = torch.eye(2).expand_as(second["affine"][night])
    assert torch.equal(second["affine"][night], expected)
    assert not torch.equal(first["affine"][night], expected)
    apply_motion_overrides(simulator, {"night_prototype_jitter_std": .35})
    third = simulator.parameters(16, seed=71053)
    assert torch.equal(second["affine"], third["affine"])
    assert torch.equal(second["translation"][~night], third["translation"][~night])
    assert not torch.equal(second["translation"][night], third["translation"][night])


def test_check_censoring_separates_hdr_overlap_and_reports_ev_buckets():
    from measurements.simulation_checks import censoring_rows, censoring_strata

    labels = dict(night=[False]*4, device_camera=[True, True, True, False],
                  ordinary_natural=[True, True, False, False], hdr=[False, False, True, False])
    records = [dict(regime=regime, camera=camera, population=population, ev=.65,
                    high_censored=value, clean_above_white=value)
               for (regime, camera, population), value in zip(censoring_strata(labels), (.0, .25, .75, .5))]
    result = censoring_rows(records, {regime: {"high_censored": [0., .1]} for regime in ("day", "night")})
    ordinary = [row for row in result if row["samples"] and row["population"] == "ordinary"]
    assert len(ordinary) == 2
    aggregate, bucket = ordinary
    assert aggregate["simulated"] == .125 and aggregate["standard_error"] == .125
    assert aggregate["status"] == "edge" and not aggregate["passed"]
    assert bucket["ev_interval"] == [.6, .7] and bucket["samples"] == 2
    assert any(row["population"] == "hdr" and row["ev_interval"] == [.6, .7] and row["simulated"] == .75
               for row in result)


def test_check_natural_sources_preserve_mixed_encodings_and_address_order(tmp_path):
    from types import SimpleNamespace
    from measurements.simulation_checks import natural_batch, natural_sources
    from n7.tests.test_data import make_data

    root, manifest = make_data(tmp_path, sides=(24, 32))
    options = SimpleNamespace(data=root, mixed_manifest=manifest, partition="valid", seed=71053)
    dataset = natural_sources(options, 32)
    images, linear = natural_batch(dataset, [1, 0, 1], "cpu")
    assert images.shape == (3, 3, 32, 32) and images.dtype == torch.float32
    assert linear.tolist() == [False, True, False]
    assert torch.equal(images[0], images[2])
    torch.testing.assert_close(images[0], torch.full_like(images[0], 130/255))
    torch.testing.assert_close(images[1, :, 0, 0], torch.tensor([4096, 6144, 8192])/16383)


def test_check_job_requires_explicit_natural_sources(tmp_path, monkeypatch, capsys):
    from measurements.simulation_checks import main

    monkeypatch.setenv("N7_CHECK_OUTPUT", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["simulation_checks", "distribution"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "check jobs require explicit --sources or --data/--mixed-manifest" in capsys.readouterr().err


def test_check_attribution_captures_all_small_natural_strata(check_real_evidence):
    import json
    from types import SimpleNamespace
    from PIL import Image
    from measurements import simulation_checks as checks

    pngs = check_real_evidence/"pngs"
    pngs.mkdir()
    side = checks.distribution_config(16).source_side
    Image.fromarray(np.full((side, side, 3), 128, np.uint8)).save(pngs/"clean.png")
    report = check_real_evidence/"attribution.json"
    options = SimpleNamespace(evidence=check_real_evidence, remeasure_noise=False, size=16, data=None,
                              sources=pngs, seed=71053, count=1, batch=2, device="cpu", report=report)
    assert checks.attribute_censoring_command(options) == 0
    document = json.loads(report.read_text())
    aggregate = [row for row in document["rows"] if row["ev_interval"] is None]
    assert len(aggregate) == 12 and all(row["samples"] == 1 for row in aggregate)
    assert len({sample["sample_index"] for sample in document["samples"]}) == 12
    assert all(row["simulated"] == 0 for row in aggregate if row["population"] == "ordinary")
    assert all(np.asarray(row["high_by_frame_colour"]).shape == (7, 3) for row in aggregate)


def test_fused_local_field_sampling_matches_an_independent_bilinear_polynomial():
    from n7.simulate import _local_at
    motion = known_motion(batch=2)
    yy, xx = torch.meshgrid(torch.arange(7).float(), torch.arange(9).float(), indexing="ij")
    local = torch.stack((.03*xx+.02*yy+.004*xx*yy, -.01*xx+.03*yy))[None, None].expand(2, 7, -1, -1, -1).clone()
    motion.update(local=local, local_step=4., local_origin=(12., 16.))
    y, x = torch.meshgrid(torch.linspace(12.2, 35.8, 19), torch.linspace(16.2, 47.8, 21), indexing="ij")
    actual_x, actual_y = _local_at(motion, x[None, None].expand(2, 7, -1, -1), y[None, None].expand(2, 7, -1, -1))
    a, b = (x-16)/4, (y-12)/4
    expected_x, expected_y = .03*a+.02*b+.004*a*b, -.01*a+.03*b
    error = max(float((actual_x-expected_x).abs().max()), float((actual_y-expected_y).abs().max()))
    print("fused local query independent polynomial max px error", error)
    assert error < 1e-6


def test_noise_check_flat_windows_do_not_include_motion_context_invalidity():
    import json
    from types import SimpleNamespace
    from measurements.simulation_checks import flat_noise_measurement
    calibration = json.loads((Path(__file__).resolve().parents[1]/"calibration/noise.json").read_text())
    result = flat_noise_measurement(SimpleNamespace(bursts=8, batch=8, seed=71053, device="cpu"), "day", calibration)
    assert all(math.isfinite(result["colors"][colour]["variance_ratio"]) for colour in ("R", "G1", "G2", "B"))


def test_selected_colour_interpolation_has_the_known_affine_radiance():
    from n7.simulate import _sample_cubic
    y, x = torch.meshgrid(torch.arange(64).float(), torch.arange(64).float(), indexing="ij")
    image = torch.stack((x, y, x+y))[None]
    qy, qx = torch.meshgrid(torch.linspace(2.3, 60.1, 13), torch.linspace(2.7, 60.8, 17), indexing="ij")
    colour = (torch.arange(13)[:, None]+torch.arange(17)[None]) % 3
    actual = _sample_cubic(image, qx[None], qy[None], colour=colour[None])[0, 0]
    expected = torch.where(colour == 0, qx, torch.where(colour == 1, qy, qx+qy))
    assert (actual-expected).abs().max() < 2e-5


def test_native_cubic_integer_shift_reads_exact_nodes_and_selected_colour():
    from n7.simulate import _sample_cubic

    image = torch.rand((2, 3, 39, 73), generator=torch.Generator().manual_seed(42))
    yy, xx = torch.meshgrid(torch.arange(39).float(), torch.arange(73).float(), indexing="ij")
    x, y = (xx+3).expand(2, -1, -1), (yy-2).expand(2, -1, -1)
    expected = image[..., (yy.long()-2).clamp(0, 38), (xx.long()+3).clamp(0, 72)]
    same(_sample_cubic(image, x, y), expected)
    colour = (xx.long()+yy.long()).remainder(3).expand_as(x)
    same(_sample_cubic(image, x, y, colour), expected.gather(1, colour[:, None]))


def test_fixed_camera_inverse_has_the_known_triangular_solution():
    from n7.scenes import inverse_camera
    matrix = torch.tensor([[[2., 1., 0.], [0., 3., 1.], [0., 0., 4.]]])
    expected = torch.tensor([[[.5, -1/6, 1/24], [0., 1/3, -1/12], [0., 0., .25]]])
    torch.testing.assert_close(inverse_camera(matrix), expected, rtol=0, atol=1e-7)


def test_device_camera_and_display_gain_fields_follow_calibration_support():
    from n7.scenes import camera_calibration
    config = replace(quiet(), camera_response=True, night_probability=1., exposure_ev=0.)
    simulator = N7Simulator(config)
    parameters = simulator.parameters(256, seed=71053)
    calibration = camera_calibration()
    device = parameters["labels"]["device_camera"]
    assert device.dtype == torch.bool and device.shape == (256,)
    assert device.any() and (~device).any()
    display_gain = parameters["display_gain"]
    base_gain = parameters["base_display_gain"]
    stage3_gain = parameters["stage3_gain"]
    centre = calibration["sampling"]["display_gain"]["night"]["center"]
    half_width = calibration["sampling"]["display_gain"]["night"]["half_width_ev"]
    assert display_gain.dtype == torch.float32
    assert (base_gain >= centre / 2**half_width).all()
    assert (base_gain <= centre * 2**half_width).all()
    assert (stage3_gain >= 1.).all() and (stage3_gain <= 6.1).all()
    torch.testing.assert_close(display_gain, base_gain * stage3_gain, rtol=1e-6, atol=1e-6)


def test_display_gain_changes_only_camera_to_linear_in_scene_outputs():
    from n7.scenes import make_scenes, random_scenes
    config = replace(quiet(), camera_response=True, night_probability=1., exposure_ev=0.)
    source_image = source(config, 1)
    parameters = random_scenes(config, 1, source_image.device, [71053])
    first = make_scenes(source_image, True, config, parameters)
    changed_parameters = dict(parameters, display_gain=parameters["display_gain"]*2)
    second = make_scenes(source_image, True, config, changed_parameters)
    for key in ("background", "reference_scene", "target", "reference_mask",
                "highlight_mask", "clean_scale", "green_median_before",
                "green_median_requested"):
        torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
    torch.testing.assert_close(second["camera_to_linear"], first["camera_to_linear"]*2,
                               rtol=0, atol=0)


def test_distribution_supplements_only_the_declared_ordinary_subset():
    from measurements.simulation_checks import check_roi, distribution_indices, indexed_batches
    simulator = N7Simulator()
    indices = distribution_indices(simulator, 128, 32, 71053)
    assert indices[:128] == list(range(128)) and len(indices) == len(set(indices))
    counts, origins = [0, 0], set()
    for batch_index, group in indexed_batches(indices, 8):
        origins.add(check_roi(simulator, 71053, batch_index))
        labels = simulator.parameters(len(group), seed=[71053+1009*index for index in group])["labels"]
        for index, ordinary, night in zip(group, labels["ordinary_natural"], labels["night"]):
            assert index < 128 or ordinary
            counts[int(night)] += int(ordinary)
    assert len(origins) > 1
    assert min(counts) >= 32


@pytest.mark.parametrize("nonrigid", (False, True))
def test_sensor_roi_32_alignment_and_cross_size_physical_flow(nonrigid):
    from n7.simulate import _flow_grid

    small = quiet(native_size=256, context=16, source_origin=(736, 992), motion_mode="empirical",
                  night_probability=.5, nonrigid_probability=float(nonrigid))
    large = replace(small, native_size=512, source_origin=(608, 864))
    assert small.sensor_size == large.sensor_size == (3024, 4032)
    assert roi_origin(123, small) == roi_origin(123, small)
    assert roi_origin(123, replace(small, full_size=(288, 288), source_origin=(0, 0))) == (0, 0)
    origins = {roi_origin(seed, large) for seed in range(24)}
    assert len(origins) > 20
    assert all(start % 32 == 0 and 0 <= start <= length-large.observed_size
               for origin in origins for start, length in zip(origin, large.sensor_size))
    with pytest.raises(ValueError, match="aligned to 32"):
        replace(small, source_origin=(16, 32))
    grids = []
    for config in (small, large):
        simulator = N7Simulator(config)
        params = simulator.parameters(8, seed=71053)
        motion = simulator._motion(params)
        assert bool(motion["local"].any()) == nonrigid
        grids.append(_flow_grid(motion, config, 16, 7.5))
    side = small.observed_size//16
    torch.testing.assert_close(grids[0], grids[1][:, :, 8:8+side, 8:8+side], rtol=0, atol=0)
    spread = [grid.std(1).square().sum(-1).sqrt().mean((1, 2)) for grid in grids]
    assert (spread[0]-spread[1]).abs().mean() < .04


def test_sensor_roi_includes_all_four_aligned_corners_with_context():
    config = quiet(native_size=16, context=8, full_size=(66, 64))
    origins = {roi_origin(seed, config) for seed in range(32)}
    assert origins == {(0, 0), (0, 32), (32, 0), (32, 32)}
    simulator = N7Simulator(config)
    for origin in sorted(origins):
        simulator.config = replace(config, source_origin=origin)
        capture = simulator.capture(source(config), seed=7, source_linear=True)
        assert capture["source_origin"] == origin
        assert capture["raw"].shape == (1, 7, 32, 32)
        assert not capture["kinds"].any()


def test_local_motion_has_no_288_pixel_energy_period():
    simulator = N7Simulator(quiet(native_size=32, full_size=(1152, 1152),
                                 motion_mode="spread", nonrigid_probability=1.))
    parameters = simulator.parameters(8, seed=76453)
    knots = simulator._motion(parameters)["local"][:, 1:, :, 1:-2, 1:-2]
    energy = knots.square().sum(2).mean(1)
    energy -= energy.mean((-1, -2), keepdim=True)

    def correlation(lag):
        along = (energy[..., lag:]*energy[..., :-lag]).mean()
        across = (energy[..., lag:, :]*energy[..., :-lag, :]).mean()
        return float((along+across)/(2*energy.square().mean()))

    assert abs(correlation(9)) < .15
    assert correlation(9) < max(correlation(7), correlation(11))+.10


def test_deep_dark_achieved_core_and_zero_motion():
    config = quiet(night_probability=1., deep_dark_probability=1., nonrigid_probability=1., context=8)
    sample = N7Simulator(config).capture(source(config, value=.0002), seed=17, source_linear=True)
    assert sample["labels"]["deep_dark_requested"].item()
    assert not sample["labels"]["deep_dark"].item()
    assert not sample["labels"]["nonrigid"].item() and not sample["flow_true_cells"].any()
    flat = replace(config, scene_family="flat", flat_level=.001)
    sample = N7Simulator(flat).capture(source(flat), seed=17, source_linear=True)
    assert sample["labels"]["deep_dark"].item() and not sample["labels"]["deep_dark_requested"].item()
    assert sample["metadata"]["green_core_median"].item() == pytest.approx(.001)


@pytest.mark.parametrize("kind,level,tint,expected", ((1, .35, .60, 1.), (1, .15, .60, 0.),
                                                     (2, -.10, -.20, 1.)))
def test_adc_censored_labels_ignore_hidden_support_signal(kind, level, tint, expected):
    config = quiet(native_size=16, occlusion_probability=1., white_level=(.2,)*3, quantize=True)

    class FullForeground(N7Simulator):
        def parameters(self, *args, **kwargs):
            values = super().parameters(*args, **kwargs)
            values["occlusion_centre"].fill_(.5)
            values["occlusion_extent"].fill_(128.)
            values["occlusion_tint"].fill_(self.tint)
            values["occlusion_dark"].zero_()
            values["hard"].fill_(True)
            return values

    from n7.evidence import KEYS

    simulator = FullForeground(config)
    if kind == 2:
        simulator.config = replace(config, scene_family="flat", flat_level=level)
    rgb = source(config, value=max(level, 0.))

    def sample(value):
        simulator.tint = value
        capture = simulator.capture(rgb, seed=17, source_linear=True)
        if kind == 2:
            capture["clean_raw"][:, 1:].fill_(value)
            capture["raw"].fill_(-config.native_black/(config.native_white-config.native_black)*.2)
            capture["kinds"].fill_(2)
        return simulator.assemble(capture)

    first = sample(tint)
    second = sample(2*tint if level == .15 else level)
    assert (first["kinds"][:, 1:] == kind).all()
    assert first["confidence_valid"][:, 1:].all() and not first["offset_valid"].any()
    if expected == 1.:
        assert first["confidence_target"][:, 1:].eq(1).all()
    else:
        variance = .2**2/(12*(config.native_white-config.native_black)**2)
        answer = variance/(variance+.05**2)
        torch.testing.assert_close(first["confidence_target"][:, 1:],
                                   torch.full_like(first["confidence_target"][:, 1:], answer), rtol=1e-4, atol=0)
    for key in (*KEYS, "confidence_target", "offset_valid"):
        assert torch.equal(first[key], second[key]), key


def test_label_support_matches_absolute_unfold_and_no_offset_action():
    from n7.unfold import unfold as actual_unfold

    config = quiet(native_size=32, context=8, source_origin=(1024, 2048))
    simulator = N7Simulator(config)
    capture = simulator.capture(planar_scene(config.observed_size), seed=17, source_linear=True)
    flow = capture["flow_true"].clone()
    flow[:, 1:, ..., 0] = .249969
    flow[:, 1:, ..., 1] = .1
    cfa = capture["cfa"][0]
    red = torch.where(cfa == 0)[0].item()
    capture["kinds"][:, 1, red//2::2, red%2::2] = 3
    reliability = torch.ones_like(capture["raw"][..., ::2, ::2])
    sample = simulator.assemble(capture, provider="external", flow=flow, reliability=reliability)
    no_offset = N7Simulator(replace(config, offset_correction=False)).assemble(capture, provider="external", flow=flow, reliability=reliability)
    weights = actual_unfold(capture["raw"], capture["kinds"], flow, capture["cfa"],
                            origin=config.source_origin, source_origin=config.source_origin, frames=(1,))["W"]
    present = F.max_pool2d(weights, 4, stride=4) > 0
    assert torch.equal(no_offset["confidence_valid"][:, 1], present)
    assert not no_offset["confidence_valid"][:, 1, 0].any()
    assert no_offset["confidence_valid"][:, 0, :, 0, 0].all()
    assert not no_offset["offset_valid"].any()
    assert sample["offset_valid"][:, 2:, :, 4:-4, 4:-4].all()
    assert no_offset["confidence_target"][:, 2:, :, 4:-4, 4:-4].mean() < .5
    assert sample["confidence_target"][:, 2:, :, 4:-4, 4:-4].mean() > .99
    assert torch.equal(no_offset["radiometric_bias2"], no_offset["placement_bias2_before"])
    capture["kinds"][:, 2, 12, 12] = 1
    censored = simulator.assemble(capture, provider="external", flow=flow, reliability=reliability)
    assert censored["confidence_valid"][:, 2, :, 6, 6].all()
    assert not censored["offset_valid"][:, 2, :, 6, 6].any()


@pytest.mark.parametrize("device", ("cpu", "mps", "cuda"))
def test_rng_stage_known_answers_and_old_collision(device):
    from n7.scenes import Random, sample_seeds

    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    modulus = 2**63
    assert sample_seeds(modulus-2, 4, device).tolist() == [modulus-2, modulus-1, 0, 1]
    probes = ((0, 17, [600372, 8004768, 8233204, 155579]),
              (4291729354515283968, 101, [3023661, 7293593, 5073489, 1839346]),
              (5029171848911687156, 101, [2181313, 7650051, 7782913, 5596109]),
              (modulus-2, 17, [6346969, 4306393, 1180190, 214547]))
    for seed, stage, expected in probes:
        rng = Random(sample_seeds(seed, 1, device), stage)
        values = torch.cat((rng.rand((1, 1)), rng.rand((1, 3))), dim=1)
        assert (values*2**23-.5).tolist() == [expected]


def test_sensor_noise_uses_high_sample_id_bits_and_replays():
    config = quiet(native_size=16, scene_family="flat", flat_level=.03, noise=True, night_probability=1.,
                   quantize=True, prnu_std=0., noise_jitter=(1., 1.))
    simulator = N7Simulator(config)
    ids = [17, 17+2**32]
    rgb = source(config, 2)
    with patch("n7.simulate.CFA_PATTERNS", (CFA_PATTERNS[0],)*4):
        first = simulator.sample(rgb, seed=ids, source_linear=True)
        same(first, simulator.sample(rgb, seed=ids, source_linear=True))
        for slot, sample_id in enumerate(ids):
            close_partition(sample_slice(first, slot, 2), simulator.sample(rgb[:1], seed=[sample_id], source_linear=True))
    same(first["clean_raw"][:1], first["clean_raw"][1:])
    same(first["noise_actual"][:1], first["noise_actual"][1:])
    assert not torch.equal(first["raw"][0], first["raw"][1])


def test_batched_sensor_noise_preserves_individual_streams_with_mixed_cfa():
    from n7.noise import sensor_noise

    calibration = N7Simulator().noise_calibration
    clean = torch.linspace(.01, .91, 3*7*16*20).reshape(3, 7, 16, 20)
    cfa = torch.tensor(CFA_PATTERNS[:3])
    seeds, regimes = [71053, 10000, 99], [1, 0, 1]
    batched = sensor_noise(clean, cfa, .0004, .00001, calibration, regime=regimes, seed=seeds)
    same(batched, sensor_noise(clean, cfa, .0004, .00001, calibration, regime=regimes, seed=seeds))
    for slot, (seed, regime) in enumerate(zip(seeds, regimes)):
        selection = slice(slot, slot+1)
        single = sensor_noise(clean[selection], cfa[selection], .0004, .00001,
                              calibration, regime=regime, seed=seed)
        same(sample_slice(batched, slot, len(seeds)), single)


def test_stage_seed_preserves_address_half_and_matches_batch():
    ids = [0, 42, 2**62-1, 2**62, 2**62+42, 2**63-1]
    sample_ids = torch.tensor(ids, dtype=torch.int64)
    derived = set()
    for stage in (REGISTRATION_STAGE, SENSOR_NOISE_STAGE, -1):
        expected = [stage_seed(value, stage) for value in ids]
        batched = stage_seeds(sample_ids, stage)
        assert batched.dtype == torch.int64 and batched.device == sample_ids.device
        assert batched.tolist() == expected
        assert all(0 <= value < 2**63 for value in expected)
        assert [value >> 62 for value in expected] == [0, 0, 0, 1, 1, 1]
        derived.update(expected)
    assert len(derived) == 3*len(ids)


@pytest.mark.parametrize("sample_id", (-1, 2**63))
def test_stage_seed_rejects_out_of_range_sample_id(sample_id):
    with pytest.raises(ValueError, match="sample ID"):
        stage_seed(sample_id, REGISTRATION_STAGE)


@pytest.mark.parametrize("sample_ids", (torch.empty(0, dtype=torch.int64), torch.tensor([1.5])))
def test_stage_seeds_rejects_empty_or_float_input(sample_ids):
    with pytest.raises(ValueError, match="nonempty integer"):
        stage_seeds(sample_ids, REGISTRATION_STAGE)


def test_registration_calibration_getter_does_not_expose_bound_dictionary():
    from n7.registration import SCHEMA

    simulator = N7Simulator(quiet(), registration_calibration=dict(schema=SCHEMA, local=dict(enabled=False)),
                            registration_calibration_sha256="a"*64)
    exposed = simulator.registration_calibration
    exposed["schema"] = "changed"
    exposed["local"]["enabled"] = True
    with pytest.raises(ValueError, match="schema"):
        simulator.registration_calibration = exposed
    assert simulator.registration_identity() == dict(registration_model=SCHEMA, registration_calibration_sha256="a"*64)
    assert simulator.registration_calibration["local"]["enabled"] is False
    exposed["schema"] = SCHEMA
    simulator.registration_calibration = exposed
    assert simulator.registration_calibration["local"]["enabled"] is True
    assert simulator.registration_calibration_sha256 is None


@pytest.mark.parametrize("sample_ids", ([0, 42, 2**62-1], [2**62, 2**63-2, 2**63-1]))
def test_registration_provider_receives_seeds_in_sample_address_half(sample_ids):
    config = quiet(native_size=16)
    simulator = N7Simulator(config)
    seen = []

    def provider(capture, *, seed, **kwargs):
        assert seed.shape == (len(sample_ids),) and seed.dtype == torch.int64
        seen.extend(seed.tolist())
        return dict(flow=capture["flow_true"], reliability=torch.ones_like(capture["raw"][..., ::2, ::2]))

    sample = simulator.sample(source(config, len(sample_ids)), seed=sample_ids, source_linear=True, provider=provider)
    assert sample["metadata"]["seed"].tolist() == sample_ids
    assert [value >> 62 for value in seen] == [value >> 62 for value in sample_ids]
    assert seen == [stage_seed(value, REGISTRATION_STAGE) for value in sample_ids]


def test_tied_foreground_ranks_prefer_earlier_frame_numbers():
    from n7.scenes import Random

    original = Random.rand

    def tied(rng, shape, lo=0., hi=1.):
        values = original(rng, shape, lo, hi)
        if shape == (1, 6):
            values.fill_(.5)
        if shape == (1, 1) and (lo, hi) == (0, 3):
            values.fill_(2.5)
        return values

    simulator = N7Simulator(quiet(reference_event_probability=1.))
    with patch.object(Random, "rand", tied):
        params = simulator.parameters(1, seed=17)
    assert params["reference_presence"].tolist() == [[True, True, True, False, False, False, False]]


def test_labels_translation_gate_with_measured_noise():
    from measurements.simulation_checks import labels

    rows = labels(device="cpu", size=16, bursts=2, batch=2)
    assert rows["passed"] and {row["regime"] for row in rows["rows"]} == {"day", "night"}
    assert all(row["valid_fraction"] > .99 for row in rows["rows"])
    assert rows["minimum_valid_fraction"] == .95
    assert len(rows["deformation"]) == 10
    assert rows["registration_calibration_used"] is False
    assert len(rows["registration_calibration_sha256"]) == 64
    for regime in ("day", "night"):
        probes = [row for row in rows["deformation"] if row["regime"] == regime and row["variant"] != "production"]
        assert len({row["valid_fraction"] for row in probes}) == 1
        assert all(0 <= row["p05"] <= 1 and 0 <= row["mean"] <= 1 for row in probes)


def test_labels_gate_rejects_valid_fraction_just_below_floor():
    from measurements.simulation_checks import label_gate, label_statistics

    scores = torch.ones(1001)
    valid = torch.arange(1001) < 950
    assert not label_gate(label_statistics([scores], [valid], 1001))
    assert label_gate(label_statistics([scores[:1000]], [valid[:1000]], 1000))


def test_label_deformation_uses_captured_geometry(monkeypatch):
    from measurements import simulation_checks as checks

    base = N7Simulator(quiet(native_size=16, source_origin=(32, 32), full_size=(96, 96)))
    local = N7Simulator(replace(base.config, source_origin=(736, 992), full_size=None))
    rgb = source(base.config)
    capture = local.capture(rgb, seed=[17], source_linear=True)
    seen = []

    def record(*args, **options):
        seen.append(options["source_origin"])
        return render_bayer(*args, **options)

    monkeypatch.setattr(checks, "render_bayer", record)
    expected = checks.deformation_label_probes(local, capture, rgb, [17])
    actual = checks.deformation_label_probes(base, capture, rgb, [17])
    assert seen == [(736, 992)]*2 and base.config.source_origin == (32, 32)
    same(actual, expected)


def test_highlight_regions_align_green_censoring_and_reject_invalid_fixtures():
    from measurements.simulation_checks import highlight_fixture_mask, highlight_regions

    kinds = torch.zeros(1, 7, 16, 16, dtype=torch.uint8)
    motion = known_motion(size=16)
    motion["translation"][:, 1:] = torch.tensor((2., 0.))
    kinds[:, 0, 4:12, 4:12] = 1
    kinds[:, 1:, 4:12, 6:14] = 1
    window = torch.zeros(1, 1, 32, 32, dtype=torch.bool)
    window[..., 8:24, 8:24] = True
    target = window.float().expand(1, 3, 32, 32)
    capture = dict(kinds=kinds, cfa=torch.tensor([CFA_PATTERNS[0]]), motion=motion, source_origin=(736, 992),
                   full_size=(3024, 4032),
                   highlight_mask=window, target=target, target_valid=torch.ones_like(target, dtype=torch.bool),
                   white=torch.ones(1, 3))
    regions = highlight_regions(capture)
    assert regions["all"][..., 10:22, 10:22].all()
    assert not regions["partial"].any()
    assert highlight_fixture_mask(regions, "all").sum() >= 16
    assert not highlight_fixture_mask(regions, "partial").any()
    capture["target"] = torch.ones_like(target)
    assert not highlight_fixture_mask(highlight_regions(capture), "all").any()
    regions["partial"][0, 10, 10] = True
    assert not highlight_fixture_mask(regions, "partial").any()
    kinds[:, 6, 4:12, 6:14] = 0
    partial = highlight_regions(capture)
    assert not partial["all"].any()
    assert highlight_fixture_mask(partial, "partial").sum() >= 16
    kinds[:, 6].fill_(3)
    invalid = highlight_regions(capture)
    assert not invalid["partial"].any() and not invalid["all"].any()


def test_common_highlight_activation_and_fixtures(monkeypatch):
    import json

    pytest.importorskip("cv2")
    pytest.importorskip("scipy")
    from measurements.frozen import frozen_file
    from measurements import simulation_checks as checks
    from measurements.simulation_checks import developed_highlight, frozen_display, highlights

    green = torch.tensor([[.89, .94, .98, 1.]])
    camera = torch.stack((torch.ones_like(green), green, torch.ones_like(green)))
    protocol = json.loads(frozen_file("benchmark/protocol.json").read_text())
    on, visible = developed_highlight(camera, torch.eye(3), 1., frozen_display(protocol))
    np.testing.assert_array_equal(on, [[False, False, True, True]])
    assert visible[0, 0, 1] < visible[0, 0, 0]
    assert visible[0, 2, 1] == pytest.approx(visible[0, 2, 0], abs=2e-7)
    seen = []
    forward = N7Pipeline.forward

    def remember(model, evidence, **options):
        seen.append((evidence["raw"].shape[1], evidence["source_origin"], evidence["full_size"]))
        return forward(model, evidence, **options)

    monkeypatch.setattr(N7Pipeline, "forward", remember)
    report = highlights(device="cpu", size=16, bursts=2, batch=2)
    assert seen == [(frames, roi_origin(address, SimulatorConfig(native_size=16, context=0)), (3024, 4032))
                    for _ in range(2) for address in (71053, 72062) for frames in (7, 1)]
    assert report["stage3_gain"] == 1.
    assert {row["mode"] for row in report["rows"]} == {"partial", "all"}
    for row in report["rows"]:
        assert row["fixture_valid"] and row["sites"] > 0
        assert row["passed"] and row["burst_on"] >= row["reference_on"]
        assert row["burst_on"] >= row["burst_activation_floor"] > 0
        assert math.isfinite(row["burst_visible"]) and math.isfinite(row["reference_visible"])
        assert row["burst_visible"] > 0 and row["reference_visible"] > 0
    monkeypatch.setattr(checks, "developed_highlight", lambda image, *args: (
        np.zeros(image.shape[1:], dtype=bool), np.zeros((*image.shape[1:], 3))))
    zero = highlights(device="cpu", size=16, bursts=1)
    assert not zero["passed"]
    assert all(row["area_valid"] and not row["fixture_valid"] and not row["passed"] for row in zero["rows"])
    assert all(row["burst_on"] == row["reference_on"] == 0. for row in zero["rows"])


@pytest.mark.parametrize("night,level", ((True, .006), (False, .08)))
def test_flat_actual_noise_predicts_measured_variance_by_bayer_phase(night, level):
    config = quiet(native_size=48, scene_family="flat", flat_level=level, night_probability=float(night),
                   noise=True, quantize=True, prnu_std=0., white_level=(.8, 1., 1.15))
    sample = N7Simulator(config).capture(source(config, 4), seed=17, source_linear=True)
    assert not sample["kinds"].any()
    phases = torch.stack([sample["raw"][..., phase//2::2, phase%2::2] for phase in range(4)], 2)
    empirical = phases.var((-2, -1), unbiased=True)
    expected = sample["noise_actual"][..., 0]*level+sample["noise_actual"][..., 1]
    ratio = (empirical/expected).mean((0, 1))
    torch.testing.assert_close(ratio, torch.ones_like(ratio), atol=.10, rtol=0)


def test_calibrated_optics_json_loading_correlated_psf_and_colour_shift(tmp_path):
    sim = N7Simulator()
    optics = sim.optics
    assert optics["calibrated"] is True
    lo, hi = optics["sigma_native"]
    assert 0.25 <= lo < hi <= 0.60 and (hi - lo) <= 0.25
    ch_jitter = optics["channel_jitter"]
    assert ch_jitter == pytest.approx(.05)
    assert optics["green_multiplier"] == pytest.approx(1.)
    assert optics["colour_shift_std"] == pytest.approx(.025)
    assert optics["lca_r_range"] == [.28, .45]
    assert optics["lca_b_range"] == [.08, .26]
    assert optics["loca_r_max"] == pytest.approx(.85)
    assert optics["loca_b_max"] == pytest.approx(1.50)
    assert optics["loca_r_axial_max"] == pytest.approx(.45)
    assert optics["loca_b_axial_max"] == pytest.approx(.90)
    assert optics["loca_r_corner_max"] == pytest.approx(.75)
    assert optics["loca_b_corner_max"] == pytest.approx(1.25)
    assert optics["loca_sample_power"] == pytest.approx(.60)
    assert isinstance(optics["source"], str) and len(optics["source"]) > 20

    params = sim.parameters(2048, seed=71053)
    psf = params["psf_sigma"]
    assert psf.shape == (2048, 3) and torch.isfinite(psf).all()
    # Green stays within calibrated center in-focus PSF range; Blue/Red add u^0.6 orthogonal axial + corner LoCA.
    assert float(psf[:, 1].min()) >= lo * (1 - ch_jitter) - 1e-6
    assert float(psf[:, 1].max()) <= hi * (1 + ch_jitter) + 1e-6
    bg_ratio = psf[:, 2] / psf[:, 1]
    rg_ratio = psf[:, 0] / psf[:, 1]
    d_sig_b = (psf[:, 2].square() - psf[:, 1].square()).clamp_min(0.).sqrt()
    assert float(bg_ratio.quantile(.90)) > 2.20 and float(bg_ratio.max()) > 3.0
    assert float(rg_ratio.quantile(.90)) > 1.45 and float(psf[:, 2].max()) <= 1.70
    # Top-heavy u^0.6 sampling ensures ~25-45% of crops hit real-world strong Blue LoCA (>= 0.85 nat px).
    strong_b_frac = float((d_sig_b >= .85).float().mean())
    assert .20 <= strong_b_frac <= .55
    # On-axis / near-center crops (r <= 0.22) receive strong axial LoCA matching real iPhone center measurements.
    near_center = params["field_radius"] <= .22
    assert int(near_center.sum()) >= 40
    assert float(bg_ratio[near_center].quantile(.90)) > 1.90
    assert float(rg_ratio[near_center].quantile(.90)) > 1.25
    assert float((d_sig_b[near_center] >= .70).float().mean()) >= .15

    # Opposite-sign radial LCA: R-G and B-G are strongly anti-correlated along the radial axis.
    shift = params["colour_shift"]
    assert torch.count_nonzero(shift[:, 1]) == 0
    rg_mag = shift[:, 0].norm(dim=-1)
    bg_mag = shift[:, 2].norm(dim=-1)
    rb_mag = (shift[:, 0] - shift[:, 2]).norm(dim=-1)
    assert .22 < float(rg_mag.median()) < .33 and .33 < float(rg_mag.quantile(.90)) < .43
    assert .09 < float(bg_mag.median()) < .17 and .17 < float(bg_mag.quantile(.90)) < .26
    assert .34 < float(rb_mag.median()) < .46 and float(rb_mag.quantile(.90)) > .48
    cos_rb = (shift[:, 0] * shift[:, 2]).sum(-1) / (rg_mag * bg_mag).clamp_min(1e-6)
    assert float(cos_rb.median()) < -.85

    # Explicit fixed PSF override disables jitter and LoCA and marks calibrated=False.
    fixed = N7Simulator(quiet(psf_sigma=(.3, .3)))
    assert fixed.optics["calibrated"] is False
    fixed_psf = fixed.parameters(16, seed=9)["psf_sigma"]
    torch.testing.assert_close(fixed_psf, torch.full((16, 3), .3), rtol=0, atol=1e-7)

    # Explicit range PSF override disables LoCA, remains correlated, and marks calibrated=False.
    ranged = N7Simulator(quiet(psf_sigma=(.2, .5)))
    assert ranged.optics["calibrated"] is False
    rpsf = ranged.parameters(256, seed=19)["psf_sigma"]
    assert float(rpsf.min()) >= .2 * (1 - ch_jitter) - 1e-6
    assert float(rpsf.max()) <= .5 * (1 + ch_jitter) + 1e-6
    rc = rpsf - rpsf.mean(0, keepdim=True)
    rn = rc.square().sum(0).sqrt()
    assert float((rc[:, 0] * rc[:, 1]).sum() / (rn[0] * rn[1])) > .85

    # Explicit colour_shift_std override disables radial LCA and uses exact isotropic N(0, std).
    high_shift = N7Simulator(SimulatorConfig(colour_shift_std=.06)).parameters(512, seed=71053)["colour_shift"]
    assert .050 < float(high_shift[:, [0, 2]].std()) < .072

    # Custom optics_path without LCA/LoCA keys loads cleanly with zero LCA/LoCA defaults.
    custom = tmp_path / "optics.json"
    custom.write_text(json.dumps(dict(sigma_native=[.4, .4], channel_jitter=0.,
                                      green_multiplier=1.1, colour_shift_std=.04,
                                      calibrated=False, source="unit test")))
    custom_sim = N7Simulator(SimulatorConfig(optics_path=str(custom)))
    cp = custom_sim.parameters(256, seed=11)
    torch.testing.assert_close(cp["psf_sigma"], torch.tensor([.4, .44, .4]).expand(256, 3), rtol=0, atol=1e-6)
    assert .033 < float(cp["colour_shift"][:, [0, 2]].std()) < .048

    for bad_payload in (
        dict(sigma_native=[.3, .5], channel_jitter=1.2),
        dict(sigma_native=[.3, .5], lca_r_range=[.5, .2]),
        dict(sigma_native=[.3, .5], loca_b_max=-.1),
        dict(sigma_native=[.3, .5], loca_b_axial_max=-.05),
        dict(sigma_native=[.3, .5], loca_r_corner_max=-.05),
        dict(sigma_native=[.3, .5], loca_sample_power=0.),
    ):
        bad = tmp_path / "bad_optics.json"
        bad.write_text(json.dumps(bad_payload))
        with pytest.raises(ValueError, match="invalid optics"):
            N7Simulator(SimulatorConfig(optics_path=str(bad)))

    # Legacy optics_path with only loca_r_max/loca_b_max (no axial/corner split keys) still works cleanly.
    legacy_opt = tmp_path / "legacy_optics.json"
    legacy_opt.write_text(json.dumps(dict(sigma_native=[.35, .35], channel_jitter=0.,
                                          loca_r_max=.40, loca_b_max=.75, calibrated=False, source="legacy")))
    lp = N7Simulator(SimulatorConfig(optics_path=str(legacy_opt))).parameters(256, seed=13)
    assert float(lp["psf_sigma"][:, 2].max()) > .60 and float(lp["psf_sigma"][:, 1].max()) == pytest.approx(.35)


def test_default_chroma_probability_is_lowered_while_explicit_override_works():
    default = SimulatorConfig()
    assert default.chroma_probability == pytest.approx(.15)
    labels = N7Simulator(default).parameters(4096, seed=71053)["labels"]
    fraction = float(labels["independent_chroma"].float().mean())
    assert .025 < fraction < .055

    all_chroma = N7Simulator(SimulatorConfig(scene_family="analytic", chroma_probability=1.)).parameters(64, seed=7)["labels"]
    assert all_chroma["independent_chroma"].all()
    no_chroma = N7Simulator(SimulatorConfig(scene_family="analytic", chroma_probability=0.)).parameters(64, seed=7)["labels"]
    assert not no_chroma["independent_chroma"].any()


def test_daytime_stage3_display_gain_sampling_and_isolation():
    from n7.scenes import DAY_STAGE3_DISPLAY_GAIN_CENTER, DAY_STAGE3_DISPLAY_GAIN_HALF_EV

    day_cfg = replace(quiet(), camera_response=True, night_probability=0., exposure_ev=0.)
    day_params = N7Simulator(day_cfg).parameters(512, seed=71053)
    gain = day_params["display_gain"]
    base_gain = day_params["base_display_gain"]
    stage3_gain = day_params["stage3_gain"]
    radius = day_params["field_radius"]
    lo = DAY_STAGE3_DISPLAY_GAIN_CENTER / 2**DAY_STAGE3_DISPLAY_GAIN_HALF_EV
    hi = DAY_STAGE3_DISPLAY_GAIN_CENTER * 2**DAY_STAGE3_DISPLAY_GAIN_HALF_EV
    assert gain.dtype == torch.float32
    assert float(base_gain.min()) >= lo - 1e-6 and float(base_gain.max()) <= hi + 1e-6
    assert float(base_gain.std()) > .15
    geo_mean = float(base_gain.log().mean().exp())
    assert 1.80 < geo_mean < 2.00
    assert float(stage3_gain.min()) >= 1.0 and float(stage3_gain.max()) <= 6.1 + 1e-6
    assert float(stage3_gain[radius < .20].max()) < 1.20
    assert float(stage3_gain[radius > .85].median()) > 3.0
    torch.testing.assert_close(gain, base_gain * stage3_gain, rtol=1e-6, atol=1e-6)

    # camera_response=False keeps unit display_gain.
    off_cfg = replace(quiet(), camera_response=False, night_probability=0.)
    off_gain = N7Simulator(off_cfg).parameters(64, seed=71053)["display_gain"]
    torch.testing.assert_close(off_gain, torch.ones_like(off_gain), rtol=0, atol=0)

    # Daytime display_gain only scales camera_to_linear; RAW, target and noise are untouched.
    day_sim = N7Simulator(replace(day_cfg, noise=True, quantize=True))
    rgb = source(day_cfg, 2)
    cap = day_sim.capture(rgb, seed=[71053, 71054], source_linear=True)
    assert (cap["display_gain"] > 1.4).all()
    from n7.scenes import make_scenes, random_scenes
    p = random_scenes(day_cfg, 2, rgb.device, [71053, 71054])
    first = make_scenes(rgb, True, day_cfg, p)
    second = make_scenes(rgb, True, day_cfg, dict(p, display_gain=torch.ones_like(p["display_gain"])))
    for key in ("background", "reference_scene", "target", "reference_mask", "highlight_mask", "clean_scale"):
        torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
    torch.testing.assert_close(first["camera_to_linear"], second["camera_to_linear"] * p["display_gain"][:, None, None],
                               rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("device", ("cpu", "mps"))
def test_v1_registration_batched_matches_singletons_and_full_primitives(device):
    from n7.registration import (LEGACY_SCHEMA, _v1_structure, apply_frontend_bounds, features_from_primitives,
                                 raw_primitives, sample_registration, sample_visible, visible_registration)

    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    dev = torch.device(device)
    config = SimulatorConfig(native_size=64, context=0, scene_family="natural", nonrigid_probability=.5)
    sim = N7Simulator(config)
    assert sim.registration_calibration["schema"] == LEGACY_SCHEMA
    seeds = [41, 42, 43, 44]
    rgb = source(config, len(seeds), device=dev)
    capture = sim.capture(rgb, seed=seeds, source_linear=True)
    visible = visible_registration(capture, full_size=capture["full_size"], source_origin=capture["source_origin"])

    # Fast v1 reference-only structure matches full raw_primitives + features_from_primitives.
    fast_struct = _v1_structure(visible)
    full_struct, _ = features_from_primitives(raw_primitives(visible), visible.flow_true,
                                              torch.zeros_like(fast_struct["estimable"]))
    for key in ("strength", "coherence", "normal", "estimable"):
        same(fast_struct[key], full_struct[key])

    # Batched v1 sample_visible / sample_registration matches per-sample singletons bit-for-bit.
    batched = sample_visible(visible, seed=seeds, parameters=sim.registration_calibration)
    direct = apply_frontend_bounds(
        sample_registration(capture["flow_true"], fast_struct, seed=seeds,
                            parameters=sim.registration_calibration),
        full_size=capture["full_size"], source_origin=capture["source_origin"])
    for key in ("flow", "error", "reliability"):
        same(batched[key], direct[key])
    for idx, s in enumerate(seeds):
        single_cap = {k: (v[idx:idx + 1] if isinstance(v, torch.Tensor) and v.ndim > 0 and v.shape[0] == len(seeds) else v)
                      for k, v in capture.items()}
        single_vis = visible_registration(single_cap, full_size=capture["full_size"], source_origin=capture["source_origin"])
        single = sample_visible(single_vis, seed=[s], parameters=sim.registration_calibration)
        for key in ("flow", "error", "reliability"):
            same(batched[key][idx:idx + 1], single[key])


def test_render_bayer_mixed_foreground_matches_individual_samples():
    config = SimulatorConfig(native_size=32, context=0, scene_family="natural", nonrigid_probability=1.,
                             reference_event_probability=.5, stripe_rows=16)
    sim = N7Simulator(config)
    seeds = [10, 11, 12, 13]
    rgb = source(config, len(seeds))
    params = sim.parameters(len(seeds), seed=seeds)
    # Guarantee a mixed foreground batch (exactly 1 active foreground sample out of 4).
    presence = torch.zeros_like(params["reference_presence"])
    presence[2, 0] = True
    presence[2, 2] = True
    presence[2, 5] = True
    params["reference_presence"] = presence
    from n7.scenes import make_scenes
    scene = make_scenes(rgb, True, config, params)
    motion = sim._motion(params)
    opts = dict(native_size=config.observed_size, context=config.render_margin,
                source_origin=config.source_origin, psf_sigma=params["psf_sigma"],
                colour_shift=params["colour_shift"], smear=params["smear"],
                stripe_rows=16, return_aux=True, reference_scene=scene["reference_scene"],
                reference_presence=presence, occluders=params, render_phase=config.render_phase)
    batched = render_bayer(scene["background"], motion, params["cfa"], **opts)
    for idx in range(len(seeds)):
        sl = slice(idx, idx + 1)
        m_i = {k: (v[sl] if isinstance(v, torch.Tensor) else v) for k, v in motion.items()}
        occ_i = {k: (v[sl] if isinstance(v, torch.Tensor) and v.shape[0] == len(seeds) else v)
                 for k, v in params.items()}
        single = render_bayer(scene["background"][sl], m_i, params["cfa"][sl],
                              native_size=config.observed_size, context=config.render_margin,
                              source_origin=config.source_origin, psf_sigma=params["psf_sigma"][sl],
                              colour_shift=params["colour_shift"][sl], smear=params["smear"][sl],
                              stripe_rows=16, return_aux=True,
                              reference_scene=scene["reference_scene"][sl],
                              reference_presence=presence[sl], occluders=occ_i,
                              render_phase=config.render_phase)
        for key in ("clean", "valid", "reference_optical"):
            same(batched[key][sl], single[key])


def test_radiometric_targets_and_assemble_fast_paths_preserve_exact_parity():
    from n7.simulate import radiometric_targets

    config = SimulatorConfig(native_size=32, context=0, source_origin=(64, 96),
                             nonrigid_probability=1., occlusion_probability=.5,
                             reference_event_probability=.5, stripe_rows=16, label_stripe_cells=8)
    sim = N7Simulator(config)
    rgb = source(config, 2)
    capture = sim.capture(rgb, seed=[501, 502], source_linear=True)
    modeled = sim.assemble(capture, provider="model")
    external = sim.assemble(capture, provider="external", flow=modeled["flow"], reliability=modeled["reliability"])
    for key in ("offset_target", "frame_trust", "geometric_trust", "local_motion_mask",
                "confidence_target", "confidence_valid", "radiometric_bias2", "radiometric_variance",
                "placement_bias2_before", "offset_valid", "offset_directional_snr"):
        same(modeled[key], external[key])

    # Stripe-size invariance and _zero_reference_residual parity for both offset_correction modes.
    for oc in (True, False):
        r_small = radiometric_targets(capture, modeled["flow"], modeled["offset_target"],
                                      stripe_cells=4, offset_correction=oc, _zero_reference_residual=None)
        r_big = radiometric_targets(capture, modeled["flow"], modeled["offset_target"],
                                    stripe_cells=16, offset_correction=oc, _zero_reference_residual=True)
        for key in ("confidence_target", "confidence_valid", "radiometric_bias2", "radiometric_variance",
                    "placement_bias2_before", "offset_valid", "offset_directional_snr"):
            same(r_small[key], r_big[key])


def test_v4_neutral_high_contrast_analytic_gratings_and_shallow_tilts():
    sim = N7Simulator(SimulatorConfig(scene_family="analytic", chroma_probability=0., partial_clip_probability=0.))
    p = sim.parameters(4096, seed=71053)
    cc = p["colour_contrast"][:, :, 0, 0]
    spread = cc.amax(1) - cc.amin(1)
    neutral_frac = float((spread == 0).float().mean())
    assert .76 < neutral_frac < .84
    bg_ratio = cc[:, 2] / cc[:, 1]
    assert float(bg_ratio.min()) >= .70 and float(bg_ratio.max()) <= 1.40

    mod = (p["amplitude"][:, 0, 0, 0] * cc[:, 1]) / p["dc"][:, 0, 0, 0]
    assert float(mod.median()) > .25 and float(mod.quantile(.90)) > .50

    freq = p["frequency"]
    assert float(freq.min()) >= .05 - 1e-6 and float(freq.max()) <= .55 + 1e-6
    assert .35 < float(((freq >= 1. / 8.) & (freq <= 1. / 2.)).float().mean()) < .70

    # Distance of grating angle to nearest horizontal/vertical axis (degrees).
    ang_deg = (p["angle"].abs() * (180. / math.pi)) % 90.
    axial_dist = torch.minimum(ang_deg, 90. - ang_deg)
    shallow_frac = float(((axial_dist >= 1.5) & (axial_dist <= 15.0)).float().mean())
    assert shallow_frac > .42


def test_v4_daytime_tiny_jitter_and_jump_shutter_smear():
    p = N7Simulator(SimulatorConfig()).parameters(4096, seed=71053)
    day = ~p["labels"]["night"]
    night = p["labels"]["night"]
    wt = p["window_translation"][:, 1:]
    tiny_day = float((wt[day].abs().amax(dim=(1, 2)) < .15).float().mean())
    assert .15 < tiny_day < .24
    # Night empirical motion share stays anchored around 60% (+ nonrigid redraws).
    night_emp = float((p["labels"]["motion"][night] == 0).float().mean())
    assert .60 < night_emp < .72

    # Daytime jump frames (>6 px) receive jump-aligned shutter smear; non-jump day frames stay small.
    wt_norm = wt.norm(dim=-1)
    day_jump = day[:, None] & (wt_norm > 6.)
    day_calm = day[:, None] & (wt_norm < 2.)
    smear_sup = p["smear"][:, 1:]
    proj = (smear_sup * wt).sum(-1) / wt_norm.clamp_min(1e-6)
    assert day_jump.any() and day_calm.any()
    assert float(proj[day_jump].median()) > .35
    assert float(smear_sup[day_calm].norm(dim=-1).median()) < .10


@pytest.mark.parametrize("device", ("cpu", "mps"))
def test_v4_coherent_block_jumps_determinism_and_batch_parity(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    dev = torch.device(device)
    cfg_on = SimulatorConfig(native_size=64, context=0, source_origin=(128, 128),
                             coherent_jump_probability=1., registration_provider="model")
    cfg_off = replace(cfg_on, coherent_jump_probability=0.)
    sim_on, sim_off = N7Simulator(cfg_on), N7Simulator(cfg_off)
    seeds = [701, 702, 703, 704]
    rgb = source(cfg_on, len(seeds), device=dev)
    cap = sim_on.capture(rgb, seed=seeds, source_linear=True)
    jumped = sim_on.assemble(cap, provider="model")
    plain = sim_off.assemble(cap, provider="model")

    diff = (jumped["flow"][:, 1:] - plain["flow"][:, 1:]).norm(dim=-1)
    assert torch.equal(jumped["flow"][:, 0], plain["flow"][:, 0])
    # Every sample must have at least one jumped block (3..8 px) AND unjumped blocks (interior boundary!).
    for idx in range(len(seeds)):
        d = diff[idx]
        assert (d > 2.9).any() and (d < 8.1).all()
        assert (d == 0).any()
        # Deceptive high reliability on interior jumped cells.
        jumped_cells = (d > 2.9)[:, :, None, :, None].expand(-1, 4, 8, 4, 8).reshape(6, 32, 32)
        assert float(jumped["reliability"][idx, 1:][jumped_cells].min()) >= .90 - 1e-6

    # Batched coherent jumps match individual singletons bit-for-bit.
    for idx, s in enumerate(seeds):
        single_cap = sim_on.capture(rgb[idx:idx + 1], seed=[s], source_linear=True)
        single = sim_on.assemble(single_cap, provider="model")
        same(jumped["flow"][idx:idx + 1], single["flow"])
        same(jumped["reliability"][idx:idx + 1], single["reliability"])


def test_v4_support_frames_map_tracks_clean_frame_availability_on_2x_grid():
    cfg_static = quiet(native_size=32, context=0, noise=True, quantize=True)
    sim_static = N7Simulator(cfg_static)
    static_sample = sim_static.sample(source(cfg_static, 2), seed=[101, 102], source_linear=True)
    sf_static = static_sample["support_frames"]
    assert sf_static.shape == (2, 1, 64, 64) and sf_static.dtype == torch.float32
    assert bool(((sf_static >= 1.) & (sf_static <= 7.)).all())
    torch.testing.assert_close(sf_static, torch.full_like(sf_static, 7.), rtol=0, atol=1e-5)

    # Full 6-support hard occluder drops interior support_frames to ~1.0 (reference only).
    class AllSupportsOccluded(N7Simulator):
        def parameters(self, *args, **kwargs):
            p = super().parameters(*args, **kwargs)
            p["occluded"][:, 1:] = True
            p["hard"][:, 1:] = True
            p["occlusion_centre"].fill_(.5)
            p["occlusion_extent"].fill_(8.)
            p["occlusion_dark"].zero_()
            p["occlusion_tint"].fill_(.85)
            return p

    cfg_occ = quiet(native_size=32, context=0, noise=True, prnu_std=0., occlusion_probability=1.)
    occ_sample = AllSupportsOccluded(cfg_occ).sample(source(cfg_occ, 2, value=.05), seed=[201, 202], source_linear=True)
    sf_occ = occ_sample["support_frames"]
    assert sf_occ.shape == (2, 1, 64, 64)
    assert float(sf_occ[:, :, 28:36, 28:36].max()) < 1.05
    assert float(sf_occ[:, :, :6, :6].min()) > 6.95


@pytest.mark.parametrize("device", ("cpu", "mps"))
def test_v4_subpixel_clean_provider_residual_bounds_and_ideal_isolation(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    dev = torch.device(device)
    cfg = SimulatorConfig(native_size=64, context=0, source_origin=(128, 128),
                          coherent_jump_probability=1., registration_provider="subpixel_clean")
    sim = N7Simulator(cfg)
    seeds = [801, 802, 803, 804]
    rgb = source(cfg, len(seeds), device=dev)
    cap = sim.capture(rgb, seed=seeds, source_linear=True)
    sub = sim.assemble(cap, provider="subpixel_clean")
    ideal = sim.assemble(cap, provider="ideal")

    # Ideal remains strictly zero-error; subpixel_clean has zero reference error and [0.04, 0.14]-scale support jitter.
    assert torch.equal(ideal["flow"], cap["flow_true"])
    assert torch.equal(sub["flow"][:, 0], cap["flow_true"][:, 0])
    err = (sub["flow"][:, 1:] - cap["flow_true"][:, 1:])
    rms_per_sample = err.square().mean(dim=(1, 2, 3, 4)).sqrt()
    assert bool(((rms_per_sample > .025) & (rms_per_sample < .20)).all())
    assert float(err.abs().max()) < .75
    assert float(sub["reliability"][:, 1:, 4:-4, 4:-4].min()) >= .92 - 1e-6
    assert sub["registration_metadata"]["provider"] == "subpixel_clean"

    for idx, s in enumerate(seeds):
        single = sim.sample(rgb[idx:idx + 1], seed=[s], source_linear=True, provider="subpixel_clean")
        same(sub["flow"][idx:idx + 1], single["flow"])
        same(sub["reliability"][idx:idx + 1], single["reliability"])





