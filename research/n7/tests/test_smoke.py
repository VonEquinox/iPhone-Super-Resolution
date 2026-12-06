"""Known-answer and fault-injection checks for the qualification report."""
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from n7 import pipeline, smoke, train, unfold as unfold_module
from n7.losses import LossNormalizers, LossWeights


def _registration_flags():
    return ["--registration-calibration-sha256", train.file_sha256(train.REGISTRATION_CALIBRATION),
            "--allow-unaccepted-registration"]


def _registration_args():
    return smoke._parse_args(["--write-reference", "unused", "--output", "result", *_registration_flags()])


def test_error_reports_near_zero_and_location(monkeypatch):
    kthvalue = torch.Tensor.kthvalue
    calls = []

    def cpu_rank(tensor, rank):
        assert tensor.device.type == "cpu"
        calls.append(rank)
        return kthvalue(tensor, rank)

    monkeypatch.setattr(torch.Tensor, "kthvalue", cpu_rank)
    result = smoke.tensor_error(torch.tensor([1., 1e-6, .52]), torch.tensor([1., 0., .5]),
                                weight=lambda index: 7 if index == (2,) else 0,
                                valid=lambda index: index == (2,))
    assert result["relative_l2"] == pytest.approx(.02 / 1.25 ** .5, rel=3e-6)
    assert result["max_local"] == pytest.approx(.02 / .501, rel=3e-6)
    assert result["peak_local"]["index"] == [2]
    assert result["peak_local"]["weight"] == 7
    assert result["peak_local"]["valid"] is True
    assert result["p99_9_abs"] == pytest.approx(.02, rel=3e-6) and calls == [3]
    assert smoke.tensor_error(torch.tensor([1., 1e-8]), torch.tensor([1., 0.]))["passed"]
    zero = torch.zeros(1)
    assert smoke.tensor_error(zero, zero)["max_local"] == 0
    assert not smoke.tensor_error(torch.tensor([float("nan")]), zero)["passed"]


@pytest.mark.parametrize("seed", (17, 42, 81, 840521))
def test_reference_cpu_threads(tmp_path, seed):
    filename = tmp_path / "thread-reference.gz"
    original_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        reference = smoke.write_reference(filename, size="S", native_size=64, seed=seed,
                                          registration_args=_registration_args())
        payload = smoke._read(filename, reference["sha256"])
        torch.set_num_threads(2)
        result = smoke.compare_reference(payload, "cpu")
        assert reference["bytes"] > 0
        active_parameters = dict(smoke._reference_model(payload["identity"]).named_parameters())
        assert {f"gradient.{name}" for name in active_parameters} == payload["locked_gradients"].keys()
        assert payload["locked_gradients"].keys() <= result["comparisons"].keys()
        peaks = {f"{tensor}/{label}": {key: row[key] for key in
                                       ("max_ratio", "abs_error", "tolerance", "atol")}
                 for tensor, values in result["pointwise"].items() for label, row in values["readings"].items()
                 if row["sites"]}
        if seed == 840521:
            old = {key: value for key, value in payload.items()
                   if key not in ("intermediates", "boundary_audit", "frame_weight_vjp")}
            old.update(schema="n7-smoke-reference-v6")
            previous = tmp_path / "v6-equivalent.gz"
            started = time.perf_counter()
            smoke._write(previous, old)
            print(json.dumps(dict(v6_equivalent_bytes=previous.stat().st_size, v7_bytes=reference["bytes"],
                                  v6_equivalent_write_seconds=time.perf_counter() - started,
                                  v7_measurement_seconds=reference["measurement_seconds"],
                                  v7_write_and_hash_seconds=reference["serialization_seconds"])))
        print(json.dumps(dict(seed=seed, bytes=reference["bytes"], threads="1 vs 2",
                              relative_l2={name: row["relative_l2"] for name, row in result["comparisons"].items()},
                              geometry={key: result["geometry"][key] for key in
                                        ("sites", "position_changes", "tap_flips", "position_fraction", "tap_flip_fraction")},
                              locked_frame={name: row["relative_l2"]
                                            for name, row in result["numerics"]["frame_gradient"]["channels"].items()},
                              native_frame=result["native_frame_gradient"]["combined"]["relative_l2"],
                              pointwise_peaks=peaks)))
        assert result["passed"], result["first_over_limit"]
        assert max(row["max_ratio"] for row in peaks.values()) <= .1
        assert result["backward"]["first_divergence"] is None
    finally:
        torch.set_num_threads(original_threads)


def test_reference_rejects_changed_weight_and_fill(tmp_path, monkeypatch):
    filename = tmp_path / "reference.gz"
    receipt = smoke.write_reference(filename, size="S", native_size=32, registration_args=_registration_args())
    payload = smoke._read(filename, receipt["sha256"])
    baseline = smoke.compare_reference(payload, "cpu")
    assert baseline["passed"]
    assert not smoke.compare_reference(payload, "cpu", weight_delta=.001, baseline=baseline)["passed"]
    real_fill = pipeline.fill
    monkeypatch.setattr(pipeline, "fill", lambda *args, **kwargs: real_fill(*args, **kwargs) + .001)
    approximate = smoke.compare_reference(payload, "cpu", baseline=baseline)
    assert approximate["first_over_limit"] == "physical"
    assert not approximate["comparisons"]["physical"]["passed"]


def test_backward_trace_preserves_forward_and_parameter_gradients():
    model = train.make_pipeline("S", frame_check="blind")
    batch = smoke._reference_batch(17, 16, True, train.file_sha256(train.REGISTRATION_CALIBRATION))
    geometry = {}
    options = dict(weights=LossWeights(), normalizers=LossNormalizers(), all_gradients=True)
    smoke._measure_reference(model, batch, **options, geometry=geometry)
    positions = geometry["positions"]
    unobserved = smoke._measure_reference(model, batch, **options, positions=positions)
    cuts, audit, frame_weights = {}, smoke._BoundaryAudit(), {}
    observed = smoke._measure_reference(model, batch, **options, positions=positions,
                                        intermediates=cuts, boundary_audit=audit, frame_weight_vjp=frame_weights)
    assert observed.keys() == unobserved.keys()
    assert all(torch.equal(smoke._bytes(observed[key]), smoke._bytes(value)) for key, value in unobserved.items())
    assert len(frame_weights) == 13
    for name, value in frame_weights.items():
        assert smoke._native_weight_reduction(observed[name], value)["passed"], name
    assert cuts["unfold.C"]["gradient"] is not None
    assert cuts["unfold.C"]["gradient"].shape == cuts["unfold.W"]["gradient"].shape
    assert cuts["normalize.statistics"]["value"].shape[1] == 18
    assert cuts["normalize.auxiliary"]["value"].shape[1] == 24
    assert "loss.pixel_snr" in observed and "loss.weighted_pixel_snr" in observed
    assert "loss.luma_gradient" in observed and "loss.weighted_luma_gradient" in observed
    assert "loss.envelope" in observed and "loss.weighted_envelope" in observed
    assert "support_frames" in batch
    assert "gradient.prior.refine_2x.2.weight" in observed
    assert cuts["frame.logits"]["value"].shape[1] == 3
    assert cuts["frame.aux_confidence"]["value"].shape[2] == 1
    assert cuts["prior.statistics"]["value"].shape[-1] > cuts["normalize.statistics"]["value"].shape[-1]
    assert cuts["frame.head_input"]["gradient"].shape[1] == 2 * model.config.frame_width
    bce, = [row for name, row in audit.rows.items() if name.endswith(":binary_cross_entropy")]
    assert bce["differentiable_calls"] == 1 and bce["counts"]["at_zero"] == bce["counts"]["at_one"] == 0


@pytest.mark.parametrize("active", (False, True))
def test_backward_trace_distinguishes_active_and_disconnected_weight_faults(tmp_path, monkeypatch, active):
    path = tmp_path / "gradients.gz"
    receipt = smoke.write_reference(path, size="S", native_size=16, registration_args=_registration_args())
    reference = smoke._read(path, receipt["sha256"])
    expected = reference["expected"]
    if active:
        support = smoke._locked_site_masks(reference["batch"], expected, reference["geometry"])
        at = tuple(support["weight_reaches_confidence"].nonzero()[0].tolist())
    else:
        at = next((0, colour, 0, column) for colour, weight in enumerate(expected["unfold.W"][0, :, 0])
                  for column in range(len(weight)) if weight[column] == 0)
    original_unfold = pipeline.unfold

    def biased_gradient(*args, **kwargs):
        stats = original_unfold(*args, **kwargs)

        def fault(gradient):
            gradient = gradient.clone()
            gradient[at] += .25
            return gradient

        stats["W"].register_hook(fault)
        return stats

    monkeypatch.setattr(pipeline, "unfold", biased_gradient)
    result = smoke.compare_reference(reference, "cpu")
    backward = result["backward"]
    assert backward["first_divergence"] == "unfold.W"
    row = next(row for row in backward["order"] if row["tensor"] == "unfold.W")
    assert row["peak"]["index"] == list(at) and row["max_abs"] == pytest.approx(.25)
    assert row["different"]["exact"] == 1
    assert not backward["active_cuts"]["unfold.W"] and not result["numerics"]["passed"]
    if active:
        assert row["regions"]["weight_reaches_confidence"]["different"] == 1
        assert not backward["weight_to_confidence"]["passed"] and not result["numerics"]["passed"]
    else:
        for name in ("weight_zero", "signal_zero", "edge", "outside_core"):
            assert row["regions"][name]["different"] == 1
        assert row["forward_categories"]["different"]["reference"]["zero"] == 1
        assert backward["weight_to_confidence"]["max_abs"] == 0. and backward["active_cuts"]["unfold.W_to_confidence"]
    assert result["comparisons"]["output"]["max_abs"] == 0.


def test_head_weight_vjp_detects_parameter_reduction_fault(tmp_path, monkeypatch):
    path = tmp_path / "head.gz"
    receipt = smoke.write_reference(path, size="S", native_size=16, registration_args=_registration_args())
    reference = smoke._read(path, receipt["sha256"])
    factory = smoke._reference_model

    def biased_head(identity):
        model = factory(identity)
        model.frame_check.head.weight.register_hook(lambda gradient: gradient + .001)
        return model

    monkeypatch.setattr(smoke, "_reference_model", biased_head)
    result = smoke.compare_reference(reference, "cpu")
    assert result["backward"]["first_divergence"] == smoke.FRAME_GRADIENT
    assert result["geometry"]["passed"] and not result["numerics"]["passed"]
    reconstruction = result["backward"]["head_weight_vjp"]
    assert reconstruction["fp64_between_platforms"]["max_abs"] == 0
    assert reconstruction["actual_vs_fp64"]["max_abs"] == pytest.approx(.001, abs=5e-6)
    assert reconstruction["reference_vs_fp64"]["max_abs"] < 5e-6
    assert reconstruction["reference_vs_fp64"]["passed"] and not reconstruction["actual_vs_fp64"]["passed"]


def test_conv_vjp_long_cancellation_has_known_sum():
    cells = 2**16
    big = 2**24
    activation = torch.tensor([big, 1., -big, 1.]).repeat(cells // 4).reshape(2, 1, 128, 256)
    upstream = torch.ones_like(activation)
    expected = torch.full((1, 1, 1, 1), cells // 2, dtype=torch.float64)
    oracle = smoke._conv_weight_vjp(activation, upstream, (1, 1), (0, 0))
    assert torch.equal(oracle["sum"], expected)
    assert oracle["sum_abs"].item() == cells // 2 * (big + 1)
    terms = activation.flatten()
    sequential = np.float32(0.)
    for term in terms.numpy():
        sequential += term
    paired = terms
    while paired.numel() > 1:
        paired = paired[::2] + paired[1::2]
    assert sequential == 1. and paired.item() == cells // 4
    for result in (torch.tensor(sequential), paired):
        reading = smoke._native_weight_reduction(result.reshape_as(expected), oracle)
        assert reading["passed"] and reading["terms"] == cells
        assert 0 < reading["max_rho"] < reading["rho_limit"]


def test_serial_accumulation_can_exceed_the_partitioned_bound():
    activation = torch.ones(2, 1, 1, 8192)
    activation[0, 0, 0, 0] = 2**24
    oracle = smoke._conv_weight_vjp(activation, torch.ones_like(activation), (1, 1), (0, 0))
    assert oracle["sum"].item() == 2**24 + activation.numel() - 1
    sequential = np.float32(0.)
    for term in activation.flatten().numpy():
        sequential += term
    assert sequential == 2**24
    reading = smoke._native_weight_reduction(torch.full((1, 1, 1, 1), sequential), oracle)
    assert not reading["passed"] and reading["elements_above_serial_limit"] == 0


def test_conv_vjp_3x3_padding_has_known_taps():
    activation = torch.tensor([[[[1., -2.], [4., 8.]]]])
    upstream = torch.tensor([[[[2., 0.], [0., -3.]]]])
    expected = torch.tensor([[[[-3., 6., 0.], [-12., -22., -4.], [0., 8., 16.]]]], dtype=torch.float64)
    absolute = torch.tensor([[[[3., 6., 0.], [12., 26., 4.], [0., 8., 16.]]]], dtype=torch.float64)
    oracle = smoke._conv_weight_vjp(activation, upstream, (3, 3), (1, 1))
    assert torch.equal(oracle["sum"], expected)
    assert torch.equal(oracle["sum_abs"], absolute)


def test_native_weight_reduction_rejects_convolution_faults():
    activation = torch.tensor([[[[1., -2.], [4., 8.]]]])
    upstream = torch.tensor([[[[2., 0.], [0., -3.]]]])
    activation = torch.cat((activation, activation * 2))
    upstream = torch.cat((upstream, upstream * 3))
    oracle = smoke._conv_weight_vjp(activation, upstream, (3, 3), (1, 1))
    weight = torch.zeros(1, 1, 3, 3, requires_grad=True)

    def native(signal, adjoint, padding=1):
        output = torch.nn.functional.conv2d(signal, weight, padding=padding)
        return torch.autograd.grad(output, weight, adjoint)[0]

    correct = native(activation, upstream)
    expected = 7 * torch.tensor([[[[-3., 6., 0.], [-12., -22., -4.], [0., 8., 16.]]]])
    assert torch.equal(correct, expected) and smoke._native_weight_reduction(correct, oracle)["passed"]
    missing_tap = correct.clone()
    missing_tap[..., 1, 1] -= 2.
    faults = (missing_tap, native(activation.roll(1, dims=-1), upstream),
              native(torch.nn.functional.pad(activation, (1, 1, 1, 1), mode="replicate"), upstream, padding=0),
              native(activation[:1], upstream[:1]))
    for corrupted in faults:
        result = smoke._frame_weight_comparison("conv.weight", corrupted, corrupted, oracle, oracle,
                                                cross_limit=smoke.CPU_LIMIT)
        assert result["native_between_platforms"]["passed"] and result["fp64_between_platforms"]["passed"]
        assert not result["reference_vs_fp64"]["passed"] and not result["actual_vs_fp64"]["passed"]
        assert not result["passed"]


def test_native_weight_reduction_rejects_one_in_a_thousand_sign_errors():
    samples = torch.ones(2, 1, 20, 25)
    oracle = smoke._conv_weight_vjp(samples, samples, (1, 1), (0, 0))
    assert oracle["sum"].item() == 1000.
    assert smoke._native_weight_reduction(torch.full((1, 1, 1, 1), 1000.), oracle)["passed"]
    flipped = samples.clone()
    flipped[0, 0, 0, 0] = -1.
    native = (samples * flipped).sum().reshape(1, 1, 1, 1)
    assert native.item() == 998.
    reading = smoke._native_weight_reduction(native, oracle)
    assert not reading["passed"] and reading["elements_above_limit"] == 1


def test_fp64_cross_platform_gate_stays_independent_of_native_reduction():
    reference, local = [torch.full((1, 1, 1, 1), value) for value in (1., 1.001)]
    reference_vjp, local_vjp = [dict(sum=value.double(), sum_abs=value.double(), reduction_shape=[2, 1, 1])
                                for value in (reference, local)]
    result = smoke._frame_weight_comparison("conv.weight", local, reference, local_vjp, reference_vjp,
                                            cross_limit=smoke.CPU_LIMIT)
    assert result["reference_vs_fp64"]["passed"] and result["actual_vs_fp64"]["passed"]
    assert not result["fp64_between_platforms"]["passed"] and not result["passed"]


def test_replay_v6_reuses_exact_input_and_weights(tmp_path, monkeypatch):
    original = tmp_path / "original.gz"
    args = _registration_args()
    generated = smoke.write_reference(original, size="S", native_size=16, registration_args=args)
    payload = smoke._read(original, generated["sha256"])
    previous = tmp_path / "previous.gz"
    smoke._write(previous, dict(payload, schema="n7-smoke-reference-v6"))
    digest = train.file_sha256(previous)
    monkeypatch.setattr(smoke, "_reference_batch",
                        lambda *args, **kwargs: pytest.fail("Replay must retain the frozen input"))
    destination = tmp_path / "replay.gz"
    receipt = smoke.write_reference(destination, size="S", native_size=16, registration_args=args,
                                    from_v6=(previous, digest))
    replay = smoke._read(destination, receipt["sha256"])
    for key in ("input_sha256", "weights_sha256"):
        assert replay["identity"][key] == payload["identity"][key]
    assert replay["identity"]["replayed_v6_sha256"] == digest
    assert smoke._replay_check(payload["expected"], replay["expected"])["passed"]
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        smoke.write_reference(destination, size="S", native_size=16, registration_args=args,
                              from_v6=(previous, "0" * 64))


def test_sparse_neighbour_and_geometry_faults(tmp_path, monkeypatch):
    filename = tmp_path / "sparse.gz"
    receipt = smoke.write_reference(filename, size="S", native_size=64, registration_args=_registration_args())
    reference = smoke._read(filename, receipt["sha256"])
    baseline = smoke.compare_reference(reference, "cpu")
    fill = pipeline.fill

    def neighbour(*args, **kwargs):
        value = fill(*args, **kwargs)
        left, right = value[0, 2, :, :-1], value[0, 2, :, 1:]
        differences = (left - right).abs()
        eligible = (differences > .001 * left.abs().clamp_min(1e-12)) & (differences < 2e-6 * value.norm())
        assert eligible.any(), "Expected a sparse neighbour error below the image-wide limit"
        row, column = eligible.nonzero()[0].tolist()
        value = value.clone()
        value[0, 2, row, column] = right[row, column]
        return value

    with monkeypatch.context() as patcher:
        patcher.setattr(pipeline, "fill", neighbour)
        wrong_neighbour = smoke.compare_reference(reference, "cpu", baseline=baseline)
    comparison = wrong_neighbour["comparisons"]["physical"]
    assert comparison["relative_l2"] < comparison["limit"]
    assert wrong_neighbour["first_over_limit"] == "physical"
    assert wrong_neighbour["geometry"]["passed"] and not wrong_neighbour["numerics"]["passed"]
    point = next(row for row in wrong_neighbour["pointwise"]["physical"]["readings"].values()
                 if row["over_limit_count"])
    index = tuple(point["index"])
    assert point["over_limit_count"] == wrong_neighbour["pointwise"]["physical"]["over_limit_count"] == 1
    assert point["core_mask"] == bool(reference["batch"]["target_valid"][index])
    assert point["weight"] == dict(reference=float(reference["expected"]["unfold.W"][index]),
                                   actual=float(reference["expected"]["unfold.W"][index]))
    assert point["geometry"]["actual"] == point["geometry"]["reference"]
    assert len(point["geometry"]["reference"]["kind"]) == 7
    unfold = pipeline.unfold

    def shift_frame(raw, kinds, flow, cfa, **kwargs):
        flow_at = unfold_module.flow_at

        def shifted(*args, **kwargs):
            value = flow_at(*args, **kwargs).clone()
            value[1, ..., 0] += .01
            return value

        with monkeypatch.context() as patcher:
            patcher.setattr(unfold_module, "flow_at", shifted)
            return unfold(raw, kinds, flow, cfa, **kwargs)

    monkeypatch.setattr(pipeline, "unfold", shift_frame)
    wrong_geometry = smoke.compare_reference(reference, "cpu", baseline=baseline)
    assert not wrong_geometry["passed"] and not wrong_geometry["geometry"]["passed"]
    assert wrong_geometry["numerics"]["passed"] and wrong_geometry["own_geometry_replay"]["passed"]
    changed = [row for row in wrong_geometry["geometry"]["by_frame_axis"] if row["position_changes"]]
    assert [(row["frame"], row["axis"]) for row in changed] == [(1, "x")]
    assert changed[0]["invalid_positions"] == changed[0]["sites"]
    print(json.dumps(dict(neighbour_relative_l2=comparison["relative_l2"], neighbour_ratio=point["max_ratio"],
                          shifted_axis=changed[0])))


def test_geometry_accepts_adjacent_representation_and_requires_crossing():
    positions = torch.full((1, 1, 2, 112, 112), 2048.5)

    def geometry(positions):
        return dict(positions=positions, tap_xy=positions.round().int())

    expected = geometry(positions)
    moved = positions.clone()
    moved[0, 0, 0, 0, 0] = torch.nextafter(positions[0, 0, 0, 0, 0], torch.tensor(float("inf")))
    actual = geometry(moved)
    accepted = smoke._geometry_gate(actual, expected)
    assert accepted["passed"] and accepted["tap_flips"] == accepted["position_changes"] == 1
    actual["tap_xy"][0, 0, 1, 0, 1] += 1
    assert smoke._geometry_gate(actual, expected)["unexplained_taps"] == 1
    moved[0, 0, 0, 0, 1] = moved[0, 0, 0, 0, 0]
    excessive = smoke._geometry_gate(geometry(moved), expected)
    assert not excessive["passed"] and excessive["invalid_positions"] == excessive["unexplained_taps"] == 0
    moved[0, 0, 0, 0, 0] = torch.nextafter(moved[0, 0, 0, 0, 0], torch.tensor(float("inf")))
    assert smoke._geometry_gate(geometry(moved), expected)["invalid_positions"] == 1


def test_half_grid_gradient_probe_rejects_passing_boundary_gradient(monkeypatch):
    original_where = torch.where

    def faulty_unfold(*args, **kwargs):
        def boundary_gradient(condition, left, right):
            if left.requires_grad and isinstance(right, float) and right == 0.:
                condition = condition | (left == 0.)
            return original_where(condition, left, right)

        with monkeypatch.context() as scope:
            scope.setattr(torch, "where", boundary_gradient)
            return unfold_module.unfold(*args, **kwargs)

    monkeypatch.setattr(smoke, "unfold", faulty_unfold)
    report = smoke._device_ops(torch.device("cpu"))
    half_grid = report["operators"]["half_grid_offset_gradient"]
    assert not half_grid["passed"] and half_grid["device_vs_known_max_abs"] == [0., 1.5]


def test_last_63_bit_seed_reaches_reference_generation(tmp_path, monkeypatch):
    seed = (1 << 63) - 1
    path = tmp_path / "seed.gz"
    calls = []
    sample = train.N7Simulator.sample

    def observe(simulator, *args, **kwargs):
        calls.append(kwargs["seed"])
        return sample(simulator, *args, **kwargs)

    monkeypatch.setattr(train.N7Simulator, "sample", observe)
    args = smoke._parse_args(["--write-reference", str(path), "--output", str(tmp_path / "receipt.json"),
                              "--seed", str(seed), *_registration_flags()])
    assert args.seed == seed
    receipt = smoke.write_reference(path, size="S", native_size=16, seed=args.seed, registration_args=args)
    assert receipt["identity"]["seed"] == seed and calls == [(1 << 62) - 1]


def test_single_low_weight_neighbor_below_whole_image_error_floor():
    expected = torch.ones((1, 3, 128, 128))
    expected[0, 2, 0, :2] = torch.tensor([1e-7, 1.13e-7])
    weight = torch.ones_like(expected)
    weight[0, 2, 0, :2] = 0.
    actual = expected.clone()
    actual[0, 2, 0, 0] = expected[0, 2, 0, 1]
    whole = smoke.tensor_error(actual, expected)
    pointwise = smoke._pointwise_gate(actual, expected, weight, tensor="physical")
    assert whole["relative_l2"] < 6e-11 and whole["passed"]
    assert not pointwise["passed"]
    assert pointwise["readings"]["low_weight"]["index"] == (0, 2, 0, 0)
    print(json.dumps(dict(fault="single_low_weight_neighbor", relative_l2=whole["relative_l2"],
                          pointwise=pointwise["readings"]["low_weight"])))


def test_pointwise_passes_near_zero_in_both_weight_bands():
    reference = torch.full((4,), 1e-9)
    actual = reference + 1e-12
    weights = torch.tensor([1., 0., 1., 0.])
    for tensor in ("physical", "unfold.W", "unfold.S", "unfold.MX", "unfold.MY", "unfold.C"):
        result = smoke._pointwise_gate(actual, reference, weights, tensor=tensor)
        assert result["passed"] and result["over_limit_count"] == 0


@pytest.mark.parametrize("corrupt", ("none", "zero", "nearest"))
def test_device_operators_reject_zero_and_nearest(monkeypatch, corrupt):
    if corrupt == "zero":
        original = F.pixel_unshuffle
        monkeypatch.setattr(F, "pixel_unshuffle", lambda *args, **kwargs: original(*args, **kwargs) * 0.)
    if corrupt == "nearest":
        original = F.grid_sample
        monkeypatch.setattr(F, "grid_sample", lambda *args, **kwargs: original(*args, mode="nearest", **kwargs))
    report = smoke._device_ops(torch.device("cpu"))
    if corrupt == "none":
        assert report["passed"], {name: row for name, row in report["operators"].items() if not row["passed"]}
    else:
        assert not report["passed"]
        assert not report["operators"]["pixel_unshuffle" if corrupt == "zero" else "grid_sample"]["passed"]


def test_pressure_and_wait_gates_fail_closed():
    rows = [dict(memory=dict(peak_allocated=1000, peak_reserved=1500)) for _ in range(50)]
    assert smoke.memory_gate(rows)["passed"]
    rows[45]["memory"]["peak_reserved"] = 1531
    assert not smoke.memory_gate(rows)["passed"]
    rows[45]["memory"]["peak_reserved"] = None
    assert not smoke.memory_gate(rows)["measured"]
    step = dict(data=.04, simulation=.3, forward=.3, backward=.3, optimization=.06,
                native_size=256, batch_size=1, total=1., memory={})
    assert smoke.data_wait_gate([step] * 20)["passed"]
    assert not smoke.data_wait_gate([dict(step, data=.051)] * 20)["passed"]
    assert not smoke.data_wait_gate([step] * 19)["measured"]
    report = smoke._finish({"checks": {name: {"passed": True, "measured": True}
                                       for name in smoke.REQUIRED if name != "data_wait"}})
    assert not report["passed"] and report["unmeasured"] == ["data_wait"]


def test_reference_only_exits_nonzero_even_when_reference_passes(tmp_path, monkeypatch):
    source = tmp_path / "unused.gz"
    source.write_bytes(b"fixture")
    monkeypatch.setattr(smoke, "_read", lambda path, sha: {"identity": {}})
    monkeypatch.setattr(smoke, "_require_reference", lambda *args, **kwargs: None)
    monkeypatch.setattr(smoke, "compare_reference", lambda *args, **kwargs: dict(
        passed=True, reference_native_size=512))
    path = tmp_path / "report.json"
    assert smoke.main(["--reference", str(source), "--reference-only", "--reference-sha256", "0" * 64,
                       *_registration_flags(),
                       "--output", str(path)]) == 1
    report = json.loads(path.read_text())
    assert not report["passed"] and report["checks"]["reference"]["passed"]
    assert "stress" in report["unmeasured"]


def test_pressure_uses_default_training_schedule_and_fifty_updates(monkeypatch):
    calls = []
    def rows(args, device, size, configs, lanes, batches, normals, **options):
        assert (size, batches, options["real_data"]) == ("L", {256: 1, 512: 1}, False)
        for lane in lanes:
            calls.append(lane)
            yield dict(native_size=lane)
    monkeypatch.setattr(smoke, "_train_rows", rows)
    result = smoke._stress(SimpleNamespace(large_every=4), torch.device("cpu"), {}, None, [],
                           weights=None, deadline=lambda: None)
    assert result["passed"] and result["large_steps"] == 12
    assert calls == [256, 256, 256, 512] * 12 + [256, 256]


def test_capacity_doubles_until_oom_and_reserves_headroom(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=1000))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(train, "memory", lambda device: dict(allocated=0, reserved=0))
    def rows(args, device, size, configs, lanes, batches, normalizers, **options):
        for lane in lanes:
            batch = batches[lane]
            if batch == 8:
                raise RuntimeError("HIP error: out of memory")
            yield _timed_row(lane, batch, 900 if batch == 4 else 400)
    monkeypatch.setattr(smoke, "_train_rows", rows)
    reports = []
    stage = {"results": {}}
    smoke._capacity(SimpleNamespace(max_batch=16), torch.device("cpu"), "M", {256: None, 512: None}, None, None,
                    stage, lambda: None, lambda: reports.append(len(stage["results"])))
    assert stage["passed"] and stage["candidates"] == {"256": [1, 2], "512": [1, 2]}
    for attempts in stage["results"].values():
        assert [row["batch"] for row in attempts] == [1, 2, 4, 8]
        assert attempts[-1]["oom"]["recovery"]["passed"]
        assert attempts[-1]["oom"]["after_reclaim"]["reserved"] == 0
    assert len(reports) == 10
    with pytest.raises(RuntimeError, match="illegal memory access"):
        smoke._attempt(lambda: (_ for _ in ()).throw(RuntimeError("HIP error: illegal memory access")), "cpu")


def _timed_row(lane, batch, peak):
    return dict(native_size=lane, batch_size=batch, data=.01, simulation=.3, forward=.3, backward=.3,
                optimization=.09, total=1., memory=dict(peak_allocated=peak - 10, peak_reserved=peak))


def test_mixed_capacity_recommends_only_actual_passing_pair(monkeypatch):
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    def rows(args, device, size, configs, lanes, batches, normalizers, **options):
        assert options["real_data"] and lanes == [256, 256, 256, 512] * 10
        for lane in lanes:
            yield _timed_row(lane, batches[lane], 900 if lane == 512 and batches[lane] == 4 else 800)
    monkeypatch.setattr(smoke, "_train_rows", rows)
    stage = dict(attempts=[])
    smoke._mixed_capacity(SimpleNamespace(large_every=4, batch_256=None, batch_512=None), "cpu", "M", {},
                          None, None, {"256": [1, 2, 4], "512": [1, 2, 4]}, 1000, stage,
                          lambda: None, lambda: None)
    assert stage["recommended_batch"] == {256: 4, 512: 2}
    assert not stage["attempts"][0]["memory"]["passed"]
    assert len(stage["attempts"][1]["rows"]) == 40 and stage["estimated_20k_seconds"] == 20000
    assert stage["timing"]["512"]["timings"]["simulation"]["p95"] == .3


def test_mixed_capacity_retries_high_512_from_peak_lane_counterexample(monkeypatch):
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def rows(args, device, size, configs, lanes, batches, normalizers, **options):
        for lane in lanes:
            peak = 900 if batches[256] == 4 and lane == 512 else 800
            yield _timed_row(lane, batches[lane], peak)

    monkeypatch.setattr(smoke, "_train_rows", rows)
    stage = dict(attempts=[])
    smoke._mixed_capacity(SimpleNamespace(large_every=4, batch_256=None, batch_512=None), "cpu", "M", {},
                          None, None, {"256": [1, 2, 4], "512": [1, 2, 4]}, 1000, stage,
                          lambda: None, lambda: None)
    assert stage["recommended_batch"] == {256: 2, 512: 4}
    statuses = {(row["batches"][256], row["batches"][512]): row["status"] for row in stage["candidate_pairs"]}
    assert statuses[(4, 4)] == "failed" and statuses[(4, 2)] == "failed" and statuses[(4, 1)] == "failed"
    assert statuses[(2, 1)] == "passed" and statuses[(2, 4)] == "passed" and statuses[(2, 2)] == "untried"


def test_oom_recovery_failure_stops_capacity_search(monkeypatch):
    device = torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=1000))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(train, "memory", lambda device: dict(allocated=0, reserved=0))

    def rows(*args, **kwargs):
        if kwargs.get("warmup"):
            raise RuntimeError("HIP error: out of memory")
        raise RuntimeError("HIP error: illegal memory access")

    monkeypatch.setattr(smoke, "_train_rows", rows)
    report = dict(results={})
    with pytest.raises(RuntimeError, match="illegal memory access"):
        smoke._capacity(SimpleNamespace(max_batch=16), device, "M", {256: None, 512: None}, None, None,
                        report, lambda: None, lambda: None)
    assert list(report["results"]) == ["256"]
    failure = report["results"]["256"][0]["oom"]
    assert "out of memory" in failure["error"]
    assert failure["recovery"] == dict(passed=False, exception="RuntimeError", error="HIP error: illegal memory access")


def test_deadline_keeps_completed_stage_and_partial_rows(tmp_path, monkeypatch, capsys):
    def qualification(args, device, weights, report, stage, deadline, publish):
        stage("identity", lambda: {"passed": True})

        def partial():
            report["checks"]["stress"] = dict(measured=False, passed=False, rows=[{"step": 1}])
            raise smoke.DeadlineReached("test budget")

        stage("stress", partial)

    monkeypatch.setattr(smoke, "_qualification", qualification)
    output = tmp_path / "smoke.json"
    assert smoke.main(["--reference", str(tmp_path / "ref"), "--reference-sha256", "0" * 64,
                       "--output", str(output)]) == 1
    result = json.loads(output.read_text())
    assert result["status"] == "deadline" and result["stopped_phase"] == "stress"
    assert result["checks"]["identity"]["passed"] and result["checks"]["stress"]["rows"] == [{"step": 1}]
    assert "stress" in result["unmeasured"]


@pytest.fixture
def fake_hip_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "test-hip")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=1000))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(smoke.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(train, "setup_device", torch.device)
    monkeypatch.setattr(train, "_runtime_identity", lambda device: {})
    monkeypatch.setattr(train, "data_identity", lambda *args, **kwargs: {})
    monkeypatch.setattr(smoke, "_require_reference", lambda *args, **kwargs: None)
    monkeypatch.setattr(smoke, "_read", lambda *args: {"identity": {"normalizers": {}}})
    monkeypatch.setattr(smoke, "_device_ops", lambda device: {"passed": True})
    monkeypatch.setattr(smoke, "_strict_update", lambda *args, **kwargs: {"passed": True})
    monkeypatch.setattr(smoke, "_simulator_checks", lambda *args, **kwargs: {"passed": True})

    def scan(args, device, size, configs, normalizers, weights, stage, deadline, publish):
        stage.update(measured=True, passed=True, candidates={"256": [2, 4], "512": [4]})

    monkeypatch.setattr(smoke, "_capacity", scan)
    output = tmp_path / "smoke.json"
    flags = ["--reference", str(tmp_path / "mock.gz"), "--reference-sha256", "0" * 64,
             "--output", str(output), "--device", "cuda", "--data", str(tmp_path),
             "--mixed-manifest", str(tmp_path / "mock.json"), "--loss-calibration", "none"]
    return flags, output


@pytest.mark.parametrize(("failed_device", "diagnostic"), (("cpu", False), ("cuda", True)))
def test_comparison_failure_keeps_all_training_checks_running(fake_hip_smoke, monkeypatch, failed_device, diagnostic):
    flags, output = fake_hip_smoke
    monkeypatch.setattr(train, "registration_identity", lambda args: dict(
        diagnostic=diagnostic, diagnostic_reasons=["fixture"] if diagnostic else []))
    devices = []

    def compare(reference, device, **kwargs):
        device = torch.device(device).type
        devices.append(device)
        if device == "cuda":
            assert kwargs["baseline"]["passed"] == (failed_device != "cpu")
        return dict(passed=device != failed_device, first_over_limit="physical" if device == failed_device else None)

    monkeypatch.setattr(smoke, "compare_reference", compare)
    monkeypatch.setattr(smoke, "_train_rows", lambda args, device, size, configs, lanes, batches, normalizers, **kwargs:
                        (_timed_row(lane, batches[lane], 800) for lane in lanes))
    assert smoke.main(flags) == 1
    result = json.loads(output.read_text())
    assert devices == ["cpu", "cuda"]
    assert result["comparison_passed"] is False and result["checks_passed"] is True
    assert result["passed"] is False and result["diagnostic"] is diagnostic and result["unmeasured"] == []
    failed = "reference_cpu" if failed_device == "cpu" else "reference"
    assert result["checks"][failed]["first_over_limit"] == "physical"
    assert {key: result["stage_status"][key] for key in smoke.REQUIRED} == {
        key: "failed" if key == failed else "passed" for key in smoke.REQUIRED}
    for size in ("M", "L"):
        assert result["checks"][f"mixed_{size}"]["recommended_batch"] == {"256": 4, "512": 4}
    assert result["checks"]["stress"]["large_steps"] == 12


@pytest.mark.parametrize("error", (smoke.DeadlineReached("budget during retry"), RuntimeError("retry failed")))
def test_interrupted_retry_keeps_recommendation_and_updates_both_statuses(fake_hip_smoke, monkeypatch, error):
    flags, output = fake_hip_smoke
    monkeypatch.setattr(smoke, "compare_reference", lambda *args, **kwargs: dict(passed=True))

    def rows(args, device, size, configs, lanes, batches, normalizers, **kwargs):
        for index, lane in enumerate(lanes):
            if batches[256] == 2 and index == 5:
                raise error
            yield _timed_row(lane, batches[lane], 800)

    monkeypatch.setattr(smoke, "_train_rows", rows)
    assert smoke.main([*flags, *_registration_flags()]) == 1
    result = json.loads(output.read_text())
    assert result["comparison_passed"] is True and result["checks_passed"] is False
    assert not result["passed"] and "mixed_M" in result["unmeasured"]
    mixed = result["checks"]["mixed_M"]
    assert mixed["recommended_batch"] == {"256": 4, "512": 4}
    status = "incomplete" if isinstance(error, smoke.DeadlineReached) else "failed"
    assert result["stage_status"]["mixed_M"] == status
    assert mixed["attempts"][1]["status"] == mixed["candidate_pairs"][1]["status"] == status
    assert mixed["attempts"][1]["reason"] == mixed["candidate_pairs"][1]["reason"] == str(error)
    assert len(mixed["attempts"][1]["rows"]) == 5


def test_reference_rejects_false_geometry_and_changed_input(tmp_path):
    path = tmp_path / "small.gz"
    args = _registration_args()
    receipt = smoke.write_reference(path, size="S", native_size=32, registration_args=args)
    reference = smoke._read(path, receipt["sha256"])
    options = dict(formal=False, registration=train.registration_identity(args))
    smoke._require_reference(reference, None, None, None, None, **options)
    reference["identity"]["native_size"] = 512
    with pytest.raises(ValueError, match="geometry|ROI"):
        smoke._require_reference(reference, None, None, None, None, **options)
    reference["identity"]["native_size"] = 32
    reference["batch"]["raw"].flatten()[0] += .001
    with pytest.raises(ValueError, match="input SHA"):
        smoke._require_reference(reference, None, None, None, None, **options)


def test_reference_receipt_pins_versions_and_checks_tensors_before_comparison(tmp_path, monkeypatch):
    path = tmp_path / "reference.gz"
    output = tmp_path / "receipt.json"
    assert smoke.main(["--write-reference", str(path), "--output", str(output), "--size", "S",
                       "--reference-native-size", "32", "--loss-calibration", "none", *_registration_flags()]) == 0
    receipt = json.loads(output.read_text())
    assert receipt["bytes"] == path.stat().st_size and receipt["sha256"] == train.file_sha256(path)
    assert receipt["diagnostic"] and receipt["identity"]["torch"] == str(torch.__version__)
    assert receipt["identity"]["registration"]["sha256"] == train.file_sha256(train.REGISTRATION_CALIBRATION)
    assert receipt["identity"]["sources_sha256"] == smoke.canonical_sha256(receipt["identity"]["sources"])
    assert receipt["identity"]["roi_seed"] != receipt["identity"]["seed"]
    payload = smoke._read(path, receipt["sha256"].upper())
    registration = train.registration_identity(_registration_args())
    options = dict(formal=False, registration=registration)
    smoke._require_reference(payload, None, None, None, None, **options)
    identity = payload["identity"]
    for key, value in (("torch", "0.0-made-up"), ("snapshot_sha256", "0" * 64)):
        forged = tmp_path / f"{key}.gz"
        smoke._write(forged, dict(payload, identity=dict(identity, **{key: value})))
        with monkeypatch.context() as scope:
            scope.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("Unverified file was deserialized"))
            with pytest.raises(ValueError, match="Reference file .* SHA-256 mismatch"):
                smoke._read(forged, receipt["sha256"])
        if key == "snapshot_sha256":
            forged_payload = smoke._read(forged, train.file_sha256(forged))
            with pytest.raises(ValueError, match="Unexpected reference.identity.snapshot_sha256"):
                smoke._require_reference(forged_payload, None, None, None, None, **options)
    for name in ("physical", "output", "unfold.C", "loss.pixel_snr", "loss.luma_gradient", "loss.envelope",
                 "gradient.prior.head.weight", "gradient.prior.refine_2x.2.weight"):
        value = payload["expected"][name]
        wrong_shape = value.unsqueeze(0) if value.ndim == 0 else value[0:0]
        for replacement, problem in ((wrong_shape, "shape"), (value.double(), "dtype"),
                                     (torch.full_like(value, float("nan")), "nonfinite")):
            bad = dict(payload, expected=dict(payload["expected"], **{name: replacement}))
            with pytest.raises(ValueError, match=rf"Expected tensor {name} .*{problem}"):
                smoke._require_reference(bad, None, None, None, None, **options)
    locked = dict(payload["locked_gradients"])
    locked.pop("gradient.prior.head.bias")
    with pytest.raises(ValueError, match="Missing expected tensor gradient.prior.head.bias"):
        smoke._require_reference(dict(payload, locked_gradients=locked), None, None, None, None, **options)
    cuts = dict(payload["intermediates"])
    stat = cuts["unfold.W"]
    cuts["unfold.W"] = dict(stat, gradient=stat["gradient"][:, :, :-1])
    with pytest.raises(ValueError, match=r"intermediate unfold.W.gradient must have shape"):
        smoke._require_reference(dict(payload, intermediates=cuts), None, None, None, None, **options)
    weight_vjps = dict(payload["frame_weight_vjp"])
    vjp = weight_vjps[smoke.FRAME_GRADIENT]
    for replacement in (dict(vjp, sum_abs=vjp["sum_abs"].float()), dict(vjp, reduction_shape=[6, 1, 1]),
                        dict(vjp, sum_abs=torch.zeros_like(vjp["sum_abs"]))):
        weight_vjps[smoke.FRAME_GRADIENT] = replacement
        with pytest.raises(ValueError, match="Invalid reference FP64 frame weight VJP"):
            smoke._require_reference(dict(payload, frame_weight_vjp=weight_vjps), None, None, None, None, **options)
    with pytest.raises(ValueError, match=r"reference.identity.diagnostic"):
        smoke._require_reference(payload, None, None, None, None, formal=False,
                                 registration=dict(registration, diagnostic=False))
    with pytest.raises(ValueError, match=r"reference.identity.diagnostic"):
        smoke._require_reference(dict(payload, identity=dict(identity, diagnostic=False)),
                                 None, None, None, None, **options)


def test_reference_aborts_when_startup_sample_reports_wrong_calibration(tmp_path, monkeypatch):
    path = tmp_path / "reference.gz"
    sample = train.N7Simulator.sample

    def wrong_metadata(simulator, *args, **kwargs):
        result = sample(simulator, *args, **kwargs)
        result["metadata"]["registration_calibration_sha256"] = None
        return result

    monkeypatch.setattr(train.N7Simulator, "sample", wrong_metadata)
    with pytest.raises(ValueError, match=r"metadata registration_calibration_sha256 mismatch"):
        smoke.write_reference(path, size="S", native_size=16, registration_args=_registration_args())
    assert not path.exists()


def test_full_diagnostic_checks_cannot_qualify_trial():
    checks = {name: dict(measured=True, passed=True) for name in smoke.REQUIRED}
    checks["device_ops"].update(operator_table_passed=True, strict_update=dict(passed=True))
    report = smoke._finish(dict(diagnostic=True, checks=checks))
    assert report["checks_passed"] and not report["passed"]
    assert report["comparison_passed"] and report["stage_status"]["operator_table"] == "passed"
    checks["device_ops"]["operator_table_passed"] = False
    assert not smoke._finish(report)["comparison_passed"] and report["checks_passed"]


def test_formal_reference_rejects_tier_and_calibration_mismatches():
    args = _registration_args()
    registration = train.registration_identity(args)
    model = train.make_pipeline("M")
    reference = dict(identity=dict(size="S", calibration=train._calibration_identity()), batch={})
    source = smoke._reference_sources()
    options = dict(formal=True, registration=registration)
    reference["identity"].update(size="S", native_size=512, model_config=model.model_config(),
                                 frame_margin_cells=3, loss_weights=vars(train._loss_weights(args)),
                                 normalizers=vars(train.LossNormalizers()), loss_calibration_sha256="none",
                                 sources=source, sources_sha256=smoke.canonical_sha256(source),
                                 registration=registration, diagnostic=True, frame_check="plain", offset=True,
                                 device="cpu", deterministic=True, deterministic_warn_only=False,
                                 system="Darwin", machine="arm64", threads=1, seed=args.seed)
    with pytest.raises(ValueError, match=r"reference.identity\.size"):
        smoke._require_reference(reference, model, args, train.LossNormalizers(), "none", **options)
    reference["identity"]["size"] = "M"
    with pytest.raises(ValueError, match=r"reference.identity\.loss_calibration_sha256"):
        smoke._require_reference(reference, model, args, train.LossNormalizers(), "other", **options)


def test_gpu_budget_uses_cpu_floor_and_cap_and_local_is_diagnostic():
    assert smoke.device_l2_limit(0.) == 3e-6
    assert smoke.device_l2_limit(1e-6) == 8e-6
    assert smoke.device_l2_limit(9e-6) == 2e-5
    for invalid in (None, float("nan"), float("inf"), -1.):
        with pytest.raises(ValueError, match="Invalid CPU reference baseline"):
            smoke.device_l2_limit(invalid)
    result = smoke.tensor_error(torch.tensor([1., 1e-6]), torch.tensor([1., 0.]))
    assert result["max_local"] > 5e-4 and result["passed"]


def test_simulator_replay_pinpoints_first_difference(monkeypatch):
    config = _registration_args()
    config.seed = 17
    assert smoke._simulator_checks(config, torch.device("cpu"))["passed"]
    nonzero = torch.Tensor.nonzero

    def host_nonzero(tensor, *args, **kwargs):
        assert tensor.device.type == "cpu"
        return nonzero(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "nonzero", host_nonzero)
    reference = {"raw": torch.zeros(2, 3)}
    actual = {"raw": torch.tensor([[0., 1., 0.], [0., 0., 0.]])}
    assert smoke._first_tensor_difference(reference, actual) == dict(tensor="raw", index=(0, 1), expected=0., actual=1.)
    assert smoke._first_tensor_difference({"zero": torch.tensor(-0.)}, {"zero": torch.tensor(0.)})["index"] == ()


def test_dispatched_update_audits_simulation_forward_backward_and_optimizer(monkeypatch):
    args = _registration_args()
    device = train.setup_device("cpu")
    result = smoke._strict_update(args, device, train._loss_weights(args), train.LossNormalizers())
    assert result["passed"], result["failure"]
    assert any(name.startswith("aten.convolution_backward.") for name in result["operators"])
    assert any("foreach_norm" in name for name in result["operators"])
    assert any(name.startswith("aten.poisson.") for name in result["operators"])
    assert any(name.startswith("aten.addcdiv_.") for name in result["operators"])


def test_smoke_cli_accepts_subpixel_clean_and_envelope_weight(tmp_path):
    args = smoke._parse_args([
        "--write-reference", str(tmp_path / "ref.gz"), "--output", str(tmp_path / "out.json"),
        "--registration-mix", "model:0.55,subpixel_clean:0.45", "--envelope-weight", "0.2",
        *_registration_flags(),
    ])
    assert args.registration_mix_parsed == (("model", pytest.approx(.55)), ("subpixel_clean", pytest.approx(.45)))
    assert train._loss_weights(args).envelope == pytest.approx(.2)
