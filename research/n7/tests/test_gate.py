"""Qualification contracts and zero-initializer invariants."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from n7 import gate, train
from n7.data import route_data
from n7.losses import LossNormalizers, LossWeights, frame_check_loss, n7_loss
from n7.simulate import N7Simulator, SimulatorConfig


def _loss_record(contract):
    return dict(schema=gate.LOSS_SCHEMA, contract=contract, contract_sha256=gate.contract_sha256(contract),
                normalizers={name: 2. for name in vars(LossNormalizers())}, valid_for_gate=True,
                diagnostic=False, diagnostic_reasons=[], seed=18, batch_256=5, steps=300)


@pytest.mark.parametrize(("field", "replacement", "reason"), (
    ("schema", "n7-loss-calibration-v6", "schema must be"),
    ("schema", "n7-loss-calibration-v5", "schema must be"),
    ("schema", "n7-loss-calibration-v4", "schema must be"),
    ("schema", "n7-loss-calibration-v3", "schema must be"),
    ("contract_sha256", "0" * 64, "does not match the report's contract"),
    ("normalizers", {"main": 1.}, "all eight"),
    ("normalizers", {"main": 1., "chroma": 1., "display": 1., "pixel_snr": 1., "frame": 1.,
                     "chroma_gradient": 1., "luma_gradient": 1.}, "all eight"),
    ("divisor", 0., "finite positive"),
    ("divisor", float("inf"), "finite positive"),
    ("divisor", True, "finite positive"),
))
def test_loss_rejects_invalid_metadata_or_divisors(tmp_path, field, replacement, reason):
    path = tmp_path / "loss.json"
    contract = {"data": {"sha256": "one"}, "large_every": 4}
    report = _loss_record(contract)
    if field == "divisor":
        report["normalizers"]["frame"] = replacement
    else:
        report[field] = replacement
    path.write_text(json.dumps(report))
    _, digest, reasons = gate.check_loss_calibration(path, contract)
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert any(reason in item for item in reasons)


def test_loss_rejects_stale_v4_six_term_calibration(tmp_path):
    path = tmp_path / "loss-v4.json"
    contract = {"data": {"sha256": "one"}, "large_every": 4}
    stale = dict(
        schema="n7-loss-calibration-v4", contract=contract, contract_sha256=gate.contract_sha256(contract),
        normalizers={"main": 1., "chroma": 1., "display": 1., "pixel_snr": 1., "frame": 1., "chroma_gradient": 1.},
        valid_for_gate=True, diagnostic=False, diagnostic_reasons=[],
    )
    path.write_text(json.dumps(stale))
    _, _, reasons = gate.check_loss_calibration(path, contract)
    assert any("schema must be n7-loss-calibration-v7" in item for item in reasons)
    assert any("all eight" in item for item in reasons)


def test_loss_uses_exactly_the_bytes_it_parsed(tmp_path, monkeypatch):
    path = tmp_path / "loss.json"
    contract = {"data": {"sha256": "one"}, "large_every": 4}
    original = json.dumps(_loss_record(contract)).encode()
    path.write_bytes(original)
    read_bytes = Path.read_bytes
    calls = []

    def replace_after_read(file):
        data = read_bytes(file)
        if file == path:
            calls.append(file)
            file.write_text("{}")
        return data

    monkeypatch.setattr(Path, "read_bytes", replace_after_read)
    normalizers, digest, reasons = gate.check_loss_calibration(path, contract)
    assert not reasons and normalizers.main == normalizers.pixel_snr == normalizers.luma_gradient == normalizers.envelope == normalizers.frame == 2.
    assert calls == [path] and digest == hashlib.sha256(original).hexdigest()


def test_gate_contracts_bind_eight_loss_terms_and_fine_pooling_weights():
    model = train.make_pipeline("S")
    loss = gate.loss_contract(**_contract_inputs(model))
    assert gate.LOSS_SCHEMA == "n7-loss-calibration-v7"
    assert gate.PREFLIGHT_SCHEMA == "n7-preflight-v7"
    assert loss["zero_initialization"]["pooling_weights"] == [1.3, 1.15, 1.0, 1.0, 1.0]
    assert loss["zero_initialization"]["pixel_snr_knee"] == .03
    assert set(loss["zero_initialization"]["loss_terms"]) == {
        "main", "chroma", "display", "pixel_snr", "frame", "chroma_gradient", "luma_gradient", "envelope"
    }
    base = gate.preflight_contract(loss, size="S", model=model, weights=LossWeights(), loss_sha256="a" * 64)
    shifted = gate.preflight_contract(loss, size="S", model=model, weights=LossWeights(envelope=.10),
                                      loss_sha256="a" * 64)
    assert base["loss_weights"]["pixel_snr"] == .65
    assert base["loss_weights"]["frame"] == .2
    assert base["loss_weights"]["chroma_gradient"] == .30
    assert base["loss_weights"]["luma_gradient"] == .35
    assert base["loss_weights"]["envelope"] == .05
    assert shifted["loss_weights"]["envelope"] == .10
    assert gate.contract_sha256(base) != gate.contract_sha256(shifted)


def test_preflight_collects_qualification_errors(tmp_path):
    path = tmp_path / "preflight.json"
    digest = "a" * 64
    contract = {"size": "M", "loss_calibration_sha256": digest}
    report = dict(schema=gate.PREFLIGHT_SCHEMA, contract=contract, contract_sha256=gate.contract_sha256(contract),
                  complete=False, valid_for_gate=False, passed=False, loss_calibration_sha256=digest,
                  rows=[dict(key=key, gate=True, status="passed") for key in gate.REQUIRED_ROWS])
    report["rows"][0]["gate"] = False
    path.write_text(json.dumps(report))
    _, reasons = gate.check_preflight(path, contract, loss_sha256=digest)
    assert reasons == ["complete must be true", "valid_for_gate must be true", "passed must be true",
                       "required row 'denoising' must have gate=true"]


def _contract_inputs(model):
    config = SimulatorConfig(native_size=32, context=0)
    return dict(data={"pixels": {"sha256": "a" * 64}},
                calibration=train._calibration_identity(),
                registration={"schema": "test-registration", "acceptance": {"passed": True}},
                configs={256: config, 512: config}, large_every=4, registration_mix=(("model", 1.),),
                model=model, frame_check="plain", device="cpu")


def test_numerical_file_manifest_binds_every_declared_file(tmp_path, monkeypatch):
    worktree = Path(gate.__file__).resolve().parents[1]
    route = Path(route_data().__file__).parent
    filenames = (
        "n7/__init__.py", "n7/data.py", "n7/evidence.py", "n7/gate.py", "n7/infer.py", "n7/losses.py",
        "n7/noise.py", "n7/normalize.py", "n7/pipeline.py", "n7/registration.py", "n7/scenes.py",
        "n7/simulate.py", "n7/train.py", "n7/unfold.py", "reference/network.py", "reference/unfold.py",
        "route_b/data/mixed.py", "route_b/data/pixelshift.py", "route_b/data/sources.py",
    )
    inputs = _contract_inputs(train.make_pipeline("S"))
    original = gate.loss_contract(**inputs)
    assert set(original["code"]) == set(filenames)
    for name in filenames:
        source = route / Path(name).name if name.startswith("route_b/") else worktree / name
        data = source.read_bytes()
        assert original["code"][name] == hashlib.sha256(data).hexdigest()
        destination = tmp_path / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    monkeypatch.setattr(gate, "__file__", str(tmp_path / "n7/gate.py"))
    monkeypatch.setattr(gate, "route_data", lambda: SimpleNamespace(__file__=tmp_path / "route_b/data/mixed.py"))
    assert gate.loss_contract(**inputs) == original
    expected = gate.contract_sha256(original)
    for name in filenames:
        path = tmp_path / name
        data = path.read_bytes()
        path.write_bytes(data + b"\n")
        assert gate.contract_sha256(gate.loss_contract(**inputs)) != expected, name
        path.write_bytes(data)
    path = tmp_path / "route_b/data/flickr2k.py"
    path.write_bytes((route / "flickr2k.py").read_bytes())
    assert gate.loss_contract(**inputs) == original
    with_flickr = gate.loss_contract(**inputs, flickr2k=True)
    assert with_flickr["code"]["route_b/data/flickr2k.py"] == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("frame_check", ("plain", "blind"))
def test_zero_initializer_tier_equivalence(frame_check):
    torch.manual_seed(17)
    config = SimulatorConfig(native_size=32, context=0)
    simulator = N7Simulator(config)
    source = torch.rand(1, 3, config.source_side, config.source_side)
    sample = simulator.sample(source, seed=17, provider="ideal")
    models = [train.make_pipeline(tier, frame_check) for tier in ("S", "M")]
    with torch.no_grad():
        predictions = [model(sample) for model in models]
        terms = [train.training_loss(model, prediction, sample, LossWeights(), LossNormalizers(), (3, 5))[1]
                 for model, prediction in zip(models, predictions)]
    outputs = {name: float((predictions[0][name] - predictions[1][name]).abs().max())
               for name in ("output", "physical", "confidence", "offset")}
    raw_terms = {name: float((terms[0][name] - terms[1][name]).abs()) for name in vars(LossNormalizers())}
    print(json.dumps(dict(frame_check=frame_check, output_max_abs=outputs, raw_term_abs=raw_terms)))
    assert not any(outputs.values()) and not any(raw_terms.values())
    normalizer_contracts = [gate.loss_contract(**dict(_contract_inputs(model), frame_check=frame_check)) for model in models]
    assert normalizer_contracts[0] == normalizer_contracts[1]
    assert gate.preflight_contract(normalizer_contracts[0], size="S", model=models[0], weights=LossWeights(),
                                   loss_sha256="a" * 64) != gate.preflight_contract(
                                       normalizer_contracts[1], size="M", model=models[1], weights=LossWeights(),
                                       loss_sha256="a" * 64)


def test_batch_reduces_by_valid_sites():
    target = torch.full((2, 3, 32, 32), .2)
    residual = torch.tensor([[.01, .02, .03], [.08, .06, .04]])[..., None, None]
    prediction = target + residual
    masks = torch.ones_like(target, dtype=torch.bool)
    masks[1, :, :, 16:] = False

    def parts(prediction, target, mask):
        _, result = n7_loss(prediction, target, sigma=.01, camera_to_linear=torch.eye(3), valid=mask,
                            dark=torch.zeros(len(target), dtype=torch.bool), pool_offset=(3, 5))
        return result

    readings = {}
    for label, mask in (("equal", torch.ones_like(masks)), ("unequal", masks)):
        batch = parts(prediction, target, mask)
        first = parts(prediction[:1], target[:1], mask[:1])
        second = parts(prediction[1:], target[1:], mask[1:])
        readings[label] = {name: [float(item[name]) for item in (batch, first, second)]
                           for name in ("main", "chroma", "display")}
        for name in readings[label]:
            expected = (first[name] + second[name]) / 2 if label == "equal" else (2 * first[name] + second[name]) / 3
            torch.testing.assert_close(batch[name], expected, atol=1e-7, rtol=1e-6)
        if label == "unequal":
            assert abs(float(batch["main"] - (first["main"] + second["main"]) / 2)) > .01
    print(json.dumps(dict(batch_terms=readings)))


def test_frame_reduces_by_valid_supervision():
    confidence = torch.full((2, 2, 3, 4, 4), .8)
    truth = torch.ones_like(confidence)
    truth[1] = 0.
    offset = torch.zeros((2, 2, 2, 4, 4))
    valid = torch.ones_like(confidence, dtype=torch.bool)
    valid[1, :, :, :, 2:] = False
    batch, _ = frame_check_loss(confidence, offset, truth, offset, confidence_valid=valid)
    singles = [frame_check_loss(confidence[index:index + 1], offset[index:index + 1], truth[index:index + 1],
                                offset[index:index + 1], confidence_valid=valid[index:index + 1])[0]
               for index in range(2)]
    torch.testing.assert_close(batch, (2 * singles[0] + singles[1]) / 3)
    print(json.dumps(dict(frame_batch=float(batch), frame_singletons=[float(value) for value in singles])))
