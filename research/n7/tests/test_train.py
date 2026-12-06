"""Update, recovery and EMA selection through the real training entry point."""
import errno
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys

import numpy as np
import pytest
import torch

from n7 import gate, registered, registration, train, validate
from n7.infer import run_inference
from n7.losses import LossNormalizers, LossWeights
from n7.pipeline import load_checkpoint
from n7.tests.test_data import make_data
from n7.tests.test_infer import _bundle
from n7.tests.test_registered import _generated as generated_receipt, _samples as registered_samples
from n7.tests.test_validate import _item as validation_sample, _process_state


@pytest.fixture(autouse=True)
def registration_fixture(tmp_path, monkeypatch):
    path = tmp_path / "registration-gate.json"
    acquisition_calibration = {name: train.file_sha256(train.CALIBRATION / name)
                               for name in ("camera.json", "motion.json", "noise.json", "optics.json")
                               if (train.CALIBRATION / name).is_file()}
    parameters = dict(schema=registration.SCHEMA, sampler_version=registration.SAMPLER_VERSION,
                      partial=False, frontend_build="b" * 64, fit_receipt_sha256="c" * 64,
                      acquisition_calibration=acquisition_calibration,
                      acceptance=dict(passed=True, report_sha256="a" * 64,
                                      criteria=registration.ACCEPTANCE_CRITERIA),
                      local=dict(enabled=False, variance=[[.04, .49]] * 6, anisotropy=[[0., 0.]] * 6,
                                 tail_probability=[0.] * 6),
                      spatial=dict(enabled=False, sides=[], weights=[1.]),
                      bias=dict(enabled=True, mean=[[.1, -.2]] * 6, shared_sd=[0., 0.], frame_sd=[0., 0.]),
                      frame=dict(enabled=False, probability=[0.] * 16, vectors=[[3., 0.]]),
                      region=dict(enabled=False, rates=[0.] * 8, slots=1, regions=[[2., 2., 3., 0.]], phase_probability=0.),
                      confidence=dict(enabled=False, state_cdf=[[0., 1., 1.]] * 120,
                                      cell_cdf=[[[1.] * (registration.CONFIDENCE_BINS + 2)] * 3] * 120))
    path.write_text(json.dumps(parameters))
    monkeypatch.setattr(train, "REGISTRATION_CALIBRATION", path)
    return path


def command(root, manifest, output, *extra, steps=6, verified=False):
    flags = ["--size", "S", "--loss-calibration", "none", "--preflight", "none", "--steps", str(steps),
            "--data", str(root), "--mixed-manifest", str(manifest), "--output", str(output),
            "--validation", "none", "--device", "cpu", "--workers", "0", "--native-256", "64",
            "--native-512", "80", "--context", "0", "--warmup-steps", "2",
            "--validate-every", "2", "--checkpoint-every", "3", "--metrics-every", "2",
            "--registration-calibration-sha256", train.file_sha256(train.REGISTRATION_CALIBRATION), *extra]
    if "--validation" in extra and extra[extra.index("--validation") + 1] == "auto" and "--registered-valid" not in extra:
        directory = root.parent / "registered-valid"
        if not directory.exists():
            registered.publish_set(directory, registered_samples(), partition="valid")
        flags += ["--registered-valid", str(directory)]
    if verified:
        return verified_reports(flags, root.parent)
    return [*flags, "--allow-unverified-gate"]


def verified_reports(flags, directory):
    args = train._parse_args(flags)
    configs = train._simulator_configs(args)
    model = train.make_pipeline(args.size, args.frame_check, args.offset)
    registration = train.registration_identity(args)
    contract = gate.loss_contract(
        data=train.data_identity(args.data, args.mixed_manifest, source_sides=[cfg.source_side for cfg in configs.values()]),
        calibration=train._calibration_identity(registration["sha256"]), registration=registration,
        configs=configs, model=model, frame_check=args.frame_check, device=args.device, large_every=args.large_every,
        registration_mix=args.registration_mix_parsed)
    loss_sha = gate.contract_sha256(contract)
    loss_path = directory / f"loss-{loss_sha}.json"
    loss_path.write_text(json.dumps(dict(schema=gate.LOSS_SCHEMA, contract=contract, contract_sha256=loss_sha,
                                        normalizers=LossNormalizers().to_dict(), diagnostic=False,
                                        diagnostic_reasons=[], valid_for_gate=True)))
    loss_digest = train.file_sha256(loss_path)
    preflight = gate.preflight_contract(contract, size=args.size, model=model,
                                       weights=train._loss_weights(args), loss_sha256=loss_digest)
    preflight_sha = gate.contract_sha256(preflight)
    preflight_path = directory / f"preflight-{preflight_sha}.json"
    preflight_path.write_text(json.dumps(dict(
        schema=gate.PREFLIGHT_SCHEMA, contract=preflight, contract_sha256=preflight_sha,
        complete=True, valid_for_gate=True, passed=True, loss_calibration_sha256=loss_digest,
        rows=[dict(key=key, gate=True, status="passed") for key in gate.REQUIRED_ROWS])))
    return [*flags, "--loss-calibration", str(loss_path), "--preflight", str(preflight_path)]


@pytest.fixture
def tiny_training(tiny_config, monkeypatch):
    monkeypatch.setitem(train.SIZES, "S", tiny_config)


def _read(path):
    return json.loads(path.read_text())


def _checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _same(left, right):
    if isinstance(left, torch.Tensor):
        return torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    return left == right


def _fake_validation(monkeypatch, measure, *, identity=None, digest=None):
    class Cases:
        def identity(self):
            return {"fixture": "selectable"} if identity is None else identity.copy()

        def __len__(self):
            return 1

    def build(config, *, data_root, mixed_manifest, device):
        assert config["registered_valid"]
        return Cases()

    def evaluate(model, cases, *, weights_identity, context, render_margin):
        assert not model.training and not torch.is_grad_enabled()
        assert (weights_identity, context, render_margin) == ({"branch": "ema"}, 0, 16)
        score, eligible = measure(model)
        return dict(eligible=eligible, score=score, ineligible_reasons=[] if eligible else ["fixture"],
                    evaluated_weights_sha256=digest or validate.weights_sha256(model.state_dict()),
                    gates={"fixture": {"passed": False, "new_metric": {"value": .125, "limit": .1}}},
                    timing_seconds=.5, integrity_seconds=.25)

    monkeypatch.setattr(validate, "build_validation", build)
    monkeypatch.setattr(validate, "evaluate", evaluate)


def _real_validation_fixture(monkeypatch):
    original = validate.build_validation
    built = []

    def build(config, **kwargs):
        assert config["size"] == "S" and config["registered_valid"].endswith("registered-valid")
        cases = original(dict(config, mode="fixture", registered_valid=None,
                              fixture={"samples": [validation_sample("natural_srgb_day")]}), **kwargs)
        built.append(cases)
        return cases

    monkeypatch.setattr(validate, "build_validation", build)
    return built


def test_resume_crosses_warmup_large_validation_and_checkpoint(tmp_path, tiny_training, monkeypatch):
    root, manifest = make_data(tmp_path)
    full, split = tmp_path / "full", tmp_path / "split"
    def measure(model):
        return float(model.prior.head.bias.square().sum()), True
    _fake_validation(monkeypatch, measure)
    train.main(command(root, manifest, full, "--validation", "auto", verified=True))
    train.main(command(root, manifest, split, "--validation", "auto", "--max-seconds", "0.00001", verified=True))
    assert _read(split / "selection.json")["last_step"] == 1
    with (split / "metrics.jsonl").open("a") as stream:
        stream.write('uncommitted row from a crash\n')
    train.main(command(root, manifest, split, "--validation", "auto", "--resume", str(split / "last.pt"), verified=True))
    left, right = (_checkpoint(run / "last.pt") for run in (full, split))
    for key in ("model", "optimizer", "ema", "scheduler", "selection", "seen_samples"):
        assert _same(left[key], right[key]), key
    text = (split / "metrics.jsonl").read_bytes()
    assert text == (full / "metrics.jsonl").read_bytes()
    rows = [json.loads(line) for line in text.splitlines()]
    assert [row["native_size"] for row in rows] == [64, 64, 64, 80, 64, 64]
    assert rows[0]["learning_rate"] == .0001
    assert rows[1]["learning_rate"] == .0002
    assert rows[-1]["learning_rate"] == .00001
    assert {row["step"] for row in right["selection"]["history"]} == {2, 4, 6}
    assert (split / "step-00000003.pt").is_file()
    assert left["seen_samples"] == 6


@pytest.mark.slow
def test_fresh_process_cpu_resume_matches_uninterrupted(tmp_path):
    root, manifest = make_data(tmp_path)
    full, split = tmp_path / "full", tmp_path / "split"

    def invoke(output, *flags):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        digest = train.file_sha256(train.CALIBRATION / "registration.json")
        subprocess.run(["timeout", "180", sys.executable, "-B", "-m", "n7.train",
                        *command(root, manifest, output, "--registration-calibration-sha256", digest,
                                 "--allow-unaccepted-registration", *flags)], env=env, check=True)

    invoke(full)
    invoke(split, "--max-seconds", "0.00001")
    invoke(split, "--resume", str(split / "last.pt"), "--metrics-every", "5")
    assert (split / "metrics.jsonl").read_bytes() == (full / "metrics.jsonl").read_bytes()
    left, right = (_checkpoint(run / "last.pt") for run in (full, split))
    for key in ("model", "optimizer", "ema", "scheduler", "seen_samples"):
        assert _same(left[key], right[key]), key


@pytest.mark.slow
def test_dcu_resume_matches_uninterrupted(tmp_path, tiny_training):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("Requires the SCNet HIP device")
    root, manifest = make_data(tmp_path)
    full, split = tmp_path / "full", tmp_path / "split"
    train.main(command(root, manifest, full, "--device", "cuda"))
    train.main(command(root, manifest, split, "--device", "cuda", "--max-seconds", ".00001"))
    train.main(command(root, manifest, split, "--device", "cuda", "--resume", str(split)))
    assert (split / "metrics.jsonl").read_bytes() == (full / "metrics.jsonl").read_bytes()
    left, right = (_checkpoint(run / "last.pt") for run in (full, split))
    for key in ("model", "optimizer", "ema", "scheduler", "seen_samples"):
        assert _same(left[key], right[key]), key


def test_contract_rejects_each_effective_change(tmp_path, tiny_training, monkeypatch, registration_fixture):
    root, manifest = make_data(tmp_path)
    output = tmp_path / "run"
    args = train._parse_args(command(root, manifest, output))
    before = train._snapshot_identity()
    assert before["sha256"]

    def build(options):
        model = train.make_pipeline(options.size, options.frame_check, options.offset)
        configs = train._simulator_configs(options)
        schedule = train.DataSchedule(options.batch_256, options.batch_512, options.large_every)
        normals, digest = train.load_normalizers(options.loss_calibration)
        return train._build_contract(options, model, configs, schedule, train._loss_weights(options),
                                     normals, digest)

    expected = build(args)
    assert expected["sampling"]["scene_families"]["natural"] == pytest.approx(.67)
    for flags, location in [
        (["--recipe", "stress"], "sampling"), (["--context", "16"], "data.pixels"),
        (["--render-margin", "24"], "data.pixels"), (["--native-512", "96"], "simulator"),
        (["--registration-mix", "ideal:0.2,model:0.8", "--allow-ideal-registration"], "registration"),
        (["--registration-mix", "model:0.55,subpixel_clean:0.45"], "registration"),
        (["--batch-512", "2"], "schedule"), (["--large-every", "2"], "schedule"),
        (["--steps", "8"], "steps"), (["--seed", "10"], "seed"),
        (["--no-offset"], "loss.offset"), (["--chroma-gradient-weight", ".35"], "loss.weights"),
        (["--pixel-snr-weight", ".25"], "loss.weights"),
        (["--luma-gradient-weight", ".1"], "loss.weights"),
        (["--envelope-weight", ".25"], "loss.weights"),
        (["--lr", ".01"], "optimizer.lr"), (["--lr-floor", ".02"], "scheduler.floor"),
        (["--ema", ".8"], "ema"), (["--ema-warmup"], "ema_warmup"),
        (["--precision", "bf16"], "precision"), (["--fast-kernels"], "optimizer.foreach"),
        (["--warmup-steps", "3"], "scheduler"), (["--validation", "auto"], "validation"),
        (["--validate-every", "4"], "validation.every"), (["--checkpoint-every", "2"], "checkpoint_every"),
    ]:
        changed = build(train._parse_args(command(root, manifest, output, *flags)))
        with pytest.raises(ValueError, match=rf"contract\.{location}"):
            train._require_contract(expected, changed)
    calibration = tmp_path / "loss.json"
    calibration.write_text(json.dumps(dict(normalizers=vars(LossNormalizers()))))
    loss_args = train._parse_args(command(root, manifest, output, "--loss-calibration", str(calibration)))
    identity = build(loss_args)
    with calibration.open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match=r"contract\.loss\.calibration_sha256"):
        train._require_contract(identity, build(loss_args))
    camera = tmp_path / "camera.json"
    camera.write_bytes(train.scenes.CAMERA_CALIBRATION.read_bytes() + b"\n")
    monkeypatch.setattr(train.scenes, "CAMERA_CALIBRATION", camera)
    parameters = json.loads(registration_fixture.read_text())
    parameters["acquisition_calibration"]["camera.json"] = train.file_sha256(camera)
    registration_fixture.write_text(json.dumps(parameters))
    args.registration_calibration_sha256 = train.file_sha256(registration_fixture)
    with pytest.raises(ValueError, match=r"contract\.calibration\.camera\.json"):
        train._require_contract(expected, build(args))
    identity = build(args)
    (tmp_path / "source-snapshot.json").write_text('{"files":[]}\n')
    monkeypatch.setenv("ROUTEB_SOURCE", str(tmp_path))
    with pytest.raises(ValueError, match=r"contract\.source_snapshot"):
        train._require_contract(identity, build(args))
    identity = build(args)
    registered = tmp_path / "registered"
    train.registered_data.publish_set(registered, registered_samples("train"), partition="train")
    index = registered / "index.json"
    ignored = train._parse_args(command(root, manifest, output, "--registered-train", str(registered)))
    train._require_contract(identity, build(ignored))
    options = train._parse_args(command(root, manifest, output, "--registered-train", str(registered),
                                       "--registration-mix", "model:.8,external:.2"))
    identity = build(options)
    with index.open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match=r"contract\.registration\.registered_train\.index_sha256"):
        train._require_contract(identity, build(options))
    with manifest.open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match=r"contract\.data\.mixed_manifest_sha256"):
        train._require_contract(identity, build(options))


def test_frame_switches_reference_exclusion_and_exposure_equivalence():
    model = train.make_pipeline("S", offset=False)
    prediction = dict(output=torch.full((2, 3, 16, 16), .19),
                      confidence=torch.full((2, 3, 3, 8, 8), .75),
                      offset=torch.zeros(2, 3, 2, 8, 8))
    prediction["confidence"][:, 0] = 1
    gain = torch.tensor([1., 4.25])
    matrix = torch.tensor([[1.1, -.1, .0], [0., 1., .0], [.02, -.1, 1.08]]).expand(2, -1, -1)
    target = torch.linspace(.05, .35, 2 * 3 * 16 * 16).reshape_as(prediction["output"])
    batch = dict(target=target, target_valid=torch.ones_like(target, dtype=torch.bool),
                 labels={"night": torch.tensor([False, True])}, display_gain=gain,
                 camera_to_linear=matrix * gain[:, None, None],
                 sigma_alpha=torch.full((2, 3), .001), sigma_beta=torch.full((2, 3), .00001),
                 confidence_target=torch.ones_like(prediction["confidence"]),
                 confidence_valid=torch.ones_like(prediction["confidence"], dtype=torch.bool),
                 offset_target_limited=torch.full_like(prediction["offset"], .5),
                 offset_valid=torch.ones(2, 3, 1, 8, 8, dtype=torch.bool))
    weights, normalizers = LossWeights(chroma_gradient=.1), LossNormalizers()
    total, parts = train.training_loss(model, prediction, batch, weights, normalizers, (0, 0))
    assert "frame_offset" not in parts
    assert float(parts["frame"]) == pytest.approx(-np.log(.75), abs=1e-6)
    batch["confidence_target"][:, 0] = .13
    revised, _ = train.training_loss(model, prediction, batch, weights, normalizers, (0, 0))
    assert torch.equal(total, revised)
    assert batch["confidence_valid"][:, 0].all()
    _, equivalent = train.n7_loss(prediction["output"], target, camera_to_linear=matrix,
                                   display_exposure=gain, alpha=batch["sigma_alpha"], beta=batch["sigma_beta"],
                                   valid=batch["target_valid"], dark=batch["labels"]["night"],
                                   weights=weights, normalizers=normalizers, frame_aux=parts["frame"])
    for name, value in equivalent.items():
        torch.testing.assert_close(parts[name], value, atol=5e-7, rtol=2e-5)
    model.frame_check_enabled = False
    _, off = train.training_loss(model, prediction, batch, weights, normalizers, (0, 0))
    assert off["frame"] == 0


@pytest.mark.parametrize(("variant", "radius"), (("plain", 3), ("blind", 5)))
def test_frame_auxiliary_keeps_inner_context(variant, radius):
    assert train.frame_margin_cells(train.make_pipeline("S", variant)) == radius
    confidence = torch.full((1, 2, 3, 24, 24), .8, requires_grad=True)
    offset = torch.zeros((1, 2, 2, 24, 24))
    prediction = dict(confidence=confidence, offset=offset)
    batch = dict(confidence_target=torch.ones_like(confidence), offset_target_limited=torch.zeros_like(offset),
                 confidence_valid=torch.ones_like(confidence, dtype=torch.bool),
                 offset_valid=torch.ones_like(offset[:, :, :1], dtype=torch.bool))

    def loss():
        return train.frame_auxiliary(batch, prediction, offset=True, margin_cells=radius)[0]

    before = loss()
    batch["confidence_target"][..., :radius, :] = 0
    batch["offset_target_limited"][..., -radius:, :] = .4
    torch.testing.assert_close(loss(), before, rtol=0, atol=0)
    batch["confidence_target"][..., radius:8, :] = 0
    after = loss()
    assert after > before
    after.backward()
    assert torch.count_nonzero(confidence.grad[..., :radius, :]) == 0
    assert torch.count_nonzero(confidence.grad[:, :, :, radius:8, radius:-radius]) > 0


def test_ideal_requires_explicit_opt_in(tmp_path):
    flags = command(tmp_path, tmp_path / "manifest", tmp_path / "out")
    assert train._parse_args(flags).registration_mix_parsed == (("model", 1.),)
    with pytest.raises(SystemExit):
        train._parse_args([*flags, "--registration-mix", "ideal:1"])
    args = train._parse_args([*flags, "--registration-mix", "ideal:1", "--allow-ideal-registration", "--no-offset"])
    assert args.allow_ideal_registration and not train._simulator_configs(args)[256].offset_correction


def test_step_reports_unclipped_norm_and_updates_ema(monkeypatch):
    class Prediction(torch.nn.Linear):
        def forward(self, value):
            return {"output": super().forward(value)}

    model = Prediction(2, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1., 2.]]))
    optimizer = train.make_optimizer(model, .1, 0.)
    ema = train.initial_ema(model)
    monkeypatch.setattr(train, "assemble_batch", lambda *args, **kwargs: (torch.tensor([[3., 4.]]), []))
    monkeypatch.setattr(train, "training_loss", lambda model, value, *args:
                        (value["output"].sum(), {"total": value["output"].sum().detach()}))
    values, _, _ = train.train_step(model, optimizer, ema, [], None, device=torch.device("cpu"),
                                    weights=None, normalizers=None, pooling=(0, 0), lr=.1, grad_clip=1., decay=.75)
    assert values["gradient_norm"].item() == 5.
    assert values["clip_scale"].item() == pytest.approx(.2, abs=1e-7)
    torch.testing.assert_close(model.weight.grad, torch.tensor([[.6, .8]]), atol=1e-6, rtol=0)
    torch.testing.assert_close(model.weight, torch.tensor([[.9, 1.9]]), atol=1e-6, rtol=0)
    torch.testing.assert_close(ema["weight"], torch.tensor([[.975, 1.975]]), atol=1e-6, rtol=0)


def test_resume_runtime_policy_and_segment_history(tmp_path, tiny_training, monkeypatch):
    root, manifest = make_data(tmp_path)
    output = tmp_path / "run"
    flags = command(root, manifest, output)
    train.main([*flags, "--max-seconds", ".00001"])
    original = train._runtime_identity

    def runtime(device):
        identity = original(device)
        identity["observed"].update(node="another-node", threads=9)
        return identity

    monkeypatch.setattr(train, "_runtime_identity", runtime)
    train.main([*flags, "--resume", str(output), "--metrics-every", "6", "--max-seconds", ".00001"])
    record = _read(output / "run.json")
    assert record["arguments"]["metrics_every"] == 2
    assert record["segments"][1]["arguments"]["metrics_every"] == 6
    assert {"node", "threads"} <= set(record["segments"][1]["environment_difference"])
    assert record["inference_weights"] == "--weights ema"
    assert record["pixel_verification"]["status"] == "verified"

    def incompatible(device):
        identity = original(device)
        identity["required"]["torch"] = "0.0"
        return identity

    monkeypatch.setattr(train, "_runtime_identity", incompatible)
    with pytest.raises(ValueError, match=r"runtime_contract\.torch"):
        train.main([*flags, "--resume", str(output)])


def test_resume_after_checkpoint_commits_before_run_json(tmp_path, tiny_training, monkeypatch):
    root, manifest = make_data(tmp_path)
    output = tmp_path / "run"
    flags = command(root, manifest, output)
    train.main([*flags, "--max-seconds", ".00001"])
    write = train.write_json

    def interrupted(path, value):
        if path.name == "selection.json" and value["last_step"] == 2:
            raise OSError("selection journal write failed")
        return write(path, value)

    with monkeypatch.context() as scoped:
        scoped.setattr(train, "write_json", interrupted)
        with pytest.raises(OSError, match="selection journal"):
            train.main([*flags, "--resume", str(output), "--max-seconds", ".00001"])
    assert _checkpoint(output / "last.pt")["step"] == 2
    assert _read(output / "selection.json")["last_step"] == 1
    train.main([*flags, "--resume", str(output)])
    assert [json.loads(line)["step"] for line in (output / "metrics.jsonl").read_text().splitlines()] == list(range(1, 7))


def test_initialize_defaults_to_evaluated_weights(tmp_path, tiny_training, monkeypatch):
    root, manifest = make_data(tmp_path)
    source = tmp_path / "best.pt"
    model = train.make_pipeline("S")
    ema = train.initial_ema(model)
    ema["prior.head.bias"].fill_(.25)
    model.save_checkpoint(source, step=17, ema=ema, selected_weights="ema")
    output = tmp_path / "run"

    def observe(model, optimizer, ema_state, *args, **kwargs):
        assert not optimizer.state
        torch.testing.assert_close(model.prior.head.bias, torch.full_like(model.prior.head.bias, .25))
        torch.testing.assert_close(ema_state["prior.head.bias"], model.prior.head.bias)
        raise RuntimeError("observed initialization")

    monkeypatch.setattr(train, "train_step", observe)
    with pytest.raises(RuntimeError, match="observed initialization"):
        train.main(command(root, manifest, output, "--initialize", str(source)))
    assert _read(output / "run.json")["initialization"]["weights"] == "ema"


def test_sigterm_is_deferred_to_step_boundary(tmp_path, tiny_training, monkeypatch):
    root, manifest = make_data(tmp_path)
    output = tmp_path / "run"
    actual_step = train.train_step
    def interrupted(*args, **kwargs):
        signal.raise_signal(signal.SIGTERM)
        return actual_step(*args, **kwargs)
    monkeypatch.setattr(train, "train_step", interrupted)
    assert train.main(command(root, manifest, output)) == 0
    assert _checkpoint(output / "last.pt")["step"] == 1
    assert _read(output / "run.json")["stop_reason"] == "SIGTERM"
    assert not _read(output / "selection.json")["budget_completed"]


@pytest.mark.parametrize("corrupt", ("loss", "parameter", "optimizer", "ema"))
def test_nonfinite_preserves_last(tmp_path, tiny_training, monkeypatch, corrupt):
    root, manifest = make_data(tmp_path)
    output = tmp_path / "run"
    train.main(command(root, manifest, output, "--max-seconds", ".00001"))
    original = (output / "last.pt").read_bytes()
    if corrupt == "loss":
        def bad_loss(prediction, *args, **kwargs):
            value = prediction.sum() * float("nan")
            return value, {"total": value.detach()}
        monkeypatch.setattr(train, "n7_loss", bad_loss)
    else:
        real_step = torch.optim.AdamW.step

        @torch.no_grad()
        def bad_step(optimizer, *args, **kwargs):
            result = real_step(optimizer, *args, **kwargs)
            if corrupt == "parameter":
                optimizer.param_groups[0]["params"][0].fill_(float("nan"))
            if corrupt == "optimizer":
                next(iter(optimizer.state.values()))["exp_avg_sq"].fill_(float("inf"))
            return result

        monkeypatch.setattr(torch.optim.AdamW, "step", bad_step)
        if corrupt == "ema":
            actual = train.train_step
            def bad_ema(model, optimizer, ema, *args, **kwargs):
                next(iter(ema.values())).fill_(float("inf"))
                return actual(model, optimizer, ema, *args, **kwargs)
            monkeypatch.setattr(train, "train_step", bad_ema)
    with pytest.raises(train.NumericalFailure):
        train.main(command(root, manifest, output, "--resume", str(output)))
    assert (output / "last.pt").read_bytes() == original
    numerical = _read(output / "numerical-failure.json")
    assert numerical["step"] == 2 and numerical["batch_size"] == 1
    assert numerical["samples"][0]["address"] and numerical["samples"][0]["provider"] == "model"
    assert numerical["pool_offset"] and numerical["contract_sha256"]
    assert {"input", "prediction", "gradient", "parameter", "ema", "optimizer"} <= numerical["stats"].keys()
    assert _read(output / "failure.json")["last_safe_checkpoint"]["step"] == 1
    assert _read(output / "run.json")["status"] == "failed"


def test_validation_exception_and_corrupt_resume(tmp_path, tiny_training, monkeypatch):
    root, manifest = make_data(tmp_path)
    output = tmp_path / "run"

    def error(model):
        raise RuntimeError("validation fixture aborted")
    _fake_validation(monkeypatch, error)
    train.main(command(root, manifest, output, "--validation", "auto", "--max-seconds", ".00001"))
    with pytest.raises(RuntimeError, match="validation fixture"):
        train.main(command(root, manifest, output, "--validation", "auto", "--resume", str(output)))
    assert _read(output / "failure.json")["phase"] == "validation"
    assert _checkpoint(output / "last.pt")["step"] == 1
    (output / "last.pt").write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="missing, corrupt or incompatible"):
        train.main(command(root, manifest, output, "--validation", "auto", "--resume", str(output)))
    assert _read(output / "failure.json")["phase"] == "checkpoint"


def test_validation_requires_valid_partition_and_disjoint_sources(tmp_path, tiny_training, capsys):
    root, manifest = make_data(tmp_path)
    output = tmp_path / "run"
    flags = command(root, manifest, output)
    with pytest.raises(SystemExit):
        train.main([*flags, "--validation", "auto"])
    assert "--validation auto requires --registered-valid" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        train.main([*flags, "--registered-set", "old"])
    assert "unrecognized arguments: --registered-set" in capsys.readouterr().err
    training, validation = tmp_path / "registered-train", tmp_path / "registered-valid"
    registered.publish_set(training, registered_samples("train"), partition="train")
    registered.publish_set(validation, registered_samples(), partition="valid")
    with pytest.raises(ValueError, match="registered split overlaps"):
        train.main([*flags, "--validation", "auto", "--registered-train", str(training),
                    "--registered-valid", str(validation)])
    with pytest.raises(ValueError, match=r"partition 'train', expected 'valid'"):
        train.main([*flags, "--validation", "auto", "--registered-valid", str(training)])
    assert not output.exists()


def test_generated_validation_requires_pinned_receipt(tmp_path, tiny_training, monkeypatch, capsys):
    root, manifest = make_data(tmp_path)
    output = tmp_path / "run"
    source, receipt, path = generated_receipt(tmp_path, full_size=[4, 4], native_size=4)
    path.write_text(json.dumps(receipt))
    directory = tmp_path / "registered-valid"
    samples = registered_samples()
    for sample in samples:
        sample["metadata"].update(source=source, scene_family="flat", seed=registered.GENERATED_VALID_SEEDS[0])
    registered.publish_set(directory, samples, partition="valid")
    flags = command(root, manifest, output, "--validation", "auto")
    with pytest.raises(ValueError, match="Generated validation sources require --registered-valid-generated"):
        train.main(flags)
    with pytest.raises(SystemExit):
        train.main([*flags, "--registered-valid-generated", str(path)])
    assert "requires a path and --registered-valid-generated-sha256" in capsys.readouterr().err

    def build(config, **kwargs):
        assert config["registered_valid_generated"] == {"path": str(path.resolve()), "sha256": train.file_sha256(path)}
        assert kwargs["data_root"] == root and kwargs["mixed_manifest"] == manifest
        assert not output.exists()
        raise RuntimeError("validation build aborted")

    monkeypatch.setattr(validate, "build_validation", build)
    with pytest.raises(RuntimeError, match="validation build aborted"):
        train.main([*flags, "--registered-valid-generated", str(path),
                    "--registered-valid-generated-sha256", train.file_sha256(path).upper()])
    assert not output.exists()


def test_best_only_changes_on_strict_improvement_and_resume_binds_validation(tmp_path, tiny_training, monkeypatch):
    root, manifest = make_data(tmp_path, sides=(96, 128))
    output = tmp_path / "run"
    config = tmp_path / "validation-config.json"
    config.write_text('{"natural_single_scale_ratio":0.9}\n')
    flags = command(root, manifest, output, "--validation", "auto", "--validation-config", str(config),
                    "--warmup-steps", "0", "--native-256", "16", "--native-512", "16", "--validate-every", "1",
                    steps=5, verified=True)
    scores = iter(((0., False), (2., True), (3., True), (2., True), (1., True)))
    identity = {"fixture": "selectable"}

    def measure(model):
        score, eligible = next(scores)
        if score == 3. or (score == 2. and (output / "best.pt").exists()):
            assert _checkpoint(output / "best.pt")["step"] == 2
        return score, eligible

    _fake_validation(monkeypatch, measure, identity=identity)
    assert train.main(flags) == 0
    rows = [json.loads(line) for line in (output / "validation.jsonl").read_text().splitlines()]
    assert [row["selected"] for row in rows] == [False, True, False, False, True]
    assert [row["score"] for row in rows] == [0., 2., 3., 2., 1.]
    chosen = _checkpoint(output / "best.pt")
    assert (chosen["step"], chosen["score"], chosen["validation_identity"]) == (5, 1., identity)
    receipt = _read(output / "run.json")["contract"]["validation"]
    assert receipt["config"] == {"sha256": train.file_sha256(config), "content": {"natural_single_scale_ratio": .9}}
    with config.open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match=r"contract\.validation\.config\.sha256"):
        train.main([*flags, "--resume", str(output)])
    config.write_text('{"natural_single_scale_ratio":0.9}\n')
    identity["fixture"] = "different"
    with pytest.raises(ValueError, match=r"contract\.validation\.identity"):
        train.main([*flags, "--resume", str(output)])


def test_wrong_evaluated_hash_keeps_last_checkpoint_and_never_saves_best(tmp_path, tiny_training, monkeypatch):
    root, manifest = make_data(tmp_path, sides=(96, 128))
    output = tmp_path / "run"
    flags = command(root, manifest, output, "--validation", "auto", "--native-256", "16", "--native-512", "16",
                    "--checkpoint-every", "1", steps=3, verified=True)
    _fake_validation(monkeypatch, lambda model: (1., True), digest="0" * 64)
    with pytest.raises(ValueError, match="Evaluated EMA weights SHA-256 mismatch"):
        train.main(flags)
    assert not (output / "best.pt").exists()
    assert not (output / ".evaluated-00000002.pt").exists()
    assert _checkpoint(output / "last.pt")["step"] == 1
    failure = _read(output / "failure.json")
    assert (failure["phase"], failure["step"], failure["last_safe_checkpoint"]["step"]) == ("validation", 2, 1)


def test_real_fixture_validation_is_unselectable_and_preserves_training(tmp_path, tiny_training, monkeypatch):
    root, manifest = make_data(tmp_path, sides=(96, 128))
    observed, draws = [], []
    built = _real_validation_fixture(monkeypatch)
    forward, evaluate, train_step = train.N7Pipeline.forward, validate.evaluate, train.train_step

    def perturb(candidate, *args, **kwargs):
        result = forward(candidate, *args, **kwargs)
        if not candidate.training:
            random.random()
            np.random.random()
            torch.rand(1)
            torch.backends.cudnn.enabled = not torch.backends.cudnn.enabled
            torch.backends.mkldnn.enabled = not torch.backends.mkldnn.enabled
        return result

    def compare_state(candidate, *args, **kwargs):
        before = _process_state()
        result = evaluate(candidate, *args, **kwargs)
        assert _process_state() == before
        assert not candidate.training
        observed.append(result)
        return result

    def check_training(model, *args, **kwargs):
        assert model.training and torch.is_grad_enabled()
        draws.append((random.random(), np.random.random(), torch.rand(1).item()))
        return train_step(model, *args, **kwargs)

    monkeypatch.setattr(train.N7Pipeline, "forward", perturb)
    monkeypatch.setattr(validate, "evaluate", compare_state)
    monkeypatch.setattr(train, "train_step", check_training)
    outputs, training_draws = [], []
    for mode in ("none", "auto"):
        random.seed(29)
        np.random.seed(29)
        output = tmp_path / mode
        flags = command(root, manifest, output, "--validation", mode, "--native-256", "16",
                        "--native-512", "16", steps=3, verified=True)
        assert train.main(flags) == 0
        outputs.append(_checkpoint(output / "last.pt"))
        training_draws.append(draws[:])
        draws.clear()
    assert training_draws[0] == training_draws[1]
    for key in ("model", "ema", "optimizer", "scheduler"):
        assert _same(outputs[0][key], outputs[1][key]), key
    cases, = built
    result, = observed
    row, = map(json.loads, (output / "validation.jsonl").read_text().splitlines())
    assert not result["selectable"] and not row["eligible"]
    assert "validation_not_selectable" in row["ineligible_reasons"]
    assert row["gates"] == result["gates"]
    assert len(row["gates"]["natural_validation"]["groups"]) == 5
    single = row["gates"]["natural_validation"]["groups"]["natural_srgb_day"]["single_scale"]
    ratio = row["natural_single_scale_ratios"]["natural_srgb_day"]
    assert ratio["value"] * single["reference"] == pytest.approx(single["value"])
    assert ratio["limit"] == 1.
    assert 0 <= row["integrity_seconds"] <= row["timing_seconds"]
    assert row["step"] == 2 and row["branch"] == "ema"
    record = _read(output / "run.json")
    assert gate.contract_sha256(record["contract"]["validation"]["identity"]) == gate.contract_sha256(cases.identity())
    assert record["validation"]["samples"] == 1 and record["validation"]["build_seconds"] > 0
    assert not (output / "best.pt").exists()


def test_checkpoint_disk_full_preserves_previous_file(tmp_path, tiny_training, monkeypatch):
    root, manifest = make_data(tmp_path)
    output = tmp_path / "run"
    train.main(command(root, manifest, output, "--max-seconds", ".00001"))
    original = (output / "last.pt").read_bytes()

    def disk_full(self, path, **state):
        Path(path).write_bytes(b"partial")
        raise OSError(errno.ENOSPC, "disk full fixture")

    monkeypatch.setattr(train.N7Pipeline, "save_checkpoint", disk_full)
    with pytest.raises(OSError, match="disk full"):
        train.main(command(root, manifest, output, "--resume", str(output)))
    assert (output / "last.pt").read_bytes() == original
    failure = _read(output / "failure.json")
    assert failure["phase"] == "checkpoint" and failure["last_safe_checkpoint"]["step"] == 1
    assert not list(output.glob("*.tmp"))


@pytest.mark.parametrize("workers", (0, pytest.param(2, marks=pytest.mark.slow)))
def test_data_read_failure_is_diagnostic(tmp_path, tiny_training, workers):
    root, manifest = make_data(tmp_path)
    cache = root / "pixelshift" / "train.npy"
    with cache.open("r+b") as stream:
        stream.write(b"broken")
    mix = train.parse_registration_mix("model:1")
    assert mix
    output = tmp_path / "run"
    with pytest.raises(ValueError):
        train.main(command(root, manifest, output, "--workers", str(workers), "--batch-256", "3"))
    assert _read(output / "failure.json")["phase"] == "data"


@pytest.mark.parametrize("passing", (False, True))
def test_gate_and_default_inference_select_evaluated_ema(tmp_path, tiny_training, monkeypatch, burst_factory, passing):
    root, manifest = make_data(tmp_path)
    output = tmp_path / "run"
    sample = burst_factory(batch=1, frames=2, height=32, width=32)
    calls = []

    @torch.no_grad()
    def measure(model):
        calls.append(model(sample)["output"].clone())
        return 1., passing

    _fake_validation(monkeypatch, measure)
    train.main(command(root, manifest, output, "--validation", "auto", "--ema", ".9", steps=3, verified=True))
    chosen = output / "best.pt"
    selection = _read(output / "selection.json")
    assert len(selection["history"]) == 1
    assert selection["history"][0]["eligible"] is passing
    row, = map(json.loads, (output / "validation.jsonl").read_text().splitlines())
    assert row["gates"] == {"fixture": {"passed": False, "new_metric": {"value": .125, "limit": .1}}}
    assert row["eligible"] is passing and row["step"] == 2
    assert (row["score"], row["timing_seconds"], row["integrity_seconds"]) == (1., .5, .25)
    if not passing:
        assert not chosen.exists() and selection["no_passing_checkpoint"]
        return
    assert train.file_sha256(chosen) == selection["best"]["checkpoint_sha256"]
    raw, state = load_checkpoint(chosen, weights="model")
    assert state["weights_identity"] == {"branch": state["selected_weights"]} == {"branch": "ema"}
    assert state["validation_identity"] == {"fixture": "selectable"}
    assert validate.weights_sha256(state["ema"]) == state["evaluated_weights_sha256"] == row["evaluated_weights_sha256"]
    with torch.no_grad():
        assert not torch.equal(raw(sample)["output"], calls[0])
    directory, _, protocol = _bundle(tmp_path, sample)
    destination = tmp_path / "inference"
    report = run_inference(directory, chosen, protocol, "night", destination, tile=32)
    actual = np.fromfile(destination / "camera.f32", dtype="<f4").reshape(64, 64, 3)
    np.testing.assert_array_equal(actual, calls[0][0].permute(1, 2, 0).numpy())
    assert report["model"]["weights"] == "ema"


@pytest.mark.parametrize("legacy", (False, True), ids=("v2", "v1"))
def test_registration_diagnostic_selection(tmp_path, tiny_training, monkeypatch, registration_fixture, capsys, legacy):
    root, manifest = make_data(tmp_path)
    if legacy:
        registration_fixture.write_text(json.dumps(dict(
            schema=registration.LEGACY_SCHEMA, texture_offset=.01, texture_knots=[0., 1.],
            variance=[[.04, .49]] * 2, anisotropy=[[0., 0.]] * 2, tail_probability=[0.] * 2,
            spatial=dict(kernel_1d=[1.]), confidence=dict(good_probability=[[1., 1.]] * 2,
                zero_probability=[[[0., 0.]] * 2] * 2, one_probability=[[[0., 0.]] * 2] * 2,
                continuous_quantiles=[[[[.25, .75]] * 2] * 2] * 2))))
    _fake_validation(monkeypatch, lambda model: (1., True))
    output = tmp_path / "diagnostic"
    flags = command(root, manifest, output, "--validation", "auto", steps=3)
    if legacy:
        with pytest.raises(ValueError, match=rf"registration-gate.json.*{registration.LEGACY_SCHEMA}.*formally accepted"):
            train.main(flags)
        assert not output.exists()
    assert train.main([*flags, "--allow-unaccepted-registration"]) == 0
    assert "HARDWARE DIAGNOSTIC ONLY" in capsys.readouterr().err
    record = _read(output / "run.json")
    assert record["diagnostic"] is True
    assert record["registration"]["accepted"] is (not legacy)
    assert record["registration"]["schema"] == (registration.LEGACY_SCHEMA if legacy else registration.SCHEMA)
    reasons = record["diagnostic_reasons"]
    assert "--allow-unaccepted-registration enabled" in reasons and "--allow-unverified-gate enabled" in reasons
    assert not (output / "best.pt").exists()
    history = _read(output / "selection.json")["history"]
    assert history[0]["eligible"] and not history[0]["selected"]
    if not legacy:
        with pytest.raises(ValueError, match=r"contract\.registration\.calibration_gate\.allow_unaccepted"):
            train.main([*flags, "--resume", str(output)])


def _registration_flags(tmp_path, *extra):
    return command(tmp_path / "data", tmp_path / "manifest.json", tmp_path / "run", *extra, steps=3)


@pytest.mark.parametrize("optics_present", (False, True))
def test_formal_registration_identity_accepts_b3(tmp_path, monkeypatch, registration_fixture, optics_present):
    parameters = _read(registration_fixture)
    for name in ("motion.json", "noise.json"):
        (tmp_path / name).write_bytes((train.CALIBRATION / name).read_bytes())
    monkeypatch.setattr(train, "CALIBRATION", tmp_path)
    parameters["acquisition_calibration"].pop("optics.json", None)
    if optics_present:
        optics = tmp_path / "optics.json"
        optics.write_text(json.dumps({"sigma_native": [.18, .58]}))
        parameters["acquisition_calibration"]["optics.json"] = train.file_sha256(optics)
    registration_fixture.write_text(json.dumps(parameters))
    flags = _registration_flags(tmp_path)
    identity = train.registration_identity(train._parse_args(flags))
    assert identity == dict(
        model=True, allow_unaccepted=False, allow_ideal=False, diagnostic_reasons=[], diagnostic=False,
        sha256=train.file_sha256(registration_fixture), schema=registration.SCHEMA,
        accepted=True, acceptance=parameters["acceptance"])


@pytest.mark.parametrize(("case", "extra", "reason"), [
    ("sampler", (), "sampler version"),
    ("sampler", ("--allow-unaccepted-registration",), "sampler version"),
    ("criteria", (), "formally accepted"),
    ("partial", (), "formally accepted"),
    ("passed", (), "formally accepted"),
    ("report", (), "formally accepted"),
    ("frontend_build", (), "formally accepted"),
    ("fit_receipt_sha256", (), "formally accepted"),
    ("acquisition", (), "current acquisition calibration"),
])
def test_registration_rejects_stale_or_mismatched_release_before_startup(
        tmp_path, registration_fixture, case, extra, reason):
    parameters = _read(registration_fixture)
    if case == "sampler":
        parameters["sampler_version"] = "n7-registration-counter-v1"
    elif case == "criteria":
        parameters["acceptance"]["criteria"] = "n7-registration-criteria-b2"
    elif case == "partial":
        parameters["partial"] = True
    elif case == "passed":
        parameters["acceptance"]["passed"] = 1
    elif case == "report":
        parameters["acceptance"]["report_sha256"] = "g" * 64
    elif case == "acquisition":
        parameters["acquisition_calibration"]["camera.json"] = "d" * 64
    else:
        parameters[case] = "invalid"
    registration_fixture.write_text(json.dumps(parameters))
    digest = train.file_sha256(registration_fixture)
    with pytest.raises(ValueError, match=rf"registration-gate\.json.*{registration.SCHEMA}.*{digest}.*{reason}"):
        train.main(_registration_flags(tmp_path, *extra))
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("expected", (None, "invalid", "0" * 64))
@pytest.mark.parametrize("extra", ((), ("--allow-unaccepted-registration",)), ids=("formal", "diagnostic"))
def test_model_registration_requires_independent_sha(tmp_path, registration_fixture, expected, extra):
    flags = _registration_flags(tmp_path, *extra)
    index = flags.index("--registration-calibration-sha256")
    del flags[index:index + 2]
    if expected is not None:
        flags += ["--registration-calibration-sha256", expected]
    reason = "SHA-256 mismatch" if expected == "0" * 64 else "requires a 64-digit SHA-256"
    with pytest.raises(ValueError, match=rf"registration-gate\.json.*{reason}"):
        train.main(flags)
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("provider", ("ideal", "external"))
def test_non_model_registration_ignores_nonformal_metadata(tmp_path, registration_fixture, provider):
    parameters = _read(registration_fixture)
    parameters.update(sampler_version="obsolete", acceptance=None)
    registration_fixture.write_text(json.dumps(parameters))
    extra = (("--allow-ideal-registration",) if provider == "ideal"
             else ("--registered-train", str(tmp_path / "registered")))
    args = train._parse_args(_registration_flags(tmp_path, "--registration-mix", f"{provider}:1", *extra))
    identity = train.registration_identity(args)
    assert identity["model"] is False and identity["accepted"] is False
    assert identity["diagnostic"] is (provider == "ideal")


def test_v2_calibration_cannot_use_provider_with_different_schema(monkeypatch, registration_fixture):
    config = train.SimulatorConfig(native_size=16)
    digest = train.file_sha256(registration_fixture)
    assert train.make_simulator(config, registration_sha256=digest).registration_calibration["schema"] == registration.SCHEMA
    monkeypatch.setattr(registration, "SCHEMA", "test-different-provider")
    with pytest.raises(ValueError, match=rf"unsupported by the active model provider .*{registration.SCHEMA}"):
        train.make_simulator(config, registration_sha256=digest)


def test_training_rejects_calibration_swapped_after_gate(tmp_path, tiny_training, monkeypatch, registration_fixture):
    root, manifest = make_data(tmp_path)
    output = tmp_path / "run"
    verify = train.registration_identity

    def swap_calibration(args):
        identity = verify(args)
        registration_fixture.write_text(registration_fixture.read_text() + "\n")
        return identity

    monkeypatch.setattr(train, "registration_identity", swap_calibration)
    with pytest.raises(ValueError, match=r"Registration calibration .*SHA-256 mismatch"):
        train.main(command(root, manifest, output))
    assert _read(output / "failure.json")["phase"] == "registration_calibration"
    assert not (output / "last.pt").exists()


def test_external_first_batch_does_not_consume_model_calibration_check(tmp_path, tiny_training, monkeypatch):
    root, manifest = make_data(tmp_path, sides=(96, 128))
    output = tmp_path / "run"
    flags = command(root, manifest, output, "--native-256", "16", "--native-512", "16",
                    "--checkpoint-every", "1", "--warmup-steps", "1", steps=2)
    args = train._parse_args(flags)
    simulator = train.make_simulator(train._simulator_configs(args)[256],
                                     registration_sha256=args.registration_calibration_sha256)
    rgb = torch.full((3, simulator.config.source_side, simulator.config.source_side), .3)
    batch = simulator.sample(rgb[None], seed=0, source_linear=True, provider="ideal")
    evidence = {key: value[0] for key, value in batch.items() if isinstance(value, torch.Tensor)}
    evidence.update(labels={name: value[0] for name, value in batch["labels"].items()},
                    source_origin=batch["source_origin"], full_size=batch["full_size"])
    external = dict(evidence=evidence, provider="external", address=0, source_family="registered", source_id="first")
    simulated = dict(rgb=rgb, provider="model", address=1, source_family="linear", source_id="second")
    monkeypatch.setattr(train, "make_loaders", lambda *args, **kwargs: {256: iter(([external], [simulated]))})
    sample = train.N7Simulator.sample

    def wrong_metadata(*args, **kwargs):
        result = sample(*args, **kwargs)
        result["metadata"]["registration_calibration_sha256"] = "0" * 64
        return result

    monkeypatch.setattr(train.N7Simulator, "sample", wrong_metadata)
    with pytest.raises(ValueError, match=r"metadata registration_calibration_sha256 mismatch"):
        train.main(flags)
    assert _read(output / "failure.json")["step"] == 2
    assert _checkpoint(output / "last.pt")["step"] == 1


def test_validation_none_last_checkpoint_ema_inference(tmp_path, tiny_training, burst_factory):
    root, manifest = make_data(tmp_path, sides=(96, 128))
    output = tmp_path / "run"
    train.main(command(root, manifest, output, "--native-256", "16", "--native-512", "16",
                       "--warmup-steps", "0", "--ema", ".9", steps=1))
    sample = burst_factory(batch=1, frames=2, height=32, width=32)
    directory, _, protocol = _bundle(tmp_path, sample)
    destination = tmp_path / "inference"
    checkpoint = output / "last.pt"
    report = run_inference(directory, checkpoint, protocol, "night", destination, tile=32, weights="ema")
    raw, _ = load_checkpoint(checkpoint)
    average, _ = load_checkpoint(checkpoint, weights="ema")
    with torch.no_grad():
        expected = average(sample)["output"]
        assert not torch.equal(raw(sample)["output"], expected)
    actual = np.fromfile(destination / "camera.f32", dtype="<f4").reshape(64, 64, 3)
    np.testing.assert_array_equal(actual, expected[0].permute(1, 2, 0).numpy())
    assert report["model"]["weights"] == "ema"
    assert _read(output / "run.json")["inference_weights"] == "--weights ema"
    assert not (output / "best.pt").exists()


@pytest.mark.parametrize("flag", ("--loss-calibration", "--preflight"))
def test_training_requires_explicit_report_arguments(tmp_path, flag):
    flags = command(tmp_path, tmp_path / "manifest", tmp_path / "output")
    index = flags.index(flag)
    with pytest.raises(SystemExit, match="2"):
        train._parse_args(flags[:index] + flags[index + 2:])


@pytest.mark.parametrize(("mutation", "reason"), (
    ("none", r"--loss-calibration none[\s\S]*--preflight none"),
    ("diagnostic", "diagnostic must be false"),
    ("unverified", "valid_for_gate must be true"),
    ("data", r"contract\.data\.pixels\.sha256"),
    ("calibration", r"contract\.calibration\.camera.json"),
    ("code", r"contract\.code\.n7/evidence.py"),
    ("large_every", r"contract\.large_every"),
    ("frame_check", r"contract\.zero_initialization\.frame_check"),
    ("missing", "missing required row 'denoising'"),
    ("duplicate", "duplicate row 'denoising'"),
    ("failed", "row 'denoising' must have status passed"),
    ("loss_reference", "loss_calibration_sha256 differs"),
    ("tier", r"contract\.size"),
))
def test_gate_refuses_before_creating_output_and_diagnostic_runs(
        tmp_path, tiny_training, monkeypatch, mutation, reason):
    root, manifest = make_data(tmp_path, sides=(96, 128))
    output = tmp_path / "run"
    flags = command(root, manifest, output, "--native-256", "16", "--native-512", "16",
                    "--warmup-steps", "0", "--validate-every", "1", "--validation", "auto", steps=1, verified=True)
    args = train._parse_args(flags)
    loss_path, preflight_path = Path(args.loss_calibration), Path(args.preflight)
    loss, preflight = _read(loss_path), _read(preflight_path)
    if mutation == "none":
        flags.extend(("--loss-calibration", "none", "--preflight", "none"))
    elif mutation in {"diagnostic", "unverified", "data", "calibration", "code", "large_every", "frame_check"}:
        contract = loss["contract"]
        if mutation == "diagnostic":
            loss.update(diagnostic=True, diagnostic_reasons=["short calibration fixture"])
        elif mutation == "unverified":
            loss["valid_for_gate"] = False
        elif mutation == "data":
            contract["data"]["pixels"]["sha256"] = "0" * 64
        elif mutation == "calibration":
            contract["calibration"]["camera.json"] = "0" * 64
        elif mutation == "code":
            contract["code"]["n7/evidence.py"] = "0" * 64
        elif mutation == "large_every":
            contract["large_every"] += 1
        elif mutation == "frame_check":
            contract["zero_initialization"]["frame_check"] = "blind"
        loss["contract_sha256"] = gate.contract_sha256(contract)
        loss_path.write_text(json.dumps(loss))
    else:
        if mutation == "missing":
            preflight["rows"].pop(0)
        elif mutation == "duplicate":
            preflight["rows"].append(preflight["rows"][0])
        elif mutation == "failed":
            preflight["rows"][0]["status"] = "failed"
        elif mutation == "loss_reference":
            preflight["loss_calibration_sha256"] = "0" * 64
        elif mutation == "tier":
            preflight["contract"].update(size="M", model=train.make_pipeline("M").model_config())
            preflight["contract_sha256"] = gate.contract_sha256(preflight["contract"])
        preflight_path.write_text(json.dumps(preflight))

    with monkeypatch.context() as scope:
        data_identity = train.data_identity

        def manifest_only(*args, verify_pixels=False, **kwargs):
            assert not verify_pixels
            return data_identity(*args, **kwargs)

        scope.setattr(train, "data_identity", manifest_only)
        scope.setattr(train, "make_loaders", lambda *args, **kwargs: pytest.fail("Loaded training examples before gate"))
        with pytest.raises(ValueError, match=reason):
            train.main(flags)
    assert not output.exists()
    _fake_validation(monkeypatch, lambda model: (1., True))
    assert train.main([*flags, "--allow-unverified-gate"]) == 0
    record = _read(output / "run.json")
    assert record["diagnostic"] and record["diagnostic_reasons"]
    assert record["gate"] == record["contract"]["gate"]
    assert not (output / "best.pt").exists()
    assert _read(output / "selection.json")["history"][0]["eligible"]


def test_verified_gate_ignores_estimator_budget_and_initialization(tmp_path, tiny_training):
    root, manifest = make_data(tmp_path, sides=(96, 128))
    output = tmp_path / "run"
    flags = command(root, manifest, output, "--native-256", "16", "--native-512", "16",
                    "--warmup-steps", "0", steps=1, verified=True)
    source = tmp_path / "initialize.pt"
    train.make_pipeline("S").save_checkpoint(source, step=30)
    assert train.main([*flags, "--initialize", str(source), "--seed", "39", "--steps", "2",
                       "--batch-256", "2", "--batch-512", "3", "--lr", ".001"]) == 0
    record = _read(output / "run.json")
    assert not record["diagnostic"] and record["initialization"]["step"] == 30
    assert record["gate"]["loss_calibration"]["passed"] and record["gate"]["preflight"]["passed"]
    assert _checkpoint(output / "last.pt")["seen_samples"] == 4


def test_resume_binds_gate_bytes_and_diagnostic_flag(tmp_path, tiny_training):
    root, manifest = make_data(tmp_path, sides=(96, 128))
    output = tmp_path / "run"
    flags = command(root, manifest, output, "--native-256", "16", "--native-512", "16",
                    "--warmup-steps", "0", steps=2, verified=True)
    assert train.main([*flags, "--allow-unverified-gate", "--max-seconds", ".00001"]) == 0
    resumed = [*flags, "--resume", str(output)]
    with pytest.raises(ValueError, match=r"contract\.gate\.allow_unverified"):
        train.main(resumed)
    args = train._parse_args(flags)
    preflight_path = Path(args.preflight)
    original = preflight_path.read_bytes()
    preflight_path.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match=r"contract\.gate\.preflight\.sha256"):
        train.main([*resumed, "--allow-unverified-gate"])
    preflight_path.write_bytes(original)
    loss_path = Path(args.loss_calibration)
    updated_loss = loss_path.read_bytes() + b"\n"
    loss_path.write_bytes(updated_loss)
    preflight = deepcopy(_read(preflight_path))
    digest = train.file_sha256(loss_path)
    preflight.update(loss_calibration_sha256=digest)
    preflight["contract"]["loss_calibration_sha256"] = digest
    preflight["contract_sha256"] = gate.contract_sha256(preflight["contract"])
    preflight_path.write_text(json.dumps(preflight))
    with pytest.raises(ValueError, match=r"contract\.gate\.loss_calibration\.sha256"):
        train.main([*resumed, "--allow-unverified-gate"])
    assert _checkpoint(output / "last.pt")["step"] == 1


def test_warmup_defaults_pixel_snr_logging_and_optics_identity(tmp_path, tiny_training):
    root, manifest = make_data(tmp_path, sides=(96, 128))
    output = tmp_path / "run"

    def base_flags(steps, *extra):
        flags = command(root, manifest, output, "--native-256", "16", "--native-512", "16", steps=steps)
        idx = flags.index("--warmup-steps")
        del flags[idx:idx + 2]
        return [*flags, *extra]

    long_default = train._parse_args(base_flags(30000))
    assert long_default.warmup_steps == 2000
    assert train._loss_weights(long_default).pixel_snr == pytest.approx(.65)
    assert train._loss_weights(long_default).luma_gradient == pytest.approx(.35)
    assert train._loss_weights(long_default).chroma_gradient == pytest.approx(.30)
    assert train._loss_weights(long_default).envelope == pytest.approx(.05)
    assert train.learning_rate(2e-4, 1000, 30000, long_default.warmup_steps) == pytest.approx(1e-4)
    assert train.learning_rate(2e-4, 2000, 30000, long_default.warmup_steps) == pytest.approx(2e-4)

    explicit = train._parse_args(base_flags(30000, "--warmup-steps", "2000", "--pixel-snr-weight", "0.25",
                                            "--luma-gradient-weight", "0.15", "--envelope-weight", "0.30"))
    assert explicit.warmup_steps == 2000
    assert train._loss_weights(explicit).pixel_snr == pytest.approx(.25)
    assert train._loss_weights(explicit).luma_gradient == pytest.approx(.15)
    assert train._loss_weights(explicit).envelope == pytest.approx(.30)

    short_default = train._parse_args(base_flags(5))
    assert short_default.warmup_steps == 0

    assert train.main(base_flags(2, "--metrics-every", "1")) == 0
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 2
    for row in rows:
        for term in ("pixel_snr", "chroma_gradient", "luma_gradient", "envelope"):
            for key in (term, f"normalized_{term}", f"weighted_{term}"):
                assert key in row["losses"] and np.isfinite(row["losses"][key])
    record = _read(output / "run.json")
    optics = train.CALIBRATION / "optics.json"
    expected_optics = train.file_sha256(optics) if optics.is_file() else "absent"
    assert record["contract"]["calibration"]["optics.json"] == expected_optics


def test_bf16_mixed_precision_keeps_fp32_master_weights_and_ema(tmp_path, tiny_training):
    root, manifest = make_data(tmp_path, sides=(96, 128))
    fp32_out, bf16_out = tmp_path / "fp32", tmp_path / "bf16"
    base = ("--native-256", "16", "--native-512", "16", "--metrics-every", "1", "--warmup-steps", "1")
    assert train.main(command(root, manifest, fp32_out, *base, steps=4)) == 0
    assert train.main(command(root, manifest, bf16_out, *base, "--precision", "bf16", steps=4)) == 0
    record = _read(bf16_out / "run.json")
    assert record["contract"]["precision"] == "bf16"
    ckpt = _checkpoint(bf16_out / "last.pt")
    for branch in ("model", "ema"):
        for tensor in ckpt[branch].values():
            if tensor.is_floating_point():
                assert tensor.dtype == torch.float32
                assert torch.isfinite(tensor).all()
    fp32_rows = [json.loads(line) for line in (fp32_out / "metrics.jsonl").read_text().splitlines()]
    bf16_rows = [json.loads(line) for line in (bf16_out / "metrics.jsonl").read_text().splitlines()]
    assert len(bf16_rows) == 4
    for left, right in zip(fp32_rows, bf16_rows):
        assert np.isfinite(right["losses"]["total"])
        assert right["losses"]["total"] == pytest.approx(left["losses"]["total"], rel=.05, abs=1e-3)
    with pytest.raises(ValueError, match=r"contract\.precision"):
        train.main(command(root, manifest, bf16_out, *base, "--resume", str(bf16_out), steps=4))


def test_fast_kernels_matches_updates_and_rejects_nonfinite_before_step(tmp_path, tiny_training, monkeypatch):
    root, manifest = make_data(tmp_path, sides=(96, 128))
    ref_out, fast_out = tmp_path / "ref", tmp_path / "fast"
    base = ("--native-256", "16", "--native-512", "16", "--metrics-every", "2", "--warmup-steps", "1")
    assert train.main(command(root, manifest, ref_out, *base, steps=4)) == 0
    assert train.main(command(root, manifest, fast_out, *base, "--fast-kernels", steps=4)) == 0
    record = _read(fast_out / "run.json")
    assert record["contract"]["optimizer"]["foreach"] is True
    assert record["runtime_contract"]["deterministic"] is False
    ref_ckpt, fast_ckpt = _checkpoint(ref_out / "last.pt"), _checkpoint(fast_out / "last.pt")
    for key in ref_ckpt["model"]:
        torch.testing.assert_close(fast_ckpt["model"][key], ref_ckpt["model"][key], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(fast_ckpt["ema"][key], ref_ckpt["ema"][key], atol=1e-5, rtol=1e-4)

    # Nonfinite loss under --fast-kernels must abort before optimizer.step() and preserve last.pt.
    guard_out = tmp_path / "guard"
    assert train.main(command(root, manifest, guard_out, *base, "--fast-kernels", "--max-seconds", ".00001", steps=4)) == 0
    before_bytes = (guard_out / "last.pt").read_bytes()

    def bad_loss(prediction, *args, **kwargs):
        value = prediction.sum() * float("nan")
        return value, {"total": value.detach()}

    monkeypatch.setattr(train, "n7_loss", bad_loss)
    with pytest.raises(train.NumericalFailure):
        train.main(command(root, manifest, guard_out, *base, "--fast-kernels", "--resume", str(guard_out), steps=4))
    assert (guard_out / "last.pt").read_bytes() == before_bytes
    assert _read(guard_out / "numerical-failure.json")["step"] == 2
    assert _read(guard_out / "run.json")["status"] == "failed"


def test_prefetch_batches_matches_synchronous_bitwise(tmp_path, tiny_training):
    root, manifest = make_data(tmp_path, sides=(96, 128))
    sync_out, pre_out, split_out = tmp_path / "sync", tmp_path / "pre", tmp_path / "split"
    base = ("--native-256", "16", "--native-512", "16", "--batch-256", "2", "--batch-512", "2",
            "--large-every", "3", "--metrics-every", "2", "--warmup-steps", "1",
            "--registration-mix", "model:0.5,ideal:0.5", "--allow-ideal-registration")
    assert train.main(command(root, manifest, sync_out, *base, steps=6)) == 0
    assert train.main(command(root, manifest, pre_out, *base, "--prefetch-batches", steps=6)) == 0
    left, right = _checkpoint(sync_out / "last.pt"), _checkpoint(pre_out / "last.pt")
    for key in ("model", "optimizer", "ema", "scheduler", "seen_samples"):
        assert _same(left[key], right[key]), key
    assert (pre_out / "metrics.jsonl").read_bytes() == (sync_out / "metrics.jsonl").read_bytes()

    # Pause + resume with --prefetch-batches also matches bitwise.
    assert train.main(command(root, manifest, split_out, *base, "--prefetch-batches", "--max-seconds", ".00001", steps=6)) == 0
    assert train.main(command(root, manifest, split_out, *base, "--prefetch-batches", "--resume", str(split_out), steps=6)) == 0
    resumed = _checkpoint(split_out / "last.pt")
    for key in ("model", "optimizer", "ema", "scheduler", "seen_samples"):
        assert _same(left[key], resumed[key]), key
    assert (split_out / "metrics.jsonl").read_bytes() == (sync_out / "metrics.jsonl").read_bytes()


def test_ema_warmup_and_lr_floor(tmp_path, tiny_training):
    assert train.ema_decay(.999, 1, warmup=False) == .999
    assert train.ema_decay(.999, 1, warmup=True) == pytest.approx(2 / 11)
    assert train.ema_decay(.999, 100, warmup=True) == pytest.approx(101 / 110)
    assert train.ema_decay(.999, 10000, warmup=True) == .999
    assert train.learning_rate(2e-4, 30000, 30000, 2000, floor=.02) == pytest.approx(4e-6)

    root, manifest = make_data(tmp_path, sides=(96, 128))
    plain_out, warm_out = tmp_path / "plain_ema", tmp_path / "warm_ema"
    base = ("--native-256", "16", "--native-512", "16", "--metrics-every", "1", "--warmup-steps", "1",
            "--lr", "0.001", "--lr-floor", "0.02", "--ema", "0.999")
    assert train.main(command(root, manifest, plain_out, *base, steps=4)) == 0
    assert train.main(command(root, manifest, warm_out, *base, "--ema-warmup", steps=4)) == 0
    plain_ckpt, warm_ckpt = _checkpoint(plain_out / "last.pt"), _checkpoint(warm_out / "last.pt")
    # Model weights are identical, while warmed EMA tracks updated weights far closer than fixed 0.999 EMA.
    assert _same(plain_ckpt["model"], warm_ckpt["model"])
    plain_dist = sum((plain_ckpt["model"][k] - plain_ckpt["ema"][k]).abs().sum().item() for k in plain_ckpt["model"])
    warm_dist = sum((warm_ckpt["model"][k] - warm_ckpt["ema"][k]).abs().sum().item() for k in warm_ckpt["model"])
    assert warm_dist < .25 * plain_dist
    rows = [json.loads(line) for line in (warm_out / "metrics.jsonl").read_text().splitlines()]
    assert rows[-1]["learning_rate"] == pytest.approx(2e-5)
    assert _read(warm_out / "run.json")["contract"]["ema_warmup"] is True
    assert _read(warm_out / "run.json")["contract"]["scheduler"]["floor"] == pytest.approx(.02)


def test_combined_fast_stack_pauses_and_resumes_cleanly(tmp_path, tiny_training):
    root, manifest = make_data(tmp_path, sides=(96, 128))
    output = tmp_path / "fast_combo"
    flags = command(root, manifest, output, "--native-256", "16", "--native-512", "16",
                    "--batch-256", "2", "--batch-512", "2", "--large-every", "3",
                    "--metrics-every", "2", "--warmup-steps", "1",
                    "--precision", "bf16", "--fast-kernels", "--prefetch-batches",
                    "--ema-warmup", "--lr-floor", "0.02",
                    "--registration-mix", "model:0.75,ideal:0.25", "--allow-ideal-registration",
                    steps=5)
    assert train.main([*flags, "--max-seconds", ".00001"]) == 0
    assert _checkpoint(output / "last.pt")["step"] == 1
    assert train.main([*flags, "--resume", str(output / "last.pt")]) == 0
    ckpt = _checkpoint(output / "last.pt")
    assert ckpt["step"] == 5
    for branch in ("model", "ema"):
        for tensor in ckpt[branch].values():
            if tensor.is_floating_point():
                assert tensor.dtype == torch.float32 and torch.isfinite(tensor).all()
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == [1, 2, 3, 4, 5]
    assert all(np.isfinite(row["losses"]["total"]) for row in rows)
    assert rows[-1]["learning_rate"] == pytest.approx(2e-4 * .02)


def _make_v3_checkpoint(path, template_model):
    """Synthesize a realistic v3 checkpoint matching template_model's shared trunk."""
    torch.manual_seed(1234)
    v3_model, v3_ema = {}, {}
    for name, tensor in template_model.state_dict().items():
        if name.startswith(train._V3_NEW_PREFIXES):
            continue
        if name == "prior.stem.weight":
            w = torch.randn(tensor.shape[0], 306, *tensor.shape[2:]) * .05
            v3_model[name] = w * .5
            v3_ema[name] = w
        elif name == "frame_check.body.0.weight":
            w = torch.randn(tensor.shape[0], 13, *tensor.shape[2:]) * .05
            v3_model[name] = w * .5
            v3_ema[name] = w
        elif name == "frame_check.head.weight":
            w = torch.randn(5, *tensor.shape[1:]) * .02
            v3_model[name] = w * .5
            v3_ema[name] = w
        elif name == "frame_check.head.bias":
            b = torch.tensor([4.8, 4.3, 4.7, -.02, .03], dtype=tensor.dtype)
            v3_model[name] = b * .5
            v3_ema[name] = b
        elif name == "prior.head.weight":
            w = torch.randn_like(tensor) * .02
            v3_model[name] = w * .5
            v3_ema[name] = w
        elif name == "prior.head.bias":
            b = torch.linspace(-.01, .01, tensor.numel(), dtype=tensor.dtype)
            v3_model[name] = b * .5
            v3_ema[name] = b
        else:
            v3_model[name] = tensor.detach().clone() * .9
            v3_ema[name] = tensor.detach().clone()
    payload = dict(contract=train.V3_CONTRACT, model_config=template_model.model_config(),
                   step=30000, model=v3_model, ema=v3_ema)
    torch.save(payload, path)
    return payload


def _make_v4_checkpoint(path, template_model):
    """Synthesize a realistic v4 checkpoint matching template_model's shared trunk + refine_2x."""
    torch.manual_seed(4321)
    v4_model, v4_ema = {}, {}
    for name, tensor in template_model.state_dict().items():
        if name.startswith(train._V4_ZERO_NEW_PREFIXES):
            continue
        if name == "prior.stem.weight":
            w = torch.randn(tensor.shape[0], 306, *tensor.shape[2:]) * .05
            v4_model[name] = w * .5
            v4_ema[name] = w
        elif name == "frame_check.body.0.weight":
            w = torch.randn(tensor.shape[0], 15, *tensor.shape[2:]) * .05
            v4_model[name] = w * .5
            v4_ema[name] = w
        elif name == "frame_check.head.weight":
            w = torch.randn_like(tensor) * .05
            v4_model[name] = w * .5
            v4_ema[name] = w
        elif name in ("prior.head.weight", "prior.refine_2x.2.weight"):
            w = torch.randn_like(tensor) * .02
            v4_model[name] = w * .5
            v4_ema[name] = w
        elif name in ("prior.head.bias", "prior.refine_2x.2.bias"):
            b = torch.linspace(-.01, .01, tensor.numel(), dtype=tensor.dtype)
            v4_model[name] = b * .5
            v4_ema[name] = b
        else:
            v4_model[name] = tensor.detach().clone() * .9
            v4_ema[name] = tensor.detach().clone()
    payload = dict(contract=train.V4_CONTRACT, model_config=template_model.model_config(),
                   step=30000, model=v4_model, ema=v4_ema)
    torch.save(payload, path)
    return payload


def test_initialize_upgrade_v3_parity_audit_and_step1_gradients(tmp_path, tiny_training):
    root, manifest = make_data(tmp_path, sides=(96, 128))
    v5_template = train.make_pipeline("S")
    v3_path = tmp_path / "step-00030000.pt"
    v3_payload = _make_v3_checkpoint(v3_path, v5_template)

    # CLI validation: --initialize-upgrade v3 requires --initialize and explicit --initialize-weights.
    with pytest.raises(SystemExit):
        train._parse_args(command(root, manifest, tmp_path / "bad1", "--initialize-upgrade", "v3"))
    with pytest.raises(SystemExit):
        train._parse_args(command(root, manifest, tmp_path / "bad2", "--initialize", str(v3_path),
                                  "--initialize-upgrade", "v3"))

    # Default strict --initialize rejects a v3 checkpoint.
    with pytest.raises(ValueError, match="incompatible N7 contract"):
        train.main(command(root, manifest, tmp_path / "strict_fail", "--warmup-steps", "0",
                           "--initialize", str(v3_path), "--initialize-weights", "ema", steps=1))

    # Mismatched trunk config or stray key fails closed before training.
    bad_cfg_path = tmp_path / "bad_cfg.pt"
    bad_cfg = deepcopy(v3_payload)
    bad_cfg["model_config"]["lowpass_radius"] = 4
    torch.save(bad_cfg, bad_cfg_path)
    with pytest.raises(ValueError, match="lowpass_radius"):
        train.upgrade_v3_checkpoint(train.make_pipeline("S"), bad_cfg_path, weights="ema")

    stray_path = tmp_path / "stray.pt"
    stray = deepcopy(v3_payload)
    stray["ema"]["unexpected.weight"] = torch.zeros(1)
    torch.save(stray, stray_path)
    with pytest.raises(ValueError, match="unused source keys"):
        train.upgrade_v3_checkpoint(train.make_pipeline("S"), stray_path, weights="ema")

    # Audited v3->v5 upgrade: check exact mapping, ICNR to_2x init, step-0 bitwise parity, and step-1 nonzero grads.
    upgraded = train.make_pipeline("S")
    # Dirty prior.to_2x and prior.refine_2x[-1] to verify upgrade_v3_checkpoint explicitly re-initializes both.
    with torch.no_grad():
        upgraded.prior.to_2x.weight.copy_(torch.arange(upgraded.prior.to_2x.weight.numel(), dtype=torch.float32).reshape_as(upgraded.prior.to_2x.weight))
        upgraded.prior.refine_2x[-1].weight.fill_(7.0)
        upgraded.prior.refine_2x[-1].bias.fill_(3.0)
    audit = train.upgrade_v3_checkpoint(upgraded, v3_path, weights="ema")
    assert audit["source_contract"] == train.V3_CONTRACT and audit["upgrade"] == "v3"
    assert audit["weights"] == "ema" and audit["step"] == 30000
    assert {"frame_check.body.0.weight", "frame_check.head.weight", "frame_check.head.bias"} <= set(audit["extended_keys"])
    assert any(k.startswith("prior.refine_2x.") for k in audit["newly_initialized_keys"])
    assert any(k.startswith("prior.to_2x.") for k in audit["newly_initialized_keys"])
    assert torch.equal(upgraded.frame_check.body[0].weight[:, :13], v3_payload["ema"]["frame_check.body.0.weight"])
    assert torch.count_nonzero(upgraded.frame_check.body[0].weight[:, 13:]) == 0
    assert torch.equal(upgraded.prior.stem.weight[:, :306], v3_payload["ema"]["prior.stem.weight"])
    if upgraded.prior.stem.weight.shape[1] > 306:
        assert torch.count_nonzero(upgraded.prior.stem.weight[:, 306:]) == 0
    assert torch.equal(upgraded.frame_check.head.weight[0], v3_payload["ema"]["frame_check.head.weight"][1])
    assert torch.equal(upgraded.frame_check.head.weight[1:3], v3_payload["ema"]["frame_check.head.weight"][3:5])
    assert torch.equal(upgraded.frame_check.head.bias[0], v3_payload["ema"]["frame_check.head.bias"][1])
    assert torch.equal(upgraded.frame_check.head.bias[1:3], v3_payload["ema"]["frame_check.head.bias"][3:5])
    assert torch.count_nonzero(upgraded.prior.refine_2x[-1].weight) == 0
    assert torch.count_nonzero(upgraded.prior.refine_2x[-1].bias) == 0
    # ICNR subpixel-phase balance on prior.to_2x: 4 subpixel phases per feature channel start aligned.
    to_2x_grouped = upgraded.prior.to_2x.weight.detach().reshape(-1, 4, *upgraded.prior.to_2x.weight.shape[1:])
    phase_spread = (to_2x_grouped - to_2x_grouped.mean(dim=1, keepdim=True)).abs().max().item()
    weight_rms = to_2x_grouped.square().mean().sqrt().item()
    assert weight_rms > 0 and phase_spread <= .05 * weight_rms
    assert audit["initialized_weights_sha256"] == train._weights_sha256(upgraded.state_dict())

    # Step-0 bitwise parity: zero-init refine_2x contributes exact 0.0 over base prior.head output.
    sim_cfg = train.SimulatorConfig(native_size=64, context=0, render_margin=2, registration_provider="ideal")
    simulator = train.N7Simulator(sim_cfg)
    source = torch.full((1, 3, sim_cfg.source_side, sim_cfg.source_side), .25)
    sample = simulator.sample(source, seed=[7], source_linear=True, provider="ideal")
    with torch.no_grad():
        out_with_refine = upgraded(sample)["output"].clone()
        saved_w0 = upgraded.prior.refine_2x[0].weight.clone()
        upgraded.prior.refine_2x[0].weight.mul_(5.)
        out_mutated_hidden = upgraded(sample)["output"].clone()
        upgraded.prior.refine_2x[0].weight.copy_(saved_w0)
    assert torch.equal(out_with_refine, out_mutated_hidden)

    # Step-1 nonzero gradients on both refine_2x[-1] AND zero-padded frame_check.body.0[:, 13:].
    upgraded.zero_grad(set_to_none=True)
    sample["flow"] = sample["flow"].clone()
    sample["flow"][:, 1:, :, ::2, :] += 1.5
    pred = upgraded(sample)
    total, _ = train.training_loss(upgraded, pred, sample, train.LossWeights(), train.LossNormalizers(), (0, 0))
    total.backward()
    refine_grad = upgraded.prior.refine_2x[-1].weight.grad
    flow_pad_grad = upgraded.frame_check.body[0].weight.grad[:, 13:15]
    assert refine_grad is not None and torch.isfinite(refine_grad).all() and refine_grad.abs().max() > 0
    assert flow_pad_grad is not None and torch.isfinite(flow_pad_grad).all() and flow_pad_grad.abs().max() > 0

    # Full end-to-end train.main(..., --initialize-upgrade v3 --initialize-weights ema) persists audit in run.json & last.pt.
    out_dir = tmp_path / "upgraded_run"
    flags = command(root, manifest, out_dir, "--native-256", "32", "--native-512", "32",
                    "--warmup-steps", "0", "--metrics-every", "1",
                    "--initialize", str(v3_path), "--initialize-weights", "ema",
                    "--initialize-upgrade", "v3", steps=2)
    assert train.main(flags) == 0
    run_meta = _read(out_dir / "run.json")["initialization"]
    ckpt_meta = _checkpoint(out_dir / "last.pt")["initialization"]
    assert run_meta == ckpt_meta
    assert run_meta["upgrade"] == "v3" and run_meta["weights"] == "ema" and run_meta["step"] == 30000
    assert run_meta["source_contract"] == train.V3_CONTRACT
    assert run_meta["copied_keys_count"] > 0
    assert {"frame_check.body.0.weight", "frame_check.head.weight", "frame_check.head.bias"} <= set(run_meta["extended_keys"])
    final_model = _checkpoint(out_dir / "last.pt")["model"]
    assert final_model["prior.refine_2x.2.weight"].abs().max() > 0
    assert final_model["frame_check.body.0.weight"][:, 13:15].abs().max() > 0


def test_initialize_upgrade_v4_lossless_parity_audit_and_step1_gradients(tmp_path, tiny_training):
    root, manifest = make_data(tmp_path, sides=(96, 128))
    v5_template = train.make_pipeline("S")
    v4_path = tmp_path / "v4-step-00030000.pt"
    v4_payload = _make_v4_checkpoint(v4_path, v5_template)

    # CLI validation: --initialize-upgrade v4 requires --initialize and explicit --initialize-weights.
    with pytest.raises(SystemExit):
        train._parse_args(command(root, manifest, tmp_path / "bad_v4_1", "--initialize-upgrade", "v4"))
    with pytest.raises(SystemExit):
        train._parse_args(command(root, manifest, tmp_path / "bad_v4_2", "--initialize", str(v4_path),
                                  "--initialize-upgrade", "v4"))

    # Default strict --initialize rejects a v4 checkpoint into v5.
    with pytest.raises(ValueError, match="incompatible N7 contract"):
        train.main(command(root, manifest, tmp_path / "strict_v4_fail", "--warmup-steps", "0",
                           "--initialize", str(v4_path), "--initialize-weights", "ema", steps=1))

    # Mismatched config or stray key fails closed before training.
    bad_cfg = deepcopy(v4_payload)
    bad_cfg["model_config"]["lowpass_radius"] = 4
    bad_cfg_path = tmp_path / "bad_v4_cfg.pt"
    torch.save(bad_cfg, bad_cfg_path)
    with pytest.raises(ValueError, match="lowpass_radius"):
        train.upgrade_v4_checkpoint(train.make_pipeline("S"), bad_cfg_path, weights="ema")

    stray = deepcopy(v4_payload)
    stray["ema"]["stray.weight"] = torch.zeros(1)
    stray_path = tmp_path / "stray_v4.pt"
    torch.save(stray, stray_path)
    with pytest.raises(ValueError, match="unused source keys"):
        train.upgrade_v4_checkpoint(train.make_pipeline("S"), stray_path, weights="ema")

    # Audited v4->v5 upgrade: exact mapping, zero-init new modules, opponent basis transform, step-1 gradients.
    upgraded = train.make_pipeline("S")
    with torch.no_grad():
        for name, param in upgraded.named_parameters():
            if name.startswith(train._V4_ZERO_NEW_PREFIXES):
                param.fill_(5.0)
    audit = train.upgrade_v4_checkpoint(upgraded, v4_path, weights="ema")
    assert audit["source_contract"] == train.V4_CONTRACT and audit["upgrade"] == "v4"
    assert audit["weights"] == "ema" and audit["step"] == 30000
    assert set(audit["extended_keys"]) == {
        "prior.stem.weight", "frame_check.body.0.weight",
        "prior.head.weight", "prior.head.bias",
        "prior.refine_2x.2.weight", "prior.refine_2x.2.bias",
    }
    assert len(audit["newly_initialized_keys"]) == 10
    assert torch.equal(upgraded.prior.stem.weight[:, :306], v4_payload["ema"]["prior.stem.weight"])
    assert torch.count_nonzero(upgraded.prior.stem.weight[:, 306:312]) == 0
    assert torch.equal(upgraded.frame_check.body[0].weight[:, :15], v4_payload["ema"]["frame_check.body.0.weight"])
    assert torch.count_nonzero(upgraded.frame_check.body[0].weight[:, 15:17]) == 0
    for name in audit["newly_initialized_keys"]:
        assert torch.count_nonzero(upgraded.state_dict()[name]) == 0
    assert audit["initialized_weights_sha256"] == train._weights_sha256(upgraded.state_dict())

    # Exact step-0 invariance to arbitrary nonzero values in the 6 new auxiliary channels.
    torch.manual_seed(99)
    stats = torch.randn(1, 18, 64, 64) * 0.4
    aux_base = torch.randn(1, 18, 16, 16) * 0.4
    aux_base[:, 8:11] = aux_base[:, 8:11].abs() * 2.5
    aux_a = torch.cat((aux_base, torch.zeros(1, 6, 16, 16)), dim=1)
    aux_b = torch.cat((aux_base, torch.randn(1, 6, 16, 16) * 3.0), dim=1)
    with torch.no_grad():
        torch.testing.assert_close(upgraded.prior(stats, aux_a), upgraded.prior(stats, aux_b), atol=0, rtol=0)

    # Step-1 nonzero finite gradients on all new v5 inputs, FiLM, support_proj, and opponent heads.
    sim_cfg = train.SimulatorConfig(native_size=64, context=0, render_margin=2, registration_provider="ideal")
    simulator = train.N7Simulator(sim_cfg)
    source = torch.full((1, 3, sim_cfg.source_side, sim_cfg.source_side), .25)
    sample = simulator.sample(source, seed=[11], source_linear=True, provider="ideal")
    sample["flow"] = sample["flow"].clone()
    sample["flow"][:, 1:, :, ::2, :] += 1.5
    upgraded.zero_grad(set_to_none=True)
    pred = upgraded(sample)
    total, _ = train.training_loss(upgraded, pred, sample, train.LossWeights(), train.LossNormalizers(), (0, 0))
    total.backward()
    for label, grad in (
        ("stem_aux", upgraded.prior.stem.weight.grad[:, 306:312]),
        ("fc_v5", upgraded.frame_check.body[0].weight.grad[:, 15:17]),
        ("middle_film", upgraded.prior.middle_film.weight.grad),
        ("detail_film", upgraded.prior.detail_film.weight.grad),
        ("support_proj.0", upgraded.prior.support_proj[0].weight.grad),
        ("head", upgraded.prior.head.weight.grad),
        ("refine_2x.2", upgraded.prior.refine_2x[-1].weight.grad),
    ):
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().max() > 0, label

    # Full end-to-end train.main(..., --initialize-upgrade v4 --initialize-weights ema) persists audit.
    out_dir = tmp_path / "v4_upgraded_run"
    flags = command(root, manifest, out_dir, "--native-256", "32", "--native-512", "32",
                    "--warmup-steps", "0", "--metrics-every", "1",
                    "--registration-mix", "model:0.30,subpixel_clean:0.70",
                    "--initialize", str(v4_path), "--initialize-weights", "ema",
                    "--initialize-upgrade", "v4", steps=2)
    assert train.main(flags) == 0
    run_meta = _read(out_dir / "run.json")["initialization"]
    ckpt_meta = _checkpoint(out_dir / "last.pt")["initialization"]
    assert run_meta == ckpt_meta and run_meta["upgrade"] == "v4" and run_meta["source_contract"] == train.V4_CONTRACT
    final_model = _checkpoint(out_dir / "last.pt")["model"]
    assert final_model["prior.stem.weight"][:, 306:312].abs().max() > 0
    assert final_model["prior.detail_film.weight"].abs().max() > 0


def test_subpixel_clean_mix_and_support_frames_forwarded_to_loss(tmp_path, tiny_training, monkeypatch):
    root, manifest = make_data(tmp_path, sides=(96, 128))
    output = tmp_path / "subpixel_run"
    flags = command(root, manifest, output, "--native-256", "16", "--native-512", "16",
                    "--batch-256", "2", "--batch-512", "2", "--warmup-steps", "0", "--metrics-every", "1",
                    "--registration-mix", "model:0.30,subpixel_clean:0.70", steps=3)
    args = train._parse_args(flags)
    assert args.registration_mix_parsed == (("model", pytest.approx(.30)), ("subpixel_clean", pytest.approx(.70)))
    assert not args.allow_ideal_registration

    seen_support = []
    real_loss = train.n7_loss

    def observe_loss(*l_args, **l_kwargs):
        sf = l_kwargs.get("support_frames")
        assert sf is not None and sf.ndim == 4 and sf.shape[1] == 1
        assert bool(torch.isfinite(sf).all() and ((sf >= 1.0) & (sf <= 7.0)).all())
        seen_support.append(tuple(sf.shape))
        return real_loss(*l_args, **l_kwargs)

    monkeypatch.setattr(train, "n7_loss", observe_loss)
    assert train.main(flags) == 0
    assert len(seen_support) == 3
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    providers = {sample["provider"] for row in rows for sample in row["samples"]}
    assert providers <= {"model", "subpixel_clean"} and "subpixel_clean" in providers


def test_v3_and_v4_upgrade_preserve_exact_184_keys_on_m_tier(tmp_path):
    v5_m = train.make_pipeline("M")
    assert len(v5_m.state_dict()) == 184

    v3_path = tmp_path / "m-v3.pt"
    _make_v3_checkpoint(v3_path, v5_m)
    up_v3 = train.make_pipeline("M")
    audit_v3 = train.upgrade_v3_checkpoint(up_v3, v3_path, weights="ema")
    assert audit_v3["copied_keys_count"] + len(audit_v3["extended_keys"]) + len(audit_v3["newly_initialized_keys"]) == 184
    assert torch.count_nonzero(up_v3.prior.refine_2x[-1].weight) == 0
    assert torch.count_nonzero(up_v3.prior.refine_2x[-1].bias) == 0

    v4_path = tmp_path / "m-v4.pt"
    _make_v4_checkpoint(v4_path, v5_m)
    up_v4 = train.make_pipeline("M")
    audit_v4 = train.upgrade_v4_checkpoint(up_v4, v4_path, weights="ema")
    assert audit_v4["copied_keys_count"] == 168
    assert len(audit_v4["extended_keys"]) == 6
    assert len(audit_v4["newly_initialized_keys"]) == 10
    assert len(up_v4.state_dict()) == 184

    real_v4 = Path(__file__).resolve().parents[2] / "runs/m-30000-v4full-real-comparison/checkpoints/step-00030000.pt"
    if real_v4.is_file():
        up_real = train.make_pipeline("M")
        real_audit = train.upgrade_v4_checkpoint(up_real, real_v4, weights="ema")
        assert real_audit["copied_keys_count"] == 168 and len(real_audit["extended_keys"]) == 6
        assert len(real_audit["newly_initialized_keys"]) == 10 and len(up_real.state_dict()) == 184
        assert all(torch.isfinite(tensor).all() for tensor in up_real.state_dict().values())

