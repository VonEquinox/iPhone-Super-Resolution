"""Small known-answer and serialization checks for preflight."""
import json
import math
from types import SimpleNamespace

import pytest
import torch

from measurements import preflight, simulation_checks
from n7 import data, gate, train


def test_radius_sums_squared_gradients_across_frames():
    gradient = torch.zeros(1, 2, 7, 7)
    gradient[0, 0, 3, 3] = 2.
    gradient[0, 1, 3, 4] = 2.
    gradient[0, 0, 0, 0] = 1.
    assert preflight.gradient_energy_radii(gradient, (3., 3.)) == pytest.approx((1., math.sqrt(18)))
    assert preflight.gradient_energy_radii(gradient, (3.25, 3.25), (.4, .8)) == pytest.approx(
        (math.sqrt(.125), math.sqrt(.625)))
    with pytest.raises(ValueError, match="nonzero"):
        preflight.gradient_energy_radii(torch.zeros_like(gradient), (3., 3.))


def test_statistics_reports_sample_error_and_tail_share():
    result = preflight.term_statistics([0., 2., 4., 6.])
    assert result["mean"] == 3.
    assert result["std"] == pytest.approx(math.sqrt(20 / 3))
    assert result["standard_error"] == pytest.approx(math.sqrt(5 / 3))
    assert result["relative_standard_error"] == pytest.approx(math.sqrt(5 / 3) / 3)
    assert result["coefficient_of_variation"] == pytest.approx(math.sqrt(20 / 3) / 3)
    assert result["quantiles"]["0.5"] == 3.
    assert result["top_one_percent_share"] == .5
    assert preflight.term_statistics([2.])["standard_error"] is None
    assert preflight.term_statistics([])["mean"] is None


def test_grouped_statistics_and_pilot():
    def row(native, family, light, loss):
        return dict(native_size=native, family=family, light=light,
                    frame_entropy=.5, **dict.fromkeys(preflight.TERMS, loss))

    rows = [row(256, "natural", "day", loss) for loss in (1., 3., 1., 3., 1., 3.)]
    rows += [row(512, "bright_window", "night", loss) for loss in (10., 14.)]
    stats = preflight.grouped_statistics(rows)
    assert stats["overall"]["display"]["mean"] == 4.5
    assert stats["overall"]["display"]["standard_error"] == pytest.approx(math.sqrt(.75 ** 2 / 5 + .5 ** 2))
    assert stats["by_family_and_light"]["bright_window/night"]["main"]["standard_error"] == 2.
    assert stats["by_family_and_light"]["bright_window/day"]["main"]["count"] == 0
    assert not preflight.precision_passed(stats)
    display = stats["overall"]["display"]
    display["coefficient_of_variation"] = .1
    assert preflight.pilot_estimates(stats, ("display",))["display"]["suggested_steps"] == 38
    display["relative_standard_error"] = .019
    assert preflight.precision_passed(stats, ("display",))
    display["relative_standard_error"] = .02
    assert not preflight.precision_passed(stats, ("display",))


def test_overfit_checks_finite_terms_entropy_and_offset_supervision():
    for term in ("pixel_snr", "chroma_gradient", "luma_gradient", "envelope"):
        assert term in preflight.IMAGE_TERMS
        assert term in preflight.active_overfit_terms(train.make_pipeline("S"))
    initial = dict(main=1., pixel_snr=.8, luma_gradient=.6, envelope=.4, frame_confidence=1.25, frame_offset=0.,
                   total=2., chroma_gradient=.5)
    final = dict(main=.04, pixel_snr=.03, luma_gradient=.02, envelope=.01, frame_confidence=.29, frame_offset=5e-7,
                 total=.2, chroma_gradient=.02)
    options = dict(active=("main", "pixel_snr", "luma_gradient", "envelope", "frame_confidence", "frame_offset"),
                   supervision={"frame_offset": 2})
    results, passed = preflight.overfit_verdict(initial, final, .25, **options)
    assert passed and results["frame_confidence"]["ratio"] == pytest.approx(.04)
    assert results["pixel_snr"]["ratio"] == pytest.approx(.0375)
    assert results["luma_gradient"]["ratio"] == pytest.approx(.02 / .6)
    assert results["envelope"]["ratio"] == pytest.approx(.01 / .4)
    assert results["frame_offset"]["criterion"] == {"absolute_tolerance": 1e-6}
    for key, value in (("main", .05), ("pixel_snr", .05), ("luma_gradient", .05), ("envelope", .025),
                       ("frame_confidence", .2), ("frame_offset", 2e-6),
                       ("total", float("nan")), ("chroma_gradient", float("inf"))):
        assert not preflight.overfit_verdict(initial, dict(final, **{key: value}), .25, **options)[1]
    results, passed = preflight.overfit_verdict(initial, final, .25, **dict(options, supervision={"frame_offset": 0}))
    assert not passed and results["frame_offset"]["reason"] == "无监督量"


def test_pair_search_reaches_beyond_first_eight_small_steps():
    def batches(first, end, *, schedule, lanes):
        assert (first, end, lanes) == (0, 64, (256,))
        for step in range(end):
            if schedule.native_size(step) == 256:
                sample = dict(source_origin=(32, 64), full_size=(3024, 4032))
                labels = [dict(night=True), dict(night=step != 26)]
                items = [dict(address=step * 2 + index, source_id=str(index), provider="model") for index in range(2)]
                yield step, 256, sample, labels, items

    _, receipt = preflight.fixed_pair(SimpleNamespace(batches=batches))
    assert receipt["step"] == 26 and receipt["addresses"] == [52, 53]
    assert len(receipt["searched_steps"]) > 8


def test_shared_frame_entropy_and_gradient_rms():
    model = train.make_pipeline("S", "plain", offset=False)
    confidence = torch.full((1, 2, 3, 8, 8), .5)
    confidence[:, 0] = 1.
    confidence[:, 1, :, 3:5, 3:5] = .25
    offset = torch.ones(1, 2, 2, 8, 8)
    target = torch.full((1, 3, 16, 16), .1)
    sample = dict(confidence_target=confidence, offset_target_limited=offset,
                  confidence_valid=torch.ones_like(confidence, dtype=torch.bool),
                  offset_valid=torch.ones_like(offset[:, :, :1], dtype=torch.bool),
                  target=target, target_valid=torch.ones_like(target, dtype=torch.bool),
                  sigma_alpha=torch.full((1, 3), .001), sigma_beta=torch.full((1, 3), .001),
                  camera_to_linear=torch.eye(3)[None], labels=dict(night=torch.tensor([False])))
    assert float(preflight.frame_entropy_tensor(model, sample)) == pytest.approx(.5623351446)
    result = dict(physical=target + torch.tensor([.01, 0., 0.])[None, :, None, None],
                  confidence=torch.full_like(confidence, .5), offset=torch.zeros_like(offset))
    fields = preflight.raw_gradient_rms(model, result, sample, (0, 0))
    assert fields["frame_offset"] is None
    assert fields["frame_confidence"] == pytest.approx(1 / 4)
    assert all(fields[name] > 0 for name in ("main", "chroma", "display", "pixel_snr"))
    assert all(fields[name] is not None and fields[name] >= 0 for name in ("chroma_gradient", "luma_gradient", "envelope"))
    overshoot_result = dict(result, physical=target + torch.tensor([.15, 0., 0.])[None, :, None, None])
    overshoot_fields = preflight.raw_gradient_rms(model, overshoot_result, sample, (0, 0))
    assert overshoot_fields["envelope"] is not None and overshoot_fields["envelope"] > 0


def test_bias_precision_and_zero_se():
    rows = [dict(level=level, colour=colour, bias=level * .009, se=0., z=float("inf"))
            for level in (.0005, .002, .006, .02) for colour in "RGB"]
    assert preflight.bias_result(rows)["status"] == "passed"
    rows[0].update(se=.000001, z=4.5)
    result = preflight.bias_result(rows)
    assert result["status"] == "failed" and result["rows"][0]["se_over_signal"] == pytest.approx(.002)
    rows[0].update(bias=.000006, se=0.)
    assert preflight.bias_result(rows)["status"] == "failed"
    rows[0].update(bias=float("nan"))
    assert preflight.bias_result(rows)["rows"][0]["bias_over_signal"] is None


def test_highlights_reject_two_zero_activation_rates():
    rows = [dict(mode=mode, passed=True, burst_on=.5, reference_on=0.) for mode in ("all", "partial")]
    assert preflight.highlight_result(dict(rows=rows, passed=True))["status"] == "passed"
    rows[0]["burst_on"] = 0.
    assert preflight.highlight_result(dict(rows=rows, passed=True))["status"] == "failed"


def test_variance_ratio_requires_positive_denominators_and_variances():
    reference = torch.arange(4.).reshape(2, 2)
    weight = torch.ones_like(reference)
    assert preflight.variance_ratio(reference * 2, weight, reference) == (4., None)
    for fields in ((reference, weight * 0, reference), (reference * 0, weight, reference),
                   (reference, weight, reference * 0)):
        ratio, reason = preflight.variance_ratio(*fields)
        assert ratio is None and "分母无效" in reason


def test_distribution_requires_all_metrics_and_valid_burst_counts():
    from measurements.noise_statistics import COLORS, METRICS

    common = dict(simulated=.5, interval=(0., 1.), status="pass", samples=128, standard_error=.01)
    rows = [dict(common, regime=regime, name=name) for regime in ("day", "night")
            for name in simulation_checks.GATE_KEYS]
    rows += [dict(common, regime=regime, colour=colour, name=name) for regime in ("day", "night")
             for colour, name in [(colour, name) for colour in COLORS for name in METRICS] + [(None, "green_cross")]]
    report = dict(rows=rows, samples={regime: {"ordinary": 128} for regime in ("day", "night")}, passed=True)
    assert preflight.distribution_result(report)["status"] == "passed"
    assert preflight.distribution_result(dict(report, rows=rows[:-1]))["status"] == "failed"
    assert preflight.distribution_result(dict(report, samples=0))["status"] == "failed"
    rows[0]["samples"] = 31
    rows[1]["simulated"] = float("nan")
    problems = preflight.distribution_result(report)["validation_errors"]
    assert len(problems) == 2


def test_boundary_gate_only_uses_aligned_supervised_cases(monkeypatch):
    monkeypatch.setattr(preflight, "boundary_fixture_result",
                        lambda task: dict(assessed=task[3], passed=task[3], pool_offset=task[2]))
    result = preflight.boundary_check(SimpleNamespace(seed=1, quick=False, jobs=1, threads=2),
                                      preflight.LossNormalizers())
    assert result["samples"] == dict(fixtures=21, assessed=14, solves_per_fixture=5)
    assert result["status"] == "passed" and not result["random_offsets_passed"]


def test_measure_row_keeps_blocked_diagnostics_and_exceptions():
    def bad():
        raise RuntimeError("tiny test")

    kwargs = dict(key="bias", name="bias", criterion="test", device=torch.device("cpu"),
                  dependencies={"registration_model": "not accepted"})
    blocked = preflight.measure_row(function=lambda: dict(status="passed", samples=1), **kwargs)
    assert blocked["status"] == "blocked" and blocked["observed_status"] == "passed"
    assert blocked["samples"] == 1 and blocked["depends_on"] == ["registration_model"]
    error = preflight.measure_row(function=bad, **kwargs)
    assert error["status"] == "error" and error["reason"] == "RuntimeError: tiny test"


def test_formal_registration_requires_model_only_and_accepted_v2():
    registration = dict(accepted=True, diagnostic_reasons=[])
    args = SimpleNamespace(registration_mix_parsed=(("model", 1.),), registered_fraction=0.)
    assert not preflight.qualification_reasons(args, registration)
    assert preflight.qualification_reasons(args, dict(registration, accepted=False))
    args.registration_mix_parsed = (("external", .25), ("model", .75))
    assert "model:1.0" in preflight.qualification_reasons(args, registration)[0]


def test_distribution_checks_staged_bytes_and_passes_training_registration(tmp_path, monkeypatch):
    config = preflight.SimulatorConfig(native_size=256, recipe="stress")
    staged = tmp_path / "real-summary.json"
    staged.write_text('{"size": 256}')
    sources = object()
    sha = preflight.digest(staged)
    inputs = SimpleNamespace(configs={256: config}, sources=lambda *_args, **_kwargs: sources,
                             registration={"sha256": "a" * 64})
    monkeypatch.setattr(simulation_checks, "read_real_summary", lambda path: json.loads(path.read_text()))

    def measure(report, **options):
        assert options["sources"] is sources and report["size"] == 256
        assert simulation_checks.distribution_config(256) == config
        return dict(rows=[dict(name="variance_ratio", status="pass")], passed=True, samples=0)

    def noise(_checks, _args, _device, _summary, registration_sha256):
        assert registration_sha256 == "a" * 64
        noise_called.append(True)
        return 0, []

    reader = simulation_checks.read_real_summary
    monkeypatch.setattr(simulation_checks, "read_real_summary", lambda path: dict(reader(path), noise={}))
    monkeypatch.setattr(simulation_checks, "distribution", measure)
    monkeypatch.setattr(preflight, "distribution_noise_rows", noise)
    noise_called = []
    args = SimpleNamespace(quick=True, batch=2, seed=42, real_summary_sha256=sha)
    result = preflight.distribution_check(args, torch.device("cpu"), inputs, staged, None)
    assert noise_called and result["status"] == "failed"
    staged.write_text('{"size": 512}')
    with pytest.raises(ValueError, match="changed before reading"):
        preflight.distribution_check(args, torch.device("cpu"), inputs, staged, None)


def test_gate_summary_requires_exact_set_and_legal_states():
    rows = [dict(key=key, gate=True, status="passed") for key in gate.REQUIRED_ROWS]
    assert preflight.gate_summary(rows, qualified_inputs=True)["passed"]
    assert not preflight.gate_summary(rows[:1], qualified_inputs=True)["passed"]
    assert not preflight.gate_summary(rows, qualified_inputs=False)["passed"]
    with pytest.raises(ValueError, match="duplicate"):
        preflight.gate_summary([*rows, rows[0]], qualified_inputs=True)
    with pytest.raises(ValueError, match="invalid"):
        preflight.gate_summary([dict(rows[0], status="report_only")], qualified_inputs=True)


def test_refuses_either_existing_report(tmp_path):
    for name in ("loss.json", "preflight.json"):
        path = tmp_path / name
        path.write_text("previous report")
        with pytest.raises(FileExistsError, match="fresh output"):
            with preflight.new_output(tmp_path):
                pytest.fail("existing report was accepted")
        assert path.read_text() == "previous report"
        path.unlink()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("flag", [None, "--pilot", "--fixture", "--quick", "--allow-unaccepted-registration"])
def test_cli_reports_round_trip_through_training_gate(tmp_path, monkeypatch, flag):
    stage = tmp_path / "inputs"
    stage.mkdir()
    summary = stage / "real-summary.json"
    summary.write_text("{}")
    monkeypatch.setenv("N7_CHECK_INPUTS", str(stage))
    monkeypatch.delenv("N7_CHECK_OUTPUT", raising=False)
    reg_sha = "a" * 64
    monkeypatch.setattr(train, "registration_identity", lambda args: dict(
        sha256=reg_sha, schema="v2-test", acceptance={"passed": True}, accepted=True, model=True,
        diagnostic_reasons=train.registration_diagnostic_reasons(args)))
    monkeypatch.setattr(data, "data_identity", lambda *_args, **_kwargs: {"pixels": {"sha256": "b" * 64}})
    seen = []
    def batches(self, first, end):
        assert (first, end, self.schedule.batch_size(0), self.schedule.batch_size(3)) == (0, 9, 1, 1)
        for step in range(end):
            seen.append(step)
            yield (step, self.schedule.native_size(step), {"output": torch.ones(1)},
                   [dict(night=True, family=0)], [dict(source_family="test", provider="model")])

    monkeypatch.setattr(preflight.TrainingInputs, "batches", batches)
    mock_losses = dict(main=2., chroma=3., display=4., frame=.5, chroma_gradient=.75, pixel_snr=1.5,
                       luma_gradient=.625, envelope=.375)
    monkeypatch.setattr(preflight, "physical_loss", lambda *_: [torch.tensor(value)
                        for value in (*[mock_losses[term] for term in preflight.TERMS], .25, True)])

    class Model:
        frame_check_enabled = True
        offset_enabled = False
        config = SimpleNamespace(frame_layers=3, frame_gap=0)
        fill_levels = (1, 2)

        def to(self, _device):
            return self

        def eval(self):
            return self

        def model_config(self):
            return {"frame_check": True}

        def __call__(self, sample):
            return sample

    monkeypatch.setattr(preflight, "pipeline", lambda *_: Model())
    for name in ("denoising_check", "chroma_check", "bias_check", "simulation_row", "confidence_check",
                 "boundary_check", "distribution_check", "receptive_check", "overfit_check"):
        monkeypatch.setattr(preflight, name, lambda *_: dict(status="passed", samples=1))
    if flag == "--quick":
        def bad_chroma(*_):
            raise RuntimeError("tiny row failure")

        def later_bias(*_):
            partial = json.loads((tmp_path / "device" / "preflight.json").read_text())
            assert not partial["finished"]
            assert partial["rows"][-1]["reason"] == "RuntimeError: tiny row failure"
            return dict(status="passed", samples=1)

        monkeypatch.setattr(preflight, "chroma_check", bad_chroma)
        monkeypatch.setattr(preflight, "bias_check", later_bias)
    common = ["--device", "cpu", "--data", str(tmp_path), "--mixed-manifest", str(tmp_path / "manifest.json"),
              "--registration-calibration-sha256", reg_sha]
    cal_dir = tmp_path / "calibrate"
    assert preflight.main(["calibrate-loss", *common, "--output", str(cal_dir), "--samples", "9",
                           *([flag] if flag else [])]) == (0 if flag in (None, "--pilot") else 1)
    assert seen == list(range(9))
    loss_path = cal_dir / "loss.json"
    loss_report = json.loads(loss_path.read_bytes())
    _, loss_sha, reasons = gate.check_loss_calibration(loss_path, loss_report["contract"])
    assert bool(reasons) == bool(flag)
    assert loss_report["normalizers"] == dict(main=2., chroma=3., display=4., frame=.5, chroma_gradient=.75,
                                              pixel_snr=1.5, luma_gradient=.625, envelope=.375)
    assert loss_report["statistics"]["by_size"]["512"]["main"]["count"] == 2
    assert loss_report["sampling"]["precision_passed"]
    run_args = ["run", *common, "--loss-calibration", str(loss_path),
                "--real-summary-sha256", preflight.digest(summary)]
    run_flags = [flag] if flag and flag != "--pilot" else []
    paths = []
    for name, rows in (("device", ",".join(key for key in gate.REQUIRED_ROWS if key != "boundary")),
                       ("cpu", "boundary")):
        out = tmp_path / name
        assert preflight.main([*run_args, "--output", str(out), "--rows", rows, *run_flags]) == int(bool(flag))
        path = out / "preflight.json"
        part = json.loads(path.read_bytes())
        assert not part["complete"] and not part["passed"] and part["finished"]
        assert part["loss_calibration_sha256"] == loss_sha
        staged_part = stage / f"{name}-preflight.json"
        staged_part.write_bytes(path.read_bytes())
        paths.append(staged_part)
    final = tmp_path / "merged"
    assert preflight.main(["merge", *(path.name for path in paths), "--output", str(final)]) == int(bool(flag))
    merged_path = final / "preflight.json"
    merged = json.loads(merged_path.read_bytes())
    _, reasons = gate.check_preflight(merged_path, merged["contract"], loss_sha256=loss_sha)
    assert bool(reasons) == bool(flag)
    assert merged["complete"] and merged["passed"] == (flag is None)
    if flag == "--quick":
        assert merged["counts"]["error"] == 1
    if flag is None:
        altered = json.loads(paths[1].read_bytes())
        altered["evidence"]["real_summary_sha256"] = "c" * 64
        paths[1].write_text(json.dumps(altered))
        with pytest.raises(ValueError, match="partial identity differs: evidence"):
            preflight.main(["merge", *map(str, paths), "--output", str(tmp_path / "different")])


@pytest.mark.parametrize("normalizers", [
    preflight.LossNormalizers(main=.13391, chroma=.16115, display=.49394, pixel_snr=1.18251, frame=.41055,
                              chroma_gradient=1.89717, luma_gradient=2.23835, envelope=.53157),
    preflight.LossNormalizers(main=.103, chroma=.112, display=.285, pixel_snr=.384, frame=.463),
    preflight.LossNormalizers(main=.12, chroma=.14, display=.35, pixel_snr=.50, frame=.45),
], ids=("scnet_1317330", "estimated_cal", "scnet_high"))
def test_denoising_check_verifies_both_night_and_day_flat_sensitivity(tiny_config, monkeypatch, normalizers):
    from measurements import loss_checks
    from n7.pipeline import N7Pipeline

    monkeypatch.setattr(preflight, "pipeline", lambda *_args: N7Pipeline(tiny_config))
    sha = train.file_sha256(train.REGISTRATION_CALIBRATION)
    args = SimpleNamespace(seed=71053, size="S", frame_check="plain", offset=True, quick=True)
    result = preflight.denoising_check(args, torch.device("cpu"), normalizers, sha)
    assert result["status"] == "passed" and result["passed"] and result["night_passed"]
    assert result["frame_aux_included"] is True and result["day"]["frame_aux_included"] is False
    assert result["share_per_area"] >= 1.
    assert result["day"]["passed"] and result["day"]["share_per_area"] >= 1.
    assert result["day"]["before"]["parts"]["pixel_snr"] > 0.
    assert result["day"]["before"]["contribution"]["frame"] == 0.

    if normalizers.frame == .41055:
        unit = preflight.denoising_check(args, torch.device("cpu"), preflight.LossNormalizers(), sha)
        assert unit["day"]["passed"] and unit["day"]["share_per_area"] >= 1.

        original = loss_checks.check_denoising
        calls = 0

        def fail_day(*c_args, **c_kwargs):
            nonlocal calls
            calls += 1
            out = original(*c_args, **c_kwargs)
            if calls == 2:
                out["passed"] = False
            return out

        monkeypatch.setattr(loss_checks, "check_denoising", fail_day)
        failed = preflight.denoising_check(args, torch.device("cpu"), normalizers, sha)
        assert failed["status"] == "failed" and not failed["passed"]
        assert failed["night_passed"] and not failed["day"]["passed"]


def test_calibrate_loss_allow_diagnostic_exit_writes_finite_normalizers(tmp_path, monkeypatch):
    reg_sha = "a" * 64
    monkeypatch.setattr(train, "registration_identity", lambda args: dict(
        sha256=reg_sha, schema="v1-test", acceptance=None, accepted=False, model=True,
        diagnostic_reasons=train.registration_diagnostic_reasons(args)))
    monkeypatch.setattr(data, "data_identity", lambda *_args, **_kwargs: {"pixels": {"sha256": "b" * 64}})

    def batches(self, first, end):
        for step in range(end):
            yield (step, self.schedule.native_size(step), {"output": torch.ones(1)},
                   [dict(night=True, family=0)], [dict(source_family="test", provider="model")])

    monkeypatch.setattr(preflight.TrainingInputs, "batches", batches)
    mock_losses = dict(main=1.0, chroma=2.0, display=3.0, frame=.4, chroma_gradient=.6,
                       pixel_snr=1.2, luma_gradient=.8, envelope=.3)
    # Vary values across steps so RSE >= 2% (precision_passed=False).
    calls = {"n": 0}
    def phys_loss(*_):
        calls["n"] += 1
        scale = 0.5 if calls["n"] % 2 else 1.5
        return [torch.tensor(mock_losses[term] * scale) for term in preflight.TERMS] + [torch.tensor(.2), torch.tensor(True)]

    monkeypatch.setattr(preflight, "physical_loss", phys_loss)

    class Model:
        frame_check_enabled = True
        offset_enabled = False
        config = SimpleNamespace(frame_layers=3, frame_gap=0)
        fill_levels = (1, 2)
        def to(self, _d): return self
        def eval(self): return self
        def model_config(self): return {"frame_check": True}
        def __call__(self, sample): return sample

    monkeypatch.setattr(preflight, "pipeline", lambda *_: Model())
    common = ["calibrate-loss", "--device", "cpu", "--data", str(tmp_path),
              "--mixed-manifest", str(tmp_path / "m.json"), "--samples", "8",
              "--registration-mix", "model:0.30,subpixel_clean:0.70",
              "--registration-calibration-sha256", reg_sha, "--allow-unaccepted-registration"]
    strict_dir = tmp_path / "strict"
    assert preflight.main([*common, "--output", str(strict_dir)]) == 1
    assert (strict_dir / "loss.json").is_file()
    diag_dir = tmp_path / "diag_ok"
    assert preflight.main([*common, "--allow-diagnostic-exit", "--output", str(diag_dir)]) == 0
    report = json.loads((diag_dir / "loss.json").read_text())
    assert report["schema"] == gate.LOSS_SCHEMA
    assert report["valid_for_gate"] is False and report["diagnostic"] is True
    assert report["sampling"]["precision_passed"] is False
    assert all(value > 0 for value in report["normalizers"].values())
