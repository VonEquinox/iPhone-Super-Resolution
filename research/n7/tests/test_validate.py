import copy
import math
import random

import numpy as np
import pytest
import torch

from n7.validate import (
    DEFAULT_VALIDATION_CONFIG, VALIDATION_ADDRESS_BIT, ValidationError, _NaturalSources, _eligibility, _low_pass,
    _observable_highlight, _reference_occlusion, build_validation, evaluate as evaluate_checkpoint,
    is_validation_address, weights_sha256,
)


def evaluate(model, validation, *, weights_identity, **geometry):
    identity = dict(branch="ema", **weights_identity) if isinstance(weights_identity, dict) else {
        "branch": "ema", "tag": weights_identity}
    return evaluate_checkpoint(model, validation, weights_identity=identity, **geometry)


SIDE = 64


def _pattern():
    axis = torch.arange(SIDE, dtype=torch.float32)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack((
        0.2 + 0.04 * torch.sin(xx / 2.7),
        0.2 + 0.03 * torch.cos(yy / 3.1),
        0.2 + 0.035 * torch.sin((xx + yy) / 3.7),
    ), 0)


def _item(category, index=0):
    side = 224 if category in ("flat_noise", "flat_noise_day", "flat_pressure") else SIDE
    native = side // 2
    target = _pattern()[None]
    physical = target + 0.01 * torch.ones_like(target)
    if category in ("flat_noise", "flat_noise_day", "flat_pressure"):
        axis = torch.arange(side, dtype=torch.float32)
        level = .20 if category == "flat_noise_day" else .02
        scale = .005 if category == "flat_noise_day" else .001
        target = torch.full((1, 3, side, side), level)
        fluctuation = scale * (torch.sin(axis / 16) + torch.cos(axis / 2.1))
        physical = target + fluctuation[None, None, None, :] * torch.tensor([1, .4, -.5])[None, :, None, None]
    if category == "deep_dark":
        target = torch.full_like(target, (.0005, .001, .002, .004)[index % 4])
        physical = target + .001
    item = {
        "category": category,
        "light": "night" if category in {"flat_noise", "deep_dark"} or category.endswith("_night") else "day",
        "source_id": f"fixture-{category}-{index}",
        "target": target,
        "physical": physical,
        "target_valid": torch.ones_like(target, dtype=torch.bool),
        "camera_to_linear": torch.eye(3)[None],
        "sigma_alpha": torch.zeros(1, 3),
        "sigma_beta": torch.zeros(1, 3),
        "white": torch.ones(1, 3),
        "raw": torch.zeros(1, 1, native, native),
        "kinds": torch.zeros(1, 1, native, native, dtype=torch.uint8),
        "flow": torch.zeros(1, 1, (native + 15) // 16, (native + 15) // 16, 2),
        "reliability": torch.ones(1, 1, native // 2, native // 2),
        "noise_alpha": torch.zeros(1, 1, 4),
        "noise_beta": torch.zeros(1, 1, 4),
        "cfa": torch.tensor([[0, 1, 1, 2]], dtype=torch.int64),
        "source_origin": (0, 0),
        "full_size": (native, native),
    }
    if category == "independent_chroma":
        wave = .12 * torch.sin(2 * torch.pi * (4, 8, 16)[index % 3] * torch.arange(SIDE) / SIDE)
        target.fill_(.2)
        target[0, 0] += wave
        target[0, 2] -= wave
        item["physical"] = .2 + .08 * (target - .2)
    if category == "occlusion":
        item["occlusion_mask"] = torch.zeros(1, 1, SIDE, SIDE, dtype=torch.bool)
        item["occlusion_mask"][..., 8:24, 8:24] = True
        item["static_mask"] = ~item["occlusion_mask"]
    if category == "highlight":
        item["highlight_mask"] = torch.zeros(1, 1, SIDE, SIDE, dtype=torch.bool)
        item["highlight_mask"][..., 8:24, 8:24] = True
        item["target"][..., 8:24, 8:24] = 1.
        item["physical"] = target.clone()
        item["physical"][:, 0, 8:24, 8:24] = .95
        item["physical"][:, 1, 8:12, 8:24] = .9
        item["observable_highlight"] = torch.zeros(1, 3, SIDE, SIDE, dtype=torch.bool)
        item["observable_highlight"][..., 8:24, 8:24] = True
    if category == "boundary":
        item["highlight_mask"] = torch.zeros(1, 1, SIDE, SIDE, dtype=torch.bool)
        item["highlight_mask"][..., 8:24, 8:24] = True
        target.fill_(.002)
        target[..., 8:24, 8:24] = .8
        item["physical"] = torch.where(item["highlight_mask"], target * .96, target)
    if category == "tilted_blinds_lca":
        angle_deg = 5.0
        theta = math.radians(angle_deg)
        axis = torch.arange(SIDE, dtype=torch.float32)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        coord = (-math.sin(theta) * xx + math.cos(theta) * yy) / 6.0
        wave = torch.tanh(2.5 * torch.sin(2.0 * math.pi * coord))
        neutral = (.26 + .16 * wave)[None, None]
        target.copy_(neutral.expand(1, 3, SIDE, SIDE))
        # Baseline physical has Blue MTF collapse, R-B dispersion, and along-slat jaggies.
        jaggy = .02 * torch.sin(2.0 * math.pi * (math.cos(theta) * xx + math.sin(theta) * yy) / 2.0)
        phys = target.clone()
        phys[:, 0] = .26 + .14 * wave + .025 * wave + jaggy
        phys[:, 1] = .26 + .13 * wave + jaggy
        phys[:, 2] = .26 + .07 * wave - .025 * wave + jaggy
        item["physical"] = phys
        item["blinds_angle_deg"] = angle_deg
    if category == "day_step_overshoot":
        angle_deg = 7.0
        theta = math.radians(angle_deg)
        axis = torch.arange(SIDE, dtype=torch.float32) - (SIDE - 1) / 2.0
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        signed = -math.sin(theta) * xx + math.cos(theta) * yy
        step_img = torch.where(signed >= 0.0, .45, .05)[None, None].expand(1, 3, SIDE, SIDE).clone()
        target.copy_(step_img)
        item["physical"] = torch.nn.functional.avg_pool2d(step_img, 3, stride=1, padding=1, count_include_pad=False)
        item["sigma_alpha"] = torch.full((1, 3), 5e-4)
        item["sigma_beta"] = torch.full((1, 3), 1e-6)
        item["step_angle_deg"] = angle_deg
    return item


def _fixture():
    categories = [
        "flat_noise", "flat_noise_day", "deep_dark", "independent_chroma", "occlusion",
        "highlight", "boundary", "tilted_blinds_lca", "day_step_overshoot",
        "natural_linear_day", "natural_linear_night",
        "natural_srgb_day", "natural_srgb_night",
    ]
    samples = [_item(category, index) for index, category in enumerate(categories)]
    samples[-1]["native_size"] = 512
    for sample in samples:
        sample["candidate"] = torch.lerp(sample["target"], sample["physical"], .2)
    registered = []
    for pair in range(2):
        frontend = _item("registration_real", pair)
        model = copy.deepcopy(frontend)
        for side, sample in (("frontend", frontend), ("model", model)):
            sample["candidate"] = sample["target"].clone()
            sample["registration_info"] = {
                "pair": f"pair-{pair}", "registration": side,
            }
        registered.append((frontend, model))
    config = {
        "mode": "fixture",
        "fixture": {"samples": samples, "registered_pairs": registered},
        "registered_pairs": "all",
    }
    return config, samples


class Candidate(torch.nn.Module):
    def forward(self, evidence):
        output = evidence["candidate"]
        physical = evidence.get("physical", output)
        return {"output": output, "physical": physical}


def _process_state():
    return (torch.get_default_dtype(), torch.is_grad_enabled(), torch.is_autocast_enabled("cpu"),
            torch.backends.cudnn.enabled, torch.backends.cudnn.benchmark,
            torch.backends.cudnn.deterministic, torch.backends.mkldnn.enabled,
            torch.get_rng_state().numpy().tobytes(), random.getstate(), repr(np.random.get_state()))


def _change_process_state():
    torch.set_default_dtype(torch.float64)
    torch.backends.mkldnn.enabled = not torch.backends.mkldnn.enabled
    torch.backends.cudnn.benchmark = not torch.backends.cudnn.benchmark
    torch.backends.cudnn.enabled = not torch.backends.cudnn.enabled
    torch.backends.cudnn.deterministic = not torch.backends.cudnn.deterministic
    torch.rand(1)
    np.random.random()
    random.random()


class StatefulCandidate(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.child = torch.nn.BatchNorm1d(2)
        self.weight = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, evidence):
        assert not torch.is_grad_enabled()
        assert not torch.is_autocast_enabled("cpu")
        _change_process_state()
        return {"output": evidence["candidate"] + self.weight * 0,
                "physical": evidence["physical"]}


def test_fixture_is_explicitly_unselectable_and_oracle_gates_pass():
    config, _ = _fixture()
    validation = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    result = evaluate(Candidate(), validation, weights_identity={"kind": "fixture"})
    assert result["selectable"] is False
    assert result["passed"] is True
    assert result["weights_identity"] == {"branch": "ema", "kind": "fixture"}
    assert not result["eligible"]
    assert result["ineligible_reasons"] == ["validation_not_selectable"]
    for name in ("flat_noise", "flat_noise_day", "deep_dark", "independent_chroma",
                 "occlusion", "highlight", "boundary", "tilted_blinds_lca", "day_step_overshoot",
                 "registration_real"):
        assert result["gates"][name]["passed"] is True


def test_strict_flat_field_mean_gate_rejects_brightness_shift():
    config, samples = _fixture()
    flat = next(sample for sample in samples if sample["category"] == "flat_noise")
    flat["candidate"] = flat["target"] * 1.5
    validation = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    result = evaluate(Candidate(), validation, weights_identity="w")
    assert {key for key, gate in result["gates"]["flat_noise"].items()
            if isinstance(gate, dict) and not gate["passed"]} == {"mse"}


@pytest.mark.parametrize("amplitude,passes", [(3.99e-5, True), (4.02e-5, False), (.01, False)])
def test_flat_fine_band_detects_luma_neutral_nyquist_chroma(amplitude, passes):
    item = _item("flat_noise")
    axis = torch.arange(item["target"].shape[-1])
    pattern = 1 - 2 * ((axis[:, None] + axis[None, :]) % 2)
    chroma = torch.tensor([1., -(.2126 - .0722) / .7152, -1.]).view(1, 3, 1, 1)
    item["candidate"] = item["target"] + amplitude * chroma * pattern
    validation = build_validation({"mode": "fixture", "fixture": {"samples": [item]}},
                                  data_root=None, mixed_manifest=None, device="cpu")
    gate = evaluate(Candidate(), validation, weights_identity="flat chroma")["gates"]["flat_noise"]
    assert gate["passed"] is passes
    assert gate["fine_red_minus_green"]["passed"] is passes
    if amplitude == .01:
        assert not gate["fine_blue_minus_green"]["passed"]
    else:
        assert gate["mse"]["passed"]


@pytest.mark.parametrize("category", ("flat_noise", "flat_noise_day"))
def test_flat_noise_night_and_day_require_half_fine_luma_and_chroma(category):
    item = _item(category)
    item["candidate"] = torch.lerp(item["target"], item["physical"], .4)
    validation = build_validation({"mode": "fixture", "fixture": {"samples": [item]}},
                                  data_root=None, mixed_manifest=None, device="cpu")
    passing = evaluate(Candidate(), validation, weights_identity="clean flat")["gates"][category]
    assert passing["passed"]

    item["candidate"] = torch.lerp(item["target"], item["physical"], .6)
    validation = build_validation({"mode": "fixture", "fixture": {"samples": [item]}},
                                  data_root=None, mixed_manifest=None, device="cpu")
    failing = evaluate(Candidate(), validation, weights_identity="noisy fine flat")["gates"][category]
    assert not failing["passed"]
    for key in ("fine_luma", "fine_red_minus_green", "fine_blue_minus_green",
                "coarse_red_minus_green", "coarse_blue_minus_green"):
        assert not failing[key]["passed"], key
    for key in ("mid_luma", "mid_red_minus_green", "mid_blue_minus_green", "coarse_luma", "mse"):
        assert failing[key]["passed"], key


def test_nan_and_empty_masks_fail_with_sample_and_gate():
    config, samples = _fixture()
    samples[0]["candidate"][..., 0, 0] = float("nan")
    validation = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    with pytest.raises(ValidationError, match="candidate_output sample=.*gate=flat_noise"):
        evaluate(Candidate(), validation, weights_identity="w")

    config, samples = _fixture()
    highlight = next(sample for sample in samples if sample["category"] == "highlight")
    highlight["observable_highlight"].zero_()
    with pytest.raises(ValidationError, match="gate=highlight"):
        build_validation(config, data_root=None, mixed_manifest=None, device="cpu")


def test_fixed_baseline_does_not_depend_on_candidate_physical():
    config, _ = _fixture()
    validation = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    before = copy.deepcopy(validation.identity())
    first = evaluate(Candidate(), validation, weights_identity="a")

    class DifferentPhysical(Candidate):
        def forward(self, evidence):
            result = super().forward(evidence)
            result["physical"] = result["physical"] + 0.25
            return result

    second = evaluate(DifferentPhysical(), validation, weights_identity="b")
    assert first["validation_identity"] == second["validation_identity"]
    assert first["gates"]["flat_noise"]["mse"]["reference"] == second["gates"]["flat_noise"]["mse"]["reference"]
    assert validation.identity() == before


def test_evaluate_restores_model_state_and_rng():
    config, _ = _fixture()
    validation = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    model = StatefulCandidate()
    model.train()
    model.child.eval()
    before_parameter = model.weight.detach().clone()
    before_buffer = model.child.running_mean.detach().clone()
    before = _process_state()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        outer_state = _process_state()
        first = evaluate(model, validation, weights_identity="w")
        assert _process_state() == outer_state
        second = evaluate(model, validation, weights_identity="w")
        assert _process_state() == outer_state
    first.pop("timing_seconds")
    second.pop("timing_seconds")
    first.pop("integrity_seconds")
    second.pop("integrity_seconds")
    assert first == second
    assert model.training is True
    assert model.child.training is False
    assert torch.equal(model.weight, before_parameter)
    assert torch.equal(model.child.running_mean, before_buffer)
    assert _process_state() == before

    class Broken(StatefulCandidate):
        def forward(self, evidence):
            super().forward(evidence)
            self.weight.add_(1)
            self.child.running_mean.add_(1)
            raise RuntimeError("probe exception")

    broken = Broken().train()
    broken.child.eval()
    before = _process_state()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        outer_state = _process_state()
        with pytest.raises(RuntimeError, match="probe exception"):
            evaluate(broken, validation, weights_identity="failed")
        assert _process_state() == outer_state
    assert broken.training and not broken.child.training
    assert broken.weight.item() == 0 and broken.child.running_mean.count_nonzero() == 0
    assert _process_state() == before


def test_missing_registered_set_makes_fixture_result_unselectable():
    config, _ = _fixture()
    config["fixture"]["registered_pairs"] = []
    validation = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    result = evaluate(Candidate(), validation, weights_identity="w")
    assert result["selectable"] is False
    assert result["gates"]["registration_real"]["passed"] is False


def test_skip_token_and_formal_missing_inputs_are_hard_errors():
    config, _ = _fixture()
    config["registered_valid"] = "skip"
    with pytest.raises(ValidationError, match="no longer supported"):
        build_validation(config, data_root=None, mixed_manifest=None, device="cpu")

    with pytest.raises(ValidationError, match="fixture sample"):
        build_validation({"mode": "fixture", "fixture": {"samples": [{}]}},
                         data_root=None, mixed_manifest=None, device="cpu")


def test_id_is_independent_of_unrelated_quota():
    config, _ = _fixture()
    first = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    config2 = copy.deepcopy(config)
    config2["fixture"]["samples"].insert(0, _item("flat_pressure", 100))
    second = build_validation(config2, data_root=None, mixed_manifest=None, device="cpu")
    ids1 = {sample["category"]: sample["sample_id"] for sample in first.samples}
    ids2 = {sample["category"]: sample["sample_id"] for sample in second.samples}
    for category in ids1:
        assert ids1[category] == ids2[category]


def test_registered_ratio_gate_uses_frontend_and_model_pair():
    for ratio, expected in ((1., True), (1.15, False), (.85, True)):
        config, _ = _fixture()
        for frontend, model in config["fixture"]["registered_pairs"]:
            model["candidate"] = model["target"] + .005
            frontend["candidate"] = frontend["target"] + .005 * ratio**.5
        validation = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
        gate = evaluate(Candidate(), validation, weights_identity="w")["gates"]["registration_real"]
        assert gate["passed"] is expected
        assert gate["real"]["passed"]
        assert gate["literal_ratio"] == pytest.approx(ratio, rel=1e-5)
        assert gate["pairs_over_ratio"] == (0 if expected else 2)

    config, _ = _fixture()
    for (frontend, model), ratio in zip(config["fixture"]["registered_pairs"], (1.15, .9)):
        model["candidate"] = model["target"] + .005
        frontend["candidate"] = frontend["target"] + .005 * ratio**.5
    validation = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    gate = evaluate(Candidate(), validation, weights_identity="w")["gates"]["registration_real"]
    assert gate["passed"] and gate["pairs_over_ratio"] == 1
    assert gate["literal_ratio"] == pytest.approx(1.025, rel=1e-5)


@pytest.mark.parametrize("real_mse,model_mse,passes", [
    (8e-7, 4e-8, False), (1.105e-6, 1e-6, True), (1.12e-6, 1e-6, False), (0., 0., True),
])
def test_registration_literal_ratio_and_capped_tolerance(real_mse, model_mse, passes):
    config, _ = _fixture()
    for frontend, model in config["fixture"]["registered_pairs"]:
        frontend["candidate"] = frontend["target"] * (1 + real_mse**.5)
        model["candidate"] = model["target"] * (1 + model_mse**.5)
    validation = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    gate = evaluate(Candidate(), validation, weights_identity="small errors")["gates"]["registration_real"]
    if model_mse:
        assert gate["literal_ratio"] == pytest.approx(real_mse / model_mse, rel=1e-3)
    else:
        assert gate["literal_ratio"] is None
    assert gate["passed"] is passes
    assert gate["pairs_over_ratio"] == (0 if passes else 2)


@pytest.mark.parametrize("category,gate", [("flat_noise", "flat_noise"), ("flat_noise_day", "flat_noise_day"),
                                           ("independent_chroma", "independent_chroma"),
                                           ("occlusion", "occlusion"), ("highlight", "highlight"),
                                           ("boundary", "boundary")])
def test_good_candidate_and_targeted_regression(category, gate):
    config, samples = _fixture()
    affected = next(sample for sample in samples if sample["category"] == category)
    reference = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    assert evaluate(Candidate(), reference, weights_identity="good")["passed"]

    candidate = affected["candidate"]
    if category in ("flat_noise", "flat_noise_day"):
        amp = .03 if category == "flat_noise_day" else .006
        coarse = amp * torch.sin(torch.arange(candidate.shape[-1]) / 14)
        candidate += coarse * torch.tensor([1., -.7, .9])[None, :, None, None]
    elif category == "independent_chroma":
        candidate.fill_(.2)
    elif category == "occlusion":
        candidate += .08 * affected["occlusion_mask"]
    elif category == "highlight":
        candidate[:, 1:2] = torch.where(affected["highlight_mask"], .9, candidate[:, 1:2])
    else:
        candidate[:, :, 8:24, 8:24] = affected["physical"][:, :, 8:24, 8:24] * .97
    changed = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    result = evaluate(Candidate(), changed, weights_identity="bad")
    assert {name for name, item in result["gates"].items() if not item["passed"]} == {gate}


def test_half_chroma_gain_still_satisfies_the_relative_gate():
    config, samples = _fixture()
    chroma = next(sample for sample in samples if sample["category"] == "independent_chroma")
    chroma["candidate"] = torch.lerp(torch.full_like(chroma["target"], .2), chroma["target"], .5)
    validation = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    report = evaluate(Candidate(), validation, weights_identity="half chroma")
    assert report["passed"]
    gain = report["gates"]["independent_chroma"]["gain"]
    assert gain["value"] == pytest.approx(.5) and gain["reference"] == pytest.approx(.08)


def test_boundary_subband_cannot_be_hidden_inside_bright_band():
    item = _item("boundary")
    item["candidate"] = item["target"].clone()
    for section in (item["candidate"][..., 8:10, 8:24], item["candidate"][..., 22:24, 8:24],
                    item["candidate"][..., 10:22, 8:10], item["candidate"][..., 10:22, 22:24]):
        section.mul_(.94)
    validation = build_validation({"mode": "fixture", "fixture": {"samples": [item]}},
                                  data_root=None, mixed_manifest=None, device="cpu")
    gate = evaluate(Candidate(), validation, weights_identity="edge")["gates"]["boundary"]
    assert gate["boundary8_G"]["passed"]
    assert not gate["boundary2_G"]["passed"]
    assert gate["boundary_outer_G_absolute"]["passed"]


def test_deep_dark_flat_levels_and_three_frequency_gains():
    levels = (.0005, .001, .002, .004)
    samples = [_item("deep_dark", index) for index in range(4)]
    for item, level in zip(samples, levels):
        item["flat_level"] = level
        item["candidate"] = item["target"] + .00025
    for index in range(3):
        item = _item("independent_chroma", index)
        item["candidate"] = .2 + .5 * (item["target"] - .2)
        samples.append(item)
    validation = build_validation({"mode": "fixture", "fixture": {"samples": samples}},
                                  data_root=None, mixed_manifest=None, device="cpu")
    result = evaluate(Candidate(), validation, weights_identity="analytic")
    deep = result["metrics"]["deep_dark"]["by_level"]
    assert set(deep) == set(map(str, levels))
    for level in levels:
        assert deep[str(level)]["deep_mse"]["candidate"] == pytest.approx((.00025 / level) ** 2, rel=1e-5)
    by_frequency = result["metrics"]["independent_chroma"]["by_frequency"]
    assert set(by_frequency) == {"low", "mid", "high"}
    for metrics in by_frequency.values():
        assert metrics["gain"]["candidate"] == pytest.approx(.5)
        assert metrics["gain"]["baseline"] == pytest.approx(.08, abs=1e-6)
    assert result["gates"]["independent_chroma"]["passed"]


def test_reference_occlusion_and_observability_follow_shift_and_cfa():
    item = _item("occlusion")
    item["sample_id"] = "translation"
    item["raw"] = item["raw"].expand(1, 2, -1, -1)
    item["flow_true"] = item["flow"].repeat(1, 2, 1, 1, 1)
    item["flow_true"][:, 1, ..., 0] = 8
    item["occlusion_alpha"] = torch.zeros_like(item["raw"])
    item["occlusion_alpha"][:, 1, 6:26, 12:24] = 1
    occlusion, static, edge = _reference_occlusion(item)
    assert occlusion[0, 0, 32, 20]
    assert static[0, 0, 32, 44]
    assert edge[0, 0, 32, 8]

    item["kinds"] = torch.ones_like(item["raw"], dtype=torch.uint8)
    item["flow_true"][:, 1, ..., 0] = 1
    item["kinds"][0, 1, 8, 9] = 0
    observable = _observable_highlight(item)
    assert observable[0, 1, 16, 16]
    assert not observable[:, (0, 2)].any()
    assert not observable[0, :, 16, 18].any()


def test_highlight_white_support_and_count_regression_fail_separately():
    config, samples = _fixture()
    sample = next(item for item in samples if item["category"] == "highlight")
    sample["target"].clamp_max_(.99)
    with pytest.raises(ValidationError, match="gate=highlight/white_ratio"):
        build_validation(config, data_root=None, mixed_manifest=None, device="cpu")

    config, _ = _fixture()
    validation = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    flat = next(row for row in validation.samples if row["category"] == "flat_noise")
    flat["target_valid"][..., 110, 110] = False
    with pytest.raises(ValidationError, match=r"tensor digest changed sample="):
        evaluate(Candidate(), validation, weights_identity="reduced")


def test_fixture_quota_and_registered_dimensions_fail_during_build():
    config, _ = _fixture()
    config["fixture"]["quotas"] = {"occlusion": 2}
    with pytest.raises(ValidationError, match="occlusion has 1, requires 2"):
        build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    config, _ = _fixture()
    config["fixture"]["registered_pairs"][0][0]["target"] = torch.zeros((1, 3, 4, 4))
    with pytest.raises(ValidationError, match="paired sample dimensions differ"):
        build_validation(config, data_root=None, mixed_manifest=None, device="cpu")


def test_gaussian_matches_flat_noise_measurement_on_full_support():
    from measurements.flat_noise import low_pass

    rng = np.random.default_rng(21)
    image = rng.uniform(-.5, .5, (206, 214, 3)).astype(np.float32)
    tensor = torch.from_numpy(image).permute(2, 0, 1)[None]
    for sigma, radius in ((1.5, 6), (6., 24), (24., 96)):
        expected = low_pass(image, sigma)[radius:-radius, radius:-radius]
        measured = _low_pass(tensor, sigma)[0].permute(1, 2, 0).numpy()
        assert np.max(np.abs(expected - measured)) < 1e-6


def test_div2k_valid_receipts_check_actual_file_content(tmp_path):
    import hashlib
    import json
    from PIL import Image

    path = tmp_path / "0801.png"
    Image.new("RGB", (24, 24), (45, 80, 90)).save(path)
    data = path.read_bytes()
    manifest = tmp_path / "div2k.json"
    row = dict(id=801, path=path.name, partition="valid", size=[24, 24],
               bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    config = dict(DEFAULT_VALIDATION_CONFIG, natural_groups=["natural_srgb_day"], div2k_manifest=manifest)

    def sources():
        manifest.write_text(json.dumps(dict(schema="route-b-div2k-sources-v1", entries=[row])))
        return _NaturalSources(config, tmp_path, None)

    assert sources().get("natural_srgb_day", 16, 0)["source_hash"] == row["sha256"]
    with pytest.raises(ValidationError, match="insufficient valid"):
        sources().get("natural_srgb_day", 16, 1)
    path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValidationError, match=r"hash mismatch.*0801.png"):
        sources().get("natural_srgb_day", 16, 0)
    path.unlink()
    with pytest.raises(ValidationError, match=r"missing.*0801.png"):
        sources().get("natural_srgb_day", 16, 0)
    row["partition"] = "train"
    with pytest.raises(ValidationError, match=r"invalid DIV2K partition.*0801.png"):
        sources().get("natural_srgb_day", 16, 0)
    row["partition"] = "valid"
    del row["sha256"]
    with pytest.raises(ValidationError, match=r"source SHA-256: div2k 801"):
        sources().trusted()


def test_fixed_geometry_pipeline_ignores_candidate_offset_head(burst_factory, tiny_config):
    from n7.pipeline import N7Pipeline

    item = _item("natural_srgb_day")
    item.update(burst_factory(batch=1, height=32, width=32))
    item.pop("physical")
    validation = build_validation({"mode": "fixture", "fixture": {"samples": [item]}},
                                  data_root=None, mixed_manifest=None, device="cpu")
    candidate = N7Pipeline(tiny_config)
    before = evaluate(candidate, validation, weights_identity="before")
    with torch.no_grad():
        candidate.frame_check.head.bias[-2:].fill_(.5)
    after = evaluate(candidate, validation, weights_identity="after")
    group = "natural_srgb_day"
    first = before["checkpoint_physical"]["metrics"][group]["mse"]
    second = after["checkpoint_physical"]["metrics"][group]["mse"]
    assert first["baseline"] == second["baseline"]
    assert first["candidate"] != second["candidate"]
    with pytest.raises(ValidationError, match="pipeline context"):
        evaluate(candidate, validation, weights_identity="wrong context", context=0)


def test_formal_calibration_missing_is_hard_error(monkeypatch):
    import n7.validate as validation_module

    monkeypatch.setattr(validation_module, "_CALIBRATION_FILES", ("missing-test-calibration.json",))
    with pytest.raises(ValidationError, match=r"missing-test-calibration.json"):
        build_validation({}, data_root=None, mixed_manifest=None, device="cpu")


@pytest.mark.parametrize("optics_present", ["current", "registered"])
def test_formal_registration_rejects_outdated_calibration(monkeypatch, tmp_path, optics_present):
    import json
    import n7.validate as validation_module
    from n7.registered import publish_set
    from n7.tests.test_registered import _samples

    def normalizers(_):
        return validation_module.LossNormalizers()

    clocked = {key: "a" * 64 for key in ("camera.json", "noise.json", "motion.json", "registration.json")}
    clocked["loss.json"] = "c" * 64
    if optics_present == "current":
        clocked["optics.json"] = "c" * 64
    monkeypatch.setattr(validation_module, "_calibration_hashes", lambda: clocked)
    monkeypatch.setattr(validation_module.LossNormalizers, "from_json", staticmethod(normalizers))
    directory = tmp_path / "registered"
    samples = _samples()
    for sample in samples:
        sample["metadata"]["calibration_hashes"]["camera.json"] = "d" * 64
        if optics_present == "registered":
            sample["metadata"]["calibration_hashes"]["optics.json"] = "c" * 64
    publish_set(directory, samples, partition="valid")
    manifest = tmp_path / "div2k.json"
    row = dict(id=801, path="0801.png", partition="valid", size=[512, 512], bytes=1, sha256="b" * 64)
    manifest.write_text(json.dumps(dict(schema="route-b-div2k-sources-v1", entries=[row])))
    config = dict(natural_groups=["natural_srgb_day"], div2k_manifest=manifest, registered_valid=directory)
    with pytest.raises(ValidationError, match=r"calibration hash mismatch.*sample-frontend: camera\.json, optics\.json"):
        build_validation(config, data_root=tmp_path, mixed_manifest=None, device="cpu")


def test_formal_generated_registration_and_eligible_checkpoint_survive_loss_recalibration(monkeypatch, tmp_path):
    import json
    from dataclasses import replace

    import n7.validate as validation_module
    from n7.registered import GENERATED_VALID_SEEDS, publish_set, sha256
    from n7.simulate import N7Simulator, SimulatorConfig, roi_origin
    from n7.tests.test_registered import _generated

    calibration = tmp_path / "calibration"
    calibration.mkdir()
    monkeypatch.setattr(validation_module, "_CALIBRATION_ROOT", calibration)
    for name in ("camera.json", "noise.json", "motion.json", "registration.json"):
        (calibration / name).write_text(name)
    hashes = {path.name: sha256(path) for path in calibration.iterdir()}
    hashes["frontend_build"] = "f" * 64
    loss_file = calibration / "loss.json"
    normalizers = validation_module.LossNormalizers().to_dict()
    loss_file.write_text(json.dumps(dict(normalizers=normalizers)))

    seed = GENERATED_VALID_SEEDS[0]
    options = SimulatorConfig(native_size=16, context=0, render_margin=2, full_size=(64, 64),
                              scene_family="flat", flat_level=.02, night_probability=0.,
                              registration_provider="ideal")
    options = replace(options, source_origin=roi_origin(seed, options))
    simulation = N7Simulator(options)
    rgb = torch.full((1, 3, options.source_side, options.source_side), .2)
    sample = simulation.sample(rgb, seed=seed, source_linear=True)
    source, receipt, receipt_path = _generated(tmp_path, source_origin=list(options.source_origin), full_size=[64, 64])
    receipt_path.write_text(json.dumps(receipt))
    registered = tmp_path / "registered"
    pair = []
    for side in ("frontend", "model"):
        meta = dict(sample["metadata"], sample_id=side, pair="first", registration=side, light="day", scene_family="flat",
                    motion="zero", native_size=16, source=source, calibration_hashes=hashes,
                    native_black=options.native_black, native_white=options.native_white)
        pair.append(dict(sample, metadata=meta, capture_sha256=receipt["entries"][0]["capture_sha256"]))
    publish_set(registered, pair, partition="valid")

    fixture, synthetic = _fixture()
    predictions = {}
    for index, item in enumerate(synthetic, 1):
        item["raw"].fill_(index)
        predictions[float(index)] = item["candidate"]
    predictions[float(sample["raw"].flatten()[0])] = sample["target"]

    def small_synthetic_set(_, __, device):
        return validation_module._prepare_fixture({"fixture": {"samples": fixture["fixture"]["samples"]}}, device)

    monkeypatch.setattr(validation_module, "_prepare_formal", small_synthetic_set)
    validation_module._context_tools()
    from route_b.data.mixed import NATIVE_SCHEMA, SCHEDULES, canonical_sha256
    from route_b.data.pixelshift import NATIVE_SCHEMA as PIXEL_SCHEMA, source_partitions

    div2k = dict(entries=[])
    members = ["train/train_rggb/pixelshift_1_crop_1.mat", "train/train_rggb/pixelshift_2_crop_1.mat",
               "test/test_rggb_1024/pixelshift_3_crop_1.mat"]
    pixel_sources = source_partitions(members, require_official=False)
    for row in pixel_sources:
        row["sha256"] = "e" * 64
    pixelshift = dict(schema=PIXEL_SCHEMA, source_side=1152, split_seed=840521, sources=pixel_sources)
    (tmp_path / "pixelshift.json").write_text(json.dumps(pixelshift))
    descriptors = dict(div2k=dict(root=".", manifest=div2k, manifest_sha256=canonical_sha256(div2k),
                                  source_encoding="srgb", caches={}, small_source_policy="skip"),
                       pixelshift200=dict(root=".", manifest_path="pixelshift.json",
                                          manifest_sha256=canonical_sha256(pixelshift),
                                          source_encoding="sony-camera-linear-proxy"))
    manifest = tmp_path / "mixed.json"
    manifest.write_text(json.dumps(dict(schema=NATIVE_SCHEMA, schedules=SCHEDULES, source_side=1152, sources=descriptors)))
    config = dict(native_size=16, context=0, render_margin=2, registered_valid=registered, registered_pairs=1)
    arguments = dict(data_root=tmp_path, mixed_manifest=manifest, device="cpu")
    with pytest.raises(ValidationError, match="generated sources require registered_valid_generated"):
        build_validation(config, **arguments)
    config["registered_valid_generated"] = dict(path=receipt_path, sha256=sha256(receipt_path))
    validation = build_validation(config, **arguments)

    class KnownCandidate(torch.nn.Module):
        def forward(self, evidence):
            raw = evidence["raw"]
            output = torch.cat([predictions[float(value)] for value in raw[:, 0, 0, 0]])
            batch, frames, height, width = raw.shape
            return dict(output=output, physical=output,
                        confidence=raw.new_ones(batch, frames, 3, height // 2, width // 2),
                        offset=raw.new_zeros(batch, frames, 2, height // 2, width // 2))

    result = evaluate_checkpoint(KnownCandidate(), validation, weights_identity={"branch": "raw"},
                                 context=0, render_margin=2)
    assert result["eligible"] and result["selectable"] and result["passed"] and not result["ineligible_reasons"]
    assert validation.frontend_build == result["validation_identity"]["frontend_build"] == hashes["frontend_build"]
    assert validation.identity()["config"]["registered_valid_generated"]["sha256"] == sha256(receipt_path)
    normalizers["main"] = 2.
    loss_file.write_text(json.dumps(dict(normalizers=normalizers)))
    rebuilt = build_validation(config, **arguments)
    assert rebuilt.frontend_build == validation.frontend_build
    assert rebuilt.identity()["calibration_hashes"]["loss.json"] != validation.identity()["calibration_hashes"]["loss.json"]
    assert rebuilt.identity()["config"]["registered_index_sha256"] == validation.identity()["config"]["registered_index_sha256"]
    assert rebuilt.identity()["samples"][0]["baseline_metrics"]["loss"]["normalized_main"] == pytest.approx(
        validation.identity()["samples"][0]["baseline_metrics"]["loss"]["normalized_main"] / 2)

    bad_roi = tmp_path / "bad-roi"
    other_origin = tuple(0 if coord else 32 for coord in options.source_origin)
    from n7.registered import RegisteredError
    with pytest.raises(RegisteredError, match="generated source source_origin differs"):
        publish_set(bad_roi, [dict(item, source_origin=other_origin, registration_metadata=dict(
            item["registration_metadata"], source_origin=other_origin)) for item in pair], partition="valid")

    bad_seed = tmp_path / "bad-seed"
    with pytest.raises(RegisteredError, match="generated source seed differs from capture"):
        publish_set(bad_seed, [dict(item, metadata=dict(item["metadata"], seed=torch.tensor([seed + 1])))
                              for item in pair], partition="valid")

    replaced = tmp_path / "different-capture"
    publish_set(replaced, [dict(item, capture_sha256="a" * 64) for item in pair], partition="valid")
    with pytest.raises(ValidationError, match=r"untrusted registered sources:.*capture_sha256"):
        build_validation(dict(config, registered_valid=replaced), **arguments)

    multiple = tmp_path / "multiple-builds"
    other_build = [dict(item, metadata=dict(item["metadata"], pair="second", sample_id="other-" + item["metadata"]["sample_id"],
                                           calibration_hashes=dict(hashes, frontend_build="0" * 64))) for item in pair]
    publish_set(multiple, pair + other_build, partition="valid")
    with pytest.raises(ValidationError, match="unique frontend_build"):
        build_validation(dict(config, registered_valid=multiple), **arguments)


def test_oracle_and_identity_have_known_strict_and_nonstrict_outcomes():
    config, samples = _fixture()
    for item in [*samples, *(side for pair in config["fixture"]["registered_pairs"] for side in pair)]:
        item["candidate"] = item["target"]
    validation = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    oracle = evaluate(Candidate(), validation, weights_identity="oracle")
    assert oracle["score"] == 0
    assert oracle["passed"]

    for item in [*samples, *(side for pair in config["fixture"]["registered_pairs"] for side in pair)]:
        item["candidate"] = item["physical"]
    validation = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    equal = evaluate(Candidate(), validation, weights_identity="identity")
    assert not equal["passed"]
    assert equal["score"] > oracle["score"]
    assert {name for name, gate in equal["gates"].items() if not gate["passed"]} == {
        "flat_noise", "flat_noise_day", "deep_dark", "tilted_blinds_lca", "registration_real", "natural_validation"}


def test_pressure_flat_reports_failure_without_changing_selection_gates():
    config, _ = _fixture()
    pressure = _item("flat_pressure")
    pressure["candidate"] = pressure["target"] * 1.5
    config["fixture"]["samples"].append(pressure)
    validation = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    result = evaluate(Candidate(), validation, weights_identity="pressure")
    report = result["metrics"]["flat_pressure"]["flat_mse"]
    assert report["candidate"] == pytest.approx(.25)
    assert report["candidate"] > report["baseline"]
    assert result["passed"]


def test_small_ideal_noiseless_chroma_health_has_three_bins():
    from n7.validate import chroma_health

    result = chroma_health(dict(native_size=16, context=0, render_margin=2,
                                independent_chroma_samples=3, native_512={}), device="cpu")
    assert set(result) == {"low", "mid", "high"}
    assert result["low"]["by_sample"][0]["frequency_cycles_native"] < .15
    assert result["high"]["by_sample"][0]["frequency_cycles_native"] >= .35
    assert all(np.isfinite(item["gain"]) for item in result.values())


def test_weight_identity_and_each_eligibility_requirement():
    digest = weights_sha256({"weight": torch.tensor([.5])})
    valid = [True, True, .01, {"branch": "ema"}, digest]
    assert not _eligibility(*valid)
    for index, invalid, reason in (
        (0, False, "validation_not_selectable"), (1, False, "gates_failed"),
        (2, float("inf"), "score_not_finite"), (3, {}, "weights_identity_incomplete"),
        (4, None, "weights_identity_incomplete"),
    ):
        inputs = valid.copy()
        inputs[index] = invalid
        assert _eligibility(*inputs) == [reason]
    config, _ = _fixture()
    validation = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    for identity in (None, {}, {"branch": "model"}, "ema"):
        with pytest.raises(ValidationError, match="weights_identity"):
            evaluate_checkpoint(Candidate(), validation, weights_identity=identity)
    result = evaluate_checkpoint(Candidate(), validation, weights_identity={"branch": "raw", "sha256": "caller"})
    assert result["evaluated_weights_sha256"] == weights_sha256({})
    assert result["weights_identity"]["sha256"] == "caller"


def test_hash_uses_order_shape_dtype_and_bits():
    weight, buffer = torch.tensor([1., 2.]), torch.tensor([-0., .5])
    original = weights_sha256({"weight": weight, "buffer": buffer})
    assert original == weights_sha256({"buffer": buffer.clone(), "weight": weight.clone()})
    for change in (buffer[None], buffer.double(), torch.tensor([0., .5])):
        assert original != weights_sha256({"weight": weight, "buffer": change})
    assert original != weights_sha256({"weight": weight, "other": buffer})
    values = dict(stride=torch.tensor([1., 2.])[::2], conjugate=torch.tensor([2+3j]).conj(),
                  negative=torch._neg_view(torch.tensor([2.])))
    expected = dict(stride=torch.tensor([1.]), conjugate=torch.tensor([2-3j]), negative=torch.tensor([-2.]))
    assert weights_sha256(values) == weights_sha256(expected)


def test_mutated_state_dict_is_rejected_and_restored():
    class Mutating(Candidate):
        def __init__(self):
            super().__init__()
            self.register_buffer("running", torch.zeros(()))
            self.register_buffer("scratch", torch.ones(()), persistent=False)
            self.weight = torch.nn.Parameter(torch.zeros(()))

        def forward(self, inputs):
            self.scratch.add_(1)
            self.running = torch.ones(())
            self.weight = None
            return super().forward(inputs)

    config, _ = _fixture()
    validation = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    model = Mutating()
    original = model.running
    before = weights_sha256(model.state_dict())
    with pytest.raises(ValidationError, match="changed model weights"):
        evaluate(model, validation, weights_identity="mutated")
    assert weights_sha256(model.state_dict()) == before
    assert model.running is original
    assert model.scratch.item() == 1.


def test_same_count_mask_replacement_fails_at_evaluation_boundary():
    config, samples = _fixture()
    samples[-1]["target_valid"][..., :5, :] = False
    validation = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    sample = next(row for row in validation.samples if row["category"] == samples[-1]["category"])
    sample["target_valid"] = sample["target_valid"].flip(-2)
    with pytest.raises(ValidationError, match=f"tensor digest changed sample={sample['sample_id']}"):
        evaluate(Candidate(), validation, weights_identity="mask")


def test_boundary_absolute_limit_applies_only_to_outer_band():
    config, samples = _fixture()
    boundary = next(row for row in samples if row["category"] == "boundary")
    target = boundary["target"]
    reference = boundary["physical"]
    for section in (reference[..., 8:10, 8:24], reference[..., 22:24, 8:24],
                    reference[..., 10:22, 8:10], reference[..., 10:22, 22:24]):
        section.fill_(.8 * .65)
    boundary["candidate"] = torch.lerp(target, reference, .2)
    good = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    report = evaluate(Candidate(), good, weights_identity="good")
    assert report["passed"]
    assert report["gates"]["boundary"]["boundary2_G"]["value"] == pytest.approx(-.056 / .798)
    boundary["candidate"][..., 10:22, 10:22] = .8 * .94
    bad = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    report = evaluate(Candidate(), bad, weights_identity="dark outer")
    assert not report["gates"]["boundary"]["boundary_outer_G_absolute"]["passed"]
    assert report["gates"]["boundary"]["boundary2_G"]["passed"]


@pytest.mark.parametrize("alteration,expected", [
    ("baseline", set()), ("convex", set()), ("bright", {"boundary2_G_overshoot"}),
    ("outer_bright", {"boundary_outer_G_overshoot"}), ("halo", {"dark_boundary8_G_upper"}),
    ("dark", {"dark_boundary8_B_lower"}), ("blue_halo", {"dark_boundary8_B_upper"}),
    ("small_blue_halo", set()), ("local_blue_halo", {"dark_boundary_mse_B"}),
    ("dark_ringing", {"dark_boundary_mse_B"}), ("outer_ringing", {"bright_boundary_mse_B"}),
    ("ninth_green", {"bright_boundary_mse_G"}), ("inner_red", {"boundary2_R_overshoot", "bright_boundary_mse_R"}),
])
def test_boundary_guards_both_sides_and_report_color_deviations(alteration, expected):
    item = _item("boundary")
    target, physical = item["target"], item["physical"]
    axis = torch.arange(SIDE)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    depth = torch.stack((y - 16, 47 - y, x - 16, 47 - x)).amin(0)
    outside = torch.maximum(torch.maximum(16 - y, y - 47), torch.maximum(16 - x, x - 47))
    bright, inner = depth >= 0, (depth >= 0) & (depth < 2)
    outer, dark_sites = (depth >= 2) & (depth < 8), (outside >= 1) & (outside <= 8)
    item["highlight_mask"][0, 0] = bright
    target.fill_(.002)
    target[..., bright] = .8
    physical.copy_(target)
    physical[..., bright] *= .96
    physical[:, 1:2] += .03 * dark_sites
    physical[:, 2:3] += .012 * dark_sites
    candidate = (physical.clone() if alteration == "baseline" else torch.lerp(target, physical, .2))
    if alteration == "bright":
        candidate[..., inner] = 1.
    elif alteration == "outer_bright":
        candidate[..., outer] = 1.
    elif alteration == "halo":
        candidate[:, 1:2] += .05 * dark_sites
    elif alteration == "dark":
        candidate[:, 2:3] -= .05 * dark_sites
    elif alteration in ("blue_halo", "small_blue_halo"):
        candidate[:, 2:3] = target[:, 2:3] + (.05 if alteration == "blue_halo" else .01) * dark_sites
    elif alteration == "local_blue_halo":
        candidate[:, 2:3] += .05 * (dark_sites & (x < 16) & (y < 32))
    elif alteration in ("dark_ringing", "outer_ringing"):
        mask = dark_sites if alteration == "dark_ringing" else outer
        candidate[:, 2:3] += .05 * (1 - 2 * ((x + y) % 2)) * mask
    elif alteration == "ninth_green":
        candidate[:, 1, depth == 8] = 1.
    elif alteration == "inner_red":
        candidate[:, 0, inner] = 1.
    item["candidate"] = candidate
    validation = build_validation({"mode": "fixture", "fixture": {"samples": [item]}},
                                  data_root=None, mixed_manifest=None, device="cpu")
    gate = evaluate(Candidate(), validation, weights_identity=alteration)["gates"]["boundary"]
    failed = {name for name, row in gate.items() if isinstance(row, dict) and not row["passed"]}
    assert expected <= failed
    if not expected:
        assert not failed
    assert gate["passed"] is (not expected)
    assert gate["dark_boundary8_G_upper"]["limit"] == pytest.approx(.03 / (.8 - .002) + .01)
    assert gate["dark_boundary8_B_lower"]["limit"] == pytest.approx(-.02)


@pytest.mark.parametrize("amplitude,local,passed", [(.04, False, False), (.01, False, False), (.04, True, False)])
def test_natural_chroma_checkerboard_coverage(amplitude, local, passed):
    config, samples = _fixture()
    axis = torch.arange(SIDE)
    pattern = 1 - 2 * ((axis[:, None] + axis[None, :]) % 2)
    if local:
        pattern = pattern * ((axis[:, None] < 16) & (axis[None, :] < 16))
    chroma = torch.tensor([1., -(.2126 - .0722) / .7152, -1.]).view(1, 3, 1, 1)
    for sample in samples:
        if sample["category"].startswith("natural_"):
            sample["candidate"] = sample["target"] + amplitude * chroma * pattern
    validation = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    result = evaluate(Candidate(), validation, weights_identity="natural chroma")
    assert result["passed"] is passed
    assert result["gates"]["natural_validation"]["passed"] is passed
    for group in result["gates"]["natural_validation"]["groups"].values():
        assert not group["hf_chroma_error"]["passed"]


def test_checkerboard_fails_composite_score_and_single_scale_for_all_natural_groups():
    config, samples = _fixture()
    good = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    good_report = evaluate(Candidate(), good, weights_identity="convex")
    assert good_report["passed"]
    for row in samples:
        if row["category"].startswith("natural_"):
            y, x = torch.meshgrid(torch.arange(SIDE), torch.arange(SIDE), indexing="ij")
            row["candidate"] = row["target"] + .04 * (1 - 2 * ((x + y) % 2))
    bad = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    report = evaluate(Candidate(), bad, weights_identity="checkerboard")
    assert {key for key, gate in report["gates"].items() if not gate["passed"]} == {"natural_validation"}
    assert report["score"] > good_report["score"]
    for group in report["gates"]["natural_validation"]["groups"].values():
        assert not group["main_passed"] and not group["single_scale"]["passed"] and not group["passed"]
        assert group["single_scale"]["value"] == pytest.approx(16 * group["single_scale"]["reference"], rel=1e-5)


def test_checkpoint_selection_score_uses_composite_image_reconstruction_loss():
    config, _ = _fixture()
    validation = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    report = evaluate(Candidate(), validation, weights_identity="composite")
    for group_name in ("natural_linear_day", "natural_linear_night", "natural_srgb_day", "natural_srgb_night"):
        record = next(iter(report["metrics"][group_name]["by_sample"].values()))
        loss = record["loss"]
        expected = (loss["weighted_main"] + loss["weighted_chroma"]
                    + loss["weighted_display"] + loss["weighted_pixel_snr"]
                    + loss["weighted_chroma_gradient"] + loss["weighted_luma_gradient"]
                    + loss["weighted_envelope"])
        assert record["score"] == pytest.approx(expected, rel=1e-6)
        assert report["score_groups"][group_name]["score"] == pytest.approx(expected, rel=1e-6)


def test_natural_hf_coupling_false_color_and_edge_sharpness_gates():
    axis = torch.arange(SIDE, dtype=torch.float32)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    step = torch.where(xx >= SIDE // 2, .45, .15)
    stripe = .08 * torch.sin(xx * (2 * torch.pi / 6.))
    neutral = (step + stripe)[None, None].expand(1, 3, SIDE, SIDE).clone()
    checker = (1 - 2 * ((xx.long() + yy.long()) % 2)).float()
    chroma_vec = torch.tensor([1., -1., .8]).view(1, 3, 1, 1)

    def make_natural(target_tensor, physical_tensor, candidate_tensor):
        item = _item("natural_linear_day")
        item["target"] = target_tensor
        item["physical"] = physical_tensor
        item["candidate"] = candidate_tensor
        item["sigma_alpha"] = torch.full((1, 3), 5e-4)
        item["sigma_beta"] = torch.full((1, 3), 1e-6)
        return item

    blurred_phys = torch.nn.functional.avg_pool2d(neutral, 3, stride=1, padding=1, count_include_pad=False)
    physical = blurred_phys + .015 * chroma_vec * checker

    good = make_natural(neutral, physical, torch.lerp(neutral, physical, .2))
    val = build_validation({"mode": "fixture", "fixture": {"samples": [good]}},
                           data_root=None, mixed_manifest=None, device="cpu")
    res = evaluate(Candidate(), val, weights_identity="good edge")["gates"]["natural_validation"]["groups"]["natural_linear_day"]
    assert res["passed"]
    assert res["hf_chroma_error"]["passed"]
    assert res["hf_rgb_corr"]["applicable"] and res["hf_rgb_corr"]["passed"]
    assert res["edge_sharpness"]["applicable"] and res["edge_sharpness"]["passed"]

    false_color = make_natural(neutral, physical, neutral + .06 * chroma_vec * checker)
    val_fc = build_validation({"mode": "fixture", "fixture": {"samples": [false_color]}},
                              data_root=None, mixed_manifest=None, device="cpu")
    res_fc = evaluate(Candidate(), val_fc, weights_identity="false color")["gates"]["natural_validation"]["groups"]["natural_linear_day"]
    assert not res_fc["passed"]
    assert not res_fc["hf_chroma_error"]["passed"]
    assert not res_fc["hf_rgb_corr"]["passed"]

    over_blur = make_natural(neutral, physical, torch.nn.functional.avg_pool2d(neutral, 7, stride=1, padding=3, count_include_pad=False))
    val_bl = build_validation({"mode": "fixture", "fixture": {"samples": [over_blur]}},
                              data_root=None, mixed_manifest=None, device="cpu")
    res_bl = evaluate(Candidate(), val_bl, weights_identity="blur")["gates"]["natural_validation"]["groups"]["natural_linear_day"]
    assert not res_bl["passed"]
    assert not res_bl["edge_sharpness"]["passed"]

    # Flat and completely black crops must remain finite (zero-NaN) and mark correlation/sharpness inapplicable.
    for level in (0., .002):
        flat_target = torch.full((1, 3, SIDE, SIDE), level)
        flat_phys = flat_target + .005 * chroma_vec * checker
        flat_item = make_natural(flat_target, flat_phys, torch.lerp(flat_target, flat_phys, .2))
        val_flat = build_validation({"mode": "fixture", "fixture": {"samples": [flat_item]}},
                                    data_root=None, mixed_manifest=None, device="cpu")
        res_flat = evaluate(Candidate(), val_flat, weights_identity=f"flat-{level}")["gates"]["natural_validation"]["groups"]["natural_linear_day"]
        assert res_flat["passed"]
        assert not res_flat["hf_rgb_corr"]["applicable"]
        assert not res_flat["edge_sharpness"]["applicable"]


def test_configured_single_scale_ratio_can_reject_a_smaller_error():
    config, _ = _fixture()
    validation = build_validation(dict(config, natural_single_scale_ratio=.02),
                                  data_root=None, mixed_manifest=None, device="cpu")
    result = evaluate(Candidate(), validation, weights_identity="tight ratio")
    gate = result["gates"]["natural_validation"]["groups"]["natural_linear_day"]
    single = gate["single_scale"]
    assert gate["main_passed"] and not gate["passed"]
    assert single["value"] == pytest.approx(.04 * single["reference"], rel=1e-5)
    assert single["limit"] == pytest.approx(.02 * single["reference"])


def test_registration_provider_stage_seeds_stay_in_validation_half():
    from n7.simulate import N7Simulator, REGISTRATION_STAGE, SimulatorConfig, stage_seed

    options = SimulatorConfig(native_size=16, context=0, render_margin=2, scene_family="flat")
    simulator = N7Simulator(options)
    addresses = [VALIDATION_ADDRESS_BIT, VALIDATION_ADDRESS_BIT + 30_000_000, 2**63 - 2, 2**63 - 1]
    source = torch.full((len(addresses), 3, options.source_side, options.source_side), .2)
    observed = []

    def provider(capture, *, seed, **_):
        observed.extend(seed.tolist())
        return dict(flow=capture["flow_true"], reliability=torch.ones(
            len(addresses), 7, options.observed_size // 2, options.observed_size // 2))

    simulator.sample(source, seed=addresses, source_linear=True, provider=provider)
    assert observed == [stage_seed(address, REGISTRATION_STAGE) for address in addresses]
    assert all(is_validation_address(value) for value in observed)


@pytest.mark.parametrize("groups", [("natural_linear_night",), ("natural_srgb_night",), "all"])
def test_black_natural_outputs_fail_group_and_size_gates(groups):
    config, samples = _fixture()
    for row in samples:
        if row["category"].startswith("natural_") and (groups == "all" or row["category"] in groups):
            row["candidate"].zero_()
    validation = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    report = evaluate(Candidate(), validation, weights_identity="black")
    gate = report["gates"]["natural_validation"]
    assert not gate["passed"]
    assert gate["groups"]["native_512"]["passed"] == (groups == ("natural_linear_night",))
    assert {name for name, row in report["gates"].items() if not row["passed"]} == {"natural_validation"}


def test_natural_blur_with_colour_bias_fails_only_natural_gate():
    config, samples = _fixture()
    for row in samples:
        if row["category"].startswith("natural_"):
            blurred = torch.nn.functional.avg_pool2d(row["target"], 9, stride=1, padding=4,
                                                     count_include_pad=False)
            row["candidate"] = blurred + torch.tensor([.06, 0., -.06]).reshape(1, 3, 1, 1)
    validation = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    result = evaluate(Candidate(), validation, weights_identity="blur and colour bias")
    failing = {name for name, gate in result["gates"].items() if not gate["passed"]}
    assert failing == {"natural_validation"}
    assert all(not group["passed"] for group in result["gates"]["natural_validation"]["groups"].values())


def test_highlight_ignores_an_unobserved_blue_with_nondiagonal_camera_matrix():
    config, samples = _fixture()
    highlight = next(row for row in samples if row["category"] == "highlight")
    highlight["camera_to_linear"][0, 0, 2] = .9
    highlight["observable_highlight"][0, 2, 12, 12] = False
    clean = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    before = evaluate(Candidate(), clean, weights_identity="before")
    highlight["candidate"][0, 2, 12, 12] += 9
    changed = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    after = evaluate(Candidate(), changed, weights_identity="after")
    assert before["gates"]["highlight"] == after["gates"]["highlight"]
    coverage = after["metrics"]["highlight"]["observable_coverage"]
    assert coverage == pytest.approx({"R-G": 1., "B-G": 255 / 256})


def test_fixed_fp32_baseline_and_validation_addresses():
    config, _ = _fixture()
    plain = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mixed = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    assert mixed.identity() == plain.identity()
    assert all(is_validation_address(row["sample_id"]) for row in mixed.samples)
    assert is_validation_address(VALIDATION_ADDRESS_BIT)
    assert not is_validation_address(VALIDATION_ADDRESS_BIT - 1)
    assert not is_validation_address(2**63)
    config["fixture"]["samples"][0]["sample_id"] = "1"
    with pytest.raises(ValidationError, match="non-validation sample addresses"):
        build_validation(config, data_root=None, mixed_manifest=None, device="cpu")


def test_simulated_source_roi_is_derived_from_its_validation_address():
    from n7.simulate import N7Simulator, SimulatorConfig, roi_origin

    options = SimulatorConfig(native_size=16, context=0, render_margin=2, registration_provider="ideal",
                              scene_family="natural", night_probability=0.)
    source = dict(simulator=N7Simulator(options), category="natural_srgb_day", light="day",
                  rgb=torch.full((3, options.source_side, options.source_side), .2))
    config = {"mode": "fixture", "fixture": {"sources": [source, source]}}
    validation = build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
    first, second = validation.identity()["samples"]
    assert first["sample_id"] != second["sample_id"]
    for row in (first, second):
        assert row["source_origin"] == roi_origin(int(row["sample_id"]), options)
    assert first["source_origin"] != second["source_origin"]
    assert validation.identity() == build_validation(config, data_root=None, mixed_manifest=None,
                                                      device="cpu").identity()


@pytest.mark.parametrize("broken", [False, True])
def test_build_restores_numeric_environment_and_uses_geometry(monkeypatch, burst_factory, tiny_config, broken):
    import n7.validate as validation_module
    from n7.pipeline import N7Pipeline

    item = _item("natural_srgb_day")
    item.update(burst_factory(batch=1, height=32, width=32))
    item.pop("physical")
    config = {"mode": "fixture", "fixture": {"samples": [item]}}
    model = N7Pipeline(tiny_config, frame_check=False).train()
    model.frame_check.eval()
    original = weights_sha256(model.state_dict())
    forward = model.forward

    def forward_probe(evidence):
        assert not torch.is_grad_enabled() and not torch.is_autocast_enabled("cpu")
        assert torch.get_default_dtype() == torch.float32
        output = forward(evidence)
        physical, _ = validation_module._geometry(evidence, evidence["flow"])
        torch.testing.assert_close(output["physical"], physical, rtol=0, atol=0)
        _change_process_state()
        model.prior.head.weight.add_(1.)
        if broken:
            raise RuntimeError("baseline failed")
        return output

    monkeypatch.setattr(model, "forward", forward_probe)
    monkeypatch.setattr(validation_module, "_base_model", lambda *_: model)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        state = _process_state()
        if broken:
            with pytest.raises(RuntimeError, match="baseline failed"):
                build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
        else:
            build_validation(config, data_root=None, mixed_manifest=None, device="cpu")
        assert _process_state() == state
    assert model.training and not model.frame_check.training
    assert weights_sha256(model.state_dict()) == original


@pytest.mark.parametrize("update", [{"registration_ratio": float("inf")}, {"registration_ratio": 2.1},
                                    {"registration_epsilon": -1}, {"registration_epsilon": 1.01e-6},
                                    {"boundary_limit": float("nan")}, {"boundary_overshoot_limit": -0.01},
                                    {"boundary_dark_limit": 1.1}, {"natural_single_scale_ratio": 0},
                                    {"natural_single_scale_ratio": 1.01},
                                    {"boundary_absolute_limits": {"boundary_outer": float("-inf")}},
                                    {"registered_pairs": 0}, {"flat_per_level": 1.25},
                                    {"flat_day_per_level": 0}, {"flat_day_levels": ()},
                                    {"native_512": {"boundary": [-1]}}, {"loss_weights": {"main": float("inf")}},
                                    {"loss_weights": {"pixel_snr": -1.}},
                                    {"edge_grad_norm_ratio_limit": 0.9}, {"day_step_overshoot_limit": 0.0},
                                    {"day_step_min_sigma": -1.0}, {"fft_prominence_limit": 0.5},
                                    {"fft_carrier_limit": 0.0}, {"deep_dark_chroma_bias_limit": 0.0}])
def test_invalid_config_values_fail_before_eval(update):
    config, _ = _fixture()
    with pytest.raises(ValidationError, match="invalid validation"):
        build_validation(dict(config, **update), data_root=None, mixed_manifest=None, device="cpu")


def test_scnet_registered_validation_smoke():
    import os
    from pathlib import Path

    if not os.environ.get("N7_SCNET_VALIDATION"):
        pytest.skip("requires the production registered validation artifacts and a DCU")
    from n7.pipeline import N7Pipeline

    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    device = torch.device("cuda:0")
    data = Path(os.environ["N7_DATA_ROOT"])
    validation = build_validation(
        dict(registered_valid=os.environ["N7_REGISTERED_VALID"], registered_valid_generated=dict(
            path=os.environ["N7_GENERATED_RECEIPT"], sha256=os.environ["N7_GENERATED_SHA256"])),
        data_root=data, mixed_manifest=data / "mixed-manifest-v2.json", device=device)
    assert len(validation) == 137 and validation.selectable and validation.frontend_build
    model = N7Pipeline("S", frame_check=False, offset=False)
    expected = weights_sha256(model.state_dict())
    model.to(device)
    result = evaluate_checkpoint(model, validation, weights_identity={"branch": "raw"},
                                 context=16, render_margin=16)
    assert result["evaluated_weights_sha256"] == expected
    assert not result["eligible"]
    print(f"validation samples={len(validation)} seconds={result['timing_seconds']:.3f} "
          f"identity_seconds={result['integrity_seconds']:.3f} frontend_build={validation.frontend_build}")


def test_natural_hf_chroma_and_corr_include_rb_purple_yellow_channel():
    axis = torch.arange(SIDE, dtype=torch.float32)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    neutral = (.30 + .12 * torch.sin(xx * (2 * math.pi / 6.)))[None, None].expand(1, 3, SIDE, SIDE).clone()
    # Pure R-B (R=+d, G=0, B=-d) error maximizes Purple-Yellow dispersion.
    py_wave = .05 * torch.sin(xx * (2 * math.pi / 4.) + .7)
    py_vec = torch.tensor([1., 0., -1.]).view(1, 3, 1, 1)
    item = _item("natural_linear_day")
    item["target"] = neutral
    item["physical"] = neutral + .4 * py_wave * py_vec
    item["candidate"] = neutral + 1.2 * py_wave * py_vec
    val = build_validation({"mode": "fixture", "fixture": {"samples": [item]}},
                           data_root=None, mixed_manifest=None, device="cpu")
    report = evaluate(Candidate(), val, weights_identity="py_bad")
    group = report["gates"]["natural_validation"]["groups"]["natural_linear_day"]
    assert not group["hf_chroma_error"]["passed"]
    assert group["hf_chroma_error"]["value"] > 2. * group["hf_chroma_error"]["reference"]


def test_tilted_blinds_lca_gate_catches_dispersion_blue_collapse_jaggies_and_blur():
    base_item = _item("tilted_blinds_lca")
    target, physical = base_item["target"], base_item["physical"]
    angle_deg = base_item["blinds_angle_deg"]
    theta = math.radians(angle_deg)
    axis = torch.arange(SIDE, dtype=torch.float32)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    coord = (-math.sin(theta) * xx + math.cos(theta) * yy) / 6.0
    wave = torch.tanh(2.5 * torch.sin(2.0 * math.pi * coord))
    jaggy = .05 * torch.sin(2.0 * math.pi * (math.cos(theta) * xx + math.sin(theta) * yy) / 2.0)

    def run_case(candidate_tensor):
        sample = copy.deepcopy(base_item)
        sample["candidate"] = candidate_tensor
        val = build_validation({"mode": "fixture", "fixture": {"samples": [sample]}},
                               data_root=None, mixed_manifest=None, device="cpu")
        return evaluate(Candidate(), val, weights_identity="blinds")["gates"]["tilted_blinds_lca"]

    good = run_case(torch.lerp(target, physical, .2))
    assert good["passed"]
    assert good["chroma_error"]["passed"] and good["jaggy_error"]["passed"]
    assert good["sharpness"]["passed"] and good["bg_ratio_error"]["passed"]

    # 1. Blue MTF collapse (B attenuated severely -> R-B dispersion + B/G ratio failure).
    collapsed = target.clone()
    collapsed[:, 2] = .26 + .02 * wave
    g_blue = run_case(collapsed)
    assert not g_blue["passed"] and not g_blue["bg_ratio_error"]["passed"] and not g_blue["chroma_error"]["passed"]

    # 2. Pure along-slat staircase jaggies.
    jagged = target + jaggy[None, None]
    g_jag = run_case(jagged)
    assert not g_jag["passed"] and not g_jag["jaggy_error"]["passed"]

    # 3. Over-smoothed slats (sharpness degraded below baseline).
    blurred = .26 + .05 * wave[None, None].expand_as(target)
    g_blur = run_case(blurred)
    assert not g_blur["passed"] and not g_blur["sharpness"]["passed"]

    # 4. Flat crop produces finite zero-NaN metrics cleanly.
    flat_item = copy.deepcopy(base_item)
    flat_item["target"] = torch.full_like(target, .25)
    flat_item["physical"] = torch.full_like(target, .25)
    flat_item["candidate"] = torch.full_like(target, .25)
    val_flat = build_validation({"mode": "fixture", "fixture": {"samples": [flat_item]}},
                                data_root=None, mixed_manifest=None, device="cpu")
    g_flat = evaluate(Candidate(), val_flat, weights_identity="flat")["gates"]["tilted_blinds_lca"]
    assert g_flat["passed"] and not g_flat["sharpness"]["applicable"] and not g_flat["bg_ratio_error"]["applicable"]


def test_sharpness_grad_norm_ratio_blocks_overshoot_exploit():
    # Natural group: unsharp-mask overshoot inflates inner product > 1.0, must fail grad_norm_ratio <= 1.06.
    axis = torch.arange(SIDE, dtype=torch.float32)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    step = torch.where(xx >= SIDE // 2, .45, .15)
    stripe = .08 * torch.sin(xx * (2 * math.pi / 6.))
    neutral = (step + stripe)[None, None].expand(1, 3, SIDE, SIDE).clone()
    blur = torch.nn.functional.avg_pool2d(neutral, 3, stride=1, padding=1, count_include_pad=False)
    overshoot = neutral + .35 * (neutral - blur)

    item = _item("natural_linear_day")
    item["target"] = neutral
    item["physical"] = blur
    item["candidate"] = overshoot
    item["sigma_alpha"] = torch.full((1, 3), 5e-4)
    item["sigma_beta"] = torch.full((1, 3), 1e-6)
    val = build_validation({"mode": "fixture", "fixture": {"samples": [item]}},
                           data_root=None, mixed_manifest=None, device="cpu")
    group = evaluate(Candidate(), val, weights_identity="nat-overshoot")["gates"]["natural_validation"]["groups"]["natural_linear_day"]
    assert group["edge_sharpness"]["value"] > 1.06
    assert group["edge_grad_norm_ratio"]["value"] > 1.06
    assert not group["edge_grad_norm_ratio"]["passed"]
    assert not group["edge_sharpness"]["passed"]
    assert not group["passed"]

    # Tilted blinds: amplifying the grating amplitude by 1.25x exploits inner product, must fail grad_norm_ratio <= 1.06.
    blinds = _item("tilted_blinds_lca")
    blinds["candidate"] = .26 + 1.25 * (blinds["target"] - .26)
    val_b = build_validation({"mode": "fixture", "fixture": {"samples": [blinds]}},
                             data_root=None, mixed_manifest=None, device="cpu")
    g_b = evaluate(Candidate(), val_b, weights_identity="blinds-overshoot")["gates"]["tilted_blinds_lca"]
    assert g_b["sharpness"]["value"] > 1.15
    assert g_b["grad_norm_ratio"]["value"] > 1.06
    assert not g_b["grad_norm_ratio"]["passed"]
    assert not g_b["sharpness"]["passed"]
    assert not g_b["passed"]


def test_day_step_overshoot_gate_rejects_overshoot_undershoot_and_negative_floor():
    from n7.simulate import N7Simulator, SimulatorConfig
    from n7.validate import _day_step_source

    base = _item("day_step_overshoot")
    target = base["target"]
    step = float(target.max() - target.min())
    bright = target[:, :1] >= .25
    dark = ~bright
    # 1-site shells adjacent to the step edge.
    bright_ring = bright & (torch.nn.functional.max_pool2d(dark.float(), 3, stride=1, padding=1) > 0)
    dark_ring = dark & (torch.nn.functional.max_pool2d(bright.float(), 3, stride=1, padding=1) > 0)

    def run_case(cand):
        sample = copy.deepcopy(base)
        sample["candidate"] = cand
        val = build_validation({"mode": "fixture", "fixture": {"samples": [sample]}},
                               data_root=None, mixed_manifest=None, device="cpu")
        return evaluate(Candidate(), val, weights_identity="step")["gates"]["day_step_overshoot"]

    # 1. Clean inward blend passes all 3 checks.
    clean = run_case(torch.lerp(target, base["physical"], .3))
    assert clean["passed"]
    assert clean["bright_overshoot"]["value"] <= .035 and clean["dark_undershoot"]["value"] <= .035
    assert clean["camera_min_sigma"]["value"] >= -4.0

    # 2. +5% bright overshoot fails bright_overshoot only.
    over_b = target.clone()
    over_b = torch.where(bright_ring.expand_as(target), target + .05 * step, over_b)
    g_over = run_case(over_b)
    assert not g_over["passed"] and not g_over["bright_overshoot"]["passed"]
    assert g_over["dark_undershoot"]["passed"] and g_over["camera_min_sigma"]["passed"]

    # 3. -5% dark undershoot fails dark_undershoot only.
    under_d = target.clone()
    under_d = torch.where(dark_ring.expand_as(target), target - .05 * step, under_d)
    g_under = run_case(under_d)
    assert not g_under["passed"] and not g_under["dark_undershoot"]["passed"]
    assert g_under["bright_overshoot"]["passed"] and g_under["camera_min_sigma"]["passed"]

    # 4. Single-channel blue LoCA +6% bright overshoot fails bright_overshoot.
    blue_over = target.clone()
    blue_over[:, 2:3] = torch.where(bright_ring, target[:, 2:3] + .06 * step, blue_over[:, 2:3])
    g_blue = run_case(blue_over)
    assert not g_blue["passed"] and not g_blue["bright_overshoot"]["passed"]

    # 5. Negative camera spike < -4 * sigma fails camera_min_sigma even when step undershoot is tiny (< 3.5%).
    sigma_dark = math.sqrt(5e-4 * .05 + 1e-6)
    neg_spike = target.clone()
    neg_spike[0, 0, 2, 2] = -5.5 * sigma_dark
    g_neg = run_case(neg_spike)
    assert not g_neg["passed"] and not g_neg["camera_min_sigma"]["passed"]
    assert g_neg["bright_overshoot"]["passed"] and g_neg["dark_undershoot"]["passed"]

    # 6. Formal _day_step_source through N7Simulator stays strictly unclipped (< white).
    cfg = SimulatorConfig(native_size=64, context=0, render_margin=2, scene_family="natural",
                          night_probability=0., exposure_ev=0., registration_provider="subpixel_clean")
    sim = N7Simulator(cfg)
    src = _day_step_source(cfg.source_side, 0)
    batch = sim.sample(src["rgb"][None], seed=[42], source_linear=True)
    assert bool((batch["target"] < batch["white"][..., None, None] - 1e-3).all())


def test_fft_narrowband_gate_detects_cell_and_nyquist_peaks_in_flat_and_blinds():
    # 1. White broadband noise below flat bands passes FFT prominence and carrier.
    item = _item("flat_noise_day")
    side = item["target"].shape[-1]
    yy, xx = torch.meshgrid(torch.arange(side, dtype=torch.float32), torch.arange(side, dtype=torch.float32), indexing="ij")
    rng = torch.Generator().manual_seed(99)
    white_noise = torch.randn(item["target"].shape, generator=rng) * .0004
    item["candidate"] = item["target"] + white_noise
    val_clean = build_validation({"mode": "fixture", "fixture": {"samples": [item]}},
                                 data_root=None, mixed_manifest=None, device="cpu")
    g_clean = evaluate(Candidate(), val_clean, weights_identity="clean-fft")["gates"]["flat_noise_day"]
    assert g_clean["fft_prominence"]["passed"] and g_clean["fft_carrier"]["passed"]
    assert g_clean["fft_prominence"]["value"] <= 6.0 and g_clean["fft_carrier"]["value"] < .35

    # 2. Periodic f_2x = (0.25, 0) and (0.25, 0.25) packed-cell harmonics fail BOTH prominence and carrier.
    for fy, fx in ((0.25, 0.0), (0.0, 0.25), (0.25, 0.25), (0.50, 0.50)):
        sample = _item("flat_noise_day")
        wave = torch.cos(2.0 * math.pi * (fy * yy + fx * xx))[None, None]
        rb_vec = torch.tensor([1., 0., -1.]).view(1, 3, 1, 1)
        sample["candidate"] = sample["target"] + white_noise + .003 * rb_vec * wave
        val_grid = build_validation({"mode": "fixture", "fixture": {"samples": [sample]}},
                                    data_root=None, mixed_manifest=None, device="cpu")
        g_grid = evaluate(Candidate(), val_grid, weights_identity="grid")["gates"]["flat_noise_day"]
        assert not g_grid["passed"]
        assert not g_grid["fft_prominence"]["passed"]
        assert not g_grid["fft_carrier"]["passed"]

    # 3. Phase-flipped non-stationary f_2x=(0.25, 0) carrier cancels global coherent average (< 0.35 u8),
    #    yet MUST still fail fft_prominence (> 6.0).
    sample_flip = _item("flat_noise_day")
    sign_flip = torch.where(yy < side // 2, 1.0, -1.0)
    wave_flip = (sign_flip * torch.cos(0.5 * math.pi * xx))[None, None]
    sample_flip["candidate"] = sample_flip["target"] + white_noise + .0015 * torch.tensor([1., 0., -1.]).view(1, 3, 1, 1) * wave_flip
    val_flip = build_validation({"mode": "fixture", "fixture": {"samples": [sample_flip]}},
                                data_root=None, mixed_manifest=None, device="cpu")
    g_flip = evaluate(Candidate(), val_flip, weights_identity="phase-flip")["gates"]["flat_noise_day"]
    assert g_flip["fft_carrier"]["value"] < .35
    assert not g_flip["fft_prominence"]["passed"] and not g_flip["passed"]

    # 4. tilted_blinds_lca also rejects f_2x = (0.25, 0.25) narrowband grid harmonics.
    blinds = _item("tilted_blinds_lca")
    b_side = blinds["target"].shape[-1]
    by, bx = torch.meshgrid(torch.arange(b_side, dtype=torch.float32), torch.arange(b_side, dtype=torch.float32), indexing="ij")
    diag_wave = torch.cos(0.5 * math.pi * (bx + by))[None, None]
    blinds["candidate"] = torch.lerp(blinds["target"], blinds["physical"], .2) + .003 * torch.tensor([1., 0., -1.]).view(1, 3, 1, 1) * diag_wave
    val_b = build_validation({"mode": "fixture", "fixture": {"samples": [blinds]}},
                             data_root=None, mixed_manifest=None, device="cpu")
    g_b = evaluate(Candidate(), val_b, weights_identity="blinds-grid")["gates"]["tilted_blinds_lca"]
    assert not g_b["passed"] and not g_b["fft_prominence"]["passed"] and not g_b["fft_carrier"]["passed"]


def test_deep_dark_signed_opponent_bias_gate_catches_blue_drop_and_red_shift():
    # Non-identity night matrix amplifying blue errors (like iPhone night CCM).
    matrix = torch.tensor([[[2.0, -.5, -.1], [-.2, 1.5, -.2], [.0, -1.0, 5.0]]])

    def run_deep(delta_lin_rgb):
        item = _item("deep_dark", index=2)  # level = 0.002
        item["camera_to_linear"] = matrix.clone()
        item["physical"] = item["target"] + .001
        inv_matrix = torch.linalg.inv(matrix[0])
        delta_cam = torch.einsum("ij,j->i", inv_matrix, torch.tensor(delta_lin_rgb, dtype=torch.float32)).view(1, 3, 1, 1)
        item["candidate"] = item["target"] + delta_cam
        val = build_validation({"mode": "fixture", "fixture": {"samples": [item]}},
                               data_root=None, mixed_manifest=None, device="cpu")
        return evaluate(Candidate(), val, weights_identity="deep-bias")["gates"]["deep_dark"]

    gt = float((matrix[0, 1] * .002).sum())  # linear sRGB E[Gt]
    # 1. Small +2% / -2% opponent shift passes (|mean| <= 0.03) with better MSE than physical.
    ok = run_deep([.02 * gt, 0., -.02 * gt])
    assert ok["passed"] and ok["mse_passed"] and ok["rg_bias"]["passed"] and ok["bg_bias"]["passed"]
    assert ok["rg_bias"]["value"] == pytest.approx(.02, rel=1e-4)
    assert ok["bg_bias"]["value"] == pytest.approx(-.02, rel=1e-4)
    assert ok["bg_bias"]["abs_value"] == pytest.approx(.02, rel=1e-4)

    # 2. -5% linear-sRGB blue drop fails bg_bias (signed value = -0.05) even while deep_mse improves!
    blue_drop = run_deep([0., 0., -.05 * gt])
    assert blue_drop["mse_passed"] and blue_drop["rg_bias"]["passed"]
    assert not blue_drop["bg_bias"]["passed"] and not blue_drop["passed"]
    assert blue_drop["bg_bias"]["value"] == pytest.approx(-.05, rel=1e-4)
    assert blue_drop["bg_bias"]["abs_value"] == pytest.approx(.05, rel=1e-4)

    # 3. +5% linear-sRGB red-green shift fails rg_bias!
    red_shift = run_deep([.05 * gt, 0., 0.])
    assert red_shift["mse_passed"] and red_shift["bg_bias"]["passed"]
    assert not red_shift["rg_bias"]["passed"] and not red_shift["passed"]
    assert red_shift["rg_bias"]["value"] == pytest.approx(.05, rel=1e-4)

    # 4. Zero-mean opposite-sign fluctuations across samples cancel in signed mean (unbiased passes).
    pair = []
    inv_matrix = torch.linalg.inv(matrix[0])
    for idx, sign in enumerate((1.0, -1.0)):
        item = _item("deep_dark", index=2 + idx)
        item["target"].fill_(.002)
        item["camera_to_linear"] = matrix.clone()
        item["physical"] = item["target"] + .001
        delta_cam = torch.einsum("ij,j->i", inv_matrix, torch.tensor([0., 0., sign * .06 * gt])).view(1, 3, 1, 1)
        item["candidate"] = item["target"] + delta_cam
        pair.append(item)
    val_pair = build_validation({"mode": "fixture", "fixture": {"samples": pair}},
                                data_root=None, mixed_manifest=None, device="cpu")
    g_pair = evaluate(Candidate(), val_pair, weights_identity="signed-cancel")["gates"]["deep_dark"]
    assert g_pair["passed"] and abs(g_pair["bg_bias"]["value"]) < 1e-5


def test_validate_forwards_support_frames_and_preserves_in_compact(monkeypatch):
    import n7.validate as val_mod

    item = _item("natural_linear_day")
    sf = torch.full((1, 1, SIDE, SIDE), 3.5, dtype=torch.float32)
    item["support_frames"] = sf.clone()
    item["candidate"] = torch.lerp(item["target"], item["physical"], .2)
    # _compact must preserve support_frames.
    copied = copy.deepcopy(item)
    val_mod._compact(copied)
    assert "support_frames" in copied and torch.equal(copied["support_frames"], sf)

    seen = []
    real_loss = val_mod.n7_loss

    def observe(*args, **kwargs):
        seen.append(kwargs.get("support_frames"))
        return real_loss(*args, **kwargs)

    monkeypatch.setattr(val_mod, "n7_loss", observe)
    validation = build_validation({"mode": "fixture", "fixture": {"samples": [item]}},
                                  data_root=None, mixed_manifest=None, device="cpu")
    evaluate(Candidate(), validation, weights_identity="sf")
    assert len(seen) >= 2 and all(t is not None and torch.equal(t, sf) for t in seen)


def test_formal_validation_accepts_explicit_loss_calibration_override(monkeypatch, tmp_path):
    import json
    import n7.validate as val_mod
    from n7.registered import sha256

    cal_root = tmp_path / "cal"
    cal_root.mkdir()
    for name in ("camera.json", "noise.json", "motion.json", "registration.json"):
        (cal_root / name).write_text(name)
    # Deliberately omit loss.json inside cal_root (reproducing SCNet read-only synced snapshot).
    monkeypatch.setattr(val_mod, "_CALIBRATION_ROOT", cal_root)

    external_loss = tmp_path / "stage1a-loss.json"
    custom_norms = {term: 1.0 + 0.1 * i for i, term in enumerate(val_mod.LossNormalizers().to_dict())}
    external_loss.write_text(json.dumps({"normalizers": custom_norms}))

    manifest = tmp_path / "div2k.json"
    manifest.write_text(json.dumps({"schema": "route-b-div2k-sources-v1", "entries": []}))
    fixture_cfg, _ = _fixture()
    monkeypatch.setattr(
        val_mod, "_prepare_formal",
        lambda _cfg, _src, dev: val_mod._prepare_fixture({"fixture": {"samples": [fixture_cfg["fixture"]["samples"][0]]}}, dev),
    )

    base_cfg = dict(natural_groups=["natural_srgb_day"], div2k_manifest=manifest)
    with pytest.raises(ValidationError, match="calibration file is missing.*loss.json"):
        build_validation(base_cfg, data_root=tmp_path, mixed_manifest=None, device="cpu")

    with pytest.raises(ValidationError, match="invalid validation loss_calibration"):
        build_validation(dict(base_cfg, loss_calibration=""), data_root=tmp_path, mixed_manifest=None, device="cpu")

    with pytest.raises(ValidationError, match="calibration file is missing"):
        build_validation(dict(base_cfg, loss_calibration=tmp_path / "missing.json"),
                         data_root=tmp_path, mixed_manifest=None, device="cpu")

    built = build_validation(dict(base_cfg, loss_calibration=external_loss),
                             data_root=tmp_path, mixed_manifest=None, device="cpu")
    assert built.calibration_hashes["loss.json"] == sha256(external_loss)
    assert built.normalizers.to_dict() == pytest.approx(custom_norms)



