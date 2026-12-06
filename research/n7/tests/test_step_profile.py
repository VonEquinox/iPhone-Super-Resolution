"""Exercise step profiling on a small real training batch."""
import json
from types import SimpleNamespace

import torch

from measurements import step_profile
from n7 import train
from n7.pipeline import N7Pipeline
from n7.simulate import SimulatorConfig
from n7.tests.test_data import make_data


def test_profile_runs_the_training_update_and_attributes_ops(tmp_path, tiny_config, monkeypatch):
    config = SimulatorConfig(native_size=16, context=0)
    root, manifest = make_data(tmp_path, (config.source_side, config.source_side + 32))
    monkeypatch.setattr(train, "_simulator_configs", lambda args: {256: config})
    monkeypatch.setattr(train, "make_pipeline", lambda *args: N7Pipeline(tiny_config))
    checkpoint = tmp_path / "step-profile.json"
    updates = []
    train_step = train.train_step

    def update(*args, **kwargs):
        result = train_step(*args, **kwargs)
        updates.append((kwargs["timed"], float(result[0]["gradient_norm"])))
        return result

    monkeypatch.setattr(train, "train_step", update)
    assert step_profile.main(["--device", "cpu", "--size", "M", "--native-size", "256", "--batch", "1",
                              "--repeats", "1", "--registration-parameters", str(train.REGISTRATION_CALIBRATION),
                              "--data", str(root), "--mixed-manifest", str(manifest), "--output", str(checkpoint)]) == 0
    report = json.loads(checkpoint.read_text())
    assert report["schema"] == "n7-step-profile-v1" and report["diagnostic"]
    assert len(updates) == 4
    assert [timed for timed, _ in updates] == [False, True, False, False]
    assert all(gradient > 0 for _, gradient in updates)
    assert report["baseline"]["forward_plus_backward"]["median"] > 0
    assert report["registration"]["registration_calibration_sha256"] == train.file_sha256(train.REGISTRATION_CALIBRATION)
    for name in ("simulation", "forward_loss", "backward", "clipping", "optimizer", "ema"):
        assert report["phases"][name]["seconds"]["median"] > 0
        assert report["phases"][name]["peak_allocated_bytes"] is None
    for name in ("frame_check.inputs", "frame_check.network", "unfold", "fill", "normalize", "prior",
                 "loss.main", "loss.chroma", "loss.display", "loss.pixel_snr", "loss.frame",
                 "loss.chroma_gradient", "loss.luma_gradient", "loss.envelope"):
        assert report["sections"][name]["calls_per_step"] == [1]
    for name in ("simulation", "forward_loss", "backward"):
        table = report["operators"][name]
        rows = table["top_operators"]
        assert table["operator_calls"] >= sum(row["calls"] for row in rows) > 0
        assert table["ranking"] == "cpu_us" and table["self_device_us"] is None
        assert 0 < len(rows) <= 40 and rows[0]["share"] > 0
        assert all(left["cpu_us"] >= right["cpu_us"] for left, right in zip(rows, rows[1:]))
    assert any(row["scope"] and row["scope"]["file"].endswith("pipeline.py")
               for row in report["operators"]["forward_loss"]["top_operators"])


def test_device_table_uses_exclusive_device_time_and_counts_calls():
    cpu, cuda = torch.autograd.DeviceType.CPU, torch.autograd.DeviceType.CUDA

    def event(name, device_us, cpu_us, *, stack=(), device=cpu):
        return SimpleNamespace(name=name, device_type=device, is_async=False, count=1, stack=stack,
                               self_cpu_time_total=cpu_us, self_device_time_total=device_us, cpu_parent=None)

    table = step_profile._operator_table([
        event("aten::add", 20., 1., stack=("n7/unfold.py(40): gather",)),
        event("aten::add", 10., 1., stack=("n7/unfold.py(41): gather",)),
        event("aten::mul", 10., 100.),
        event("raw kernel", 40., 0., device=cuda),
    ], device_profile=True, sources={})
    assert table["operator_calls"] == 3 and table["device_events"] == 1
    assert table["ranking"] == "device_us" and table["self_device_us"] == 40.
    first, second = table["top_operators"]
    assert (first["name"], first["calls"], first["device_us"], first["share"]) == ("aten::add", 2, 30., .75)
    assert first["stack_top"] == {"file": "n7/unfold.py", "line": 40}
    assert second["name"] == "aten::mul" and second["share"] == .25
