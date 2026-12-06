import json

import numpy as np
import pytest
import torch

from n7.registered import (
    DurabilityUnconfirmed,
    GENERATED_PREFIX,
    GENERATED_VALID_SEEDS,
    RegisteredError,
    check_pair,
    confirm_set,
    load_generated_sources,
    load_sample,
    load_set,
    pairs,
    publish_set,
    verify_sources,
    check_disjoint,
    save_sample,
    sha256,
)


def _sample(sample_id, pair, registration, partition="valid"):
    sample = {
        "capture_sha256": "c" * 64,
        "raw": (torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4) - 8) / 14268,
        "kinds": torch.zeros(1, 1, 4, 4, dtype=torch.uint8),
        "flow": torch.zeros(1, 1, 1, 1, 2),
        "reliability": torch.ones(1, 1, 2, 2),
        "noise_alpha": torch.zeros(1, 1, 4),
        "noise_beta": torch.zeros(1, 1, 4),
        "cfa": torch.tensor([[0, 1, 1, 2]], dtype=torch.int64),
        "target": torch.full((1, 3, 8, 8), 0.2),
        "target_valid": torch.ones(1, 3, 8, 8, dtype=torch.bool),
        "camera_to_linear": torch.eye(3)[None],
        "sigma_alpha": torch.zeros(1, 3),
        "sigma_beta": torch.zeros(1, 3),
        "white": torch.ones(1, 3),
        "confidence_target": torch.full((1, 1, 3, 2, 2), .7),
        "confidence_valid": torch.ones(1, 1, 3, 2, 2, dtype=torch.bool),
        "offset_target": torch.zeros(1, 1, 2, 2, 2),
        "offset_target_limited": torch.zeros(1, 1, 2, 2, 2),
        "offset_valid": torch.ones(1, 1, 1, 2, 2, dtype=torch.bool),
        "source_origin": (0, 0),
        "full_size": (4, 4),
        "labels": {},
        "highlight_mask": torch.zeros(1, 1, 8, 8, dtype=torch.bool),
        "reference_mask": torch.zeros(1, 1, 8, 8, dtype=torch.bool),
        "occlusion_alpha": torch.zeros(1, 1, 4, 4),
        "metadata": {
            "sample_id": sample_id, "pair": pair, "registration": registration,
            "capture_sha256": "c" * 64,
            "light": "day", "scene_family": "analytic", "motion": "zero",
            "native_size": 4, "recipe": "default", "calibration_hashes": {
                key: "a" * 64 for key in ("camera.json", "noise.json", "motion.json", "registration.json", "frontend_build")},
            "source": dict(family="div2k", id="801", scene="801", partition=partition, sha256="b" * 64),
            "native_black": 2112, "native_white": 16380,
        },
        "registration_metadata": dict(provider=registration, source_origin=(0, 0), full_size=(4, 4)),
    }
    sample["flow"] = torch.full_like(sample["flow"], 0.1 if registration == "frontend" else 0.)
    return sample


def _samples(partition="valid"):
    return [_sample(f"sample-{side}", "pair-0", side, partition) for side in ("frontend", "model")]


def _make_set(root):
    if root.is_dir():
        root.rmdir()
    publish_set(root, _samples(), partition="valid")


def test_roundtrip_and_pair_validation(tmp_path):
    directory = tmp_path / "valid"
    _make_set(directory)
    loaded = load_set(directory, partition="valid")
    assert len(loaded) == 2
    roundtrip_dir = tmp_path / "roundtrip"
    roundtrip_dir.mkdir()
    original = _sample("roundtrip", "pair-r", "model")
    path = roundtrip_dir / "roundtrip.npz"
    save_sample(path, original)
    with np.load(path, allow_pickle=False) as archive:
        raw_key = json.loads(str(archive["__meta__"]))["fields"]["raw"]["array"]
        assert archive[raw_key].dtype == np.uint16
        assert archive[raw_key][0, 0, 0, 0] == 2104
    restored = load_sample(path)
    for key, value in original.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(restored[key], value)
        else:
            assert restored[key] == value
    result = pairs(directory, partition="valid")
    assert len(result) == 1
    assert result[0][0]["registration_info"]["registration"] == "frontend"
    assert result[0][1]["registration_info"]["registration"] == "model"


def test_hash_mismatch_and_missing_pair_fail(tmp_path):
    _make_set(tmp_path)
    path = tmp_path / "000000.npz"
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(RegisteredError, match="hash mismatch"):
        load_set(tmp_path, partition="valid")

    _make_set(tmp_path / "other")
    index_path = tmp_path / "other" / "index.json"
    index = json.loads(index_path.read_text())
    index["samples"] = index["samples"][:1]
    index_path.write_text(json.dumps(index))
    (tmp_path / "other" / "000001.npz").unlink()
    with pytest.raises(RegisteredError, match="does not contain"):
        pairs(tmp_path / "other", partition="valid")


def test_wrong_partition_and_paired_tensor_difference_fail(tmp_path):
    _make_set(tmp_path)
    index_path = tmp_path / "index.json"
    index = json.loads(index_path.read_text())
    index["samples"][0]["source"]["partition"] = "train"
    index_path.write_text(json.dumps(index))
    with pytest.raises(RegisteredError, match="not from valid"):
        load_set(tmp_path, partition="valid")

    _make_set(tmp_path / "different")
    index_path = tmp_path / "different" / "index.json"
    index = json.loads(index_path.read_text())
    frontend_path = tmp_path / "different" / "000000.npz"
    frontend = load_sample(frontend_path)
    frontend["target"] = frontend["target"] + 1
    frontend_path.unlink()
    save_sample(frontend_path, frontend)
    index["samples"][0]["sha256"] = sha256(frontend_path)
    index_path.write_text(json.dumps(index))
    with pytest.raises(RegisteredError, match="paired field differs"):
        pairs(tmp_path / "different", partition="valid")


def test_paired_size_mismatch_fails(tmp_path):
    _make_set(tmp_path)
    model_path = tmp_path / "000001.npz"
    model = load_sample(model_path)
    model["target"] = torch.zeros(1, 3, 10, 10)
    with pytest.raises(RegisteredError, match="target shape"):
        save_sample(tmp_path / "wrong-size.npz", model)
    index_path = tmp_path / "index.json"
    index = json.loads(index_path.read_text())
    index["samples"][1]["native_size"] = 256
    index_path.write_text(json.dumps(index))
    with pytest.raises(RegisteredError, match="native_size"):
        pairs(tmp_path, partition="valid")


def test_simulator_capture_roundtrip_preserves_sensor_and_fixture_supervision(tmp_path):
    from n7.simulate import N7Simulator, SimulatorConfig

    options = SimulatorConfig(native_size=16, context=0, render_margin=2, scene_family="flat",
                              flat_level=.02, white_level=(.8, 1.2, 2.), registration_provider="ideal")
    simulator = N7Simulator(options)
    source = torch.full((1, 3, options.source_side, options.source_side), .18)
    sample = simulator.capture(source, seed=12, source_linear=True)
    sample["capture_sha256"] = sample["metadata"]["capture_sha256"] = "c" * 64
    spatial = (options.native_size // 2,) * 2
    sample.update(flow=sample["flow_true"], reliability=torch.ones(1, 7, *spatial),
                  confidence_target=torch.full((1, 7, 3, *spatial), .7),
                  confidence_valid=torch.ones(1, 7, 3, *spatial, dtype=torch.bool),
                  offset_target=torch.zeros(1, 7, 2, *spatial),
                  offset_target_limited=torch.zeros(1, 7, 2, *spatial),
                  offset_valid=torch.zeros(1, 7, 1, *spatial, dtype=torch.bool))
    path = tmp_path / "simulated.npz"
    save_sample(path, sample)
    restored = load_sample(path, device="cpu")

    def assert_equal(before, after):
        if isinstance(before, torch.Tensor):
            assert before.dtype == after.dtype
            assert before.shape == after.shape
            assert before.numpy().tobytes() == after.numpy().tobytes()
        elif isinstance(before, dict):
            assert before.keys() == after.keys()
            for key in before:
                assert_equal(before[key], after[key])
        else:
            assert before == after

    assert_equal(sample, restored)


def test_missing_index_file_and_unrepresentable_raw_fail(tmp_path):
    with pytest.raises(RegisteredError, match="index is missing"):
        pairs(tmp_path, partition="valid")
    sample = _sample("bad", "p", "frontend")
    sample["raw"][..., 0, 0] += 1e-6
    with pytest.raises(RegisteredError, match="not exactly representable"):
        save_sample(tmp_path / "bad.npz", sample)


def test_trusted_sources_and_split_overlap(tmp_path):
    valid, train = tmp_path / "valid", tmp_path / "train"
    publish_set(valid, _samples(), partition="valid")
    publish_set(train, _samples("train"), partition="train")
    assert len(load_set(train, partition="train")) == 2
    with pytest.raises(RegisteredError, match="index partition"):
        load_set(train, partition="valid")
    trusted = {("div2k", "801"): dict(partition="valid", scene="801", sha256="b" * 64)}
    verify_sources(valid, trusted)
    with pytest.raises(RegisteredError, match=r"sample-frontend.*sha256"):
        verify_sources(valid, {})
    trusted[("div2k", "801")]["sha256"] = "a" * 64
    with pytest.raises(RegisteredError, match=r"sample-frontend.*sha256"):
        verify_sources(valid, trusted)
    trusted[("div2k", "801")]["sha256"] = "b" * 64
    trusted[("div2k", "801")]["partition"] = "train"
    with pytest.raises(RegisteredError, match=r"sample-frontend.*partition.*sample-model"):
        verify_sources(valid, trusted)
    with pytest.raises(RegisteredError, match=r"scenes=\['801'\].*sha256="):
        check_disjoint(train, valid)
    separate_scene = _samples("train")
    for sample in separate_scene:
        sample["metadata"]["source"].update(id="800", scene="800")
    other = tmp_path / "same-content"
    publish_set(other, separate_scene, partition="train")
    with pytest.raises(RegisteredError, match=r"scenes=\[\].*sha256=\['b+"):
        check_disjoint(other, valid)
    separate_hash = _samples("train")
    for sample in separate_hash:
        sample["metadata"]["source"]["sha256"] = "c" * 64
    other = tmp_path / "same-scene"
    publish_set(other, separate_hash, partition="train")
    with pytest.raises(RegisteredError, match=r"scenes=\['801'\], sha256=\[\]"):
        check_disjoint(other, valid)


def test_index_source_must_match_npz(tmp_path):
    directory = tmp_path / "valid"
    index = publish_set(directory, _samples(), partition="valid")
    index["samples"][0]["source"]["sha256"] = "c" * 64
    (directory / "index.json").write_text(json.dumps(index))
    with pytest.raises(RegisteredError, match=r"metadata/index mismatch.*sample-frontend.*source"):
        load_set(directory, partition="valid")


@pytest.mark.parametrize("fault", ["missing", "malformed", "metadata", "pair", "index"])
def test_capture_digest_is_required_and_bound(tmp_path, fault):
    samples = _samples()
    directory = tmp_path / "valid"
    if fault == "index":
        index = publish_set(directory, samples, partition="valid")
        index["samples"][0]["capture_sha256"] = "d" * 64
        (directory / "index.json").write_text(json.dumps(index))
        with pytest.raises(RegisteredError, match=r"metadata/index mismatch.*capture_sha256"):
            load_set(directory, partition="valid")
        return
    if fault == "missing":
        del samples[1]["capture_sha256"]
    elif fault == "malformed":
        samples[1]["capture_sha256"] = "bad"
    elif fault == "metadata":
        samples[1]["metadata"]["capture_sha256"] = "d" * 64
    else:
        samples[1]["capture_sha256"] = samples[1]["metadata"]["capture_sha256"] = "d" * 64
    with pytest.raises(RegisteredError, match="capture_sha256"):
        publish_set(directory, samples, partition="valid")
    assert not directory.exists()


@pytest.mark.parametrize("field", ["source", "native_black", "native_white"])
def test_publication_rejects_missing_fields(tmp_path, field):
    samples = _samples()
    del samples[1]["metadata"][field]
    destination = tmp_path / "valid"
    with pytest.raises(RegisteredError, match="sample-model"):
        publish_set(destination, samples, partition="valid")
    assert list(tmp_path.iterdir()) == []


def test_publication_is_atomic_and_exclusive(tmp_path, monkeypatch):
    import n7.registered as registered

    destination = tmp_path / "valid"
    original = registered.np.savez_compressed
    writes = 0

    def fail(stream, **arrays):
        nonlocal writes
        writes += 1
        if writes == 1:
            return original(stream, **arrays)
        stream.write(b"partial")
        raise OSError("write abandoned")

    with monkeypatch.context() as patch:
        patch.setattr(registered.np, "savez_compressed", fail)
        with pytest.raises(OSError, match="write abandoned"):
            publish_set(destination, _samples(), partition="valid")
        with pytest.raises(OSError, match="write abandoned"):
            save_sample(tmp_path / "sample.npz", _samples()[0])
    assert registered.np.savez_compressed is original
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(RegisteredError, match="does not contain"):
        publish_set(destination, _samples()[:1], partition="valid")
    assert list(tmp_path.iterdir()) == []
    index = publish_set(destination, _samples(), partition="valid")
    with pytest.raises(FileExistsError):
        publish_set(destination, _samples(), partition="valid")
    with pytest.raises(FileExistsError):
        save_sample(destination / index["samples"][0]["file"], _samples()[0])
    assert json.loads((destination / "index.json").read_text()) == index


@pytest.mark.parametrize("member", ["index.json", "000000.npz", "extra.txt"])
def test_rejects_symlinks_and_unindexed_files(tmp_path, member):
    directory = tmp_path / "valid"
    publish_set(directory, _samples(), partition="valid")
    path = directory / member
    if path.exists():
        original = tmp_path / member
        path.rename(original)
        path.symlink_to(original)
    else:
        path.write_text("extra")
    with pytest.raises(RegisteredError, match=member):
        pairs(directory, partition="valid")


def test_pair_checks_registration_geometry(tmp_path):
    samples = _samples()
    samples[1]["registration_metadata"]["source_origin"] = (32, 0)
    with pytest.raises(RegisteredError, match="registration_metadata/source_origin"):
        publish_set(tmp_path / "valid", samples, partition="valid")


def _generated(tmp_path, **parameters):
    values = dict(family="flat", recipe="default", light="day", motion="zero",
                  seed=GENERATED_VALID_SEEDS[0], source_origin=[0, 0],
                  full_size=[32, 32], native_size=16)
    values.update(parameters)
    identity = GENERATED_PREFIX + json.dumps(values, sort_keys=True, separators=(",", ":"))
    source = dict(family="generated", id=identity, scene=identity, partition="valid", sha256="b" * 64)
    row = dict({key: source[key] for key in ("id", "scene", "partition", "sha256")},
               seed=values["seed"], capture_sha256="c" * 64)
    receipt = dict(schema="n7-generated-sources-v1", generator="n7.scenes.make_scenes",
                   seed_interval=list(GENERATED_VALID_SEEDS), entries=[row])
    return source, receipt, tmp_path / "generated.json"


def test_generated_receipt_authenticates_valid_set(tmp_path):
    source, receipt, path = _generated(tmp_path, full_size=[4, 4], native_size=4)
    path.write_text(json.dumps(receipt))
    with pytest.raises(RegisteredError, match="receipt SHA-256"):
        load_generated_sources(path, sha256="0" * 64)
    trusted = load_generated_sources(path, sha256=sha256(path))
    assert trusted == {("generated", source["id"]): dict(
        {key: source[key] for key in ("sha256", "partition", "scene")}, capture_sha256="c" * 64)}
    samples = _samples()
    for sample in samples:
        sample["metadata"].update(source=source, scene_family="flat", seed=GENERATED_VALID_SEEDS[0])
    directory = tmp_path / "valid"
    publish_set(directory, samples, partition="valid")
    verify_sources(directory, trusted)
    trusted["generated", source["id"]]["capture_sha256"] = "e" * 64
    with pytest.raises(RegisteredError, match=r"sample-frontend.*capture_sha256"):
        verify_sources(directory, trusted)
    with pytest.raises(RegisteredError, match="generated source requires valid"):
        publish_set(tmp_path / "train", samples, partition="train")
    with pytest.raises(RegisteredError, match="invalid source record"):
        source["scene"] = "other"
        publish_set(tmp_path / "wrong-scene", samples, partition="valid")


@pytest.mark.parametrize("overrides", [
    {"source_origin": [32, 0]}, {"full_size": [64, 32]}, {"native_size": 8},
    {"recipe": "stress"}, {"light": "night"}, {"motion": "translate"}, {"family": "analytic"},
])
def test_generated_identity_fields_match_sample(tmp_path, overrides):
    parameters = dict(full_size=[4, 4], native_size=4) | overrides
    source, _, _ = _generated(tmp_path, **parameters)
    samples = _samples()
    for sample in samples:
        sample["metadata"].update(source=source, scene_family="flat", seed=GENERATED_VALID_SEEDS[0])
    with pytest.raises(RegisteredError, match=f"generated source {next(iter(overrides))} differs"):
        publish_set(tmp_path / "valid", samples, partition="valid")


def test_generated_identity_accepts_only_contained_registration_crop(tmp_path):
    source, _, _ = _generated(tmp_path, full_size=[64, 64], native_size=40)
    samples = _samples()
    for sample in samples:
        sample.update(source_origin=(32, 32), full_size=(64, 64), registration_metadata={
            "source_origin": (32, 32), "full_size": (64, 64), "provider": sample["metadata"]["registration"]})
        sample["metadata"].update(source=source, scene_family="flat", seed=GENERATED_VALID_SEEDS[0],
                                  capture_source_origin=(0, 0), capture_native_size=40)
    directory = tmp_path / "valid"
    publish_set(directory, samples, partition="valid")
    frontend, _ = pairs(directory, partition="valid")[0]
    assert frontend["source_origin"] == (32, 32)
    assert frontend["metadata"]["capture_source_origin"] == (0, 0)
    for sample in samples:
        sample["source_origin"] = sample["registration_metadata"]["source_origin"] = (48, 32)
    with pytest.raises(RegisteredError, match="generated capture crop"):
        publish_set(tmp_path / "wrong-crop", samples, partition="valid")


@pytest.mark.parametrize("invalid,pattern", [
    ("schema", "header"), ("generator", "header"), ("seed_interval", "header"), ("entries", "header"),
    ("missing", "fields"), ("extra", "fields"), ("prefix", "prefix"), ("json", "source JSON"),
    ("canonical", "canonical"), ("parameters", "generator parameters"), ("duplicate_key", "duplicate JSON key"),
    ("seed_lo", "interval"), ("seed_hi", "interval"), ("seed_float", "interval"), ("seed_bool", "interval"),
    ("seed_mismatch", "seed differs"), ("seed_type", "seed differs"),
    ("partition", "partition"), ("scene", "scene"), ("sha256", "hash"), ("capture_sha256", "hash"),
    ("duplicate", "duplicate generated source ID"),
])
def test_generated_receipt_rejects_invalid_records(tmp_path, invalid, pattern):
    seed = {"seed_lo": GENERATED_VALID_SEEDS[0] - 1, "seed_hi": GENERATED_VALID_SEEDS[1],
            "seed_float": float(GENERATED_VALID_SEEDS[0]), "seed_bool": True}.get(invalid, GENERATED_VALID_SEEDS[0])
    _, receipt, path = _generated(tmp_path, seed=seed)
    row = receipt["entries"][0]
    if invalid in ("schema", "generator", "seed_interval", "entries"):
        receipt[invalid] = "bad"
    elif invalid == "missing":
        del row["capture_sha256"]
    elif invalid == "extra":
        row["extra"] = "bad"
    elif invalid == "duplicate":
        receipt["entries"].append(dict(row))
    elif invalid == "seed_type":
        row["seed"] = str(seed)
    elif invalid == "seed_mismatch":
        row["seed"] += 1
    elif invalid in ("partition", "scene", "sha256", "capture_sha256"):
        row[invalid] = "bad"
    elif invalid in ("prefix", "json", "canonical", "parameters", "duplicate_key"):
        row["id"] = {
            "prefix": row["id"].removeprefix(GENERATED_PREFIX), "json": GENERATED_PREFIX + "{",
            "canonical": row["id"] + " ", "parameters": row["id"].replace('"motion"', '"unknown"'),
            "duplicate_key": row["id"].replace('"motion":', '"motion":"zero","motion":'),
        }[invalid]
        row["scene"] = row["id"]
    path.write_text(json.dumps(receipt))
    with pytest.raises(RegisteredError, match=pattern):
        load_generated_sources(path, sha256=sha256(path))


@pytest.mark.parametrize("invalid,pattern", [
    ("loss.json", "loss.json has been removed"), ("noise.json", "missing=.*noise.json"),
    ("frontend_build", "SHA-256.*frontend_build"), ("unknown.json", "extra=.*unknown.json"),
])
def test_registered_calibration_key_contract(tmp_path, invalid, pattern):
    samples = _samples()
    calibration = samples[0]["metadata"]["calibration_hashes"]
    if invalid == "noise.json":
        del calibration[invalid]
    else:
        calibration[invalid] = "bad"
    with pytest.raises(RegisteredError, match=pattern):
        publish_set(tmp_path / "valid", samples, partition="valid")


def test_pair_compares_dense_values_of_strided_and_lazy_views():
    frontend, model = _samples()
    frontend.update(probe=torch.tensor([1., 2.])[::2], complex_probe=torch.tensor([2 + 3j]).conj(),
                    negative_probe=torch._neg_view(torch.tensor([2.])))
    model.update(probe=torch.tensor([1.]), complex_probe=torch.tensor([2 - 3j]), negative_probe=torch.tensor([-2.]))
    check_pair(frontend, model, "pair-0")
    model["probe"].fill_(2.)
    with pytest.raises(RegisteredError, match="paired field differs at probe"):
        check_pair(frontend, model, "pair-0")


@pytest.mark.parametrize("directory", [False, True])
@pytest.mark.parametrize("committed", [False, True])
def test_publication_sync_failure_distinguishes_commit(tmp_path, monkeypatch, directory, committed):
    import n7.registered as registered

    target = tmp_path / ("valid" if directory else "sample.npz")
    with monkeypatch.context() as patch:
        if committed:
            sync = registered._sync_directory

            def fail_parent(path):
                if path == tmp_path:
                    raise OSError("parent fsync failed")
                sync(path)

            patch.setattr(registered, "_sync_directory", fail_parent)
        else:
            def fail(*_):
                raise OSError("commit syscall failed")

            if directory:
                patch.setattr(registered, "_rename_new_directory", fail)
            else:
                patch.setattr(registered.os, "link", fail)
        with pytest.raises(DurabilityUnconfirmed if committed else OSError) as error:
            if directory:
                publish_set(target, _samples(), partition="valid")
            else:
                save_sample(target, _samples()[0])
        if committed:
            assert error.value.path == target
    assert list(tmp_path.iterdir()) == ([target] if committed else [])
    if committed and directory:
        confirm_set(target, partition="valid")
        path = target / "000000.npz"
        path.write_bytes(path.read_bytes() + b"corrupt")
        with pytest.raises(RegisteredError, match="hash mismatch"):
            confirm_set(target, partition="valid")
    elif committed:
        assert torch.equal(load_sample(target)["raw"], _samples()[0]["raw"])


def test_staging_sync_failure_does_not_publish_the_set(tmp_path, monkeypatch):
    import n7.registered as registered

    def fail_staging(_):
        raise OSError("staging fsync failed")

    monkeypatch.setattr(registered, "_sync_directory", fail_staging)
    with pytest.raises(RegisteredError, match="staging sync failed") as error:
        publish_set(tmp_path / "valid", _samples(), partition="valid")
    assert not isinstance(error.value, DurabilityUnconfirmed)
    assert list(tmp_path.iterdir()) == []
