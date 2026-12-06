"""Read the native cache through the same Route B reader used on SCNet."""
import json

import numpy as np
from PIL import Image
import pytest
import torch

from n7 import data, simulate
from n7.evidence import KEYS
from n7.simulate import CALIBRATION, N7Simulator, SimulatorConfig


def make_data(tmp_path, sides=(192, 224), *, bitmap=False):
    mixed = data.route_data()
    from route_b.data import pixelshift

    root = tmp_path / "data"
    cache = root / "pixelshift"
    div = root / "DIV2K" / "DIV2K_train_HR"
    cache.mkdir(parents=True)
    div.mkdir(parents=True)
    small, large = sides
    entries = pixelshift.source_partitions(
        ["train/train_rggb/pixelshift_1_crop_1.mat", "train/train_rggb/pixelshift_2_crop_1.mat",
         "test/test_rggb_1024/pixelshift_3_crop_1.mat"], require_official=False)
    for index, entry in enumerate(entries):
        entry.update(sha256=f"{index:064x}", decoded_sha256=f"{index+8:064x}", shape=[large, large, 4])
    source = next(entry for entry in entries if entry["partition"] == "train")
    entries.append(dict(source, crop=2, member=source["member"].replace("crop_1.mat", "crop_2.mat"),
                        sha256="a" * 64, decoded_sha256="b" * 64, zero_blocks=True))
    pixels = np.broadcast_to(np.array([4096, 6144, 6144, 8192], dtype=np.uint16)[None, :, None, None],
                             (1, 4, large, large)).copy()
    if bitmap:
        pixels[..., :small, :small] = 2048
    grids = {str(side): dict(encoding="rectangle", shape=[large-side+1] * 2, count=(large-side+1)**2)
             for side in sides}
    if bitmap:
        origins = np.zeros((large-small+1, large-small+1), dtype=bool)
        origins[0, 0] = origins[-1, -1] = True
        grids[str(small)] = pixelshift._origin_bitmap(origins)
    partitions = {}
    for partition in pixelshift.PARTITIONS:
        entry = next(entry for entry in entries if entry["partition"] == partition)
        path = cache / f"{partition}.npy"
        np.save(path, pixels)
        record = dict(index=0, scene=entry["scene"], source_id=entry["source_id"], member=entry["member"],
                      source_sha256=entry["sha256"], xywh=[0, 0, large, large], sampling_side=large,
                      valid_origins=grids)
        partitions[partition] = dict(pixel_file=path.name, shape=list(pixels.shape), pixel_bytes=path.stat().st_size,
                                     pixel_sha256=data.file_sha256(path), records=[record])
    manifest = dict(schema=pixelshift.NATIVE_SCHEMA, source_contract=pixelshift.SOURCE_CONTRACT,
                    source_side=large, storage_contract="native rectangle at top-left; zero storage padding is never sampleable",
                    origin_contract=pixelshift.ORIGIN_CONTRACT, sampling_source_sides=list(sides), split_seed=840521,
                    max_source_saturated_fraction=.01, sources=entries,
                    splits={name: sorted({entry["scene"] for entry in entries if entry["partition"] == name})
                            for name in pixelshift.PARTITIONS},
                    partitions=partitions)
    (cache / "manifest.json").write_text(json.dumps(manifest))
    pictures = []
    for index, side in ((1, small), (2, large), (3, large)):
        png = div / f"{index:04d}.png"
        Image.fromarray(np.full((side, side, 3), 128 + index - 2, dtype=np.uint8)).save(png)
        pictures.append(dict(id=index, partition="train", path=f"DIV2K_train_HR/{png.name}",
                             sha256=data.file_sha256(png), bytes=png.stat().st_size, size=[side, side]))
    for partition, index, level in (("valid", 801, 130), ("test", 851, 131)):
        png = div / f"{index:04d}.png"
        Image.fromarray(np.full((large, large, 3), level, dtype=np.uint8)).save(png)
        pictures.append(dict(id=index, partition=partition, path=f"DIV2K_train_HR/{png.name}",
                             sha256=data.file_sha256(png), bytes=png.stat().st_size, size=[large, large]))
    result = mixed.build_mixed_manifest(root, dict(schema="route-b-div2k-sources-v1", entries=pictures),
                                        "pixelshift", source_side=large)
    mixed_path = root / "mixed.json"
    mixed_path.write_text(json.dumps(result))
    return root, mixed_path


def test_schedule_through_the_512th_update():
    schedule = data.DataSchedule(3, 2, 4)
    sizes = [schedule.native_size(step) for step in range(516)]
    assert sizes[:4] == sizes[508:512] == sizes[512:516] == [256, 256, 256, 512]
    assert sizes.count(512) == 129
    assert schedule.seen(512) == 384 * 3 + 128 * 2


def _training_addresses():
    return [data.address_seed(seed, step, slot) for seed in (0, 1, (1 << 63) - 1)
            for step in (0, 1, 511, 512, 19999) for slot in range(16)]


def test_training_addresses_stay_in_lower_half():
    addresses = _training_addresses()
    assert all(0 <= address < (1 << 62) for address in addresses)
    assert len(set(addresses)) == len(addresses)


def test_simulator_boundary_preserves_last_training_address(monkeypatch):
    config = SimulatorConfig(native_size=16, context=0)
    simulator = N7Simulator(config)
    address = data.address_seed(6394980455729908567, 0, 0)
    assert address == (1 << 62) - 2
    sample = dict(provider="ideal", address=address, rgb=torch.full((3, config.source_side, config.source_side), .2))
    original = simulator.sample
    received = []

    def capture(source, *, seed, **kwargs):
        received.extend(seed)
        return original(source, seed=seed, **kwargs)

    monkeypatch.setattr(simulator, "sample", capture)
    data.assemble_batch([sample], simulator, torch.device("cpu"))
    assert received == [address]
    for invalid in (-1, 1 << 62):
        with pytest.raises(ValueError, match="outside"):
            data.assemble_batch([dict(sample, address=invalid)], simulator, torch.device("cpu"))
    assert received == [address]


def test_model_registration_stage_keeps_address_partition(monkeypatch):
    if not hasattr(simulate, "stage_seeds"):
        pytest.skip("Simulator stage partition support has not landed")
    config = SimulatorConfig(native_size=16, context=0)
    simulator = N7Simulator(config)
    address = data.address_seed(6394980455729908567, 0, 0)
    source = torch.full((1, 3, config.source_side, config.source_side), .2)
    original = simulate.model_registration
    received = []

    def registration(capture, *, seed, **kwargs):
        received.extend(seed.tolist())
        return original(capture, seed=seed, **kwargs)

    monkeypatch.setattr(simulate, "model_registration", registration)
    data.assemble_batch([dict(provider="model", address=address, rgb=source[0])], simulator, torch.device("cpu"))
    simulator.sample(source, seed=(1 << 62) | address, source_linear=True, provider="model")
    training, validation = received
    assert 0 <= training < 1 << 62 <= validation < 1 << 63


def test_training_addresses_excluded_from_validate():
    validate = pytest.importorskip("n7.validate")
    if not hasattr(validate, "is_validation_address"):
        pytest.skip("Validator address-space interface is not available yet")
    assert not any(validate.is_validation_address(address) for address in _training_addresses())


def test_bitmap_crops_and_forged_padding_rejected(tmp_path):
    root, path = make_data(tmp_path, sides=(24, 32), bitmap=True)
    dataset = data.MixedSourceDataset(root, path, source_side=24)
    patches = [dataset[index]["rgb"] for index in range(0, 120, 3)]
    assert any(torch.equal(patch, torch.full_like(patch, 2048 / 16383)) for patch in patches)
    assert any(float(patch.max()) == float(torch.tensor(8192 / 16383)) for patch in patches)
    counts = {int((patch[0] == 2048 / 16383).sum()) for patch in patches}
    assert counts == {24 * 24, 16 * 16}
    raw_path = root / "pixelshift" / "manifest.json"
    document = json.loads(raw_path.read_text())
    document["partitions"]["train"]["records"][0]["xywh"][2] = 23
    raw_path.write_text(json.dumps(document))
    mixed = json.loads(path.read_text())
    mixed["sources"]["pixelshift200"]["manifest_sha256"] = data.canonical_sha256(document)
    path.write_text(json.dumps(mixed))
    with pytest.raises(ValueError, match="native rectangle"):
        data.MixedSourceDataset(root, path, source_side=24)


def test_div2k_skip_identity_and_inverse_srgb_once(tmp_path):
    root, path = make_data(tmp_path, sides=(24, 32))
    small = data.MixedSourceDataset(root, path, source_side=24)
    large = data.MixedSourceDataset(root, path, source_side=32)
    assert small[2]["source_id"] == "div2k:0001"
    assert [large[address]["source_id"] for address in (2, 5, 8)] == ["div2k:0002", "div2k:0003", "div2k:0002"]
    assert large[2]["source_linear"]
    assert float(large[2]["rgb"][0, 0, 0]) == pytest.approx(.2158605001, abs=1e-7)


def test_div2k_to_simulator_matches_internal_linearization(tmp_path):
    config = SimulatorConfig(native_size=16, context=0, render_margin=2, scene_family="natural")
    root, path = make_data(tmp_path, sides=(32, config.source_side))
    dataset = data.AddressedDataset(
        data.MixedSourceDataset(root, path, source_side=config.source_side), None,
        data.parse_registration_mix("ideal:1"), 0.)
    sample = dataset[2]
    simulator = N7Simulator(config)
    encoded = torch.full((1, 3, config.source_side, config.source_side), 128 / 255)
    expected = simulator.sample(encoded, seed=2, provider="ideal", source_linear=False)
    actual, _ = data.assemble_batch([sample], simulator, torch.device("cpu"))
    assert sample["source_id"] == "div2k:0002"
    for key in ("target", "raw"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)


@pytest.mark.slow
@pytest.mark.parametrize("workers", (2, 8))
def test_workers_preserve_addressed_crops(tmp_path, workers):
    root, path = make_data(tmp_path, sides=(24, 32), bitmap=True)
    dataset = data.AddressedDataset(data.MixedSourceDataset(root, path, source_side=24), None,
                                    data.parse_registration_mix("model:.8,ideal:.2"), 0.)
    options = dict(steps=range(7), seed=127, batch_size=3, pin_memory=False)
    expected = list(data._addressed_loader(dataset, workers=0, **options))
    actual = list(data._addressed_loader(dataset, workers=workers, **options))
    for first, second in zip(expected, actual, strict=True):
        for left, right in zip(first, second, strict=True):
            assert torch.equal(left["rgb"], right["rgb"])
            assert {key: value for key, value in left.items() if key != "rgb"} == {
                key: value for key, value in right.items() if key != "rgb"}


def test_registration_mix_ratios_and_external_skips_natural():
    mix = data.parse_registration_mix("model:.8,ideal:.2")
    addresses = [data.address_seed(41, step, 0) for step in range(2000)]
    ideal = sum(data.choose_registration(mix, address) == "ideal" for address in addresses)
    assert 350 < ideal < 450
    dataset = data.AddressedDataset(None, {addresses[0]: {"source_id": "already-registered"}},
                                    mix, 1.)
    assert dataset[addresses[0]]["provider"] == "external"


def test_published_training_pairs_preserve_frontend_labels_and_verify_bytes(tmp_path):
    from n7.registered import publish_set
    from n7.tests.test_registered import _samples

    config = SimulatorConfig(native_size=32, context=0, full_size=(32, 32))
    simulator = N7Simulator(config)
    sample = simulator.sample(torch.full((1, 3, config.source_side, config.source_side), .23),
                              seed=9, source_linear=True, provider="ideal")
    fields = (*KEYS, *data.SUPERVISION, "offset_target", "source_origin", "full_size",
              "highlight_mask", "reference_mask", "occlusion_alpha")
    pair = _samples("train")
    for item in pair:
        item.update({key: sample[key] for key in fields}, raw=torch.zeros_like(sample["raw"]),
                    labels={"night": torch.tensor([True]), "family": torch.tensor([2])})
        item["metadata"].update(native_size=32, light="night")
        item["registration_metadata"].update(source_origin=(0, 0), full_size=(32, 32))
    directory = tmp_path / "train"
    index = publish_set(directory, pair, partition="train")
    identity = data.registered_identity(directory)
    reader = data.RegisteredEvidenceDataset(directory, config, index_sha256=identity["index_sha256"])
    assert len(reader) == 1
    assert reader[0]["source_id"] == "sample-frontend"
    assert reader[0]["evidence"]["labels"]["night"].item() is True
    assert torch.equal(reader[0]["evidence"]["flow"], sample["flow"][0])
    with pytest.raises(ValueError, match=r"partition 'train', expected 'valid'"):
        data.registered_identity(directory, partition="valid")
    path = directory / index["samples"][0]["file"]
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="registered hash mismatch"):
        data.registered_identity(directory)
    with pytest.raises(ValueError, match="registered hash mismatch"):
        reader[0]


def test_batched_provider_groups_match_singletons():
    config = SimulatorConfig(native_size=64, context=0)
    template = N7Simulator(config)
    simulator = data.step_simulator(template, 47, 3)
    assert simulator.config.source_origin == data.step_origin(config, 47, 3)
    assert simulator.config.source_origin != template.config.source_origin
    assert all(value % 32 == 0 for value in simulator.config.source_origin)
    mix = data.parse_registration_mix("model:.5,ideal:.5")
    natural = {address: dict(rgb=torch.full((3, config.source_side, config.source_side), .2 + .03 * address))
               for address in range(6)}
    dataset = data.AddressedDataset(natural, None, mix, 0.)
    samples = [dataset[address] for address in range(6)]
    assert {sample["provider"] for sample in samples} == {"ideal", "model"}
    batch, labels = data.assemble_batch(samples, simulator, torch.device("cpu"))
    for index, sample in enumerate(samples):
        single = simulator.sample(sample["rgb"][None], seed=[sample["address"]],
                                  source_linear=True, provider=sample["provider"])
        for key in (*KEYS, *data.SUPERVISION):
            assert torch.equal(batch[key][index], single[key][0]), key
        assert torch.equal(labels[index]["night"], single["labels"]["night"][0])
        assert torch.equal(labels[index]["display_gain"], single["display_gain"][0])


@pytest.mark.parametrize("reported", (None, "0" * 64))
def test_assemble_rejects_wrong_registration_metadata(reported, monkeypatch):
    config = SimulatorConfig(native_size=16, context=0)
    digest = data.file_sha256(CALIBRATION / "registration.json")
    simulator = N7Simulator(config, registration_calibration_sha256=digest)
    source = torch.full((3, config.source_side, config.source_side), .23)
    samples = [dict(rgb=source, address=17, provider="model")]
    device = torch.device("cpu")
    data.assemble_batch(samples, simulator, device, registration_sha256=digest.upper())
    sample = simulator.sample

    def wrong_metadata(*args, **kwargs):
        result = sample(*args, **kwargs)
        result["metadata"]["registration_calibration_sha256"] = reported
        return result

    monkeypatch.setattr(simulator, "sample", wrong_metadata)
    with pytest.raises(ValueError, match=rf"metadata registration_calibration_sha256 mismatch: expected {digest}"):
        data.assemble_batch(samples, simulator, device, registration_sha256=digest)


@pytest.mark.parametrize("member", ("pixelshift/train.npy", "pixelshift/valid.npy", "DIV2K/DIV2K_train_HR/0002.png"))
def test_pixel_hash_detects_legal_size_mutation(tmp_path, member):
    root, manifest = make_data(tmp_path)
    options = dict(source_sides=(192, 224))
    before = data.data_identity(root, manifest, verify_pixels=True, **options)
    path = root / member
    with path.open("r+b") as stream:
        stream.seek(-1, 2)
        final_byte = stream.read(1)
        stream.seek(-1, 2)
        stream.write(bytes([final_byte[0] ^ 1]))
    assert data.data_identity(root, manifest, **options) == before
    with pytest.raises(ValueError, match="pixel SHA-256 differs"):
        data.data_identity(root, manifest, verify_pixels=True, **options)


def test_subpixel_clean_registration_mix_and_support_frames_forwarding():
    mix = data.parse_registration_mix("model:0.55,subpixel_clean:0.45")
    assert mix == (("model", pytest.approx(.55)), ("subpixel_clean", pytest.approx(.45)))
    addresses = [data.address_seed(840521, step, 0) for step in range(2000)]
    counts = {name: sum(data.choose_registration(mix, address) == name for address in addresses)
              for name in ("model", "subpixel_clean")}
    assert 800 < counts["subpixel_clean"] < 1000 and sum(counts.values()) == 2000

    config = SimulatorConfig(native_size=32, context=0)
    simulator = data.step_simulator(N7Simulator(config), 19, 0)
    natural = {address: dict(rgb=torch.full((3, config.source_side, config.source_side), .2 + .02 * address))
               for address in range(6)}
    dataset = data.AddressedDataset(natural, None, mix, 0.)
    samples = [dataset[address] for address in range(6)]
    assert {sample["provider"] for sample in samples} == {"model", "subpixel_clean"}
    batch, _ = data.assemble_batch(samples, simulator, torch.device("cpu"))
    assert "support_frames" in batch
    sf = batch["support_frames"]
    assert sf.shape == (6, 1, 2 * config.observed_size, 2 * config.observed_size)
    assert sf.dtype == torch.float32 and bool(((sf >= 1.0) & (sf <= 7.0)).all())
    for index, sample in enumerate(samples):
        single = simulator.sample(sample["rgb"][None], seed=[sample["address"]],
                                  source_linear=True, provider=sample["provider"])
        assert torch.equal(sf[index], single["support_frames"][0])
    # Single-provider subpixel_clean path also preserves support_frames bitwise.
    sub_only = [dict(rgb=natural[0]["rgb"], address=0, provider="subpixel_clean")]
    single_batch, _ = data.assemble_batch(sub_only, simulator, torch.device("cpu"))
    expected_single = simulator.sample(natural[0]["rgb"][None], seed=[0], source_linear=True, provider="subpixel_clean")
    assert torch.equal(single_batch["support_frames"], expected_single["support_frames"])
