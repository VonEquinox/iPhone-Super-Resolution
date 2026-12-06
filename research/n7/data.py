"""Addressed source reads on workers; simulation stays on the training device."""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader, Dataset

from . import registered
from .evidence import KEYS, validate


SUPERVISION = ("target", "target_valid", "camera_to_linear", "sigma_alpha", "sigma_beta",
               "white", "confidence_target", "confidence_valid", "offset_target_limited", "offset_valid")
ADDRESS_LIMIT = 1 << 62


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _splitmix64(value):
    mask = 2**64 - 1
    value = (value + 0x9E3779B97F4A7C15) & mask
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9 & mask
    value = (value ^ (value >> 27)) * 0x94D049BB133111EB & mask
    return value ^ (value >> 31)


def address_seed(run_seed, step, slot):
    """Keep the low 62 mixed bits in the training half of the address space."""
    if min(step, slot) < 0:
        raise ValueError("step and slot must be nonnegative")
    value = _splitmix64(_splitmix64(run_seed) ^ (step * 0xD1342543DE82EF95))
    return _splitmix64(value ^ (slot * 0xA24BAED4963EE407)) & (ADDRESS_LIMIT - 1)


def batch_addresses(run_seed, step, batch_size):
    return [address_seed(run_seed, step, slot) for slot in range(batch_size)]


def require_training_addresses(addresses):
    """Validate sample IDs before crossing into the simulator."""
    for address in addresses:
        if not 0 <= address < ADDRESS_LIMIT:
            raise ValueError(f"Training sample address {address} is outside [0, {ADDRESS_LIMIT})")


def parse_registration_mix(spec):
    weights = {}
    for item in spec.split(","):
        name, separator, text = item.strip().partition(":")
        if not separator or name not in {"model", "ideal", "subpixel_clean", "external"} or name in weights:
            raise ValueError("registration mix requires distinct model/ideal/subpixel_clean/external provider:weight entries")
        weight = float(text)
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("registration weights must be finite and nonnegative")
        weights[name] = weight
    total = sum(weights.values())
    if not math.isfinite(total) or total <= 0:
        raise ValueError("registration weights must have a finite positive sum")
    return tuple((name, weight / total) for name, weight in sorted(weights.items()) if weight)


def choose_registration(mix, address, registered_fraction=0.):
    if _splitmix64(address ^ 0x8A5CD789) / 2**64 < registered_fraction:
        return "external"
    threshold = _splitmix64(address ^ 0xD6E8FEB86659FD93) / 2**64
    for name, weight in mix:
        threshold -= weight
        if threshold < 0:
            return name
    return mix[-1][0]


def _inside(root, path):
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"data path escapes its root: {path}")
    return resolved


def route_data():
    if importlib.util.find_spec("route_b") is None:
        tools = Path(__file__).resolve().parents[2] / "GlassCam-SR-Context" / "tools"
        sys.path.insert(0, str(tools))
    from route_b.data import mixed
    return mixed


def srgb_to_linear(rgb):
    return torch.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055).pow(2.4))


class MixedSourceDataset(Dataset):
    def __init__(self, root, manifest, *, source_side, seed=0, verify_hashes=False):
        mixed = route_data()
        document = json.loads(Path(manifest).read_text())
        if document.get("schema") != mixed.NATIVE_SCHEMA:
            raise ValueError("N7 training requires a v2 mixed source manifest")
        self.sources = mixed.MixedPatchDataset(
            root, document, "train", source_side=source_side, sample_count=ADDRESS_LIMIT,
            seed=seed, verify_hashes=verify_hashes)

    def __len__(self):
        return len(self.sources)

    def __getitem__(self, address):
        sample = self.sources[address]
        if not sample["source_linear"]:
            sample = dict(sample, rgb=srgb_to_linear(sample["rgb"]), source_linear=True)
        elif not bool(sample["rgb"].any()):
            raise ValueError("PixelShift selected an all-black native crop")
        return sample


def data_identity(root, manifest, *, source_sides=(), verify_pixels=False, deadline=None):
    document = json.loads(Path(manifest).read_text())
    root = Path(root).resolve()
    if document.get("schema") != route_data().NATIVE_SCHEMA:
        raise ValueError("N7 training requires a v2 mixed source manifest")
    shifts = document["sources"]["pixelshift200"]
    shift_manifest = _inside(root, shifts["manifest_path"])
    cache = json.loads(shift_manifest.read_text())
    div = document["sources"]["div2k"]
    used = [entry for entry in div["manifest"]["entries"] if entry["partition"] == "train"
            and source_sides and min(entry["size"]) >= min(source_sides)]
    contents = {}
    for partition in ("train", "valid", "test"):
        entry = cache["partitions"][partition]
        path = _inside(_inside(root, shifts["root"]), entry["pixel_file"])
        contents[str(path.relative_to(root))] = entry["pixel_sha256"]
    for entry in used:
        path = _inside(_inside(root, div["root"]), entry["path"])
        contents[str(path.relative_to(root))] = entry["sha256"]
    if verify_pixels:
        for name, expected in sorted(contents.items()):
            if deadline is not None:
                deadline()
            actual = file_sha256(_inside(root, name))
            if actual != expected:
                raise ValueError(f"Data pixel SHA-256 differs: {name} (expected {expected}, got {actual})")
    identity = dict(mixed_manifest_sha256=file_sha256(manifest),
                    pixelshift_manifest_sha256=file_sha256(shift_manifest),
                    div2k_manifest_sha256=div["manifest_sha256"],
                    pixels=dict(sha256=canonical_sha256(contents), pixelshift_files=3, div2k_files=len(used)))
    if "quality_selection" in shifts:
        identity["pixelshift_quality_sha256"] = file_sha256(_inside(root, shifts["quality_selection"]["path"]))
    return identity


class RegisteredEvidenceDataset(Dataset):
    """Read the frontend side of published training pairs on demand."""

    def __init__(self, directory, config, *, index_sha256=None):
        self.root = Path(directory)
        self.config = config
        index = self.root / "index.json"
        if index_sha256 is not None and file_sha256(index) != index_sha256:
            raise ValueError(f"Registered training index changed after startup: {self.root}")
        self.entries = [entry for entry in registered._read_index(self.root, "train")
                        if entry["native_size"] == config.native_size and entry["registration"] == "frontend"]
        if index_sha256 is not None and file_sha256(index) != index_sha256:
            raise ValueError(f"Registered training index changed after startup: {self.root}")
        if not self.entries:
            raise ValueError(f"{self.root} has no registered samples for native size {config.native_size}")

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, address):
        entry = self.entries[address % len(self)]
        path = self.root / entry["file"]
        registered._verify_file(path, entry)
        batch = registered.load_sample(path)
        registered._validate_receipt(batch, entry)
        sample = {key: batch[key][0] for key in (*KEYS, *SUPERVISION)}
        if "support_frames" in batch:
            sample["support_frames"] = batch["support_frames"][0]
        sample.update(source_origin=batch["source_origin"], full_size=batch["full_size"],
                      labels={key: value.squeeze(0) for key, value in batch["labels"].items()})
        _validate_registered(sample, self.config, path)
        return dict(evidence=sample, source_family="registered", source_id=entry["sample_id"])


def registered_identity(directory, *, partition="train"):
    if directory is None:
        return None
    root = Path(directory)
    index = root / "index.json"
    entries = registered._read_index(root, partition)
    digest = file_sha256(index)
    for entry in entries:
        registered._verify_file(root / entry["file"], entry)
    if registered._read_index(root, partition) != entries or file_sha256(index) != digest:
        raise ValueError(f"Registered {partition} index changed during startup: {root}")
    return dict(index_sha256=digest, partition=partition)


def uses_registered(args):
    return "external" in dict(args.registration_mix_parsed)


def _validate_registered(sample, config, path):
    size, cells = config.observed_size, config.observed_size // 2
    shapes = dict(raw=(7, size, size), target=(3, 2 * size, 2 * size),
                  target_valid=(3, 2 * size, 2 * size), camera_to_linear=(3, 3),
                  sigma_alpha=(3,), sigma_beta=(3,), white=(3,),
                  confidence_target=(7, 3, cells, cells), confidence_valid=(7, 3, cells, cells),
                  offset_target_limited=(7, 2, cells, cells), offset_valid=(7, 1, cells, cells))
    for key, shape in shapes.items():
        actual = tuple(sample[key].shape)
        if actual != shape and not (key in {"target_valid", "confidence_valid"} and
                                    actual == (*shape[:-3], 1, *shape[-2:])):
            raise ValueError(f"{path} has invalid shape for {key}: {actual}")
    validate({**{key: sample[key][None] for key in KEYS}, "source_origin": sample["source_origin"]})
    for key in (*KEYS, *SUPERVISION):
        tensor = sample[key]
        if key.endswith("_valid"):
            valid = tensor.dtype == torch.bool
        elif key == "cfa":
            valid = sorted(tensor.tolist()) == [0, 1, 1, 2]
        elif key == "kinds":
            valid = bool((tensor <= 4).all())
        else:
            valid = tensor.dtype == torch.float32 and bool(torch.isfinite(tensor).all())
            if key in {"reliability", "confidence_target"}:
                valid &= bool(((tensor >= 0) & (tensor <= 1)).all())
            if key in {"noise_alpha", "noise_beta", "sigma_alpha", "sigma_beta", "white", "target"}:
                valid &= bool((tensor > 0 if key == "white" else tensor >= 0).all())
            if key == "offset_target_limited":
                valid &= bool((tensor.abs() <= .5).all())
        if not valid:
            raise ValueError(f"{path} has invalid dtype or values for {key}")
    labels = sample["labels"]
    if (not {"night", "family"}.issubset(labels) or
            any(value.ndim != 0 or value.dtype not in (torch.bool, torch.int32, torch.int64)
                for key, value in labels.items() if key != "display_gain") or labels["night"].dtype != torch.bool
            or labels["family"].dtype == torch.bool or not 0 <= int(labels["family"]) < 4):
        raise ValueError(f"{path} has invalid labels")
    if (sample["full_size"] != config.sensor_size
            or any(origin % 32 or origin < 0 or origin + size > full
                   for origin, full in zip(sample["source_origin"], sample["full_size"]))):
        raise ValueError(f"{path} has incompatible registered geometry")


@dataclass(frozen=True)
class DataSchedule:
    batch_256: int
    batch_512: int
    large_every: int = 4

    def __post_init__(self):
        if min(self.batch_256, self.batch_512, self.large_every) < 1:
            raise ValueError("batch sizes and large_every must be positive")

    def native_size(self, step):
        """Return the schedule lane for a zero-based update address."""
        return 512 if (step + 1) % self.large_every == 0 else 256

    def batch_size(self, step):
        return self.batch_512 if self.native_size(step) == 512 else self.batch_256

    def seen(self, updates):
        large = updates // self.large_every
        return large * self.batch_512 + (updates - large) * self.batch_256


class AddressedDataset(Dataset):
    def __init__(self, natural, registered, mix, registered_fraction):
        self.natural, self.registered = natural, registered
        self.mix, self.registered_fraction = mix, registered_fraction

    def __getitem__(self, address):
        provider = choose_registration(self.mix, address, self.registered_fraction)
        source = self.registered if provider == "external" else self.natural
        return dict(source[address], address=address, provider=provider)


def _samples(batch):
    return batch


@dataclass(frozen=True)
class AddressBatchSampler:
    steps: range | tuple
    seed: int
    batch_size: int

    def __iter__(self):
        return (batch_addresses(self.seed, step, self.batch_size) for step in self.steps)

    def __len__(self):
        return len(self.steps)


def _addressed_loader(dataset, steps, *, seed, batch_size, workers, pin_memory):
    batches = AddressBatchSampler(steps, seed, batch_size)
    return DataLoader(dataset, batch_sampler=batches, num_workers=workers,
                      pin_memory=pin_memory, collate_fn=_samples,
                      generator=torch.Generator().manual_seed(0),
                      **(dict(multiprocessing_context="spawn", persistent_workers=True) if workers else {}))


def make_loaders(args, configs, first, end, *, pin_memory, schedule=None, registered=None):
    schedule = schedule or DataSchedule(args.batch_256, args.batch_512, args.large_every)
    result = {}
    directory = getattr(args, "registered_train", getattr(args, "registered_set", None))
    for lane, config in configs.items():
        steps = tuple(step for step in range(first, end) if schedule.native_size(step) == lane)
        if not steps:
            continue
        needs_natural = args.registered_fraction < 1 and any(
            name != "external" for name, _ in args.registration_mix_parsed)
        natural = (MixedSourceDataset(args.data, args.mixed_manifest, source_side=config.source_side,
                                      seed=args.seed) if needs_natural else None)
        external = (RegisteredEvidenceDataset(directory, config, index_sha256=(registered or {}).get("index_sha256"))
                    if uses_registered(args) else None)
        dataset = AddressedDataset(natural, external, args.registration_mix_parsed, args.registered_fraction)
        result[lane] = iter(_addressed_loader(dataset, steps, seed=args.seed, batch_size=schedule.batch_size(steps[0]),
                                              workers=args.workers, pin_memory=pin_memory))
    return result


def step_origin(config, seed, step):
    from .simulate import roi_origin

    return roi_origin(roi_seed(seed, step), config)


def roi_seed(seed, step):
    return address_seed(seed ^ 0xBF58476D1CE4E5B9, step, 0)


def step_simulator(simulator, seed, step):
    config = simulator.config
    local = copy(simulator)
    local.config = replace(config, source_origin=step_origin(config, seed, step))
    return local


def check_registration_metadata(sample, expected_sha256):
    """Require the simulator's first sample to identify the requested calibration."""
    if expected_sha256 is not None:
        actual = sample.get("metadata", {}).get("registration_calibration_sha256")
        if actual != expected_sha256.lower():
            raise ValueError(f"Sample metadata registration_calibration_sha256 mismatch: "
                             f"expected {expected_sha256.lower()}, got {actual!r}")


def _stack_source(samples, indices, device):
    tensors = [samples[index]["rgb"] for index in indices]
    if device.type == "cuda" and all(tensor.is_pinned() for tensor in tensors):
        return torch.stack([tensor.to(device, non_blocking=True) for tensor in tensors])
    return torch.stack(tensors).to(device, non_blocking=True)


def assemble_batch(samples, simulator, device, *, registration_sha256=None):
    """Assemble provider groups and restore the original order before loss reduction."""
    providers = dict.fromkeys(sample["provider"] for sample in samples)
    if "external" not in providers:
        groups = []
        for provider in providers:
            indices = [index for index, sample in enumerate(samples) if sample["provider"] == provider]
            addresses = [samples[index]["address"] for index in indices]
            require_training_addresses(addresses)
            source = _stack_source(samples, indices, device)
            result = simulator.sample(source, seed=addresses, source_linear=True, provider=provider)
            if registration_sha256 is not None:
                check_registration_metadata(result, registration_sha256)
                registration_sha256 = None
            if len(providers) == 1:
                batch = {key: result[key] for key in (*KEYS, *SUPERVISION, "source_origin", "full_size")}
                if "support_frames" in result:
                    batch["support_frames"] = result["support_frames"]
                labels = result["labels"]
                batch["labels"] = {key: labels[key] for key in ("night", "family")}
                if "display_gain" in result:
                    labels = dict(labels, display_gain=result["display_gain"])
                return batch, [{key: value[slot] for key, value in labels.items()} for slot in range(len(samples))]
            groups.append((indices, result))
            del source
        first_origin, first_full = groups[0][1]["source_origin"], groups[0][1]["full_size"]
        for _, result in groups[1:]:
            if result["source_origin"] != first_origin or result["full_size"] != first_full:
                raise ValueError("Cannot collate registered and simulated evidence with different physical geometry")
        group_indices = [torch.tensor(indices, device=device, dtype=torch.long) for indices, _ in groups]
        total = len(samples)
        batch = {}
        tensor_keys = (*KEYS, *SUPERVISION) + (("support_frames",) if all("support_frames" in res for _, res in groups) else ())
        for key in tensor_keys:
            template = groups[0][1][key]
            merged = template.new_empty((total, *template.shape[1:]))
            for index_tensor, (_, result) in zip(group_indices, groups):
                merged.index_copy_(0, index_tensor, result[key])
            batch[key] = merged
        batch["labels"] = {}
        for key in ("night", "family"):
            template = groups[0][1]["labels"][key]
            merged = template.new_empty((total, *template.shape[1:]))
            for index_tensor, (_, result) in zip(group_indices, groups):
                merged.index_copy_(0, index_tensor, result["labels"][key])
            batch["labels"][key] = merged
        row_labels = [None] * total
        for indices, result in groups:
            labels = result["labels"]
            if "display_gain" in result:
                labels = dict(labels, display_gain=result["display_gain"])
            for slot, index in enumerate(indices):
                row_labels[index] = {key: value[slot] for key, value in labels.items()}
        batch.update(source_origin=first_origin, full_size=first_full)
        return batch, row_labels
    rows = [None] * len(samples)
    for provider in providers:
        indices = [index for index, sample in enumerate(samples) if sample["provider"] == provider]
        addresses = [samples[index]["address"] for index in indices]
        require_training_addresses(addresses)
        if provider == "external":
            for index in indices:
                rows[index] = samples[index]["evidence"]
            continue
        source = _stack_source(samples, indices, device)
        result = simulator.sample(source, seed=addresses, source_linear=True, provider=provider)
        if registration_sha256 is not None:
            check_registration_metadata(result, registration_sha256)
            registration_sha256 = None
        for slot, index in enumerate(indices):
            rows[index] = {key: result[key][slot] for key in (*KEYS, *SUPERVISION)}
            if "support_frames" in result:
                rows[index]["support_frames"] = result["support_frames"][slot]
            rows[index].update(labels={key: value[slot] for key, value in result["labels"].items()},
                               source_origin=result["source_origin"], full_size=result["full_size"])
            if "display_gain" in result:
                rows[index]["labels"]["display_gain"] = result["display_gain"][slot]
        del result, source
    for row in rows:
        if (row["source_origin"] != rows[0]["source_origin"] or row["full_size"] != rows[0]["full_size"]):
            raise ValueError("Cannot collate registered and simulated evidence with different physical geometry")
        row["target_valid"] = row["target_valid"].expand_as(row["target"])
        row["confidence_valid"] = row["confidence_valid"].expand_as(row["confidence_target"])
    tensor_keys = (*KEYS, *SUPERVISION) + (("support_frames",) if all("support_frames" in row for row in rows) else ())
    batch = {key: torch.stack([row[key].to(device, non_blocking=True) for row in rows])
             for key in tensor_keys}
    batch["labels"] = {key: torch.stack([row["labels"][key].to(device, non_blocking=True) for row in rows])
                       for key in ("night", "family")}
    batch.update(source_origin=rows[0]["source_origin"], full_size=rows[0]["full_size"])
    return batch, [row["labels"] for row in rows]
