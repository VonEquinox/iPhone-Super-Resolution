"""Persistent paired validation samples for the real registration front end.

index.json uses {"schema": SCHEMA, "partition": ..., "samples": [...]} in receipt order.
load_set attaches each receipt as registration_info. The NPZ payload itself
is an assemble result. Custom ADC levels belong in metadata as native_black
and native_white. RAW is reconstructed in the supplied per-phase white units.
capture_sha256 binds the acquisition package and is mirrored into metadata.
For generated samples cropped from a larger capture, metadata keeps the
original capture_source_origin and capture_native_size.
"""
from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np
import torch


SCHEMA = "n7-registered-set-v2"
GENERATED_PREFIX = "n7.scenes.make_scenes:"
GENERATED_VALID_SEEDS = (2**62 + 30_000_000, 2**62 + 40_000_000)
_GENERATED_PARAMETERS = {"family", "recipe", "light", "motion", "seed",
                         "source_origin", "full_size", "native_size"}
_REQUIRED_CALIBRATION = {"camera.json", "noise.json", "motion.json", "registration.json", "frontend_build"}
_NPZ_SCHEMA = "n7-registered-valid-v1"
_RECEIPT_FIELDS = ("sample_id", "pair", "capture_sha256", "registration", "light", "scene_family",
                   "motion", "native_size", "source", "recipe", "calibration_hashes")
_IGNORED_PAIR_KEYS = {
    "flow", "reliability", "confidence_target", "confidence_valid",
    "offset_target", "offset_target_limited", "offset_valid",
    "offset_directional_snr", "radiometric_bias2",
    "radiometric_variance", "placement_bias2_before", "frame_trust",
    "geometric_trust",
}
_IGNORED_PAIR_PATHS = {
    "metadata/sample_id", "metadata/pair", "metadata/registration",
    "registration_info", "registration_metadata/provider",
}


class RegisteredError(ValueError):
    """Raised when a registered sample or its index is invalid."""


class DurabilityUnconfirmed(RegisteredError):
    """A final path is visible, but syncing its parent failed."""

    def __init__(self, path):
        self.path = Path(path)
        super().__init__(f"published but durability unconfirmed: {self.path}")


def _tensor_bytes(value):
    flat = value.detach().resolve_conj().resolve_neg().cpu().reshape(-1).contiguous()
    if flat.stride(0) != 1:
        flat = torch.empty(flat.shape, dtype=flat.dtype).copy_(flat)
    return memoryview(flat.view(torch.uint8).numpy())


def sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_value(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not np.isfinite(value):
            raise RegisteredError("metadata contains a nonfinite float")
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        raise RegisteredError("metadata tensors must be stored as tensor fields")
    if isinstance(value, tuple):
        return {"kind": "tuple", "items": [_json_value(item) for item in value]}
    if isinstance(value, list):
        return {"kind": "list", "items": [_json_value(item) for item in value]}
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise RegisteredError("sample dictionaries must use string keys")
        return {"kind": "dict", "items": {key: _json_value(item) for key, item in value.items()}}
    raise RegisteredError(f"unsupported sample value {type(value).__name__}")


def _restore_json(value):
    if isinstance(value, dict) and value.keys() == {"kind", "items"}:
        if value["kind"] == "tuple":
            return tuple(_restore_json(item) for item in value["items"])
        if value["kind"] == "list":
            return [_restore_json(item) for item in value["items"]]
        if value["kind"] == "dict":
            return {key: _restore_json(item) for key, item in value["items"].items()}
    return value


def _encode(value, path, arrays, specs):
    if isinstance(value, torch.Tensor):
        value = value.detach().resolve_conj().resolve_neg().cpu().contiguous()
        array_name = f"array_{len(arrays):05d}"
        arrays[array_name] = value.numpy()
        specs[path] = dict(kind="tensor", array=array_name, dtype=str(value.numpy().dtype),
                           shape=list(value.shape))
        return
    if isinstance(value, dict):
        specs[path] = dict(kind="dict", keys=list(value))
        for key, item in value.items():
            if not isinstance(key, str) or not key or "/" in key:
                raise RegisteredError(f"invalid dictionary key at {path}: {key!r}")
            _encode(item, f"{path}/{key}" if path else key, arrays, specs)
        return
    if isinstance(value, (list, tuple)):
        specs[path] = dict(kind="tuple" if isinstance(value, tuple) else "list", length=len(value))
        for index, item in enumerate(value):
            _encode(item, f"{path}/{index}" if path else str(index), arrays, specs)
        return
    specs[path] = dict(kind="value", value=_json_value(value))


def _decode(path, specs, arrays, device):
    spec = specs[path]
    kind = spec["kind"]
    if kind == "tensor":
        array = arrays[spec["array"]]
        if str(array.dtype) != spec["dtype"] or list(array.shape) != spec["shape"]:
            raise RegisteredError(f"array contract differs at {path}")
        value = torch.from_numpy(np.array(array, copy=True))
        return value.to(device) if device is not None else value
    if kind == "value":
        return _restore_json(spec["value"])
    if kind in ("list", "tuple"):
        values = [_decode(f"{path}/{index}" if path else str(index), specs, arrays, device)
                  for index in range(spec["length"])]
        return tuple(values) if kind == "tuple" else values
    if kind == "dict":
        return {key: _decode(f"{path}/{key}" if path else key, specs, arrays, device)
                for key in spec["keys"]}
    raise RegisteredError(f"unknown field kind {kind!r} at {path}")


def _validate_batch(sample):
    if not isinstance(sample, dict) or "raw" not in sample:
        raise RegisteredError("sample must be a dictionary containing raw")
    raw = sample["raw"]
    if not isinstance(raw, torch.Tensor) or raw.ndim != 4 or raw.shape[0] != 1:
        raise RegisteredError("raw must have shape [1,F,H,W]")
    required = ("kinds", "flow", "reliability", "noise_alpha", "noise_beta", "cfa",
                "target", "target_valid", "camera_to_linear", "sigma_alpha",
                "sigma_beta", "white", "confidence_target", "confidence_valid",
                "offset_target", "offset_target_limited", "offset_valid", "source_origin",
                "full_size", "labels", "highlight_mask", "reference_mask", "occlusion_alpha",
                "metadata")
    missing = [key for key in required if key not in sample]
    if missing:
        raise RegisteredError("sample is missing fields: " + ", ".join(missing))
    for key, value in sample.items():
        if isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] != 1:
            raise RegisteredError(f"tensor {key} must have batch dimension 1")
    _, frames, height, width = raw.shape
    if raw.dtype != torch.float32 or min(frames, height, width) <= 0 or height % 2 or width % 2:
        raise RegisteredError("raw must be float32 with even native dimensions")
    shape = (1, frames)
    cells = (height // 2, width // 2)
    contracts = dict(
        kinds=(raw.shape, torch.uint8), flow=(shape + ((height + 15) // 16, (width + 15) // 16, 2), torch.float32),
        reliability=(shape + cells, torch.float32), noise_alpha=(shape + (4,), torch.float32),
        noise_beta=(shape + (4,), torch.float32), cfa=((1, 4), torch.int64),
        target=((1, 3, 2 * height, 2 * width), torch.float32),
        target_valid=((1, 3, 2 * height, 2 * width), torch.bool),
        camera_to_linear=((1, 3, 3), torch.float32), sigma_alpha=((1, 3), torch.float32),
        sigma_beta=((1, 3), torch.float32), white=((1, 3), torch.float32),
        confidence_target=(shape + (3,) + cells, torch.float32),
        confidence_valid=(shape + (3,) + cells, torch.bool),
        offset_target=(shape + (2,) + cells, torch.float32),
        offset_target_limited=(shape + (2,) + cells, torch.float32),
        offset_valid=(shape + (1,) + cells, torch.bool),
        highlight_mask=((1, 1, 2 * height, 2 * width), torch.bool),
        reference_mask=((1, 1, 2 * height, 2 * width), torch.bool),
        occlusion_alpha=(raw.shape, torch.float32))
    for name, (size, dtype) in contracts.items():
        value = sample[name]
        if not isinstance(value, torch.Tensor) or value.shape != size or value.dtype != dtype:
            raise RegisteredError(f"{name} shape/dtype differs from simulator contract")
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise RegisteredError(f"nonfinite sample field {name}")
    if not isinstance(sample["metadata"], dict) or not isinstance(sample["labels"], dict):
        raise RegisteredError("metadata and labels must be dictionaries")
    if not torch.isfinite(raw).all():
        raise RegisteredError("nonfinite sample field raw")


def _adc_scale(sample):
    meta = sample["metadata"]
    black, white = meta.get("native_black", 2112), meta.get("native_white", 16380)
    if type(black) is not int or type(white) is not int or not 0 <= black < white < 2**14:
        raise RegisteredError("invalid 14-bit ADC levels")
    height, width = sample["raw"].shape[-2:]
    phase = torch.arange(height)[:, None] % 2 * 2 + torch.arange(width)[None, :] % 2
    scale = sample["white"].cpu().gather(1, sample["cfa"].cpu())[:, phase][:, None]
    return black, white - black, scale


def save_sample(path, sample):
    """Save a batch-one quantized capture with lossless 14-bit RAW codes."""
    _validate_batch(sample)
    sample = _with_capture_digest(sample)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    fields = {}
    black, span, scale = _adc_scale(sample)
    raw = sample["raw"].detach().cpu()
    codes = (raw / scale * span + black).round()
    decoded = ((codes - black) / span) * scale
    if (not torch.equal(raw.view(torch.int32), decoded.view(torch.int32))
            or not bool(((codes >= 0) & (codes <= black + span)).all())):
        raise RegisteredError("raw is not exactly representable by its 14-bit ADC contract")
    _encode(dict(sample, raw=codes.to(torch.uint16)), "", arrays, fields)
    specs = {"schema": _NPZ_SCHEMA, "root": "", "fields": fields}
    arrays["__meta__"] = np.asarray(json.dumps(specs, sort_keys=True, allow_nan=False))
    if os.path.lexists(path):
        raise FileExistsError(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        staging = Path(stream.name)
    try:
        with staging.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(staging, path)
    finally:
        staging.unlink()
    _confirm_parent(path)
    return path


def load_sample(path, device=None):
    """Load and validate one sample written by :func:`save_sample`."""
    path = Path(path)
    if path.is_symlink():
        raise RegisteredError(f"symbolic link is not a registered sample: {path}")
    try:
        archive = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as error:
        raise RegisteredError(f"cannot read registered sample {path}") from error
    with archive:
        if "__meta__" not in archive.files:
            raise RegisteredError(f"registered sample has no metadata: {path}")
        try:
            specs = json.loads(str(archive["__meta__"]))
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            raise RegisteredError(f"invalid registered metadata: {path}") from error
        if not isinstance(specs, dict) or specs.get("schema") != _NPZ_SCHEMA or specs.get("root") != "":
            raise RegisteredError(f"unsupported registered sample schema: {path}")
        arrays = {name: archive[name] for name in archive.files if name != "__meta__"}
        try:
            sample = _decode("", specs["fields"], arrays, None)
            if sample["raw"].dtype != torch.uint16:
                raise RegisteredError("expected uint16 storage for 14-bit RAW")
            black, span, scale = _adc_scale(sample)
            if (sample["raw"].to(torch.int32) > black + span).any():
                raise RegisteredError("RAW code exceeds ADC white")
            sample["raw"] = ((sample["raw"].float() - black) / span) * scale
            _validate_batch(sample)
            if "capture_sha256" not in sample["metadata"]:
                raise RegisteredError("missing capture_sha256 in NPZ metadata")
            sample = _with_capture_digest(sample)
        except (KeyError, TypeError, RuntimeError, ValueError) as error:
            raise RegisteredError(f"invalid registered sample {path}: {error}") from error
    return _on_device(sample, device)


def _on_device(value, device):
    if device is None:
        return value
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _on_device(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_on_device(item, device) for item in value)
    return value


def _digest(value):
    return (isinstance(value, str) and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _strict_json(payload):
    def fields(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError("duplicate JSON key")
        return result

    return json.loads(payload, object_pairs_hook=fields)


def _generated_parameters(identity):
    if not isinstance(identity, str) or not identity.startswith(GENERATED_PREFIX):
        raise RegisteredError("invalid generated source prefix")
    encoded = identity[len(GENERATED_PREFIX):]
    try:
        obj = _strict_json(encoded)
        canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (ValueError, TypeError) as error:
        raise RegisteredError(f"invalid generated source JSON: {error}") from error
    if not isinstance(obj, dict) or obj.keys() != _GENERATED_PARAMETERS or canonical != encoded:
        raise RegisteredError("generated source ID requires canonical JSON with exactly the generator parameters")
    seed = obj["seed"]
    lower, upper = GENERATED_VALID_SEEDS
    if type(seed) is not int or not lower <= seed < upper:
        raise RegisteredError("generated source seed is outside the valid integer interval")
    return obj


def load_generated_sources(path, *, sha256) -> dict:
    """Load an independently approved receipt and return entries for verify_sources."""
    try:
        contents = Path(path).read_bytes()
        if not _digest(sha256) or hashlib.sha256(contents).hexdigest() != sha256:
            raise RegisteredError(f"generated source receipt SHA-256 mismatch: {path}")
        receipt = _strict_json(contents)
    except (OSError, ValueError) as error:
        raise RegisteredError(f"cannot verify generated source receipt {path}: {error}") from error
    interval = receipt.get("seed_interval") if isinstance(receipt, dict) else None
    if (not isinstance(receipt, dict) or receipt.get("schema") != "n7-generated-sources-v1"
            or receipt.get("generator") != GENERATED_PREFIX[:-1]
            or interval != list(GENERATED_VALID_SEEDS) or any(type(seed) is not int for seed in interval)
            or not isinstance(receipt.get("entries"), list)):
        raise RegisteredError(f"invalid generated source receipt header: {path}")
    trusted = {}
    for index, row in enumerate(receipt["entries"]):
        try:
            if (not isinstance(row, dict)
                    or row.keys() != {"id", "sha256", "partition", "scene", "seed", "capture_sha256"}):
                raise RegisteredError("invalid generated receipt entry fields")
            seed = _generated_parameters(row["id"])["seed"]
            if (row["partition"] != "valid" or row["scene"] != row["id"]
                    or not _digest(row["sha256"]) or not _digest(row["capture_sha256"])):
                raise RegisteredError("invalid generated receipt source, partition, scene or hash")
            if type(row["seed"]) is not int or row["seed"] != seed:
                raise RegisteredError("generated receipt seed differs from source ID")
            key = "generated", row["id"]
            if key in trusted:
                raise RegisteredError("duplicate generated source ID")
            trusted[key] = {field: row[field] for field in ("partition", "scene", "sha256", "capture_sha256")}
        except RegisteredError as error:
            raise RegisteredError(f"{path}: generated receipt entry {index}: {error}") from error
    return trusted


def _index_entry(entry, partition):
    required = ("file", "sha256", *_RECEIPT_FIELDS)
    if not isinstance(entry, dict):
        raise RegisteredError("index entry must be a dictionary")
    missing = [key for key in required if key not in entry]
    if missing:
        raise RegisteredError("index entry missing fields: " + ", ".join(missing))
    if entry["registration"] not in ("frontend", "model"):
        raise RegisteredError("registration must be frontend or model")
    source = entry["source"]
    if (not isinstance(source, dict) or source.keys() != {"family", "id", "sha256", "partition", "scene"}
            or source["family"] not in ("div2k", "pixelshift", "flickr2k", "generated")
            or not all(isinstance(source[key], str) and source[key] for key in ("id", "scene"))
            or (source["family"] != "pixelshift" and source["scene"] != source["id"])
            or not _digest(source["sha256"])):
        raise RegisteredError(f"invalid source record for {entry['sample_id']}")
    if source["family"] == "generated":
        if partition != "valid" or source["partition"] != "valid":
            raise RegisteredError(f"generated source requires valid partition: {entry['sample_id']}")
        try:
            _generated_parameters(source["id"])
        except RegisteredError as error:
            raise RegisteredError(f"{entry['sample_id']}: {error}") from error
    if source["partition"] != partition:
        raise RegisteredError(f"registered sample {entry['sample_id']} is not from {partition}")
    if type(entry["native_size"]) is not int or entry["native_size"] <= 0:
        raise RegisteredError(f"invalid native size for {entry['sample_id']}")
    calibration = entry["calibration_hashes"]
    if not isinstance(calibration, dict):
        raise RegisteredError(f"invalid calibration hashes for {entry['sample_id']}")
    if "loss.json" in calibration:
        raise RegisteredError(f"loss.json has been removed from registered calibration_hashes: {entry['sample_id']}")
    missing = _REQUIRED_CALIBRATION - calibration.keys()
    extra = calibration.keys() - (_REQUIRED_CALIBRATION | {"optics.json"})
    if missing or extra:
        raise RegisteredError(f"invalid calibration keys for {entry['sample_id']}: "
                              f"missing={sorted(missing)} extra={sorted(extra)}")
    for key in ("file", "light", "scene_family", "motion", "recipe", "sha256"):
        if not isinstance(entry[key], str) or not entry[key]:
            raise RegisteredError(f"invalid index {key} for {entry['sample_id']}")
    if Path(entry["file"]).name != entry["file"] or not entry["file"].endswith(".npz"):
        raise RegisteredError(f"invalid NPZ name {entry['file']}")
    if entry["light"] not in ("night", "day"):
        raise RegisteredError(f"invalid light for {entry['sample_id']}")
    if any(type(entry[key]) not in (str, int) for key in ("sample_id", "pair")):
        raise RegisteredError("sample_id and pair must be strings or integers")
    for key, digest in (("sha256", entry["sha256"]), ("capture_sha256", entry["capture_sha256"]),
                        *calibration.items()):
        if not _digest(digest):
            raise RegisteredError(f"invalid SHA-256 for {entry['sample_id']}: {key}")
    return entry


def _read_index(directory, partition=None):
    directory = Path(directory)
    index_path = directory / "index.json"
    if directory.is_symlink() or index_path.is_symlink():
        raise RegisteredError(f"symbolic link in registered set: {index_path}")
    if not index_path.is_file():
        raise RegisteredError(f"registered index is missing: {index_path}")
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise RegisteredError(f"cannot read registered index: {index_path}") from error
    if not isinstance(index, dict) or index.get("schema") != SCHEMA or not isinstance(index.get("samples"), list):
        raise RegisteredError(f"invalid registered index schema: {index_path}")
    actual_partition = index.get("partition")
    if actual_partition not in ("train", "valid") or (partition is not None and actual_partition != partition):
        raise RegisteredError(f"registered index partition {actual_partition!r}, expected {partition!r}: {index_path}")
    entries = [_index_entry(entry, actual_partition) for entry in index["samples"]]
    if not entries:
        raise RegisteredError("registered index contains no samples")
    names = [entry["file"] for entry in entries]
    if len(set(names)) != len(names):
        raise RegisteredError("registered index contains duplicate files")
    ids = [entry["sample_id"] for entry in entries]
    if len(set(ids)) != len(ids):
        raise RegisteredError("registered index contains duplicate sample IDs")
    indexed = {"index.json", *names}
    actual = set()
    for path in directory.iterdir():
        if path.is_symlink() or not path.is_file():
            raise RegisteredError(f"invalid registered directory entry: {path}")
        actual.add(path.name)
    if actual != indexed:
        raise RegisteredError(f"registered file set differs from index in {directory}: "
                              f"missing={sorted(indexed - actual)} extra={sorted(actual - indexed)}")
    return entries


def _with_capture_digest(sample):
    metadata = sample["metadata"]
    digest = sample.get("capture_sha256")
    if not _digest(digest):
        raise RegisteredError(f"missing or invalid capture_sha256 for {metadata.get('sample_id', 'sample')}")
    if metadata.get("capture_sha256", digest) != digest:
        raise RegisteredError(f"capture_sha256 differs from metadata for {metadata.get('sample_id', 'sample')}")
    return dict(sample, capture_sha256=digest, metadata=dict(metadata, capture_sha256=digest))


def _validate_generated_geometry(sample, entry):
    parameters = _generated_parameters(entry["source"]["id"])
    metadata = sample["metadata"]
    seed = metadata.get("seed")
    if isinstance(seed, torch.Tensor):
        seed = seed.item() if seed.numel() == 1 and seed.dtype == torch.int64 else None
    if type(seed) is not int or seed != parameters["seed"]:
        raise RegisteredError(f"generated source seed differs from capture sample={entry['sample_id']}")
    origin = metadata.get("capture_source_origin", sample["source_origin"])
    native_size = metadata.get("capture_native_size", entry["native_size"])
    if (not isinstance(origin, (tuple, list)) or len(origin) != 2
            or any(type(start) is not int or start < 0 for start in origin)
            or type(native_size) is not int or native_size < entry["native_size"]):
        raise RegisteredError(f"invalid generated capture geometry sample={entry['sample_id']}")
    geometry = dict(source_origin=list(origin), full_size=list(sample["full_size"]), native_size=native_size,
                    recipe=entry["recipe"], light=entry["light"], motion=entry["motion"],
                    family=entry["scene_family"])
    for key, value in geometry.items():
        declared = parameters[key]
        if (type(declared) is not type(value) or declared != value
                or isinstance(value, list) and any(type(coord) is not int for coord in declared)):
            raise RegisteredError(f"generated source {key} differs from capture sample={entry['sample_id']}")
    if {"capture_source_origin", "capture_native_size"} & metadata.keys():
        if (not {"capture_source_origin", "capture_native_size"} <= metadata.keys()
                or any(start + native_size > full or crop < start or crop + side > start + native_size
                       for start, full, crop, side in zip(origin, sample["full_size"],
                                                         sample["source_origin"], sample["raw"].shape[-2:]))):
            raise RegisteredError(f"invalid generated capture crop sample={entry['sample_id']}")


def _validate_receipt(sample, entry):
    metadata = sample["metadata"]
    for key in _RECEIPT_FIELDS:
        if key not in metadata or metadata[key] != entry[key]:
            raise RegisteredError(f"metadata/index mismatch for {entry['sample_id']}: {key}")
    if sample["capture_sha256"] != entry["capture_sha256"]:
        raise RegisteredError(f"capture_sha256/index mismatch for {entry['sample_id']}")
    if not {"native_black", "native_white"}.issubset(metadata):
        raise RegisteredError(f"missing ADC black/white levels for {entry['sample_id']}")
    if metadata.get("core_size", min(sample["raw"].shape[-2:])) != entry["native_size"]:
        raise RegisteredError(f"native size differs for {entry['sample_id']}")
    geometry = sample.get("registration_metadata", {})
    if not isinstance(geometry, dict):
        raise RegisteredError(f"invalid registration_metadata for {entry['sample_id']}")
    for key in ("source_origin", "full_size"):
        if key in geometry and geometry[key] != sample[key]:
            raise RegisteredError(f"registration_metadata/{key} differs for {entry['sample_id']}")
    if "night" in sample["labels"] and bool(sample["labels"]["night"].item()) != (entry["light"] == "night"):
        raise RegisteredError(f"light label differs for {entry['sample_id']}")
    if entry["source"]["family"] == "generated":
        _validate_generated_geometry(sample, entry)


def load_set(directory, *, partition, device=None):
    """Load a declared train or valid set, checking file and metadata receipts."""
    if partition not in ("train", "valid"):
        raise RegisteredError(f"expected train or valid partition, got {partition!r}")
    directory = Path(directory)
    entries = _read_index(directory, partition)
    result = []
    for entry in entries:
        path = directory / entry["file"]
        _verify_file(path, entry)
        sample = load_sample(path, device=device)
        _validate_receipt(sample, entry)
        sample["registration_info"] = dict(entry)
        result.append(sample)
    return result


def _verify_file(path, entry):
    if sha256(path) != entry["sha256"]:
        raise RegisteredError(f"registered hash mismatch for {entry['sample_id']}: {path}")


def _same_value(left, right, path, ignored):
    head = path.split("/", 1)[0]
    if path in _IGNORED_PAIR_PATHS or head in ignored:
        return
    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        if not isinstance(left, torch.Tensor) or not isinstance(right, torch.Tensor):
            raise RegisteredError(f"paired field type differs at {path}")
        if (left.dtype != right.dtype or left.shape != right.shape
                or _tensor_bytes(left) != _tensor_bytes(right)):
            raise RegisteredError(f"paired field differs at {path}")
        return
    if isinstance(left, dict) or isinstance(right, dict):
        if not isinstance(left, dict) or not isinstance(right, dict) or left.keys() != right.keys():
            raise RegisteredError(f"paired dictionary differs at {path}")
        for key in left:
            _same_value(left[key], right[key], f"{path}/{key}" if path else key, ignored)
        return
    if isinstance(left, (tuple, list)) or isinstance(right, (tuple, list)):
        if type(left) is not type(right) or len(left) != len(right):
            raise RegisteredError(f"paired sequence differs at {path}")
        for index, (a, b) in enumerate(zip(left, right)):
            _same_value(a, b, f"{path}/{index}" if path else str(index), ignored)
        return
    if left != right:
        raise RegisteredError(f"paired value differs at {path}")


def pairs(directory, *, partition, device=None):
    """Return ``[(frontend, model), ...]`` in index order."""
    return _pairs(load_set(directory, partition=partition), device)


def _pairs(samples, device=None):
    grouped = {}
    for sample in samples:
        info = sample["registration_info"]
        key = info["pair"]
        if info["registration"] in grouped.setdefault(key, {}):
            raise RegisteredError(f"duplicate registration side for pair {key}")
        grouped[key][info["registration"]] = sample
    result = []
    for pair, sides in grouped.items():
        if set(sides) != {"frontend", "model"}:
            raise RegisteredError(f"pair {pair} does not contain frontend and model")
        frontend, model = sides["frontend"], sides["model"]
        check_pair(frontend, model, pair)
        result.append((_on_device(frontend, device), _on_device(model, device)))
    return result


def verify_sources(directory, trusted):
    """Check every indexed source against the trusted original-source table."""
    failures = []
    for entry in _read_index(directory):
        source = entry["source"]
        key = source["family"], source["id"]
        expected = trusted.get(key)
        fields = dict(source, capture_sha256=entry["capture_sha256"])
        checked = ["partition", "sha256", "scene"]
        if source["family"] == "generated":
            checked.append("capture_sha256")
        differing = [field for field in checked if expected is None or fields[field] != expected.get(field)]
        if differing:
            failures.append(f"{entry['sample_id']} {key}: {', '.join(differing)}")
    if failures:
        raise RegisteredError("untrusted registered sources: " + "; ".join(failures))


def check_disjoint(train_directory, valid_directory):
    """Reject shared source scenes or original content across partitions."""
    train = _read_index(train_directory, "train")
    valid = _read_index(valid_directory, "valid")
    scenes = {row["source"]["scene"] for row in train} & {row["source"]["scene"] for row in valid}
    digests = {row["source"]["sha256"] for row in train} & {row["source"]["sha256"] for row in valid}
    if scenes or digests:
        raise RegisteredError(f"registered split overlaps: scenes={sorted(scenes)}, sha256={sorted(digests)}")


def _sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _confirm_parent(path):
    try:
        _sync_directory(path.parent)
    except OSError as error:
        raise DurabilityUnconfirmed(path) from error


def confirm_set(directory, *, partition):
    """Verify the published index and NPZ hashes, then sync their directory entries."""
    if partition not in ("train", "valid"):
        raise RegisteredError(f"expected train or valid partition, got {partition!r}")
    directory = Path(directory)
    entries = _read_index(directory, partition)
    for entry in entries:
        _verify_file(directory / entry["file"], entry)
    try:
        _sync_directory(directory)
    except OSError as error:
        raise DurabilityUnconfirmed(directory) from error
    _confirm_parent(directory)


def _rename_new_directory(source, destination):
    """Use the native no-replace rename on the Mac and Linux hosts."""
    libc = ctypes.CDLL(None, use_errno=True)
    paths = os.fsencode(source), os.fsencode(destination)
    if sys.platform == "darwin":
        result = libc.renamex_np(*paths, 4)
    elif sys.platform == "linux":
        result = libc.renameat2(-100, paths[0], -100, paths[1], 1)
    else:
        raise OSError(errno.ENOSYS, "atomic no-replace directory rename is unavailable")
    if result != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), destination)


def publish_set(directory, samples, *, partition) -> dict:
    """Validate and atomically publish a complete paired train or valid set."""
    if partition not in ("train", "valid"):
        raise RegisteredError(f"expected train or valid partition, got {partition!r}")
    directory = Path(directory)
    if os.path.lexists(directory):
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=f".{directory.name}.") as temporary:
        staging = Path(temporary)
        entries, prepared, ids = [], [], set()
        for index, sample in enumerate(samples):
            _validate_batch(sample)
            sample = _with_capture_digest(sample)
            metadata = sample["metadata"]
            missing = set(_RECEIPT_FIELDS) - metadata.keys()
            if missing:
                raise RegisteredError(f"sample {metadata.get('sample_id', index)} missing metadata: {sorted(missing)}")
            entry = dict(file=f"{index:06d}.npz", sha256="0" * 64,
                         **{key: metadata[key] for key in _RECEIPT_FIELDS})
            _index_entry(entry, partition)
            _validate_receipt(sample, entry)
            if entry["sample_id"] in ids:
                raise RegisteredError(f"duplicate sample ID {entry['sample_id']}")
            ids.add(entry["sample_id"])
            try:
                path = save_sample(staging / entry["file"], sample)
            except DurabilityUnconfirmed as error:
                raise RegisteredError(f"registered set staging sync failed: {error.path}") from error
            entry["sha256"] = sha256(path)
            entries.append(entry)
            prepared.append(dict(sample, registration_info=entry))
        if not entries:
            raise RegisteredError("registered set contains no samples")
        _pairs(prepared)
        index = dict(schema=SCHEMA, partition=partition, samples=entries)
        with (staging / "index.json").open("x", encoding="utf-8") as stream:
            json.dump(index, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        _sync_directory(staging)
        _rename_new_directory(staging, directory)
        _confirm_parent(directory)
    return index


def check_pair(frontend, model, pair):
    """Check that both registrations use the identical capture."""
    if frontend["raw"].shape != model["raw"].shape or frontend["target"].shape != model["target"].shape:
        raise RegisteredError(f"paired sample dimensions differ for pair {pair}")
    left, right = frontend.get("registration_info", {}), model.get("registration_info", {})
    for key in set(left) | set(right):
        if key not in ("file", "sha256", "sample_id", "registration") and left.get(key) != right.get(key):
            raise RegisteredError(f"paired index field differs for pair {pair}: {key}")
    try:
        _same_value(frontend, model, "", _IGNORED_PAIR_KEYS)
    except RegisteredError as error:
        raise RegisteredError(f"pair {pair}: {error}") from error
