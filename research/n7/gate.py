"""Shared identities and qualification for N7 loss calibration and preflight."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import __version__ as pillow_version
import torch

from .data import canonical_sha256, file_sha256, route_data
from .losses import LEVELS, LEVEL_WEIGHTS, PIXEL_SNR_KNEE, LossNormalizers, LossWeights


LOSS_SCHEMA = "n7-loss-calibration-v7"
PREFLIGHT_SCHEMA = "n7-preflight-v7"
REQUIRED_ROWS = ("denoising", "chroma", "bias", "highlights", "confidence",
                 "boundary", "distribution", "labels", "receptive", "overfit")
ADDRESS_RULE = "low-62-bits-v1"
ROI_RULE = "addressed-aligned-32-per-step-v1"
DISPLAY_EXPOSURE = 1.
_EXCLUDED = {"smoke.py", "validate.py", "registered.py"}
_ROUTE_DATA = ("mixed.py", "pixelshift.py", "sources.py")


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def contract_sha256(contract):
    return canonical_sha256(contract)


def _numerical_paths(root, route, *, flickr2k=False):
    n7 = sorted(path for path in (root / "n7").rglob("*.py")
                if "tests" not in path.relative_to(root / "n7").parts and path.name not in _EXCLUDED)
    paths = {path.relative_to(root).as_posix(): path
             for path in (*n7, *sorted((root / "reference").glob("*.py")))}
    files = (*_ROUTE_DATA, "flickr2k.py") if flickr2k else _ROUTE_DATA
    paths.update({f"route_b/data/{name}": route / name for name in files})
    return paths


def frame_margin_cells(model):
    """One cell per 3x3 layer plus the blind branch's spatial shift."""
    return model.config.frame_layers + model.config.frame_gap if model.frame_check_enabled else 0


def loss_contract(*, data, calibration, registration, configs, large_every, registration_mix,
                  model, frame_check, device, registered_fraction=0., registered_set=None, flickr2k=False):
    """Bind the zero-initializer measurement to data, arithmetic and sampling."""
    root = Path(__file__).resolve().parents[1]
    paths = _numerical_paths(root, Path(route_data().__file__).parent, flickr2k=flickr2k)
    files = {name: file_sha256(path) for name, path in paths.items()}
    device_type = torch.device(device).type
    files_used = {name: calibration[name] for name in
                  ("camera.json", "noise.json", "motion.json", "optics.json", "registration.json")}
    if files_used["optics.json"] == "absent":
        files_used["optics.json"] = None
    contract = dict(
        data=data, calibration=files_used,
        registration=dict(schema=registration.get("schema"), acceptance=registration.get("acceptance"),
                          mix=registration_mix, registered_fraction=registered_fraction,
                          registered_set=registered_set),
        simulator={str(lane): dict(asdict(config), source_side=config.source_side,
                                   sensor_size=config.sensor_size, roi=ROI_RULE)
                   for lane, config in configs.items()},
        large_every=large_every, address_space=ADDRESS_RULE,
        zero_initialization=dict(frame_check=frame_check, offset=model.offset_enabled, reference_frame=False,
                                 frame_margin_cells=frame_margin_cells(model), fill_levels=model.fill_levels,
                                 display_exposure=DISPLAY_EXPOSURE, pooling_levels=LEVELS,
                                 pooling_weights=LEVEL_WEIGHTS, pixel_snr_knee=PIXEL_SNR_KNEE,
                                 loss_terms=tuple(vars(LossNormalizers())),
                                 pool_offset="addressed-per-step-v1", precision="fp32"),
        code=files, runtime=dict(torch=str(torch.__version__), numpy=np.__version__, pillow=pillow_version,
                                 device_type=device_type, hip=torch.version.hip if device_type == "cuda" else None))
    return json.loads(_canonical(contract))


def preflight_contract(loss, *, size, model, weights, loss_sha256):
    """Add the model and objective tested by the preflight measurements."""
    if isinstance(weights, dict):
        weights = LossWeights(**weights)
    contract = dict(loss, size=size, model=model.model_config(), loss_weights=asdict(weights),
                    loss_calibration_sha256=loss_sha256)
    return json.loads(_canonical(contract))


def _read_report(path):
    if str(path) == "none":
        return None, "none", ["explicitly disabled (none)"]
    try:
        data = Path(path).read_bytes()
    except OSError as error:
        return None, None, [str(error)]
    digest = hashlib.sha256(data).hexdigest()
    try:
        document = json.loads(data)
    except (ValueError, RecursionError) as error:
        return None, digest, [f"invalid JSON ({error})"]
    if not isinstance(document, dict):
        return None, digest, ["report must be a JSON object"]
    return document, digest, []


def _first_difference(expected, actual, path):
    if type(expected) is not type(actual):
        return path
    if isinstance(expected, dict):
        for key in sorted(expected.keys() | actual.keys()):
            field = f"{path}.{key}"
            if key not in expected or key not in actual:
                return field
            if difference := _first_difference(expected[key], actual[key], field):
                return difference
    elif isinstance(expected, list):
        for index, (left, right) in enumerate(zip(expected, actual)):
            if difference := _first_difference(left, right, f"{path}[{index}]"):
                return difference
        if len(expected) != len(actual):
            return f"{path}[{min(len(expected), len(actual))}]"
    elif expected != actual:
        return path
    return None


def _contract_reasons(document, expected):
    recorded = document.get("contract")
    if not isinstance(recorded, dict):
        return ["contract must be an object"]
    reasons = []
    try:
        if document.get("contract_sha256") != contract_sha256(recorded):
            reasons.append("contract_sha256 does not match the report's contract")
    except (ValueError, RecursionError):
        reasons.append("report contract is not finite canonical JSON")
    expected = json.loads(_canonical(expected))
    differences = []
    for key in sorted(expected.keys() | recorded.keys()):
        field = f"contract.{key}"
        if key not in expected or key not in recorded:
            differences.append(field)
        elif difference := _first_difference(expected[key], recorded[key], field):
            differences.append(difference)
    if differences:
        keys = [path.split(".", 2)[1].split("[", 1)[0] for path in differences]
        reasons.append(f"contract differs in {', '.join(keys)} (first differences: {', '.join(differences)})")
    return reasons


def check_loss_calibration(path, contract):
    """Check a single read of loss.json, retaining usable divisors for diagnostics."""
    document, digest, reasons = _read_report(path)
    defaults = LossNormalizers()
    if document is None:
        return defaults, digest, reasons
    if document.get("schema") != LOSS_SCHEMA:
        reasons.append(f"schema must be {LOSS_SCHEMA}, got {document.get('schema')!r}")
    if document.get("valid_for_gate") is not True:
        reasons.append("valid_for_gate must be true")
    if document.get("diagnostic") is not False:
        reasons.append("diagnostic must be false")
        details = document.get("diagnostic_reasons")
        if isinstance(details, list):
            reasons.extend(f"report diagnostic reason: {detail}" for detail in details if isinstance(detail, str))
    reasons.extend(_contract_reasons(document, contract))
    values = document.get("normalizers")
    if not isinstance(values, dict) or values.keys() != vars(defaults).keys():
        reasons.append("normalizers must contain all eight loss terms")
        return defaults, digest, reasons
    try:
        return LossNormalizers(**values), digest, reasons
    except (ValueError, OverflowError) as error:
        reasons.append(f"invalid normalizers ({error})")
        return defaults, digest, reasons


def check_preflight(path, contract, *, loss_sha256):
    """Require affirmative coverage of every release check and the actual loss bytes."""
    document, digest, reasons = _read_report(path)
    if document is None:
        return digest, reasons
    if document.get("schema") != PREFLIGHT_SCHEMA:
        reasons.append(f"schema must be {PREFLIGHT_SCHEMA}, got {document.get('schema')!r}")
    for key in ("complete", "valid_for_gate", "passed"):
        if document.get(key) is not True:
            reasons.append(f"{key} must be true")
    if document.get("diagnostic", False) is not False:
        reasons.append("diagnostic must be false")
    actual_loss = document.get("loss_calibration_sha256")
    if not loss_sha256 or loss_sha256 == "none" or actual_loss != loss_sha256:
        reasons.append(f"loss_calibration_sha256 differs (expected {loss_sha256!r}, got {actual_loss!r})")
    reasons.extend(_contract_reasons(document, contract))
    rows = document.get("rows")
    if not isinstance(rows, list):
        reasons.append("rows must be a list")
        rows = []
    by_key = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("key"), str) or type(row.get("gate")) is not bool:
            reasons.append(f"rows[{index}] needs a string key and boolean gate")
            continue
        key = row["key"]
        if key in by_key:
            reasons.append(f"duplicate row {key!r}")
        by_key[key] = row
        if (key in REQUIRED_ROWS or row["gate"]) and row.get("status") != "passed":
            reasons.append(f"row {key!r} must have status passed, got {row.get('status')!r}")
    for key in REQUIRED_ROWS:
        if key not in by_key:
            reasons.append(f"missing required row {key!r}")
        elif by_key[key]["gate"] is not True:
            reasons.append(f"required row {key!r} must have gate=true")
    return digest, reasons
