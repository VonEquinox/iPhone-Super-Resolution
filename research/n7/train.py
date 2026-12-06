"""Single-device FP32 N7 training with addressed data and recoverable checkpoints."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, replace
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import sys
import tempfile
import time
import traceback

import numpy as np
from PIL import __version__ as pillow_version
import torch

from reference.network import OPPONENT_BASIS_M, SIZES, icnr_init_, rgb_to_opponent_conv
from . import gate, registered as registered_data, registration as registration_model, scenes, validate
from .data import (DataSchedule, address_seed, assemble_batch, canonical_sha256, data_identity,
                   file_sha256, make_loaders, parse_registration_mix, registered_identity, route_data,
                   step_simulator, uses_registered)
from .losses import LEVELS, LossNormalizers, LossWeights, frame_check_loss, n7_loss
from .pipeline import CONTRACT, N7Pipeline, load_checkpoint
from .simulate import CALIBRATION, N7Simulator, SimulatorConfig


TRAINING_SCHEMA = "n7-training-v6"
REGISTRATION_CALIBRATION = CALIBRATION / "registration.json"
JOURNALS = ("metrics.jsonl", "runtime.jsonl", "validation.jsonl")
DEFAULT_WARMUP_STEPS = 2000


def _fsync_parent(path):
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _replace_file(path, write):
    path = Path(path)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    temporary = Path(name)
    try:
        write(temporary)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_parent(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    text = json.dumps(value, indent=2, allow_nan=False) + "\n"
    _replace_file(path, lambda temporary: temporary.write_text(text, encoding="utf-8"))


def atomic_checkpoint(model, path, **state):
    def write(temporary):
        temporary.unlink()
        model.save_checkpoint(temporary, **state)
    _replace_file(path, write)


def _append(path, rows):
    if rows:
        with path.open("a", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")


def _first_difference(expected, actual, path="contract"):
    if isinstance(expected, (tuple, list)) and isinstance(actual, (tuple, list)):
        if len(expected) != len(actual):
            return path
        for index, (left, right) in enumerate(zip(expected, actual)):
            difference = _first_difference(left, right, f"{path}[{index}]")
            if difference:
                return difference
        return None
    if type(expected) is not type(actual):
        return path
    if isinstance(expected, dict):
        for key in sorted(expected.keys() | actual.keys()):
            field = f"{path}.{key}"
            if key not in expected or key not in actual:
                return field
            difference = _first_difference(expected[key], actual[key], field)
            if difference:
                return difference
        return None
    return None if expected == actual else path


def _require_contract(expected, actual):
    difference = _first_difference(expected, actual)
    if difference:
        raise ValueError(f"Resume training contract differs at {difference}")


def _snapshot_identity():
    if source := os.environ.get("ROUTEB_SOURCE"):
        return dict(kind="snapshot", sha256=file_sha256(Path(source) / "source-snapshot.json"))
    root = Path(__file__).resolve().parents[1]
    route = Path(route_data().__file__).parent
    files = {str(path.relative_to(root)): file_sha256(path)
             for package in ("n7", "reference") for path in sorted((root / package).glob("*.py"))}
    files.update({f"route_b/data/{path.name}": file_sha256(path) for path in sorted(route.glob("*.py"))})
    return dict(kind="local", sha256=canonical_sha256(files), files=files)


def _calibration_identity(registration_sha256=None):
    required = {"camera.json": scenes.CAMERA_CALIBRATION,
                **{name: CALIBRATION / name for name in ("noise.json", "motion.json")}}
    return {**{name: file_sha256(path) for name, path in required.items()},
            "registration.json": registration_sha256 or file_sha256(REGISTRATION_CALIBRATION),
            "optics.json": file_sha256(CALIBRATION / "optics.json") if (CALIBRATION / "optics.json").is_file() else "absent"}


def valid_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def add_registration_gate_arguments(parser):
    parser.add_argument("--registration-calibration-sha256")
    parser.add_argument("--allow-unaccepted-registration", action="store_true")


def registration_diagnostic_reasons(args):
    reasons = []
    if args.allow_ideal_registration:
        reasons.append("--allow-ideal-registration enabled")
    if args.allow_unaccepted_registration:
        reasons.append("--allow-unaccepted-registration enabled")
    return reasons


def registration_identity(args):
    """Check the requested model calibration before constructing a simulator."""
    reasons = registration_diagnostic_reasons(args)
    model = "model" in dict(args.registration_mix_parsed)
    result = dict(model=model, allow_unaccepted=args.allow_unaccepted_registration,
                  allow_ideal=args.allow_ideal_registration, diagnostic_reasons=reasons)
    expected = args.registration_calibration_sha256
    path = REGISTRATION_CALIBRATION
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    try:
        document = json.loads(data)
        if not isinstance(document, dict):
            raise ValueError("expected a JSON object")
    except ValueError as error:
        raise ValueError(f"Registration calibration {path} (schema=unreadable, sha256={digest}): {error}") from error
    schema = document.get("schema")
    context = f"Registration calibration {path} (schema={schema!r}, sha256={digest})"
    if model or expected is not None:
        if not valid_sha256(expected):
            raise ValueError(f"{context}: --registration-calibration-sha256 requires a 64-digit SHA-256")
        if digest != expected.lower():
            raise ValueError(f"{context}: SHA-256 mismatch, expected {expected}")
    acceptance = document.get("acceptance")
    if model and args.allow_unaccepted_registration and schema == registration_model.SCHEMA:
        try:
            registration_model.validate_sampler_version(document)
        except ValueError as error:
            raise ValueError(f"{context}: {error}") from error
    if model:
        acquisition = {name: sha for name, sha in _calibration_identity(digest).items()
                       if name != "registration.json" and sha != "absent"}
        try:
            registration_model.validate_accepted_calibration(
                document, acquisition_calibration=acquisition)
        except ValueError as error:
            if not args.allow_unaccepted_registration:
                raise ValueError(f"{context}: {error}") from error
            reasons.append(str(error))
            accepted = False
        else:
            accepted = True
    else:
        accepted = (schema == registration_model.SCHEMA and isinstance(acceptance, dict)
                    and acceptance.get("passed") is True and valid_sha256(acceptance.get("report_sha256"))
                    and isinstance(acceptance.get("criteria"), str) and bool(acceptance["criteria"].strip()))
    result.update(sha256=digest, schema=schema, accepted=accepted, acceptance=acceptance)
    result["diagnostic"] = bool(reasons)
    return result


def make_simulator(config, *, registration_sha256, model=True):
    simulator = N7Simulator(config, registration_calibration=REGISTRATION_CALIBRATION,
                            registration_calibration_sha256=registration_sha256)
    schema = simulator.registration_calibration.get("schema")
    if model and schema not in (registration_model.SCHEMA, registration_model.LEGACY_SCHEMA):
        raise ValueError(f"Registration calibration {REGISTRATION_CALIBRATION} (schema={schema!r}, "
                         f"sha256={simulator.registration_calibration_sha256}): unsupported by the active model provider "
                         f"(expects {registration_model.SCHEMA!r} or {registration_model.LEGACY_SCHEMA!r})")
    return simulator


def setup_device(name, *, fast_kernels=False):
    device = torch.device(name)
    if device.type not in ("cpu", "cuda", "mps"):
        raise ValueError(f"Unsupported training device {device}")
    if device.type == "cuda":
        if not fast_kernels:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA/HIP device requested but unavailable")
        device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = bool(fast_kernels)
        torch.backends.cudnn.deterministic = not fast_kernels
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS device requested but unavailable")
    torch.use_deterministic_algorithms(not fast_kernels)
    torch.set_float32_matmul_precision("highest")
    return device


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def memory(device):
    if device.type == "cuda":
        return dict(allocated=torch.cuda.memory_allocated(device), reserved=torch.cuda.memory_reserved(device),
                    peak_allocated=torch.cuda.max_memory_allocated(device),
                    peak_reserved=torch.cuda.max_memory_reserved(device))
    return dict(allocated=None, reserved=None, peak_allocated=None, peak_reserved=None)


def reset_peak(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _runtime_identity(device):
    required = dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                    pillow=pillow_version, system=platform.system(), machine=platform.machine(),
                    device_type=device.type, cuda=torch.version.cuda, hip=torch.version.hip,
                    deterministic=torch.are_deterministic_algorithms_enabled(),
                    warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                    matmul_precision=torch.get_float32_matmul_precision(),
                    backend_build_sha256=canonical_sha256(torch.__config__.show()))
    if device.type == "cuda":
        driver = Path("/sys/module/amdgpu/version")
        required.update(device_name=torch.cuda.get_device_name(device),
                        device_capability=torch.cuda.get_device_capability(device),
                        amdgpu_driver=driver.read_text().strip() if driver.is_file() else None,
                        dnn_version=torch.backends.cudnn.version(),
                        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                        convolution_tf32=torch.backends.cudnn.allow_tf32,
                        convolution_benchmark=torch.backends.cudnn.benchmark,
                        convolution_deterministic=torch.backends.cudnn.deterministic,
                        workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
    return dict(required=required, observed=dict(node=platform.node(), platform=platform.platform(),
                device=str(device), threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                thread_env={name: os.environ.get(name) for name in
                            ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS")}))


def make_pipeline(size, frame_check="plain", offset=True):
    config = replace(SIZES[size], frame_gap=2) if frame_check == "blind" else SIZES[size]
    return N7Pipeline(config, frame_check=frame_check != "off", offset=offset and frame_check != "off")


def _simulator_configs(args):
    return {lane: SimulatorConfig(native_size=native, context=args.context, render_margin=args.render_margin,
                                  registration_provider=args.registration_provider, recipe=args.recipe,
                                  offset_correction=bool(args.offset and args.frame_check != "off"))
            for lane, native in ((256, args.native_256), (512, args.native_512))}


def load_normalizers(calibration):
    if calibration == "none":
        return LossNormalizers(), "none"
    path = Path(calibration)
    if not path.is_file():
        raise FileNotFoundError(f"Missing loss calibration {path}. Explicitly pass --loss-calibration none to use unit normalizers.")
    return LossNormalizers.from_json(path), file_sha256(path)


def _sampling_contract(config):
    schedule = route_data().SCHEDULES["train"]
    natural = {name: schedule.count(name) / len(schedule) for name in sorted(set(schedule))}
    analytic, flat, bright = config.analytic_probability, config.flat_probability, config.bright_probability
    return dict(natural_sources=natural, scene_families=dict(natural=1 - (analytic + flat + bright),
                analytic=analytic, flat=flat, bright_window=bright),
                independent_chroma=analytic * config.chroma_probability, night=config.night_probability)


def _validation_objects(args, device, config):
    if args.validation == "none":
        return None, None, None
    entries = registered_data._read_index(args.registered_valid, "valid")
    generated = None
    if args.registered_valid_generated is not None:
        generated = dict(path=str(args.registered_valid_generated.resolve()),
                         sha256=args.registered_valid_generated_sha256.lower())
    elif any(entry["source"]["family"] == "generated" for entry in entries):
        raise ValueError("Generated validation sources require --registered-valid-generated "
                         "and --registered-valid-generated-sha256")
    required = dict(size=args.size, context=config.context, render_margin=config.render_margin,
                    offset_correction=config.offset_correction, registered_valid=str(args.registered_valid.absolute()),
                    registered_valid_generated=generated)
    overrides, receipt = {}, None
    if args.validation_config is not None:
        path = args.validation_config
        try:
            payload = path.read_bytes()
            overrides = json.loads(payload)
            if not isinstance(overrides, dict):
                raise ValueError("expected a JSON object")
            canonical_sha256(overrides)
            unknown = overrides.keys() - validate.DEFAULT_VALIDATION_CONFIG.keys()
            if unknown:
                raise ValueError(f"unknown validation keys: {', '.join(sorted(unknown))}")
            for key in required.keys() & overrides.keys():
                if _first_difference(required[key], overrides[key], key):
                    raise ValueError(f"{key} must match the training CLI")
        except (OSError, ValueError) as error:
            raise ValueError(f"--validation-config {path}: {error}") from error
        receipt = dict(sha256=hashlib.sha256(payload).hexdigest(), content=overrides)
    started = time.perf_counter()
    validation = validate.build_validation(dict(overrides, **required), data_root=args.data,
                                           mixed_manifest=args.mixed_manifest, device=device)
    timing = dict(build_seconds=time.perf_counter() - started, samples=len(validation))
    identity = json.loads(json.dumps(validation.identity(), allow_nan=False))
    return validation, dict(config=receipt, identity=identity), timing


@torch.no_grad()
def _validate_once(validation, model, ema, config):
    candidate = deepcopy(model).eval()
    candidate.load_state_dict(ema, strict=True)
    return validate.evaluate(candidate, validation, weights_identity={"branch": "ema"},
                             context=config.context, render_margin=config.render_margin)


def _build_contract(args, model, configs, schedule, weights, normalizers, loss_sha, *, identities=None,
                    registration=None, calibration=None, registered=None, gate_receipt=None, validation=None):
    if identities is None:
        identities = data_identity(args.data, args.mixed_manifest,
                                   source_sides=[config.source_side for config in configs.values()])
    if registered is None and uses_registered(args):
        registered = registered_identity(args.registered_train)
    registration = registration_identity(args) if registration is None else registration
    calibration = _calibration_identity(registration.get("sha256")) if calibration is None else calibration
    use_foreach = bool(args.fast_kernels and torch.device(args.device).type != "mps")
    return dict(schema=TRAINING_SCHEMA, checkpoint_contract=CONTRACT, precision=args.precision,
                model=model.model_config(), seed=args.seed, steps=args.steps, address_space=gate.ADDRESS_RULE,
                simulator={str(lane): dict(asdict(config), source_side=config.source_side,
                                           sensor_size=config.sensor_size, roi=gate.ROI_RULE)
                           for lane, config in configs.items()},
                schedule=asdict(schedule), sampling=_sampling_contract(configs[256]),
                registration=dict(mix=args.registration_mix_parsed, registered_fraction=args.registered_fraction,
                                  registered_train=registered, calibration_gate=registration),
                data=identities, calibration=calibration, gate=gate_receipt,
                source_snapshot=_snapshot_identity(),
                loss=dict(weights=asdict(weights), normalizers=asdict(normalizers), calibration_sha256=loss_sha,
                          frame_check=args.frame_check, offset=model.offset_enabled, reference_frame=False,
                          frame_margin_cells=frame_margin_cells(model),
                          display_exposure=gate.DISPLAY_EXPOSURE, pooling_levels=LEVELS),
                optimizer=dict(kind="AdamW", lr=args.lr, weight_decay=args.weight_decay, grad_clip=args.grad_clip,
                               betas=(.9, .999), eps=1e-8, amsgrad=False, foreach=use_foreach, fused=False),
                scheduler=dict(kind="linear_then_cosine", warmup_steps=args.warmup_steps, floor=args.lr_floor),
                ema=args.ema, ema_warmup=args.ema_warmup, checkpoint_every=args.checkpoint_every,
                validation=dict(mode=args.validation, every=args.validate_every, weights="ema",
                                **(validation or {})))


def learning_rate(base, step, steps, warmup, floor=.05):
    if warmup and step <= warmup:
        return base * step / warmup
    if step == steps:
        return base * floor
    start = max(1, warmup)
    progress = (step - start) / max(1, steps - start)
    return base * (floor + (1. - floor) * .5 * (1 + math.cos(math.pi * progress)))


def ema_decay(base, step, *, warmup=False):
    if not warmup:
        return base
    return min(base, (1. + step) / (10. + step))


def pool_offset(seed, step):
    return tuple(address_seed(seed ^ 0xD6E8FEB86659FD93, step - 1, lane) % LEVELS[-1] for lane in range(2))


def make_optimizer(model, lr, weight_decay, *, foreach=False):
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, foreach=foreach, fused=False)


def _update_ema(model, ema, decay, *, foreach=False):
    with torch.no_grad():
        if foreach:
            targets, sources = [], []
            for name, value in model.state_dict().items():
                target = ema[name]
                if target.is_floating_point():
                    targets.append(target)
                    sources.append(value)
                else:
                    target.copy_(value)
            if targets:
                torch._foreach_mul_(targets, decay)
                torch._foreach_add_(targets, sources, alpha=1. - decay)
        else:
            for name, value in model.state_dict().items():
                ema[name].mul_(decay).add_(value, alpha=1. - decay)


def initial_ema(model):
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}


def frame_margin_cells(model):
    return gate.frame_margin_cells(model)


def frame_auxiliary(batch, prediction, *, offset: bool, margin_cells: int, joint_confidence: bool = True):
    """Return the trainable frame-check loss and its detached components."""
    confidence_valid = batch["confidence_valid"].clone()
    offset_valid = batch["offset_valid"].clone() if offset else torch.zeros_like(batch["offset_valid"])
    confidence_valid[:, 0] = False
    offset_valid[:, 0] = False
    total, parts = frame_check_loss(
        prediction["confidence"], prediction["offset"], batch["confidence_target"], batch["offset_target_limited"],
        confidence_valid=confidence_valid, offset_valid=offset_valid, margin_cells=margin_cells,
        joint_confidence=joint_confidence)
    if not offset:
        parts.pop("offset")
    return total, parts


def training_loss(model, prediction, batch, weights, normalizers, pooling, *, joint_confidence: bool = True):
    frame_aux, frame_parts = None, {}
    if model.frame_check_enabled:
        frame_aux, frame_parts = frame_auxiliary(batch, prediction, offset=model.offset_enabled,
                                                margin_cells=frame_margin_cells(model),
                                                joint_confidence=joint_confidence)
    # camera_to_linear already includes display_gain, so use unit display_exposure.
    total, parts = n7_loss(
        prediction["output"], batch["target"], camera_to_linear=batch["camera_to_linear"],
        alpha=batch["sigma_alpha"], beta=batch["sigma_beta"], valid=batch["target_valid"],
        pool_offset=pooling, weights=weights, normalizers=normalizers, frame_aux=frame_aux,
        dark=batch["labels"]["night"], display_exposure=gate.DISPLAY_EXPOSURE,
        support_frames=batch.get("support_frames"), white=batch.get("white", 1.))
    return total, {**parts, **{f"frame_{name}": value for name, value in frame_parts.items()}}


class NumericalFailure(FloatingPointError):
    pass


def _number(value):
    value = float(value)
    return value if math.isfinite(value) else None


def _stats(tensor):
    tensor = tensor.detach().cpu().float()
    finite = torch.isfinite(tensor)
    values = tensor[finite]
    return dict(shape=list(tensor.shape), nonfinite=tensor.numel() - values.numel(),
                max_abs=float(values.abs().max()) if values.numel() else None,
                mean_abs=float(values.abs().double().mean()) if values.numel() else None)


def _finite(tensors):
    groups = {}
    for tensor in tensors:
        if tensor is not None and tensor.is_floating_point() and tensor.numel():
            groups.setdefault(tensor.device, []).append(tensor.detach())
    for device, values in groups.items():
        maxima = (torch._foreach_norm(values, math.inf) if device.type in ("cpu", "cuda")
                  else [value.abs().amax() for value in values])
        if not torch.isfinite(torch.stack(maxima)).all().item():
            return False
    return True


def _moments(optimizer):
    return {f"{index}.{name}": tensor for index, state in enumerate(optimizer.state.values())
            for name, tensor in state.items() if isinstance(tensor, torch.Tensor)}


def _record_stream(value, stream):
    if isinstance(value, torch.Tensor):
        if value.is_cuda:
            value.record_stream(stream)
    elif isinstance(value, dict):
        for item in value.values():
            _record_stream(item, stream)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _record_stream(item, stream)


class _BatchPrefetcher:
    """Overlap next-step data read and GPU simulation with current fwd/bwd/opt."""

    def __init__(self, readers, simulators, schedule, device, seed, *, registration_sha256=None):
        self.readers = readers
        self.simulators = simulators
        self.schedule = schedule
        self.device = device
        self.seed = seed
        self.registration_sha256 = registration_sha256
        self.calibration_checked = set()
        self.stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self._pending = None

    def _produce(self, index, check_sha):
        lane = self.schedule.native_size(index)
        before = time.perf_counter()
        samples = next(self.readers[lane])
        data_seconds = time.perf_counter() - before
        simulator = step_simulator(self.simulators[lane], self.seed, index)
        sim_start = time.perf_counter()
        if self.stream is not None:
            with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                batch, labels = assemble_batch(samples, simulator, self.device, registration_sha256=check_sha)
        else:
            batch, labels = assemble_batch(samples, simulator, self.device, registration_sha256=check_sha)
        sim_seconds = time.perf_counter() - sim_start
        return index, lane, samples, simulator, batch, labels, data_seconds, sim_seconds

    def submit(self, index):
        if self._pending is not None:
            raise RuntimeError("Prefetcher already has an in-flight batch")
        lane = self.schedule.native_size(index)
        check_sha = self.registration_sha256 if lane not in self.calibration_checked else None
        self._pending = (index, lane, check_sha is not None, self.executor.submit(self._produce, index, check_sha))

    def take(self, index):
        if self._pending is None:
            self.submit(index)
        pending_index, lane, checked, future = self._pending
        self._pending = None
        if pending_index != index:
            raise RuntimeError(f"Prefetched step {pending_index} does not match requested step {index}")
        _, _, samples, simulator, batch, labels, data_seconds, sim_seconds = future.result()
        if checked and any(sample["provider"] != "external" for sample in samples):
            self.calibration_checked.add(lane)
        if self.stream is not None:
            current = torch.cuda.current_stream(self.device)
            current.wait_stream(self.stream)
            _record_stream(batch, current)
            _record_stream(labels, current)
        return lane, samples, simulator, batch, labels, data_seconds, sim_seconds

    def close(self):
        try:
            if self._pending is not None:
                future = self._pending[3]
                self._pending = None
                try:
                    future.result()
                except Exception:
                    pass
        finally:
            self.executor.shutdown(wait=True)


def train_step(model, optimizer, ema, samples, simulator, *, device, weights, normalizers,
               pooling, lr, grad_clip, decay, timed=False, diagnose=None, registration_sha256=None,
               precision="fp32", fast_kernels=False, check_state=True, preassembled=None, sim_seconds=None):
    """Run one complete update, shared by the trainer and smoke test."""
    timing = {}
    if timed:
        synchronize(device)
    previous = time.perf_counter()

    def phase(name):
        nonlocal previous
        if timed:
            synchronize(device)
            now = time.perf_counter()
            timing[name] = now - previous
            previous = now

    batch = prediction = parts = {}
    stage = "simulation"
    parameters = dict(model.named_parameters())
    use_foreach = bool(fast_kernels and device.type != "mps")
    optimizer.zero_grad(set_to_none=True)
    try:
        if preassembled is not None:
            batch, labels = preassembled
            if timed:
                timing["simulation"] = float(sim_seconds or 0.)
                previous = time.perf_counter()
        else:
            batch, labels = assemble_batch(samples, simulator, device, registration_sha256=registration_sha256)
            phase("simulation")
        stage = "forward"
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            prediction = model(batch)
        if not fast_kernels and not _finite(prediction.values()):
            raise NumericalFailure("Non-finite prediction")
        total, parts = training_loss(model, prediction, batch, weights, normalizers, pooling)
        if not fast_kernels and not _finite((total, *parts.values())):
            raise NumericalFailure("Non-finite loss")
        phase("forward")
        stage = "backward"
        total.backward()
        grads = [parameter.grad for parameter in parameters.values() if parameter.grad is not None]
        if not grads:
            raise RuntimeError("Training loss produced no gradients")
        norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads, 2.) if device.type != "mps"
                                                   else [gradient.norm() for gradient in grads]))
        if fast_kernels:
            scalars = torch.stack((total.detach().float(), *(value.detach().float() for value in parts.values()),
                                   norm.detach().float()))
            if not bool(torch.isfinite(scalars).all().item()):
                if not _finite(prediction.values()):
                    stage = "forward"
                    raise NumericalFailure("Non-finite prediction")
                if not _finite((total, *parts.values())):
                    stage = "forward"
                    raise NumericalFailure("Non-finite loss")
                raise NumericalFailure("Non-finite gradients or gradient norm")
        elif not _finite((norm,)):
            raise NumericalFailure("Non-finite gradients or gradient norm")
        scale = (grad_clip / (norm + 1e-6)).clamp(max=1.) if grad_clip else torch.ones_like(norm)
        if grad_clip:
            if device.type == "mps":
                for gradient in grads:
                    gradient.mul_(scale)
            else:
                torch._foreach_mul_(grads, scale)
        phase("backward")
        stage = "optimizer"
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()
        if (not fast_kernels or check_state) and not _finite((*parameters.values(), *_moments(optimizer).values())):
            raise NumericalFailure("Non-finite parameter or optimizer state after update")
        stage = "ema"
        _update_ema(model, ema, decay, foreach=use_foreach)
        if (not fast_kernels or check_state) and not _finite(ema.values()):
            raise NumericalFailure("Non-finite EMA after update")
        phase("optimization")
    except Exception as error:
        if diagnose is not None and (isinstance(error, NumericalFailure) or
                                     "nonfinite" in str(error).lower().replace("-", "")):
            stats = dict(input={name: _stats(value) for name, value in batch.items()
                                if isinstance(value, torch.Tensor)},
                         source={str(item["address"]): _stats(item["rgb"]) for item in samples if "rgb" in item},
                         prediction={name: _stats(value) for name, value in prediction.items()},
                         gradient={name: _stats(value.grad) for name, value in parameters.items() if value.grad is not None},
                         parameter={name: _stats(value) for name, value in parameters.items()},
                         ema={name: _stats(value) for name, value in ema.items()},
                         optimizer={name: _stats(value) for name, value in _moments(optimizer).items()})
            diagnose(dict(stage=stage, error=str(error), stats=stats,
                          losses={name: _number(value) for name, value in parts.items()}))
        raise
    return dict(losses=parts, gradient_norm=norm.detach(), clip_scale=scale.detach()), labels, timing


def _weights_sha256(weights):
    digest = hashlib.sha256()
    for name, tensor in sorted(weights.items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(json.dumps([name, array.dtype.str, list(array.shape)]).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


V3_CONTRACT = "n7-camera-linear-2x-v3"
V4_CONTRACT = "n7-camera-linear-2x-v4"
_V3_TRUNK_TOP = ("frame_check", "offset", "fill_levels", "lowpass_radius")
_V3_TRUNK_NETWORK = ("widths", "encoder", "middle", "decoder", "detail_width", "frame_width", "frame_layers", "frame_gap")
_V4_ZERO_NEW_PREFIXES = ("prior.middle_film.", "prior.detail_film.", "prior.support_proj.")
_V3_NEW_PREFIXES = ("prior.to_2x.", "prior.refine_2x.", *_V4_ZERO_NEW_PREFIXES)


def _normalize_config_value(value):
    return list(value) if isinstance(value, (list, tuple)) else value


def _rgb_to_opponent_tensor(tensor, *, scale=1):
    """Exact invertible RGB -> (dG, d(R-G), d(B-G)) basis transform along dim 0 (3 * scale^2)."""
    r2 = scale * scale
    if tensor.shape[0] != 3 * r2:
        raise ValueError(f"Expected leading dimension {3 * r2} for opponent transform, got {tensor.shape[0]}")
    if tensor.ndim == 4:
        return rgb_to_opponent_conv(tensor, tensor.new_zeros(tensor.shape[0]), scale=scale)[0]
    basis = OPPONENT_BASIS_M.to(device=tensor.device, dtype=tensor.dtype)
    return torch.einsum("ij,jp->ip", basis, tensor.reshape(3, r2)).reshape_as(tensor).contiguous()


def _is_frame_first_weight(name):
    return name == "frame_check.body.0.weight" or (
        name.startswith("frame_check.body.") and name.endswith(".0.weight")
    )


def _uses_opponent_head(model):
    return bool(getattr(model.prior, "opponent_output", False) or hasattr(model.prior, "middle_film")
                or CONTRACT == "n7-camera-linear-2x-v5")


def _validate_upgrade_config(source, model, expected_contract, label):
    if source.get("contract") != expected_contract:
        raise ValueError(f"{label} upgrade requires source contract {expected_contract!r}, got {source.get('contract')!r}")
    src_cfg = source.get("model_config")
    dst_cfg = model.model_config()
    if not isinstance(src_cfg, dict) or not isinstance(src_cfg.get("network"), dict):
        raise ValueError(f"{label} upgrade source checkpoint lacks a valid model_config")
    for key in _V3_TRUNK_TOP:
        if src_cfg.get(key) != dst_cfg.get(key):
            raise ValueError(f"{label} upgrade model_config.{key} differs: {src_cfg.get(key)!r} vs {dst_cfg.get(key)!r}")
    for key in _V3_TRUNK_NETWORK:
        left = _normalize_config_value(src_cfg["network"].get(key))
        right = _normalize_config_value(dst_cfg["network"].get(key))
        if left != right:
            raise ValueError(f"{label} upgrade model_config.network.{key} differs: {left!r} vs {right!r}")


def upgrade_v3_checkpoint(model, path, *, weights):
    """Load an audited v3 checkpoint into a v4/v5 pipeline with zero silent mismatch."""
    if weights not in ("model", "ema"):
        raise ValueError(f"v3 upgrade requires weights='model' or 'ema', got {weights!r}")
    source = torch.load(path, map_location="cpu", weights_only=True)
    _validate_upgrade_config(source, model, V3_CONTRACT, "v3")
    src = source.get(weights)
    if not isinstance(src, dict):
        raise ValueError(f"v3 upgrade checkpoint has no {weights!r} weights")
    dst = model.state_dict()
    refine_zero_keys = ()
    if hasattr(model.prior, "refine_2x"):
        last_idx = len(model.prior.refine_2x) - 1
        refine_zero_keys = (f"prior.refine_2x.{last_idx}.weight", f"prior.refine_2x.{last_idx}.bias")
    opponent = _uses_opponent_head(model)
    upgraded, used_src, copied, extended, newly_initialized = {}, set(), [], {}, []
    for name, target in dst.items():
        if opponent and name in ("prior.head.weight", "prior.head.bias") and name in src and tuple(src[name].shape) == tuple(target.shape):
            tensor = src[name].to(dtype=target.dtype, device=target.device)
            upgraded[name] = _rgb_to_opponent_tensor(tensor, scale=2)
            used_src.add(name)
            extended[name] = dict(source_shape=list(src[name].shape), target_shape=list(target.shape),
                                  rule="rgb_to_opponent_basis_M")
        elif name in src and tuple(src[name].shape) == tuple(target.shape):
            upgraded[name] = src[name].to(dtype=target.dtype, device=target.device).clone()
            used_src.add(name)
            copied.append(name)
        elif (name == "prior.stem.weight" and name in src
              and src[name].ndim == 4 and target.ndim == 4
              and src[name].shape[0] == target.shape[0]
              and src[name].shape[1] == 306 and target.shape[1] == 312
              and src[name].shape[2:] == target.shape[2:]):
            padded = torch.zeros_like(target)
            padded[:, :306].copy_(src[name].to(dtype=target.dtype, device=target.device))
            upgraded[name] = padded
            used_src.add(name)
            extended[name] = dict(source_shape=list(src[name].shape), target_shape=list(target.shape),
                                  rule="copy_first_306_zero_pad_v5_aux_6ch")
        elif (_is_frame_first_weight(name) and name in src
              and src[name].ndim == 4 and target.ndim == 4
              and src[name].shape[0] == target.shape[0]
              and src[name].shape[1] == 13 and target.shape[1] in (15, 17)
              and src[name].shape[2:] == target.shape[2:]):
            padded = torch.zeros_like(target)
            padded[:, :13].copy_(src[name].to(dtype=target.dtype, device=target.device))
            upgraded[name] = padded
            used_src.add(name)
            extended[name] = dict(source_shape=list(src[name].shape), target_shape=list(target.shape),
                                  rule=f"copy_first_13_zero_pad_to_{target.shape[1]}")
        elif (name in ("frame_check.head.weight", "frame_check.head.bias") and name in src
              and src[name].shape[0] == 5 and target.shape[0] == 3
              and src[name].shape[1:] == target.shape[1:]):
            tensor = src[name].to(dtype=target.dtype, device=target.device)
            collapsed = torch.empty_like(target)
            collapsed[0].copy_(tensor[1])
            collapsed[1:3].copy_(tensor[3:5])
            upgraded[name] = collapsed
            used_src.add(name)
            extended[name] = dict(source_shape=list(src[name].shape), target_shape=list(target.shape),
                                  rule="green_confidence_row_1_plus_offsets_3_4")
        elif name not in src and name.startswith(_V3_NEW_PREFIXES):
            zero_it = name in refine_zero_keys or name.startswith(_V4_ZERO_NEW_PREFIXES)
            upgraded[name] = torch.zeros_like(target) if zero_it else target.detach().clone()
            newly_initialized.append(name)
        else:
            src_shape = list(src[name].shape) if name in src else None
            raise ValueError(f"v3 upgrade unexpected or incompatible key {name!r}: "
                             f"source_shape={src_shape}, target_shape={list(target.shape)}")
    unused = sorted(src.keys() - used_src)
    if unused:
        raise ValueError(f"v3 upgrade left unused source keys: {unused}")
    model.load_state_dict(upgraded, strict=True)
    if hasattr(model.prior, "to_2x") and any(name.startswith("prior.to_2x.") for name in newly_initialized):
        icnr_init_(model.prior.to_2x, scale=2)
    return dict(
        checkpoint_sha256=file_sha256(path),
        step=source.get("step"),
        weights=weights,
        source_contract=source["contract"],
        upgrade="v3",
        copied_keys_count=len(copied),
        extended_keys=extended,
        newly_initialized_keys=sorted(newly_initialized),
        initialized_weights_sha256=_weights_sha256(model.state_dict()),
    )


def upgrade_v4_checkpoint(model, path, *, weights):
    """Load an audited v4 checkpoint into a v5 pipeline with step-0 lossless parity."""
    if weights not in ("model", "ema"):
        raise ValueError(f"v4 upgrade requires weights='model' or 'ema', got {weights!r}")
    source = torch.load(path, map_location="cpu", weights_only=True)
    _validate_upgrade_config(source, model, V4_CONTRACT, "v4")
    src = source.get(weights)
    if not isinstance(src, dict):
        raise ValueError(f"v4 upgrade checkpoint has no {weights!r} weights")
    dst = model.state_dict()
    refine_head_keys = ()
    if hasattr(model.prior, "refine_2x"):
        last_idx = len(model.prior.refine_2x) - 1
        refine_head_keys = (f"prior.refine_2x.{last_idx}.weight", f"prior.refine_2x.{last_idx}.bias")
    opponent = _uses_opponent_head(model)
    upgraded, used_src, copied, extended, newly_initialized = {}, set(), [], {}, []
    for name, target in dst.items():
        if opponent and name in ("prior.head.weight", "prior.head.bias") and name in src and tuple(src[name].shape) == tuple(target.shape):
            tensor = src[name].to(dtype=target.dtype, device=target.device)
            upgraded[name] = _rgb_to_opponent_tensor(tensor, scale=2)
            used_src.add(name)
            extended[name] = dict(source_shape=list(src[name].shape), target_shape=list(target.shape),
                                  rule="rgb_to_opponent_basis_M")
        elif opponent and name in refine_head_keys and name in src and tuple(src[name].shape) == tuple(target.shape):
            tensor = src[name].to(dtype=target.dtype, device=target.device)
            upgraded[name] = _rgb_to_opponent_tensor(tensor, scale=1)
            used_src.add(name)
            extended[name] = dict(source_shape=list(src[name].shape), target_shape=list(target.shape),
                                  rule="rgb_to_opponent_basis_M")
        elif name in src and tuple(src[name].shape) == tuple(target.shape):
            upgraded[name] = src[name].to(dtype=target.dtype, device=target.device).clone()
            used_src.add(name)
            copied.append(name)
        elif (name == "prior.stem.weight" and name in src
              and src[name].ndim == 4 and target.ndim == 4
              and src[name].shape[0] == target.shape[0]
              and src[name].shape[1] == 306 and target.shape[1] == 312
              and src[name].shape[2:] == target.shape[2:]):
            padded = torch.zeros_like(target)
            padded[:, :306].copy_(src[name].to(dtype=target.dtype, device=target.device))
            upgraded[name] = padded
            used_src.add(name)
            extended[name] = dict(source_shape=list(src[name].shape), target_shape=list(target.shape),
                                  rule="copy_first_306_zero_pad_v5_aux_6ch")
        elif (_is_frame_first_weight(name) and name in src
              and src[name].ndim == 4 and target.ndim == 4
              and src[name].shape[0] == target.shape[0]
              and src[name].shape[1] == 15 and target.shape[1] == 17
              and src[name].shape[2:] == target.shape[2:]):
            padded = torch.zeros_like(target)
            padded[:, :15].copy_(src[name].to(dtype=target.dtype, device=target.device))
            upgraded[name] = padded
            used_src.add(name)
            extended[name] = dict(source_shape=list(src[name].shape), target_shape=list(target.shape),
                                  rule="copy_first_15_zero_pad_homog_taylor_2ch")
        elif name not in src and name.startswith(_V4_ZERO_NEW_PREFIXES):
            upgraded[name] = torch.zeros_like(target)
            newly_initialized.append(name)
        else:
            src_shape = list(src[name].shape) if name in src else None
            raise ValueError(f"v4 upgrade unexpected or incompatible key {name!r}: "
                             f"source_shape={src_shape}, target_shape={list(target.shape)}")
    unused = sorted(src.keys() - used_src)
    if unused:
        raise ValueError(f"v4 upgrade left unused source keys: {unused}")
    model.load_state_dict(upgraded, strict=True)
    return dict(
        checkpoint_sha256=file_sha256(path),
        step=source.get("step"),
        weights=weights,
        source_contract=source["contract"],
        upgrade="v4",
        copied_keys_count=len(copied),
        extended_keys=extended,
        newly_initialized_keys=sorted(newly_initialized),
        initialized_weights_sha256=_weights_sha256(model.state_dict()),
    )


def _load_for_resume(path, device):
    try:
        return load_checkpoint(path, device, weights="model")
    except Exception as error:
        raise ValueError(f"Cannot read resume checkpoint {path} (missing, corrupt or incompatible): {error}") from error


def _journal_offsets(output):
    result = {}
    for name in JOURNALS:
        path = output / name
        if path.exists():
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
                result[name] = os.fstat(stream.fileno()).st_size
        else:
            result[name] = 0
    return result


def _restore_journals(output, offsets):
    for name in JOURNALS:
        path, offset = output / name, offsets[name]
        if offset and (not path.is_file() or path.stat().st_size < offset):
            raise ValueError(f"Run journal {path} is shorter than the resume checkpoint")
    for name in JOURNALS:
        path, offset = output / name, offsets[name]
        if offset or path.exists():
            with path.open("r+b") as stream:
                stream.truncate(offset)
                os.fsync(stream.fileno())


def _restore_best(output, selection):
    target = output / "best.pt"
    if selection["best"] is None:
        target.unlink(missing_ok=True)
        return
    record = selection["best"]
    source = output / record["artifact"]
    if not source.is_file() or file_sha256(source) != record["checkpoint_sha256"]:
        raise ValueError(f"Selected checkpoint is missing or corrupt: {source}")
    if not target.is_file() or not source.samefile(target):
        def link(temporary):
            temporary.unlink()
            os.link(source, temporary)
        _replace_file(target, link)


def _record_validation(output, model, ema, step, result, selection, contract_sha, *,
                       validation_identity, diagnostic_reasons):
    score = _number(result["score"]) if result["score"] is not None else None
    eligible = result["eligible"] is True
    if eligible and score is None:
        raise ValueError("Eligible validation must have a finite score")
    best = selection["best"]
    choose = not diagnostic_reasons and eligible and (best is None or score < best["score"])
    evaluated = result["evaluated_weights_sha256"]
    row = dict(step=step, eligible=eligible, score=score, selected=choose, branch="ema",
               diagnostic=bool(diagnostic_reasons), diagnostic_reasons=diagnostic_reasons,
               ineligible_reasons=result["ineligible_reasons"], evaluated_weights_sha256=evaluated,
               contract_sha256=contract_sha)
    if choose:
        actual = validate.weights_sha256(ema)
        if actual != evaluated:
            raise ValueError(f"Evaluated EMA weights SHA-256 mismatch: expected {evaluated}, got {actual}")
        name = f".evaluated-{step:08d}.pt"
        path = output / name
        atomic_checkpoint(model, path, step=step, ema=ema, selected_weights="ema",
                          weights_identity={"branch": "ema"}, evaluated_weights_sha256=evaluated,
                          score=score, validation_identity=validation_identity, training_contract_sha256=contract_sha)
        selection["best"] = dict(row, artifact=name, checkpoint_sha256=file_sha256(path))
    selection["history"].append(row)
    gates = result["gates"]
    single_scale_ratios = {}
    for name, group in gates.get("natural_validation", {}).get("groups", {}).items():
        if single := group.get("single_scale"):
            reference = single["reference"]
            single_scale_ratios[name] = dict(value=single["value"] / reference if reference else None,
                                             limit=single["limit"] / reference if reference else None)
    _append(output / "validation.jsonl", [dict(row, gates=gates, natural_single_scale_ratios=single_scale_ratios,
            timing_seconds=result["timing_seconds"], integrity_seconds=result["integrity_seconds"])])


def _write_failure(output, run_record, phase, step, error, safe):
    failure = dict(phase=phase, step=step, exception=type(error).__name__, message=str(error),
                   traceback=traceback.format_exc(), last_safe_checkpoint=safe)
    run_record.update(status="failed", failure=dict(phase=phase, step=step, message=str(error)), safe_checkpoint=safe)
    for path, value in ((output / "failure.json", failure), (output / "run.json", run_record)):
        try:
            write_json(path, value)
        except OSError as write_error:
            print(f"Could not write {path}: {write_error}; {failure}", file=sys.stderr)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--size", choices=("S", "M", "L"), default="S")
    parser.add_argument("--frame-check", choices=("plain", "blind", "off"), default="plain")
    parser.add_argument("--offset", action=argparse.BooleanOptionalAction, default=True)
    for name, value in asdict(LossWeights()).items():
        parser.add_argument(f"--{name.replace('_', '-')}-weight", type=float, default=value)
    parser.add_argument("--loss-calibration", required=True, metavar="PATH|none")
    parser.add_argument("--preflight", required=True, metavar="PATH|none")
    parser.add_argument("--allow-unverified-gate", action="store_true",
                        help="Run in diagnostic mode with unverified or disabled reports")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch-256", type=int, default=1)
    parser.add_argument("--batch-512", type=int, default=1)
    parser.add_argument("--large-every", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lr-floor", type=float, default=.05,
                        help="Cosine learning-rate floor ratio relative to --lr (default: 0.05)")
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=1.)
    parser.add_argument("--ema", type=float, default=.999)
    parser.add_argument("--ema-warmup", action="store_true",
                        help="Ramp EMA decay as min(ema, (1 + step) / (10 + step)) during early steps")
    parser.add_argument("--warmup-steps", type=int, default=None,
                        help="Linear warmup steps (default: min(2000, steps // 10))")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32",
                        help="Network forward/backward compute precision (sensor/loss/weights stay FP32)")
    parser.add_argument("--fast-kernels", action="store_true",
                        help="Enable cuDNN/MIOpen benchmark, foreach AdamW/EMA, and reduced host syncs")
    parser.add_argument("--prefetch-batches", action="store_true",
                        help="Overlap next-step data read and simulation with current fwd/bwd/opt")
    parser.add_argument("--seed", type=int, default=840521)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--mixed-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--resume", type=Path)
    start.add_argument("--initialize", type=Path)
    parser.add_argument("--initialize-weights", choices=("model", "ema"))
    parser.add_argument("--initialize-upgrade", choices=("none", "v3", "v4"), default="none",
                        help="Audited cross-contract initialization upgrade (default: none/strict)")
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--validate-every", type=int, default=1000)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--metrics-every", type=int, default=50)
    parser.add_argument("--validation", choices=("auto", "none"), default="auto")
    parser.add_argument("--validation-config", type=Path)
    parser.add_argument("--registered-valid", type=Path)
    parser.add_argument("--registered-valid-generated", type=Path)
    parser.add_argument("--registered-valid-generated-sha256")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--registration", "--registration-mix", dest="registration_mix")
    parser.add_argument("--allow-ideal-registration", action="store_true")
    add_registration_gate_arguments(parser)
    parser.add_argument("--registered-train", type=Path)
    parser.add_argument("--registered-fraction", type=float, default=0.)
    parser.add_argument("--registration-provider", choices=("model", "ideal", "subpixel_clean"), default="model")
    parser.add_argument("--recipe", choices=("default", "stress"), default="default")
    parser.add_argument("--context", type=int, default=16)
    parser.add_argument("--render-margin", type=int, default=16)
    parser.add_argument("--native-256", type=int, default=256)
    parser.add_argument("--native-512", type=int, default=512)
    args = parser.parse_args(argv)
    if (min(args.steps, args.batch_256, args.batch_512, args.large_every, args.checkpoint_every,
            args.metrics_every, args.validate_every) < 1 or args.workers < 0):
        parser.error("steps, batches and intervals must be positive and workers nonnegative")
    if args.warmup_steps is None:
        args.warmup_steps = min(DEFAULT_WARMUP_STEPS, args.steps // 10)
    if not 0 <= args.warmup_steps < args.steps:
        parser.error("warmup must be shorter than the update budget")
    if not 0 <= args.seed < 2**63:
        parser.error("seed must be in [0, 2**63)")
    if (not all(math.isfinite(value) for value in (args.lr, args.lr_floor, args.weight_decay, args.grad_clip, args.ema))
            or args.lr <= 0 or not 0 < args.lr_floor <= 1
            or min(args.weight_decay, args.grad_clip) < 0 or not 0 <= args.ema < 1):
        parser.error("invalid optimizer or EMA configuration")
    if args.max_seconds is not None and not (math.isfinite(args.max_seconds) and args.max_seconds > 0):
        parser.error("max-seconds must be finite and positive")
    try:
        args.registration_mix_parsed = parse_registration_mix(args.registration_mix or f"{args.registration_provider}:1.0")
        _simulator_configs(args)
        _loss_weights(args)
    except ValueError as error:
        parser.error(str(error))
    if not 0 <= args.registered_fraction <= 1:
        parser.error("registered-fraction must be in [0,1]")
    if ("ideal" in dict(args.registration_mix_parsed) or args.registration_provider == "ideal") and not args.allow_ideal_registration:
        parser.error("ideal registration requires --allow-ideal-registration")
    if args.registered_fraction and not uses_registered(args):
        parser.error("--registered-fraction requires external in --registration-mix")
    if uses_registered(args) and args.registered_train is None:
        parser.error("external registration requires --registered-train")
    if args.validation == "auto" and args.registered_valid is None:
        parser.error("--validation auto requires --registered-valid")
    if args.validation == "none" and (args.validation_config is not None
            or args.registered_valid_generated is not None or args.registered_valid_generated_sha256 is not None):
        parser.error("--validation-config and --registered-valid-generated options require --validation auto")
    if (args.registered_valid_generated is not None or args.registered_valid_generated_sha256 is not None) and (
            args.registered_valid_generated is None or not valid_sha256(args.registered_valid_generated_sha256)):
        parser.error("--registered-valid-generated requires a path and --registered-valid-generated-sha256 (64 hex digits)")
    if args.initialize_upgrade != "none":
        if args.initialize is None:
            parser.error("--initialize-upgrade requires --initialize")
        if args.initialize_weights not in ("model", "ema"):
            parser.error("--initialize-upgrade requires explicit --initialize-weights {model,ema}")
    return args


def _loss_weights(args):
    return LossWeights(**{name: getattr(args, f"{name}_weight") for name in vars(LossWeights())})


@contextmanager
def _stop_at_boundary():
    stop = []
    def request(signum, _frame):
        if not stop:
            stop.append(signal.Signals(signum).name)
    previous = signal.signal(signal.SIGTERM, request)
    try:
        yield stop
    finally:
        signal.signal(signal.SIGTERM, previous)


def _check_training_gate(args, model, configs, weights, identities, calibration, registration, registered):
    loss = gate.loss_contract(data=identities, calibration=calibration, registration=registration,
                              configs=configs, large_every=args.large_every, registration_mix=args.registration_mix_parsed,
                              model=model, frame_check=args.frame_check, device=args.device,
                              registered_fraction=args.registered_fraction, registered_set=registered)
    normalizers, loss_sha, loss_reasons = gate.check_loss_calibration(args.loss_calibration, loss)
    preflight = gate.preflight_contract(loss, size=args.size, model=model, weights=weights, loss_sha256=loss_sha)
    preflight_sha, preflight_reasons = gate.check_preflight(args.preflight, preflight, loss_sha256=loss_sha)
    receipt = dict(allow_unverified=args.allow_unverified_gate,
                   loss_calibration=dict(sha256=loss_sha, contract_sha256=gate.contract_sha256(loss),
                                         passed=not loss_reasons, reasons=loss_reasons),
                   preflight=dict(sha256=preflight_sha, contract_sha256=gate.contract_sha256(preflight),
                                  passed=not preflight_reasons, reasons=preflight_reasons))
    failures = [f"{option} {path}: {reason}"
                for option, path, reasons in (("--loss-calibration", args.loss_calibration, loss_reasons),
                                              ("--preflight", args.preflight, preflight_reasons)) for reason in reasons]
    if failures and not args.allow_unverified_gate:
        raise ValueError("Training gate refused startup:\n- " + "\n- ".join(failures))
    reasons = ([*registration["diagnostic_reasons"], "--allow-unverified-gate enabled", *failures]
               if args.allow_unverified_gate else registration["diagnostic_reasons"])
    return normalizers, receipt, reasons


def run(args):
    started = time.monotonic()
    registration = registration_identity(args)
    if args.registered_train is not None and args.registered_valid is not None:
        registered_data.check_disjoint(args.registered_train, args.registered_valid)
    registered = registered_identity(args.registered_train)
    if args.validation == "none" and args.registered_valid is not None:
        registered_identity(args.registered_valid, partition="valid")
    if not uses_registered(args):
        registered = None
    configs = _simulator_configs(args)
    identities = data_identity(args.data, args.mixed_manifest,
                               source_sides=[config.source_side for config in configs.values()])
    calibration = _calibration_identity(registration.get("sha256"))
    torch.manual_seed(args.seed)
    model = make_pipeline(args.size, args.frame_check, args.offset)
    weights = _loss_weights(args)
    normalizers, gate_receipt, reasons = _check_training_gate(
        args, model, configs, weights, identities, calibration, registration, registered)
    device = setup_device(args.device, fast_kernels=args.fast_kernels)
    validation, validation_contract, validation_timing = _validation_objects(args, device, configs[256])
    schedule = DataSchedule(args.batch_256, args.batch_512, args.large_every)
    contract = _build_contract(args, model, configs, schedule, weights, normalizers, gate_receipt["loss_calibration"]["sha256"],
                               identities=identities, registration=registration, calibration=calibration,
                               registered=registered, gate_receipt=gate_receipt, validation=validation_contract)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=bool(args.resume))
    with (output / ".training.lock").open("a") as lock, _stop_at_boundary() as stop:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run(args, output, stop, started=started, reasons=reasons, contract=contract, model=model,
                    configs=configs, schedule=schedule, weights=weights, normalizers=normalizers, device=device,
                    validation=validation, validation_timing=validation_timing)


def _run(args, output, stop, *, started, reasons, contract, model, configs, schedule, weights, normalizers,
         device, validation, validation_timing):
    phase, step, safe = "startup", 0, None
    arguments = json.loads(json.dumps(vars(args), default=str))
    diagnostic = bool(reasons)
    registration = contract["registration"]["calibration_gate"]
    identities = contract["data"]
    record = dict(schema=TRAINING_SCHEMA, status="starting", arguments=arguments, segments=[],
                  diagnostic=diagnostic, diagnostic_reasons=reasons)
    pending = []
    try:
        if args.resume and (output / "run.json").is_file():
            record = json.loads((output / "run.json").read_text())
            safe = record.get("safe_checkpoint")
        segment = dict(arguments=arguments, started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       start_step=safe["step"] if safe else 0, diagnostic=diagnostic,
                       diagnostic_reasons=reasons, gate=contract["gate"], validation=validation_timing)
        record.setdefault("segments", []).append(segment)
        if reasons:
            print(f"*** HARDWARE DIAGNOSTIC ONLY: {', '.join(reasons)} ***", file=sys.stderr, flush=True)
        if not args.resume:
            record.update(registration=registration, gate=contract["gate"], validation=validation_timing)
        phase = "startup"
        environment = _runtime_identity(device)
        segment["environment"] = environment
        phase = "data"
        if not args.resume:
            verified = data_identity(args.data, args.mixed_manifest,
                                     source_sides=[config.source_side for config in configs.values()],
                                     verify_pixels=True)
            if difference := _first_difference(identities, verified, "data"):
                raise ValueError(f"Data identity changed after training gate validation at {difference}")
        contract_sha = canonical_sha256(contract)
        if not args.resume:
            record.update(contract=contract, contract_sha256=contract_sha, runtime_contract=environment["required"],
                          parameters=sum(parameter.numel() for parameter in model.parameters()),
                          pixel_verification=dict(status="verified", **identities["pixels"]),
                          inference_weights="--weights ema" if args.validation == "none" or diagnostic else "best.pt selection")
        else:
            segment["pixel_verification"] = "identity_only"
            segment["environment_difference"] = sorted(
                key for key, value in environment["observed"].items()
                if value != record["segments"][0].get("environment", {}).get("observed", {}).get(key))
        selection = dict(best=None, history=[], last_step=0, budget_completed=False)
        initialization = None
        state = None
        phase = "checkpoint"
        if args.resume:
            path = args.resume / "last.pt" if args.resume.is_dir() else args.resume
            recorded_path = output / "run.json"
            path = path.resolve()
            if path.parent != output or not recorded_path.is_file():
                raise ValueError("Resume requires a checkpoint from its original run directory")
            last_path = output / "last.pt"
            if path != last_path and last_path.exists():
                raise ValueError("Resume from the latest committed last.pt in this run")
            safe = None
            model, state = _load_for_resume(path, "cpu")
            step = state["step"]
            safe = dict(path=str(path), step=step)
            _require_contract(contract, state.get("training_contract"))
            _require_contract(contract, record.get("contract"))
            for prior in (state.get("runtime_contract"), record.get("runtime_contract")):
                difference = _first_difference(environment["required"], prior, "runtime_contract")
                if difference:
                    raise ValueError(f"Resume runtime differs at {difference}")
            segment["start_step"] = step
            if (type(step) is not int or not 0 <= step <= args.steps
                    or state["seen_samples"] != schedule.seen(step)
                    or state["scheduler"]["last_step"] != step):
                raise ValueError("Resume checkpoint counters disagree with the schedule")
            selection, initialization = state["selection"], state["initialization"]
            if diagnostic and selection["best"] is not None:
                raise ValueError("Diagnostic checkpoints cannot carry a selected best.pt")
            _restore_best(output, selection)
            _restore_journals(output, state["journal_offsets"])
        elif args.initialize:
            if args.initialize_upgrade == "v3":
                initialization = upgrade_v3_checkpoint(model, args.initialize, weights=args.initialize_weights)
            elif args.initialize_upgrade == "v4":
                initialization = upgrade_v4_checkpoint(model, args.initialize, weights=args.initialize_weights)
            else:
                initialized, source = load_checkpoint(args.initialize, weights=args.initialize_weights)
                if initialized.model_config() != model.model_config():
                    raise ValueError("Initialization model configuration differs")
                model.load_state_dict(initialized.state_dict())
                initialization = dict(checkpoint_sha256=file_sha256(args.initialize), step=source.get("step"),
                                      weights=args.initialize_weights or source.get("selected_weights", "model"))
                del initialized, source
        model.to(device).train()
        use_foreach = bool(args.fast_kernels and device.type != "mps")
        optimizer = make_optimizer(model, args.lr, args.weight_decay, foreach=use_foreach)
        ema = initial_ema(model) if state is None else {name: value.to(device) for name, value in state["ema"].items()}
        if state is not None:
            optimizer.load_state_dict(state["optimizer"])
            del state
        record.pop("failure", None)
        record.update(status="running", safe_checkpoint=safe, initialization=initialization)
        write_json(output / "run.json", record)

        def flush():
            if not pending:
                return
            fetched_rows = torch.stack([torch.stack((*values["losses"].values(), values["gradient_norm"], values["clip_scale"]))
                                        for _, values, _ in pending]).cpu().tolist()
            int_tensors, float_tensors, label_specs = [], [], []
            for metadata, _, labels in pending:
                for sample, sample_labels in zip(metadata["samples"], labels):
                    keys = sorted(key for key, value in sample_labels.items()
                                  if value.ndim == 0 and not value.is_floating_point())
                    bool_flags = [sample_labels[key].dtype == torch.bool for key in keys]
                    start = len(int_tensors)
                    int_tensors.extend(sample_labels[key].to(device, dtype=torch.int64) for key in keys)
                    gain_idx = None
                    if "display_gain" in sample_labels:
                        gain_idx = len(float_tensors)
                        float_tensors.append(sample_labels["display_gain"].to(device, dtype=torch.float32).reshape(()))
                    label_specs.append((sample, keys, bool_flags, start, len(keys), gain_idx))
            host_ints = torch.stack(int_tensors).cpu().tolist() if int_tensors else []
            host_floats = torch.stack(float_tensors).cpu().tolist() if float_tensors else []
            for sample, keys, bool_flags, start, count, gain_idx in label_specs:
                sample["labels"] = {key: bool(value) if is_bool else value
                                    for key, is_bool, value in zip(keys, bool_flags, host_ints[start:start + count])}
                if gain_idx is not None:
                    sample["display_gain"] = _number(host_floats[gain_idx])
            rows = [dict(metadata, losses=dict(zip(values["losses"], fetched[:-2])),
                         gradient_norm=fetched[-2], clip_scale=fetched[-1])
                    for (metadata, values, _), fetched in zip(pending, fetched_rows)]
            _append(output / "metrics.jsonl", rows)
            pending.clear()

        def snapshot():
            return dict(step=step, seen_samples=schedule.seen(step), training_contract=contract,
                        runtime_contract=environment["required"],
                        optimizer=optimizer.state_dict(), scheduler=dict(last_step=step), ema=ema,
                        initialization=initialization)

        def commit(end_reason=None):
            nonlocal safe
            if args.fast_kernels and not _finite((*model.parameters(), *_moments(optimizer).values(), *ema.values())):
                raise NumericalFailure("Non-finite parameter, optimizer, or EMA state before checkpoint")
            flush()
            selection.update(last_step=step, budget_completed=step == args.steps,
                             no_passing_checkpoint=selection["best"] is None)
            destination = output / "last.pt"
            if safe is None or safe["step"] != step:
                atomic_checkpoint(model, destination, **snapshot(), journal_offsets=_journal_offsets(output),
                                  selection=selection)
                safe = dict(path=str(destination), step=step)
            _restore_best(output, selection)
            write_json(output / "selection.json", selection)
            record.update(safe_checkpoint=safe, last_step=step, budget_completed=step == args.steps,
                          status="complete" if step == args.steps else "paused" if end_reason else "running",
                          stop_reason=end_reason)
            segment.update(last_step=step, stop_reason=end_reason, status=record["status"])
            write_json(output / "run.json", record)

        if step == args.steps:
            commit()
            return 0
        phase = "registration_calibration"
        registration_sha256 = registration.get("sha256")
        simulators = {lane: make_simulator(config, registration_sha256=registration_sha256, model=registration["model"])
                      for lane, config in configs.items()}
        calibration_checked = set()
        phase = "data"
        readers = make_loaders(args, configs, step, args.steps, pin_memory=device.type == "cuda",
                               registered=contract["registration"]["registered_train"])
        if validation is not None and safe is None:
            commit()
        prefetcher = (_BatchPrefetcher(readers, simulators, schedule, device, args.seed,
                                       registration_sha256=registration_sha256)
                      if args.prefetch_batches else None)
        try:
            if prefetcher is not None and step < args.steps and not stop:
                prefetcher.submit(step)
            for index in range(step, args.steps):
                if stop:
                    break
                step = index + 1
                lane = schedule.native_size(index)
                timed = step % args.metrics_every == 0 or step == 1
                validate_now = validation is not None and step % args.validate_every == 0
                phase = "data"
                if timed:
                    synchronize(device)
                    reset_peak(device)
                preassembled = None
                sim_seconds = None
                if prefetcher is not None:
                    lane, samples, simulator, batch, labels_pre, data_seconds, sim_seconds = prefetcher.take(index)
                    preassembled = (batch, labels_pre)
                    if index + 1 < args.steps and not stop and not validate_now:
                        prefetcher.submit(index + 1)
                else:
                    before = time.perf_counter()
                    samples = next(readers[lane])
                    data_seconds = time.perf_counter() - before
                    simulator = step_simulator(simulators[lane], args.seed, index)
                pooling = pool_offset(args.seed, step)
                lr = learning_rate(args.lr, step, args.steps, args.warmup_steps, floor=args.lr_floor)
                decay = ema_decay(args.ema, step, warmup=args.ema_warmup)
                phase = "training"
                metadata = dict(step=step, native_size=configs[lane].native_size, batch_size=len(samples),
                                source_origin=simulator.config.source_origin, full_size=simulator.config.sensor_size,
                                frame_margin_cells=frame_margin_cells(model),
                                pool_offset=pooling, learning_rate=lr, frame_check=args.frame_check,
                                offset="enabled" if model.offset_enabled else "disabled",
                                samples=[{key: sample[key] for key in ("address", "provider", "source_family", "source_id")}
                                         for sample in samples])
                step_kwargs = {}
                if args.precision != "fp32":
                    step_kwargs["precision"] = args.precision
                if args.fast_kernels:
                    step_kwargs["fast_kernels"] = True
                    step_kwargs["check_state"] = timed
                if preassembled is not None:
                    step_kwargs["preassembled"] = preassembled
                    step_kwargs["sim_seconds"] = sim_seconds
                values, labels, timing = train_step(
                    model, optimizer, ema, samples, simulator, device=device, weights=weights,
                    normalizers=normalizers, pooling=pooling, lr=lr, grad_clip=args.grad_clip, decay=decay,
                    registration_sha256=registration_sha256 if (prefetcher is None and lane not in calibration_checked) else None,
                    timed=timed, diagnose=lambda details: write_json(output / "numerical-failure.json",
                                                                     dict(metadata, contract_sha256=contract_sha, **details)),
                    **step_kwargs)
                if prefetcher is None and registration_sha256 and any(sample["provider"] != "external" for sample in samples):
                    calibration_checked.add(lane)
                pending.append((metadata, values, labels))
                phase = "checkpoint"
                if timed:
                    total = data_seconds + sum(timing.values())
                    _append(output / "runtime.jsonl", [dict(step=step, native_size=metadata["native_size"],
                            batch_size=len(samples), data=data_seconds, **timing, total=total,
                            wait_share=data_seconds / total, data_samples_per_second=len(samples) / max(data_seconds, 1e-12),
                            memory=memory(device))])
                    flush()
                if validate_now:
                    phase = "validation"
                    result = _validate_once(validation, model, ema, configs[256])
                    _record_validation(output, model, ema, step, result, selection, contract_sha,
                                       validation_identity=contract["validation"]["identity"], diagnostic_reasons=reasons)
                phase = "checkpoint"
                milestone = step % args.checkpoint_every == 0
                expired = args.max_seconds is not None and time.monotonic() - started >= args.max_seconds
                reason = stop[0] if stop else "max_seconds" if expired else "budget" if step == args.steps else None
                if milestone or validate_now or reason:
                    commit(reason)
                if milestone:
                    def link_last(temporary):
                        temporary.unlink()
                        os.link(output / "last.pt", temporary)
                    _replace_file(output / f"step-{step:08d}.pt", link_last)
                if reason:
                    break
        finally:
            if prefetcher is not None:
                prefetcher.close()
        phase = "checkpoint"
        if stop and record.get("stop_reason") != stop[0]:
            commit(stop[0])
    except Exception as error:
        if record.get("segments"):
            record["segments"][-1].update(status="failed", failure_step=step)
        _write_failure(output, record, phase, step, error, safe)
        raise
    return 0


def main(argv=None):
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("N7 training requires a single process")
    return run(_parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
