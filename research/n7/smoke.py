"""Fail-closed N7 accelerator qualification and portable FP32 reference."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import resource
import statistics
import sys
import time
import traceback
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from reference.network import AUXILIARY, STATISTICS, N7Config
from . import pipeline, train
from .data import (ADDRESS_LIMIT, DataSchedule, SUPERVISION, batch_addresses, canonical_sha256, check_registration_metadata,
                   choose_registration, file_sha256, make_loaders, parse_registration_mix,
                   roi_seed, step_origin, step_simulator)
from .evidence import KEYS, validate
from .losses import LossNormalizers, LossWeights
from .normalize import WEIGHT_SMOOTHING
from .simulate import SimulatorConfig
from .unfold import bilinear, gather, unfold


REFERENCE_SCHEMA = "n7-smoke-v11"
CPU_LIMIT = 1e-5
# pixel_snr normalizes by 2*sigma + 0.03*|target|, amplifying a 1-ULP (~4e-8) forward
# rounding difference near zero to ~1e-5 in backward intermediates across CPU thread counts.
BACKWARD_CPU_LIMIT = 2e-5
DEVICE_FLOOR, DEVICE_FACTOR, DEVICE_CAP = 3e-6, 8., 2e-5
FP32_UNIT_ROUNDOFF, FP64_UNIT_ROUNDOFF = 2.**-24, 2.**-53
GEOMETRY_LIMITS = {"position_fraction": 1e-3, "tap_flip_fraction": 1e-4}
NATIVE_GRADIENT_COSINE_MIN = .999
NATIVE_GRADIENT_NORM_TOLERANCE = .01
FRAME_GRADIENT = "gradient.frame_check.head.weight"
FRAME_CHANNELS = ("confidence", "dx", "dy")


def _frame_channels(count):
    if count == 1:
        return ("confidence",)
    if count == 3:
        return FRAME_CHANNELS
    if count == 5:
        return ("confidence_R", "confidence_G", "confidence_B", "dx", "dy")
    raise ValueError(f"Unsupported FrameCheck output channel count: {count}")
POINT_WEIGHT_FLOOR = 1e-6
POINT_BUDGETS = {
    "unfold": {"observed": (2e-6, 2e-5), "low_weight": (2e-6, 1e-5)},
    "physical": {"observed": (2e-6, 2e-5), "low_weight": (1e-6, 1e-5)},
}
COMPARISONS = ("reference_cpu", "reference")
COMPARISON_GATES = ("geometry", "numerics", "own_geometry_replay", "native_frame_gradient")
REQUIRED = ("identity", "data_identity", "device_ops", "simulator", "reference_cpu", "reference", "stress",
            "memory_stability", "capacity_M", "mixed_M", "data_wait", "capacity_L", "mixed_L")
BACKWARD_DEPENDENCIES = {
    "output": (),
    "frame.aux_confidence": (),
    "frame.aux_offset": (),
    "prior.residual": ("output",),
    "prior.statistics": ("prior.residual",),
    "prior.auxiliary": ("prior.residual",),
    "normalize.statistics": ("prior.statistics",),
    "normalize.auxiliary": ("prior.auxiliary",),
    "amplitude": ("output", "normalize.statistics", "normalize.auxiliary"),
    "normalize.lowpass": ("normalize.statistics", "normalize.auxiliary"),
    "physical": ("output", "amplitude", "normalize.lowpass", "normalize.statistics"),
    "unfold.W": ("physical", "normalize.statistics"),
    "unfold.S": ("physical", "normalize.statistics"),
    "unfold.MX": ("normalize.statistics",),
    "unfold.MY": ("normalize.statistics",),
    "unfold.C": ("normalize.statistics",),
    "frame.confidence": ("frame.aux_confidence", "normalize.auxiliary", "unfold.W", "unfold.S", "unfold.MX", "unfold.MY", "unfold.C"),
    "frame.offset": ("frame.aux_offset",),
    "frame.logits": ("frame.confidence", "frame.offset"),
    "frame.head_input": ("frame.logits",),
}


def _write(path, payload):
    def compressed(temporary):
        with temporary.open("wb") as file, gzip.GzipFile(filename="", fileobj=file, mode="wb",
                                                        compresslevel=3, mtime=0) as stream:
            torch.save(payload, stream)
    train._replace_file(path, compressed)


def _read(path, expected_sha256, *, schema=REFERENCE_SCHEMA):
    compressed = Path(path).read_bytes()
    digest = hashlib.sha256(compressed).hexdigest()
    if not train.valid_sha256(expected_sha256) or digest != expected_sha256.lower():
        raise ValueError(f"Reference file {path}: SHA-256 mismatch (expected {expected_sha256}, actual {digest})")
    value = torch.load(io.BytesIO(gzip.decompress(compressed)), map_location="cpu", weights_only=True)
    if value.get("schema") != schema:
        raise ValueError(f"Unsupported smoke reference format; expected {schema}")
    return value


def _bytes(tensor):
    return tensor.detach().contiguous().reshape(-1).view(torch.uint8)


def tensor_error(actual, reference, *, weight=None, valid=None, limit=CPU_LIMIT, exact=False):
    if actual.shape != reference.shape or actual.dtype != reference.dtype or not actual.numel():
        return dict(error="tensor shape or dtype mismatch", relative_l2=None, max_local=None, passed=False)
    actual, reference = actual.detach().cpu(), reference.detach().cpu()
    identical = torch.equal(_bytes(actual), _bytes(reference)) if exact else None
    actual, reference = actual.double(), reference.double()
    delta = (actual - reference).abs()
    if not bool(torch.isfinite(delta).all() & torch.isfinite(reference).all()):
        return dict(error="nonfinite tensor", relative_l2=None, max_local=None, passed=False)
    amplitude = float(reference.abs().max())
    denominator = reference.abs() + 1e-3 * amplitude if amplitude else 1e-12
    local = delta / denominator

    def location(flat_index):
        position = []
        for size in reversed(reference.shape):
            flat_index, index = divmod(flat_index, size)
            position.append(index)
        return tuple(reversed(position))

    def point(index):
        return dict(index=list(index), reference=float(reference[index]), actual=float(actual[index]),
                    abs_error=float(delta[index]), weight=weight(index) if weight else None,
                    valid=valid(index) if valid else None)

    actual_norm, reference_norm = float(actual.norm()), float(reference.norm())
    ratios = dict(relative_l2=float(delta.norm()) / max(reference_norm, 1e-12), max_local=float(local.max()))
    count = delta.numel()
    p99 = float(delta.flatten().kthvalue(math.ceil(.999 * count)).values)
    return dict(**ratios, max_abs=float(delta.max()), peak_local=point(location(int(local.argmax()))),
                peak_absolute=point(location(int(delta.argmax()))), reference_max_abs=amplitude,
                p99_9_abs=p99, norm_ratio=actual_norm / reference_norm if reference_norm else None,
                cosine=max(-1., min(1., float(torch.dot(actual.flatten(), reference.flatten())) /
                                   (actual_norm * reference_norm))) if actual_norm and reference_norm else None,
                limit=0. if exact else limit, rule="exact" if exact else "relative_l2",
                passed=identical if exact else ratios["relative_l2"] <= limit)


def _probe_source(config):
    axis = (torch.arange(config.source_side, dtype=torch.float32) + .5) / config.source_side
    rows, cols = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack((.1 + .5 * cols + .1 * torch.sin(rows * 83.),
                        .15 + .5 * rows + .1 * torch.cos(cols * 119.),
                        .2 + .4 * rows * cols + .1 * torch.sin((rows + cols) * 157.)))


def _reference_simulator(seed, native_size, offset, registration_sha256):
    simulator = train.make_simulator(SimulatorConfig(native_size=native_size, offset_correction=offset),
                                     registration_sha256=registration_sha256)
    return step_simulator(simulator, seed, 0)


def _reference_batch(seed, native_size, offset, registration_sha256):
    simulator = _reference_simulator(seed, native_size, offset, registration_sha256)
    batch = simulator.sample(_probe_source(simulator.config)[None], seed=seed & (ADDRESS_LIMIT - 1),
                             source_linear=True, provider="model")
    check_registration_metadata(batch, registration_sha256)
    result = {**{name: batch[name] for name in (*KEYS, *SUPERVISION, "source_origin", "full_size")},
              "labels": {"night": batch["labels"]["night"]}}
    if "support_frames" in batch:
        result["support_frames"] = batch["support_frames"]
    return result


def _perturb_heads(model, seed):
    rng = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        heads = [(model.prior.head, .01)]
        if hasattr(model.prior, "refine_2x"):
            heads.append((model.prior.refine_2x[-1], .01))
        heads.append((model.frame_check.head, .01))
        for head, scale in heads:
            head.weight.normal_(std=scale, generator=rng)
        model.prior.head.bias.fill_(.001)
        if hasattr(model.prior, "refine_2x"):
            model.prior.refine_2x[-1].bias.fill_(.001)
        if model.frame_check.head.bias.numel() >= 3:
            model.frame_check.head.bias[-2:].fill_(.01)


def _measure_reference(model, batch, weights, normalizers, *, positions=None, geometry=None, all_gradients=False,
                       intermediates=None, boundary_audit=None, frame_weight_vjp=None):
    traces = {}
    captured = {}
    original_unfold = pipeline.unfold
    original_round = torch.round
    original_normalize = pipeline.normalize
    original_aux_loss = train.frame_check_loss

    def capture(name, value):
        if intermediates is not None:
            captured[name] = value
            if value.requires_grad:
                value.retain_grad()

    def normalize(*args, **kwargs):
        result = original_normalize(*args, **kwargs)
        for name, value in result.items():
            capture("amplitude" if name == "amplitude" else f"normalize.{name}", value)
        return result

    def frame_aux(confidence, offset, *args, **kwargs):
        bce, absolute = F.binary_cross_entropy, torch.Tensor.abs

        def observe_bce(probability, *args, **kwargs):
            capture("frame.aux_confidence", probability)
            if boundary_audit is not None:
                boundary_audit.rows["losses.py:binary_cross_entropy"] = dict(
                    calls=1, elements=probability.numel(), differentiable_calls=int(probability.requires_grad),
                    counts=dict(at_zero=int((probability == 0).count_nonzero()),
                                at_one=int((probability == 1).count_nonzero()),
                                at_backward_floor=int((probability * (1 - probability) == 1e-12).count_nonzero())))
            return bce(probability, *args, **kwargs)

        def observe_abs(error):
            capture("frame.aux_offset", error)
            return absolute(error)

        with patch.object(F, "binary_cross_entropy", observe_bce), patch.object(torch.Tensor, "abs", observe_abs):
            return original_aux_loss(confidence, offset, *args, **kwargs)

    def prior_hook(_module, inputs, output):
        capture("prior.statistics", inputs[0])
        capture("prior.auxiliary", inputs[1])
        capture("prior.residual", output)

    def frame_hook(_module, _inputs, output):
        capture("frame.confidence", output[0])
        capture("frame.offset", output[1])

    def head_hook(_module, inputs, output):
        capture("frame.head_input", inputs[0])
        capture("frame.logits", output)

    def weight_hook(name):
        def observe_weight(module, inputs, output):
            value = inputs[0].detach()

            def reduce(upstream):
                result = _conv_weight_vjp(value, upstream.detach(), module.kernel_size, module.padding)
                keep = getattr(module, "keep", None)
                if keep is not None:
                    for key in ("sum", "sum_abs"):
                        result[key].mul_(keep.cpu())
                frame_weight_vjp[name] = result

            output.register_hook(reduce)
        return observe_weight

    def observe(*args, **kwargs):
        if intermediates is not None:
            kwargs["compute_c"] = True
        if geometry is None:
            stats = original_unfold(*args, **kwargs)
        else:
            axes = []

            def record_round(value):
                rounded = original_round(value)
                axes.append(rounded.detach().to(torch.int32))
                return rounded

            with patch.object(torch, "round", record_round):
                stats = original_unfold(*args, **kwargs)
            if len(axes) == 2 and axes[0].shape == stats["positions"][:, :, 0].shape:
                geometry["tap_xy"] = torch.stack(axes, 2).cpu()
            elif len(axes) == 2 * batch["raw"].shape[1]:
                geometry["tap_xy"] = torch.stack(axes, 1).reshape_as(stats["positions"]).cpu()
            else:
                raise ValueError("Unfold comparison did not record X and Y rounding for every frame")
        traces.update({f"unfold.{name}": value.detach() for name, value in stats.items() if name != "positions"})
        for name, value in stats.items():
            if name != "positions":
                capture(f"unfold.{name}", value)
        return stats

    model.zero_grad(set_to_none=True)
    with ExitStack() as scope:
        scope.enter_context(patch.object(pipeline, "unfold", observe))
        if intermediates is not None:
            scope.enter_context(patch.object(pipeline, "normalize", normalize))
            scope.enter_context(patch.object(train, "frame_check_loss", frame_aux))
            for module, hook in ((model.prior, prior_hook), (model.frame_check, frame_hook),
                                 (model.frame_check.head, head_hook)):
                scope.callback(module.register_forward_hook(hook).remove)
        if boundary_audit is not None:
            scope.enter_context(boundary_audit)
        if frame_weight_vjp is not None:
            for name, module in _frame_weight_layers(model).items():
                scope.callback(module.register_forward_hook(weight_hook(name)).remove)
        prediction = model(batch, positions=positions, return_positions=geometry is not None)
        capture("output", prediction["output"])
        capture("physical", prediction["physical"])
        total, parts = train.training_loss(model, prediction, batch, weights, normalizers, (3, 5))
    if geometry is not None:
        geometry["positions"] = prediction.pop("positions").cpu()
    total.backward()
    if intermediates is not None:
        copied = {}
        for name in BACKWARD_DEPENDENCIES:
            value = captured.get(name)
            if value is None:
                intermediates[name] = None
            else:
                if id(value) not in copied:
                    copied[id(value)] = dict(value=value.detach().cpu(),
                                             gradient=value.grad.detach().cpu() if value.grad is not None else None)
                intermediates[name] = copied[id(value)]
    for key, value in prediction.items():
        traces[key] = value.detach()
    for name in ("confidence", "offset"):
        traces[f"reference_frame.{name}"] = prediction[name][:, 0].detach()
    traces.update({f"loss.{key}": value.detach() for key, value in parts.items()})
    parameters = dict(model.named_parameters())
    for name in _gradient_names(model, all_parameters=all_gradients):
        gradient = parameters[name].grad
        if gradient is None:
            raise ValueError(f"Missing reference gradient: {name}")
        traces[f"gradient.{name}"] = gradient.detach()
    return {name: value.cpu() for name, value in traces.items()}


def _forward_traces(traces):
    return {name: value for name, value in traces.items() if not name.startswith("gradient.")}


def _replay_check(native, replay):
    different = [name for name, value in _forward_traces(native).items()
                 if not torch.equal(_bytes(value), _bytes(replay[name]))]
    return dict(passed=not different, different_tensors=different)


class _BoundaryAudit(TorchFunctionMode):
    """Count exact branch boundaries in the observed forward pass."""

    def __init__(self):
        self.rows = {}

    def __torch_function__(self, function, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = function(*args, **kwargs)
        name = function.__name__
        comparisons = {"gt", "ge", "le", "lt", "__gt__", "__ge__", "__le__", "__lt__"}
        if name not in comparisons | {"clamp", "clamp_min", "clamp_max", "abs", "absolute", "sqrt", "round",
                                      "where", "amin", "amax", "maximum", "minimum", "sort", "binary_cross_entropy"}:
            return result
        frame = sys._getframe(1)
        while frame and (frame.f_globals.get("__name__", "").startswith("torch.")
                         or frame.f_code.co_name in {"observe_abs", "observe_bce"}):
            frame = frame.f_back
        if frame is None or frame.f_globals.get("__name__") not in {
                "n7.pipeline", "n7.unfold", "n7.normalize", "n7.losses", "reference.network"}:
            return result
        first = args[0] if args else kwargs.get("input")
        if not isinstance(first, torch.Tensor):
            return result
        with torch.no_grad():
            masks = {}
            if name in {"clamp", "clamp_min", "clamp_max"}:
                if name != "clamp_max" and (lower := kwargs.get("min", args[1] if len(args) > 1 else None)) is not None:
                    masks["at_min"] = first == lower
                index = 1 if name == "clamp_max" else 2
                if name != "clamp_min" and (upper := kwargs.get("max", args[index] if len(args) > index else None)) is not None:
                    masks["at_max"] = first == upper
            elif name in {"abs", "absolute", "sqrt", "round"}:
                masks["at_zero"] = first == 0
                if name == "round":
                    masks["half_integer"] = first.frac().abs() == .5
            elif name in comparisons | {"maximum", "minimum"}:
                masks["equal"] = first == args[1]
            elif name == "where" and len(args) == 3:
                masks["true_branch"] = first
                equal = args[1] == args[2]
                masks["equal_values"] = torch.broadcast_to(torch.as_tensor(equal, device=first.device), result.shape)
                first = result
            elif name == "binary_cross_entropy":
                masks.update(at_zero=first == 0, at_one=first == 1,
                             at_backward_floor=first * (1 - first) == 1e-12)
            elif name == "sort":
                dim = kwargs.get("dim", args[1] if len(args) > 1 else -1)
                masks["equal_adjacent_sorted"] = result.values.diff(dim=dim) == 0
            elif name in {"amin", "amax"}:
                dim = kwargs.get("dim", args[1] if len(args) > 1 else None)
                dim = tuple(range(first.ndim)) if dim is None else dim
                extreme = function(first, dim=dim, keepdim=True)
                masks["equal_reduction_extremum"] = first == extreme
                masks["tied_reduction_extremum"] = (first == extreme).sum(dim=dim) > 1
            if masks:
                site = f"{Path(frame.f_code.co_filename).name}:{frame.f_lineno}:{name}"
                row = self.rows.setdefault(site, dict(calls=0, elements=0, differentiable_calls=0, counts={}))
                row["calls"] += 1
                row["elements"] += first.numel()
                row["differentiable_calls"] += int(first.requires_grad)
                for label, mask in masks.items():
                    row["counts"][label] = row["counts"].get(label, 0) + int(mask.count_nonzero())
        return result


def _gradient_names(model, *, all_parameters=False):
    if all_parameters:
        return tuple(name for name, _ in model.named_parameters()
                     if model.frame_check_enabled or not name.startswith("frame_check."))
    deep = (f"prior.middle.{model.config.middle - 1}.second.weight" if model.config.middle
            else "prior.down.3.weight")
    names = ["prior.stem.weight", deep, "prior.head.weight"]
    if hasattr(model.prior, "refine_2x"):
        names.append(f"prior.refine_2x.{len(model.prior.refine_2x) - 1}.weight")
    names = tuple(names)
    return ("frame_check.head.weight", *names) if model.frame_check_enabled else names


def _reference_sources():
    root = Path(__file__).resolve().parents[1]
    names = ("data", "evidence", "gate", "losses", "noise", "normalize", "pipeline", "registration", "scenes",
             "simulate", "smoke", "train", "unfold")
    paths = [root / "n7" / f"{name}.py" for name in names] + sorted((root / "reference").glob("*.py"))
    return {str(path.relative_to(root)): file_sha256(path) for path in paths}


def _batch_sha256(batch):
    tensors = {**{key: batch[key] for key in (*KEYS, *SUPERVISION)}, "labels.night": batch["labels"]["night"]}
    if "support_frames" in batch:
        tensors["support_frames"] = batch["support_frames"]
    return canonical_sha256(dict(tensors=train._weights_sha256(tensors),
                                 source_origin=batch["source_origin"], full_size=batch["full_size"]))


def write_reference(path, *, size="M", seed=840521, native_size=512, normalizers=LossNormalizers(),
                    weights=LossWeights(), loss_sha="none", frame_check="plain", offset=True, registration_args,
                    from_v6=None):
    started = time.perf_counter()
    registration = train.registration_identity(registration_args)
    if "ideal" in dict(registration_args.registration_mix_parsed):
        raise ValueError("Reference generation requires model registration")
    train.setup_device("cpu")
    torch.manual_seed(seed)
    model = train.make_pipeline(size, frame_check, offset)
    _perturb_heads(model, seed + 1)
    registration_sha256 = registration["sha256"]
    calibration = train._calibration_identity(registration_sha256)
    previous = None
    if from_v6 is None:
        batch = _reference_batch(seed, native_size, model.offset_enabled, registration_sha256)
    else:
        if not registration["diagnostic"]:
            raise ValueError("Reusing a v6 fixture requires diagnostic registration")
        path_v6, digest = from_v6
        previous = _read(path_v6, digest, schema="n7-smoke-reference-v6")
        prior = previous["identity"]
        required = dict(size=size, seed=seed, native_size=native_size, model_config=model.model_config(),
                        diagnostic=True, calibration=calibration, normalizers=vars(normalizers),
                        loss_weights=vars(weights), loss_calibration_sha256=loss_sha)
        if changed := train._first_difference(required, {key: prior.get(key) for key in required}, "v6.identity"):
            raise ValueError(f"Cannot replay v6 reference: {changed} differs")
        batch = previous["batch"]
        if _batch_sha256(batch) != prior["input_sha256"] or (
                train._weights_sha256(previous["model_state"]) != prior["weights_sha256"]):
            raise ValueError("Cannot replay v6 reference: input or model state SHA-256 differs")
        model.load_state_dict(previous["model_state"])
    geometry = {}
    frame = _measure_reference(model, batch, weights, normalizers, geometry=geometry)
    if previous is not None and (not _replay_check(previous["expected"], frame)["passed"] or
            not torch.equal(_bytes(previous["geometry"]["positions"]), _bytes(geometry["positions"]))):
        raise ValueError("Replaying the v6 fixture changed its native forward or sampled positions")
    intermediates, boundaries, frame_weight_vjp = {}, _BoundaryAudit(), {}
    locked = _measure_reference(model, batch, weights, normalizers, positions=geometry["positions"], all_gradients=True,
                                intermediates=intermediates, boundary_audit=boundaries, frame_weight_vjp=frame_weight_vjp)
    if not _replay_check(frame, locked)["passed"]:
        raise ValueError("CPU reference replay changed the forward output or loss")
    if not train._finite((*frame.values(), *locked.values(), geometry["positions"])):
        raise train.NumericalFailure("Non-finite CPU reference")
    model_state = model.state_dict()
    weight_sha = train._weights_sha256(model_state)
    sources = _reference_sources()
    diagnostic = registration["diagnostic"]
    identity = dict(size=size, native_size=native_size, model_config=model.model_config(), frame_check=frame_check,
                    offset=model.offset_enabled, roi_seed=roi_seed(seed, 0), source_origin=list(batch["source_origin"]),
                    full_size=list(batch["full_size"]), registration=registration, diagnostic=diagnostic,
                    frame_margin_cells=train.frame_margin_cells(model), input_sha256=_batch_sha256(batch),
                    weights_sha256=weight_sha, loss_weights=vars(weights), normalizers=vars(normalizers),
                    loss_calibration_sha256=loss_sha, calibration=calibration,
                    sources=sources, sources_sha256=canonical_sha256(sources),
                    torch=str(torch.__version__), numpy=np.__version__, platform=platform.platform(),
                    threads=torch.get_num_threads(), machine=platform.machine(), system=platform.system(),
                    device="cpu", deterministic=torch.are_deterministic_algorithms_enabled(),
                    deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(), seed=seed)
    if from_v6 is not None:
        identity["replayed_v6_sha256"] = from_v6[1].lower()
    locked_gradients = {name: value for name, value in locked.items() if name.startswith("gradient.")}
    for name, entry in intermediates.items():
        if entry is not None and name in frame:
            entry["value"] = frame[name]
    _require_intermediates(intermediates, model, batch["raw"].shape[-1])
    _require_frame_weight_vjp(frame_weight_vjp, model, batch["raw"].shape[-1])
    reductions = {name: _native_weight_reduction(locked_gradients[name], oracle)
                  for name, oracle in frame_weight_vjp.items()}
    payload = dict(schema=REFERENCE_SCHEMA, identity=identity, model_state=model_state, batch=batch, expected=frame,
                   geometry=geometry, locked_gradients=locked_gradients, intermediates=intermediates,
                   boundary_audit=boundaries.rows, frame_weight_vjp=frame_weight_vjp)
    measured = time.perf_counter()
    _write(path, payload)
    return dict(status="written", path=str(path), bytes=path.stat().st_size, sha256=file_sha256(path),
                identity=identity, diagnostic=diagnostic, diagnostic_reasons=registration["diagnostic_reasons"],
                boundary_audit=boundaries.rows, native_weight_reductions=reductions, measurement_seconds=measured - started,
                serialization_seconds=time.perf_counter() - measured)


def _require_reference(reference, model, args, normalizers, loss_sha, *, formal, registration):
    identity, batch = reference["identity"], reference["batch"]
    sources = _reference_sources()
    if "snapshot_sha256" in identity:
        raise ValueError("Unexpected reference.identity.snapshot_sha256; the source file manifest is authoritative")
    required = dict(sources=sources, sources_sha256=canonical_sha256(sources),
                    diagnostic=registration["diagnostic"], registration=registration)
    if formal:
        if "replayed_v6_sha256" in identity:
            raise ValueError("Replayed v6 references require --reference-only")
        required.update(size="M", native_size=512, model_config=model.model_config(), frame_check=args.frame_check,
                        offset=model.offset_enabled, frame_margin_cells=train.frame_margin_cells(model),
                        loss_weights=vars(train._loss_weights(args)), normalizers=vars(normalizers),
                        loss_calibration_sha256=loss_sha, calibration=train._calibration_identity(registration.get("sha256")),
                        device="cpu", deterministic=True, deterministic_warn_only=False,
                        system="Darwin", machine="arm64", threads=1, seed=args.seed)
    mismatch = train._first_difference(required, {key: identity.get(key) for key in required}, "reference.identity")
    if mismatch:
        raise ValueError(f"Reference qualification differs at {mismatch}")
    for field in ("torch", "numpy", "platform"):
        if not isinstance(identity.get(field), str) or not identity[field].strip():
            raise ValueError(f"Missing reference generation identity {field}")
    config = SimulatorConfig(native_size=512 if formal else identity["native_size"],
                             offset_correction=identity["model_config"]["offset"])
    size = config.observed_size
    origin = step_origin(config, identity["seed"], 0)
    if (tuple(batch["source_origin"]) != origin or tuple(batch["full_size"]) != config.sensor_size
            or identity.get("source_origin") != list(origin) or identity.get("full_size") != list(config.sensor_size)
            or identity.get("roi_seed") != roi_seed(identity["seed"], 0)):
        raise ValueError("Reference sensor geometry or sampled ROI differs")
    validate(batch)
    shapes = dict(raw=((1, 7, size, size), torch.float32), kinds=((1, 7, size, size), torch.uint8),
                  target=((1, 3, 2 * size, 2 * size), torch.float32), target_valid=((1, 3, 2 * size, 2 * size), torch.bool),
                  flow=((1, 7, size // 16, size // 16, 2), torch.float32),
                  reliability=((1, 7, size // 2, size // 2), torch.float32), noise_alpha=((1, 7, 4), torch.float32),
                  noise_beta=((1, 7, 4), torch.float32), cfa=((1, 4), torch.int64),
                  camera_to_linear=((1, 3, 3), torch.float32), sigma_alpha=((1, 3), torch.float32),
                  sigma_beta=((1, 3), torch.float32), white=((1, 3), torch.float32),
                  confidence_target=((1, 7, 3, size // 2, size // 2), torch.float32),
                  confidence_valid=((1, 7, 3, size // 2, size // 2), torch.bool),
                  offset_target_limited=((1, 7, 2, size // 2, size // 2), torch.float32),
                  offset_valid=((1, 7, 1, size // 2, size // 2), torch.bool))
    if "support_frames" in batch:
        shapes["support_frames"] = ((1, 1, 2 * size, 2 * size), torch.float32)
    for key, (shape, dtype) in shapes.items():
        if tuple(batch[key].shape) != shape or batch[key].dtype != dtype:
            raise ValueError(f"Reference tensor {key} has wrong geometry or dtype, expected {shape}, {dtype}")
    if "support_frames" in batch:
        sf = batch["support_frames"]
        if not bool(torch.isfinite(sf).all() and ((sf >= 1.0) & (sf <= 7.0)).all()):
            raise ValueError("Reference tensor support_frames must be finite in [1.0, 7.0]")
    core = torch.zeros_like(batch["target_valid"])
    margin = 2 * config.context
    core[..., margin:2 * size - margin, margin:2 * size - margin] = True
    if not torch.equal(core, batch["target_valid"]):
        raise ValueError("Reference target_valid does not mark the complete unpadded core")
    if batch["labels"]["night"].shape != (1,) or batch["labels"]["night"].dtype != torch.bool:
        raise ValueError("Reference night label has wrong geometry or dtype")
    if _batch_sha256(batch) != identity["input_sha256"]:
        raise ValueError("Reference input SHA-256 differs")
    if train._weights_sha256(reference["model_state"]) != identity["weights_sha256"]:
        raise ValueError("Reference weight SHA-256 differs")
    if model is None:
        with torch.device("meta"):
            model = _reference_model(identity)
    _require_expected(reference["expected"], model, size)
    geometry = reference.get("geometry", {})
    shape = (1, 7, 2, 2 * size, 2 * size)
    for name, dtype in (("positions", torch.float32), ("tap_xy", torch.int32)):
        value = geometry.get(name)
        if not isinstance(value, torch.Tensor) or value.shape != shape or value.dtype != dtype:
            raise ValueError(f"Reference geometry.{name} must have shape {shape} and dtype {dtype}")
    if not torch.isfinite(geometry["positions"]).all().item():
        raise ValueError("Reference geometry.positions contains nonfinite values")
    locked = reference.get("locked_gradients")
    if not isinstance(locked, dict) or any(not name.startswith("gradient.") for name in locked):
        raise ValueError("Reference locked_gradients must contain only gradients")
    _require_expected(dict(_forward_traces(reference["expected"]), **locked), model, size, all_gradients=True)
    _require_intermediates(reference.get("intermediates"), model, size)
    _require_frame_weight_vjp(reference.get("frame_weight_vjp"), model, size)
    if not isinstance(reference.get("boundary_audit"), dict) or not reference["boundary_audit"]:
        raise ValueError("Reference is missing the forward boundary audit")


def _reference_model(identity):
    config = dict(identity["model_config"])
    return pipeline.N7Pipeline(N7Config(**config.pop("network")), **config)


def _frame_weight_layers(model):
    if not model.frame_check_enabled:
        return {}
    return {f"gradient.frame_check.{name}.weight": module for name, module in model.frame_check.named_modules()
            if isinstance(module, torch.nn.Conv2d)}


def _require_frame_weight_vjp(values, model, size):
    layers = _frame_weight_layers(model)
    if not isinstance(values, dict) or values.keys() != layers.keys():
        raise ValueError("Reference FP64 frame weight VJPs do not match frame convolution layers")
    for name, layer in layers.items():
        entry = values[name]
        if (not isinstance(entry, dict) or entry.keys() != {"sum", "sum_abs", "reduction_shape"}
                or entry["reduction_shape"] != [6, size // 2, size // 2]):
            raise ValueError(f"Invalid reference FP64 frame weight VJP {name}: reduction geometry")
        for key in ("sum", "sum_abs"):
            value = entry[key]
            if (not isinstance(value, torch.Tensor) or value.dtype != torch.float64 or value.shape != layer.weight.shape
                    or not torch.isfinite(value).all().item()):
                raise ValueError(f"Invalid reference FP64 frame weight VJP {name}.{key}")
        rounding = (math.prod(entry["reduction_shape"]) - 1) * FP64_UNIT_ROUNDOFF
        ratio = 1 / (1 - 2 * rounding)
        if bool((entry["sum_abs"] < 0).any()) or bool((entry["sum"].abs() > ratio * entry["sum_abs"]).any()):
            raise ValueError(f"Invalid reference FP64 frame weight VJP {name}: inconsistent absolute sum")


def _require_intermediates(intermediates, model, size):
    if not isinstance(intermediates, dict) or intermediates.keys() != BACKWARD_DEPENDENCIES.keys():
        missing = sorted(BACKWARD_DEPENDENCIES.keys() - (intermediates or {}).keys()) if isinstance(intermediates, dict) else []
        raise ValueError(f"Invalid reference intermediates, missing: {missing}")
    cells = size // 2
    padded = (cells + 15) // 16 * 16
    image = (1, 3, 2 * size, 2 * size)
    shapes = dict(output=image, physical=image, amplitude=(1, 1, cells, cells))
    shapes.update({f"unfold.{name}": image for name in ("W", "S", "MX", "MY", "C")})
    shapes.update({
        "prior.residual": (1, 3, 4 * padded, 4 * padded),
        "prior.statistics": (1, STATISTICS, 4 * padded, 4 * padded),
        "prior.auxiliary": (1, AUXILIARY, padded, padded),
        "normalize.statistics": (1, STATISTICS, 2 * size, 2 * size),
        "normalize.auxiliary": (1, AUXILIARY, cells, cells),
        "normalize.lowpass": (1, 3, cells, cells),
    })
    if model.frame_check_enabled:
        cropped = cells - 2 * train.frame_margin_cells(model)
        shapes.update({
            "frame.aux_confidence": (1, 7, 1, cropped, cropped),
            "frame.aux_offset": (1, 7, 2, cropped, cropped),
            "frame.confidence": (6, 3, cells, cells),
            "frame.offset": (6, 2, cells, cells),
            "frame.logits": (6, model.frame_check.head.out_channels, cells, cells),
            "frame.head_input": (6, model.frame_check.head.in_channels, cells, cells),
        })
    needs_grad = {"output", "prior.residual"}
    if model.frame_check_enabled:
        needs_grad.update(shapes.keys() - {"frame.offset", "frame.aux_offset"})
        if model.offset_enabled:
            needs_grad.update(("frame.offset", "frame.aux_offset"))
    for name, entry in intermediates.items():
        if name not in shapes:
            if entry is not None:
                raise ValueError(f"Reference intermediate {name} must be inactive")
            continue
        if not isinstance(entry, dict) or entry.keys() != {"value", "gradient"}:
            raise ValueError(f"Missing reference intermediate {name}")
        for key, value in entry.items():
            if key == "gradient" and name not in needs_grad:
                if value is not None:
                    raise ValueError(f"Reference intermediate {name}.{key} must be inactive")
            elif not isinstance(value, torch.Tensor) or value.shape != shapes[name] or value.dtype != torch.float32:
                raise ValueError(f"Reference intermediate {name}.{key} must have shape {shapes[name]} and dtype float32")
            elif not torch.isfinite(value).all().item():
                raise ValueError(f"Reference intermediate {name}.{key} contains nonfinite values")


def _require_expected(expected, model, size, *, all_gradients=False):
    image = (1, 3, 2 * size, 2 * size)
    cells = (size // 2, size // 2)
    shapes = {name: image for name in ("unfold.W", "unfold.S", "unfold.MX", "unfold.MY", "unfold.C", "physical", "output")}
    shapes.update(amplitude=(1, 1, *cells), confidence=(1, 7, 3, *cells), offset=(1, 7, 2, *cells))
    shapes.update({"reference_frame.confidence": (1, 3, *cells), "reference_frame.offset": (1, 2, *cells)})
    terms = vars(LossWeights())
    losses = [*terms, "display_0ev", "display_2ev", "total",
              *(f"{prefix}_{name}" for prefix in ("normalized", "weighted") for name in terms)]
    if model.frame_check_enabled:
        losses.extend(("frame_confidence", "frame_total"))
        if model.offset_enabled:
            losses.append("frame_offset")
    shapes.update({f"loss.{name}": () for name in losses})
    parameters = dict(model.named_parameters())
    shapes.update({f"gradient.{name}": tuple(parameters[name].shape)
                   for name in _gradient_names(model, all_parameters=all_gradients)})
    for name, shape in shapes.items():
        value = expected.get(name)
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"Missing expected tensor {name}")
        if tuple(value.shape) != shape or value.dtype != torch.float32:
            raise ValueError(f"Expected tensor {name} must have shape {shape} and dtype torch.float32")
        if not torch.isfinite(value).all().item():
            raise ValueError(f"Expected tensor {name} contains nonfinite values")
    if extra := expected.keys() - shapes.keys():
        raise ValueError(f"Unexpected reference tensor {min(extra)}")


def device_l2_limit(cpu_l2):
    if cpu_l2 is None or not math.isfinite(cpu_l2) or cpu_l2 < 0:
        raise ValueError(f"Invalid CPU reference baseline: {cpu_l2!r}")
    return min(DEVICE_CAP, max(DEVICE_FLOOR, DEVICE_FACTOR * cpu_l2))


def _pointwise_gate(actual, reference, weight, *, tensor, point=None):
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        return dict(passed=False, error="tensor shape or dtype mismatch")
    magnitude = reference.double().abs()
    delta = (actual.double() - reference.double()).abs()
    if not bool((torch.isfinite(delta) & torch.isfinite(magnitude)).all()):
        return dict(passed=False, error="nonfinite pointwise error")
    readings = {}
    observed = weight >= POINT_WEIGHT_FLOOR
    budgets = POINT_BUDGETS["physical" if tensor == "physical" else "unfold"]
    tensor_rms = float(magnitude.square().mean().sqrt())
    for label, mask in (("observed", observed), ("low_weight", ~observed)):
        rms_factor, rtol = budgets[label]
        sites = int(mask.sum())
        if not sites:
            readings[label] = dict(sites=0, over_limit_count=0, over_limit_fraction=0., passed=True)
            continue
        rms = float(magnitude[mask].square().mean().sqrt()) if tensor == "physical" else tensor_rms
        atol = max(rms_factor * rms, 1e-11)
        tolerance = atol + rtol * magnitude
        ratio = delta / tolerance
        count = int((mask & (delta > tolerance)).sum())
        peak, flat = torch.where(mask, ratio, -1.).flatten().max(0)
        index = tuple(int(i) for i in np.unravel_index(flat.item(), reference.shape))
        reading = dict(sites=sites, rms=rms, atol=atol, rtol=rtol, rms_factor=rms_factor,
                       max_ratio=float(peak), index=index, reference=float(reference[index]),
                       actual=float(actual[index]), abs_error=float(delta[index]),
                       tolerance=float(tolerance[index]), over_limit_count=count,
                       over_limit_fraction=count / sites, passed=count == 0)
        if point is not None and count:
            reading.update(point(index))
        readings[label] = reading
    count = sum(row["over_limit_count"] for row in readings.values())
    return dict(passed=all(row["passed"] for row in readings.values()), weight_floor=POINT_WEIGHT_FLOOR,
                rms_scope="weight_band" if tensor == "physical" else "tensor",
                over_limit_count=count, over_limit_fraction=count / delta.numel(), readings=readings)


def _geometry_gate(actual, reference):
    rows = []
    for frame in range(reference["positions"].shape[1]):
        for axis, name in enumerate(("x", "y")):
            expected = reference["positions"][:, frame, axis]
            measured = actual["positions"][:, frame, axis]
            expected_tap = reference["tap_xy"][:, frame, axis]
            measured_tap = actual["tap_xy"][:, frame, axis]
            finite = torch.isfinite(expected) & torch.isfinite(measured)
            adjacent = ((measured >= torch.nextafter(expected, torch.full_like(expected, -math.inf))) &
                        (measured <= torch.nextafter(expected, torch.full_like(expected, math.inf))))
            changed = measured != expected
            flipped = measured_tap != expected_tap
            half = torch.minimum(measured_tap, expected_tap).double() + .5
            crossed = ((measured_tap - expected_tap).abs() == 1) & (
                (torch.minimum(expected, measured) <= half) & (half <= torch.maximum(expected, measured)))
            wrong_tap = ((expected_tap != expected.round()) | (measured_tap != measured.round()) |
                         (flipped & (~crossed | ~adjacent)))
            errors = ~finite | ~adjacent | wrong_tap
            first = None
            if errors.any():
                index = tuple(errors.nonzero()[0].tolist())
                first = dict(index=index, reference=train._number(expected[index]), actual=train._number(measured[index]),
                             reference_tap=int(expected_tap[index]), actual_tap=int(measured_tap[index]))
            rows.append(dict(frame=frame, axis=name, sites=expected.numel(), position_changes=int(changed.sum()),
                             tap_flips=int(flipped.sum()), invalid_positions=int((~finite | ~adjacent).sum()),
                             unexplained_taps=int(wrong_tap.sum()), first_invalid=first))

    def summarize(row):
        sites = row["sites"]
        ratios = dict(position_fraction=row["position_changes"] / sites, tap_flip_fraction=row["tap_flips"] / sites)
        margins = {key: limit / ratios[key] if ratios[key] else None for key, limit in GEOMETRY_LIMITS.items()}
        return dict(row, **ratios, margins=margins, passed=not (row["invalid_positions"] or row["unexplained_taps"])
                    and all(ratios[key] <= limit for key, limit in GEOMETRY_LIMITS.items()))

    totals = {key: sum(row[key] for row in rows) for key in
              ("sites", "position_changes", "tap_flips", "invalid_positions", "unexplained_taps")}
    overall = summarize(totals)
    rows = [summarize(row) for row in rows]
    return dict(overall, passed=overall["passed"] and all(row["passed"] for row in rows),
                limits=GEOMETRY_LIMITS, by_frame_axis=rows)


def _peak_geometry(batch, geometry, index):
    sample, colour, row, column = index
    top, left = batch["source_origin"]
    height, width = batch["raw"].shape[-2:]
    nearest = geometry["tap_xy"][sample, :, :, row, column].long()
    positions = geometry["positions"][sample, :, :, row, column]
    ix, iy = (nearest - nearest.new_tensor([left, top])).unbind(1)
    outside = (ix < 0) | (ix >= width) | (iy < 0) | (iy >= height)
    frames = torch.arange(len(nearest))
    codes = batch["kinds"][sample, frames, iy.clamp(0, height - 1), ix.clamp(0, width - 1)]
    phases = nearest[:, 1].remainder(2) * 2 + nearest[:, 0].remainder(2)
    contributes = batch["cfa"][sample, phases] == colour
    return dict(positions_xy=positions.tolist(), rounded_xy=nearest.tolist(),
                kind=[None if out else code for out, code in zip(outside.tolist(), codes.tolist())],
                same_colour=contributes.tolist(),
                half_grid_distance_native_px=[train._number(value) for value in
                                              (positions - positions.floor() - .5).abs().amin(1)])


def _frame_gradient(actual, expected, *, limit, native=False):
    if FRAME_GRADIENT not in expected:
        return dict(passed=True, applicable=False, channels={})
    left, right = actual[FRAME_GRADIENT], expected[FRAME_GRADIENT]
    channels = {}
    for name, measured, reference in zip(_frame_channels(left.shape[0]), left, right, strict=True):
        row = tensor_error(measured, reference, limit=limit)
        if native:
            ratio, cosine = row.get("norm_ratio"), row.get("cosine")
            both_zero = row.get("max_abs") == row.get("reference_max_abs") == 0
            row.update(norm_ratio_tolerance=NATIVE_GRADIENT_NORM_TOLERANCE, cosine_min=NATIVE_GRADIENT_COSINE_MIN,
                       passed=both_zero or (ratio is not None and cosine is not None
                                            and abs(ratio - 1.) <= NATIVE_GRADIENT_NORM_TOLERANCE
                                            and cosine > NATIVE_GRADIENT_COSINE_MIN))
        elif row.get("relative_l2") is not None:
            row["margin"] = limit / row["relative_l2"] if row["relative_l2"] else None
        channels[name] = row
    combined = tensor_error(left, right, limit=limit)
    combined["passed"] = all(row["passed"] for row in channels.values())
    return dict(passed=combined["passed"], channels=channels, applicable=True, combined=combined)


def _locked_taps(batch, geometry):
    height, width = batch["raw"].shape[-2:]
    top, left = batch["source_origin"]
    for frame, taps in enumerate(geometry["tap_xy"][0]):
        x, y = taps.long()
        ix, iy = x - left, y - top
        inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
        kinds = batch["kinds"][0, frame, iy.clamp(0, height - 1), ix.clamp(0, width - 1)]
        phase = y.remainder(2) * 2 + x.remainder(2)
        colour = batch["cfa"][0, phase]
        tent = (1 - 2 * (geometry["positions"][0, frame] - taps).abs()).clamp_min(0).prod(0)
        yield colour, kinds, tent * inside


def _locked_site_masks(batch, expected, geometry):
    weight, signal = expected["unfold.W"], expected["unfold.S"]
    masks = {name: torch.zeros_like(weight, dtype=torch.bool) for name in
             ("high_censored", "low_censored", "weight_reaches_confidence")}
    for frame, (colour, kinds, tap) in enumerate(_locked_taps(batch, geometry)):
        same_colour = colour == torch.arange(3)[:, None, None]
        for label, code in (("high_censored", 1), ("low_censored", 2)):
            masks[label] |= (tap > 0) & (kinds == code) & same_colour
        if frame != 0:
            masks["weight_reaches_confidence"] |= (tap > 0) & (kinds <= 2) & same_colour
    masks.update(weight_zero=weight == 0, weight_near_lambda=(weight >= .5 * WEIGHT_SMOOTHING) &
                 (weight <= 2 * WEIGHT_SMOOTHING), signal_zero=signal == 0,
                 saturated_target=batch["target"] >= batch["white"][..., None, None],
                 outside_core=~batch["target_valid"].expand_as(weight))
    return masks


def _gradient_regions(name, shape, masks):
    height, width = next(iter(masks.values())).shape[-2:]
    rows, columns = shape[-2:]
    packed = name.startswith("frame.") or name in {
        "amplitude", "normalize.lowpass", "normalize.auxiliary", "prior.auxiliary"}
    if packed:
        masks = {key: value.reshape(1, 3, height // 4, 4, width // 4, 4).any(dim=(3, 5))
                 for key, value in masks.items()}
    pad_rows, pad_columns = (height // 4, width // 4) if packed else (height, width)
    margin = (pad_rows - rows) // 2 if name.startswith("frame.aux_") else 0
    for key, value in masks.items():
        if name in {"prior.statistics", "normalize.statistics"}:
            value = value.repeat_interleave(STATISTICS // 3, dim=1)
        elif name == "frame.logits" or shape[-3] != 3:
            value = value.any(dim=1, keepdim=True)
        if margin:
            value = value[..., margin:margin + rows, margin:margin + columns]
        if value.shape[-2:] != (rows, columns):
            value = F.pad(value, (0, columns - value.shape[-1], 0, rows - value.shape[-2]))
        yield key, value
    edge = torch.ones(rows, columns, dtype=torch.bool)
    border = 1 if packed else 4
    edge[border:-border, border:-border] = False
    yield "edge", edge
    if not margin and (rows, columns) != (pad_rows, pad_columns):
        padding = torch.ones(rows, columns, dtype=torch.bool)
        padding[:pad_rows, :pad_columns] = False
        yield "prior_padding", padding


def _forward_categories(name, value, mask):
    if not mask.any().item():
        return {}
    bounds = {"frame.aux_confidence": (0., 1.), "frame.confidence": (0., 1.),
              "frame.offset": (-.5, .5), "unfold.W": (0., 1.)}
    maximum = value.amax(dim=-3, keepdim=True)
    at_max = value == maximum
    categories = dict(zero=value == 0, tensor_min=value == value.min(), tensor_max=value == value.max(),
                      tied_channel_max=at_max & (at_max.sum(dim=-3, keepdim=True) > 1))
    if name in bounds:
        lower, upper = bounds[name]
        categories.update(at_lower=value == lower, at_upper=value == upper)
    return {key: int((mask & selected).count_nonzero()) for key, selected in categories.items()}


def _conv_weight_vjp(inputs, upstream, kernel, padding):
    """Sum signed and absolute products of FP32 operands in bounded FP64 CPU stripes."""
    if inputs.dtype != torch.float32 or upstream.dtype != torch.float32:
        raise ValueError("The FP32 weight reduction gate requires FP32 convolution operands")
    inputs, upstream = inputs.to(device="cpu", dtype=torch.float64), upstream.to(device="cpu", dtype=torch.float64)
    frames, channels, height, width = upstream.shape
    pad_y, pad_x = padding
    padded = F.pad(inputs, (pad_x, pad_x, pad_y, pad_y)) if any(padding) else inputs
    result = inputs.new_zeros((channels, inputs.shape[1] * math.prod(kernel)))
    absolute = torch.zeros_like(result)
    for frame in range(frames):
        for top in range(0, height, 16):
            bottom = min(height, top + 16)
            stripe = padded[frame:frame + 1, :, top:bottom + kernel[0] - 1]
            patches = F.unfold(stripe, kernel)[0] if kernel != (1, 1) else stripe[0].flatten(1)
            adjoint = upstream[frame, :, top:bottom].reshape(channels, -1)
            result.addmm_(adjoint, patches.T)
            absolute.addmm_(adjoint.abs(), patches.T.abs())
    shape = (channels, inputs.shape[1], *kernel)
    return dict(sum=result.reshape(shape), sum_abs=absolute.reshape(shape), reduction_shape=[frames, height, width])


def _native_weight_reduction(actual, oracle):
    """Gate against the rounding depth of independent frame sums and a final merge.

    Gamma(d, u) = d*u/(1-d*u) bounds the absolute error per unit absolute
    product sum, for a dot-product tree with at most d roundings on any path.
    The gate allows sequential accumulation inside each frame and sequential
    merging of frame totals. The unpartitioned serial bound is diagnostic.
    Opaque backend topology is unverified; exceeding the gate does not prove
    an arithmetic fault. This model assumes FP32 products/additions or FMA,
    no intermediate overflow and no material underflow or reduced precision.
    """
    expected, absolute = oracle["sum"], oracle["sum_abs"]
    frames, height, width = oracle["reduction_shape"]
    sites = height * width
    terms = frames * sites
    depth = sites + frames - 1
    u = FP32_UNIT_ROUNDOFF
    # FP32 products are exact in FP64. Allow FP64 oracle rounding in both sums.
    gamma64 = (terms - 1) * FP64_UNIT_ROUNDOFF / (1 - (terms - 1) * FP64_UNIT_ROUNDOFF)

    def bound(roundings):
        if roundings * u >= 1:
            return None
        return (roundings / (1 - roundings * u) + gamma64 / u) / (1 - gamma64)

    rho_limit, serial_limit = bound(depth), bound(terms)
    report = dict(terms=terms, reduction_shape=oracle["reduction_shape"], unit_roundoff=u,
                  depth_budget=depth, rho_limit=rho_limit, serial_rho_limit=serial_limit,
                  pairwise_rho_limit=bound(1 + (terms - 1).bit_length()),
                  topology_assumption="independent frame sums followed by a merge, or equivalent rounding depth",
                  backend_topology_verified=False)
    if rho_limit is None or not bool(torch.isfinite(actual).all()):
        return dict(report, passed=False, error="rounding bound unavailable or native gradient nonfinite")
    error = (actual.double() - expected).abs()
    positive = absolute > 0
    nonzero_without_terms = ~positive & (error != 0)
    rho = torch.zeros_like(error)
    rho[positive] = error[positive] / (u * absolute[positive])
    above = (rho > rho_limit) | nonzero_without_terms
    peak = tuple(int(index) for index in torch.unravel_index(rho.argmax(), rho.shape))
    relative_sites = expected != 0
    condition = absolute[relative_sites] / expected[relative_sites].abs()
    median = float(condition.median()) if condition.numel() else None
    maximum = float(condition.max()) if condition.numel() else None
    norm = float(expected.norm())
    norm_condition = float(absolute.norm()) / norm if norm else None
    relative_budget = rho_limit * u
    above_serial = (rho > serial_limit) | nonzero_without_terms if serial_limit is not None else None
    channel_rho = rho.flatten(1).amax(dim=1).tolist()
    return dict(report, passed=not bool(above.any()), elements_above_limit=int(above.count_nonzero()),
                elements_above_serial_limit=int(above_serial.count_nonzero()) if above_serial is not None else None,
                elements_above_limit_by_output_channel=above.flatten(1).count_nonzero(dim=1).tolist(),
                max_rho_by_output_channel=[value if math.isfinite(value) else None for value in channel_rho],
                max_rho=float(rho[peak]) if bool(torch.isfinite(rho[peak])) else None,
                peak=dict(index=list(peak), native=float(actual[peak]), fp64=float(expected[peak]),
                          sum_abs=float(absolute[peak])),
                nonzero_native_without_terms=int(nonzero_without_terms.count_nonzero()),
                zero_sum_with_terms=int((positive & ~relative_sites).count_nonzero()),
                condition_median=median, condition_max=maximum, condition_l2=norm_condition,
                abs_error_budget_fraction=relative_budget,
                relative_error_budget=dict(median=relative_budget * median if median is not None else None,
                                           maximum=relative_budget * maximum if maximum is not None else None,
                                           l2=relative_budget * norm_condition if norm_condition is not None else None))


def _frame_weight_comparison(name, actual, reference, local_vjp, reference_vjp, *, cross_limit):
    def compare(left, right, budget):
        if name == FRAME_GRADIENT:
            report = _frame_gradient({name: left.double()}, {name: right.double()}, limit=budget)
            return dict(report["combined"], channels=report["channels"])
        return tensor_error(left.double(), right.double(), limit=budget)

    def native_check(value, oracle):
        readings = compare(value, oracle["sum"], cross_limit)
        result = _native_weight_reduction(value, oracle)
        if "channels" in readings and "elements_above_limit_by_output_channel" in result:
            for row, count, rho in zip(readings["channels"].values(), result["elements_above_limit_by_output_channel"],
                                       result["max_rho_by_output_channel"], strict=True):
                row.pop("limit", None)
                row.pop("margin", None)
                row.update(rule="rounding_bound", passed=count == 0, elements_above_limit=count, max_rho=rho)
        readings.pop("limit", None)
        return dict(readings, rule="rounding_bound") | result

    rows = dict(reference_vs_fp64=native_check(reference, reference_vjp),
                actual_vs_fp64=native_check(actual, local_vjp),
                fp64_between_platforms=compare(local_vjp["sum"], reference_vjp["sum"], cross_limit),
                native_between_platforms=compare(actual, reference, cross_limit))
    return dict(rows, passed=all(rows[key]["passed"] for key in
                                 ("reference_vs_fp64", "actual_vs_fp64", "fp64_between_platforms")))


def _weight_confidence_vjp(gradient, batch, geometry):
    """Project the W adjoint onto the trainable confidence cells of locked unfolding."""
    _, colours, height, width = gradient.shape
    rows = []
    for frame, (colour, kinds, tap) in enumerate(_locked_taps(batch, geometry)):
        if frame == 0:
            continue
        response = gradient[0].double() * tap * (kinds <= 2) * (colour == torch.arange(colours)[:, None, None])
        rows.append(response.reshape(colours, height // 4, 4, width // 4, 4).sum(dim=(2, 4)))
    return torch.stack(rows)


def _intermediate_comparison(actual, reference, *, batch, expected, geometry, limit, parameters, frame_weights):
    masks = _locked_site_masks(batch, expected, geometry)
    rows = []
    within_limit = {}
    for name, downstream in BACKWARD_DEPENDENCIES.items():
        left, right = actual[name], reference[name]
        row = dict(tensor=name, downstream=list(downstream))
        if left is None or right is None or left["gradient"] is None or right["gradient"] is None:
            same = (left is None and right is None) or (
                left is not None and right is not None and left["gradient"] is None and right["gradient"] is None)
            row.update(status="inactive" if same else "activity_mismatch", within_limit=same)
            if same and right is not None:
                row["nonzero_forward_elements"] = int(right["value"].count_nonzero())
        else:
            measured, wanted = left["gradient"], right["gradient"]
            delta = (measured.double() - wanted.double()).abs()
            finite = bool(torch.isfinite(delta).all())
            if not finite:
                row.update(status="nonfinite", within_limit=False)
            else:
                different = delta != 0
                max_abs = float(delta.max())
                scale = float(wanted.abs().max())
                large = delta > limit * max(scale, 1e-12)
                relative = float(delta.norm()) / max(float(wanted.double().norm()), 1e-12)
                index = tuple(int(value) for value in torch.unravel_index(delta.argmax(), delta.shape))
                forward_delta = (left["value"] - right["value"]).abs()
                counts = dict(exact=int(different.count_nonzero()), above_local_threshold=int(large.count_nonzero()))
                spatial = different.flatten(0, -3).sum(0)
                rows4 = [part.tensor_split(4, dim=1) for part in spatial.tensor_split(4, dim=0)]
                regions = {label: dict(total=int(mask.expand_as(different).count_nonzero()),
                                       different=int((different & mask).count_nonzero()),
                                       above_local_threshold=int((large & mask).count_nonzero()))
                           for label, mask in _gradient_regions(name, different.shape, masks)}
                row.update(status="measured", relative_l2=relative, limit=limit, within_limit=relative <= limit,
                           max_abs=max_abs, elements=delta.numel(), different=counts,
                           reference_max_abs=scale, local_threshold=limit * max(scale, 1e-12),
                           peak=dict(index=list(index), reference=float(wanted[index]), actual=float(measured[index]),
                                     forward_reference=float(right["value"][index]), forward_actual=float(left["value"][index])),
                           forward_relative_l2=float(forward_delta.double().norm()) /
                           max(float(right["value"].double().norm()), 1e-12),
                           exact_differences_by_leading_indices=different.sum(dim=(-2, -1)).tolist(),
                           exact_differences_spatial_grid=[[int(part.sum()) for part in strip] for strip in rows4],
                           regions=regions, forward_categories={
                               group: {label: _forward_categories(name, item["value"], selection)
                                       for label, item in (("reference", right), ("actual", left))}
                               for group, selection in (("different", different), ("above_local_threshold", large))})
                if name == "frame.confidence":
                    channels = ("confidence_R", "confidence_G", "confidence_B")
                elif name in ("frame.offset", "frame.aux_offset"):
                    channels = ("dx", "dy")
                elif name == "frame.aux_confidence":
                    channels = ("confidence",) if delta.shape[-3] == 1 else ("confidence_R", "confidence_G", "confidence_B")
                elif name == "frame.logits":
                    channels = _frame_channels(delta.shape[-3])
                else:
                    channels = None
                if channels:
                    row["by_channel"] = {
                        label: dict(relative_l2=float(error.norm()) / max(float(target.double().norm()), 1e-12),
                                    max_abs=float(error.max()), different=int(error.count_nonzero()))
                        for label, error, target in zip(channels, delta.unbind(-3), wanted.unbind(-3), strict=True)}
        rows.append(row)
        within_limit[name] = row["within_limit"]
    parameter_limit = ("frame.logits", "frame.head_input")
    frontiers = [row["tensor"] for row in rows if not row["within_limit"] and
                 all(within_limit[name] for name in row["downstream"])]
    if all(within_limit[name] for name in parameter_limit):
        frontiers += [name for name in (FRAME_GRADIENT, "gradient.frame_check.head.bias")
                      if name in parameters and not parameters[name]["passed"]]
    confidence_names = ("unfold.W", "frame.confidence", "frame.offset", "frame.logits", "frame.head_input")
    active_rows = {row["tensor"]: row for row in rows if row["tensor"] in confidence_names}
    active = {name: bool(row["within_limit"] and all(channel["relative_l2"] <= limit
                    for channel in row.get("by_channel", {}).values())) for name, row in active_rows.items()}
    weight_vjp = None
    weight_cut = actual["unfold.W"]
    if (weight_cut["gradient"] is not None and reference["unfold.W"]["gradient"] is not None
            and actual["frame.confidence"] is not None):
        left = _weight_confidence_vjp(weight_cut["gradient"], batch, geometry)
        right = _weight_confidence_vjp(reference["unfold.W"]["gradient"], batch, geometry)
        weight_vjp = tensor_error(left, right, limit=limit)
        active["unfold.W_to_confidence"] = weight_vjp["passed"]
    return dict(order=rows, first_divergence=frontiers[0] if frontiers else None, divergence_frontier=frontiers,
                intermediate_gated_rows=list(active_rows), head_weight_vjp=frame_weights.get(FRAME_GRADIENT),
                frame_weight_vjps=frame_weights, active_cuts=active, weight_to_confidence=weight_vjp,
                local_threshold_rule="limit times max(abs(reference gradient), over the whole tensor), floored at 1e-12",
                weight_lambda=WEIGHT_SMOOTHING, spatial_grid=[4, 4],
                spatial_note="Image sites preserve colour where applicable. Packed cells use any constituent site.",
                active_C="C enters normalize.statistics (6th channel per colour) and backpropagates to frame.confidence.")


def compare_reference(path, device, *, expected_sha256=None, weight_delta=0., baseline=None):
    device = torch.device(device)
    reference = path if isinstance(path, dict) else _read(path, expected_sha256)
    identity = reference["identity"]
    model = _reference_model(identity).to(device)
    model.load_state_dict(reference["model_state"])
    if train._weights_sha256(model.state_dict()) != identity["weights_sha256"]:
        raise ValueError("Loaded device weight SHA-256 differs")
    if weight_delta:
        with torch.no_grad():
            model.prior.head.weight[0, 0, 1, 1].add_(weight_delta)
    batch = {name: value.to(device) if isinstance(value, torch.Tensor) else value
             for name, value in reference["batch"].items()}
    batch["labels"] = {"night": batch["labels"]["night"].to(device)}
    if _batch_sha256(batch) != identity["input_sha256"]:
        raise ValueError("Loaded device input SHA-256 differs")
    weights, normalizers = LossWeights(**identity["loss_weights"]), LossNormalizers(**identity["normalizers"])
    native_geometry = {}
    native = _measure_reference(model, batch, weights, normalizers, geometry=native_geometry)
    replay = _measure_reference(model, batch, weights, normalizers, positions=native_geometry["positions"].to(device))
    replay_check = _replay_check(native, replay)
    del replay
    expected_geometry = reference["geometry"]
    geometry = _geometry_gate(native_geometry, expected_geometry)
    locked_limit = BACKWARD_CPU_LIMIT if device.type == "cpu" else DEVICE_CAP
    native_gradient = _frame_gradient(native, reference["expected"], limit=locked_limit, native=True)
    del native, native_geometry
    actual_geometry, intermediates, boundaries, local_vjp = {}, {}, _BoundaryAudit(), {}
    actual = _measure_reference(model, batch, weights, normalizers, positions=expected_geometry["positions"].to(device),
                                geometry=actual_geometry, all_gradients=True, intermediates=intermediates,
                                boundary_audit=boundaries, frame_weight_vjp=local_vjp)
    _require_frame_weight_vjp(local_vjp, model, batch["raw"].shape[-1])
    replay_check["locked_positions_match"] = torch.equal(_bytes(actual_geometry["positions"]),
                                                         _bytes(expected_geometry["positions"]))
    replay_check["locked_taps_match"] = torch.equal(actual_geometry["tap_xy"], expected_geometry["tap_xy"])
    replay_check["passed"] &= replay_check["locked_positions_match"] and replay_check["locked_taps_match"]
    expected = dict(_forward_traces(reference["expected"]), **reference["locked_gradients"])
    if actual.keys() != expected.keys():
        raise ValueError("Reference and current comparison tensors differ")
    comparisons = {}
    pointwise = {}
    frame_weights = {}
    valid_mask = reference["batch"]["target_valid"].expand_as(expected["physical"])
    dependencies = ("confidence", "offset", "reference_frame.confidence", "reference_frame.offset",
                    "unfold.W", "unfold.S", "unfold.MX", "unfold.MY", "unfold.C", "physical", "amplitude", "output")
    order = (*dependencies, *(name for name in expected if name.startswith("loss.")),
             *(name for name in expected if name.startswith("gradient.")))
    raw_locked_gradient = _frame_gradient(actual, expected, limit=locked_limit)
    for name in order:
        value = expected[name]
        spatial = name.startswith("unfold.") or name in {"physical", "output"}
        weights_at = (lambda index: dict(reference=float(expected["unfold.W"][index]),
                                         actual=float(actual["unfold.W"][index]))) if spatial else None
        valid_at = (lambda index: dict(target_valid=bool(valid_mask[index]),
                                      reference_has_weight=bool(expected["unfold.W"][index] > 0),
                                      actual_has_weight=bool(actual["unfold.W"][index] > 0))) if spatial else None
        limit = CPU_LIMIT
        baseline_error = None
        if name == FRAME_GRADIENT:
            limit = locked_limit
        elif baseline is not None:
            cpu_l2 = baseline["comparisons"][name]["relative_l2"]
            if name in local_vjp:
                cpu_l2 = baseline["backward"]["frame_weight_vjps"][name]["fp64_between_platforms"]["relative_l2"]
            try:
                limit = device_l2_limit(cpu_l2)
            except ValueError as error:
                baseline_error = str(error)
                limit = DEVICE_FLOOR
        exact = name.startswith("reference_frame.") or not value.is_floating_point()
        if name in local_vjp:
            check = _frame_weight_comparison(name, actual[name], value, local_vjp[name],
                                             reference["frame_weight_vjp"][name], cross_limit=limit)
            frame_weights[name] = check
            comparisons[name] = dict(check["native_between_platforms"], passed=check["passed"],
                                     native_cross_platform_passed=check["native_between_platforms"]["passed"],
                                     rule="both_native_vs_local_fp64_and_cross_platform_fp64")
        else:
            comparisons[name] = tensor_error(actual[name], value, weight=weights_at, valid=valid_at,
                                             limit=limit, exact=exact)
        if baseline_error:
            comparisons[name].update(passed=False, baseline_error=baseline_error)
        if exact and name.startswith("reference_frame."):
            constant = 1 if name.endswith(".confidence") else 0
            comparisons[name]["passed"] &= torch.equal(_bytes(value), _bytes(torch.full_like(value, constant)))
        if name.startswith("unfold.") or name == "physical":
            def diagnose(index):
                return dict(weight=weights_at(index), core_mask=bool(valid_mask[index]),
                            geometry={label: _peak_geometry(reference["batch"], trace, index) for label, trace in
                                      (("reference", expected_geometry), ("actual", actual_geometry))})

            pointwise[name] = _pointwise_gate(actual[name], value, expected["unfold.W"], tensor=name, point=diagnose)
            comparisons[name]["passed"] &= pointwise[name]["passed"]
    backward = _intermediate_comparison(intermediates, reference["intermediates"], batch=reference["batch"],
                                        expected=expected, geometry=expected_geometry, limit=locked_limit,
                                        parameters=comparisons, frame_weights=frame_weights)
    backward["boundary_audit"] = boundaries.rows
    numerics = dict(passed=all(row["passed"] for row in comparisons.values()) and all(backward["active_cuts"].values()),
                    frame_gradient=raw_locked_gradient, active_backward_cuts=backward["active_cuts"],
                    frame_weight_reductions_passed=all(row["passed"] for row in frame_weights.values()))
    return dict(passed=all(row["passed"] for row in (geometry, numerics, replay_check, native_gradient)),
                geometry=geometry, numerics=numerics, own_geometry_replay=replay_check,
                native_frame_gradient=native_gradient, comparisons=comparisons, pointwise=pointwise, backward=backward,
                first_over_limit=next((name for name, row in comparisons.items() if not row["passed"]),
                                      next((name for name, passed in backward["active_cuts"].items() if not passed), None)),
                torch=str(torch.__version__), threads=torch.get_num_threads(), machine=platform.machine(),
                diagnostic_only=bool(weight_delta))


def _known_ops():
    ramp = [[[[1., 2., 3., 4.], [5., 6., 7., 8.], [9., 10., 11., 12.], [13., 14., 15., 16.]]]]
    phases = [[[[1., 3.], [9., 11.]], [[2., 4.], [10., 12.]],
               [[5., 7.], [13., 15.]], [[6., 8.], [14., 16.]]]]
    ones = torch.ones(1, 1, 4, 4).tolist()
    repeated = [2, 0, 2]
    grid_source = [[[[1., 3.], [5., 7.]]]]
    kernel = [[[[1., 0.], [0., 2.]]]]
    spectrum = torch.arange(16).reshape(1, 1, 4, 4).float()
    dense = torch.ones(1, 1, 3, 3).tolist()
    wide = (torch.arange(100).reshape(1, 1, 10, 10) / 32.).tolist()
    near_zero = [[[[2.5e-7, 0.]]]]
    return {
        "pixel_unshuffle": (lambda aa: F.pixel_unshuffle(aa, 2), [ramp], phases, [ones]),
        "pixel_shuffle": (lambda aa: F.pixel_shuffle(aa, 2), [phases], ramp, [torch.ones(1, 4, 2, 2).tolist()]),
        "stride2_conv": (lambda aa, bb: F.conv2d(aa, bb, stride=2),
                         [ramp, kernel], [[[[13., 19.], [37., 43.]]]],
                         [[[[[1., 0., 1., 0.], [0., 2., 0., 2.], [1., 0., 1., 0.], [0., 2., 0., 2.]]]],
                          [[[[24., 28.], [40., 44.]]]]]),
        "gather": (lambda aa: aa.gather(0, aa.new_tensor(repeated, dtype=torch.long)),
                   [[2., 3., 5.]], [5., 2., 5.], [[1., 0., 2.]]),
        "indexed_gather_strided": (lambda aa: aa[::2][aa.new_tensor([1, 0, 1], dtype=torch.long)],
                                   [[2., 3., 5., 7.]], [5., 2., 5.], [[1., 0., 2., 0.]]),
        "index_add": (lambda aa: aa.new_zeros(3).index_add_(0, aa.new_tensor([0, 0, 2], dtype=torch.long), aa),
                      [[2., 3., 7.]], [5., 0., 7.], [[1., 1., 1.]]),
        "scatter_add": (lambda aa: aa.new_zeros(3).scatter_add_(0, aa.new_tensor([0, 0, 2], dtype=torch.long), aa),
                        [[2., 3., 7.]], [5., 0., 7.], [[1., 1., 1.]]),
        "grid_sample": (lambda aa, grid: F.grid_sample(aa, grid, align_corners=False, padding_mode="border"),
                        [grid_source, [[[[0., 0.]]]]], [[[[4.]]]], None),
        "bilinear_fill": (lambda aa: F.interpolate(aa, scale_factor=2, mode="bilinear", align_corners=False),
                          [grid_source], [[[[1., 1.5, 2.5, 3.], [2., 2.5, 3.5, 4.],
                                            [4., 4.5, 5.5, 6.], [5., 5.5, 6.5, 7.]]]],
                          [[[[[4., 4.], [4., 4.]]]]]),
        "avg_pool": (lambda aa: F.avg_pool2d(aa, 2), [grid_source], [[[[4.]]]],
                     [[[[[.25, .25], [.25, .25]]]]]),
        "max_pool": (lambda aa: F.max_pool2d(aa, 2), [grid_source], [[[[7.]]]],
                     [[[[[0., 0.], [0., 1.]]]]]),
        "replicate_pad": (lambda aa: F.pad(aa, (1, 0, 0, 1), mode="replicate"),
                          [grid_source], [[[[1., 1., 3.], [5., 5., 7.], [5., 5., 7.]]]],
                          [[[[[2., 1.], [4., 2.]]]]]),
        "grouped_conv": (lambda aa, bb: F.conv2d(aa, bb, groups=2),
                         [[[[[2.]], [[3.]]]], [[[[5.]]], [[[7.]]]]],
                         [[[[10.]], [[21.]]]], [[[[[5.]], [[7.]]]], [[[[2.]]], [[[3.]]]]]),
        "einsum": (lambda aa, bb: torch.einsum("ij,j->i", aa, bb),
                   [[[1., 2.], [3., 4.]], [5., 7.]], [19., 43.],
                   [[[5., 7.], [5., 7.]], [4., 6.]]),
        "binary_cross_entropy": (lambda aa: F.binary_cross_entropy(aa, aa.new_tensor([0., 1.]), reduction="none"),
                                 [[.25, .25]], [-math.log(.75), -math.log(.25)], [[4 / 3, -4.]]),
        "uint8_pixel_unshuffle": (lambda aa: F.pixel_unshuffle(aa.to(torch.uint8), 2), [ramp], phases, None),
        "pixel_unshuffle4": (lambda aa: F.pixel_unshuffle(aa, 4), [ramp], torch.arange(1, 17).reshape(1, 16, 1, 1).tolist(), None),
        "pixel_shuffle4": (lambda aa: F.pixel_shuffle(aa, 4), [torch.arange(1, 17).reshape(1, 16, 1, 1).tolist()], ramp, None),
        "multidimensional_strided_gather": (
            lambda aa: gather(aa[..., ::2], aa.new_tensor([[0, 0, 1], [1, 0, 1]]),
                              aa.new_tensor([[1, 1, 2], [2, 1, 2]])),
            [spectrum.tolist()], [[[[4., 4., 10.], [10., 4., 10.]]]], None),
        "padded_conv3x3": (lambda aa, bb: F.conv2d(aa, bb, padding=1), [dense, dense],
                           [[[[4., 6., 4.], [6., 9., 6.], [4., 6., 4.]]]], None),
        "grouped_registration_conv": (
            lambda aa, bb: F.conv2d(aa, bb.expand(2, 1, 1, 3), groups=2),
            [[[[[1., 3., 5., 7.]], [[4., 2., 4., 2.]]]], [[[[.25, .5, .25]]]]],
            [[[[3., 5.]], [[3., 3.]]]], None),
        "grouped_prnu_conv": (
            lambda aa, bb: F.conv2d(aa, bb.expand(4, 1, 3, 3), groups=4),
            [[[[[scale] * 3] * 3 for scale in (1., 2., 3., 4.)]], [[[[1 / 16.] * 3] * 3]]],
            [[[[9 / 16.]], [[18 / 16.]], [[27 / 16.]], [[36 / 16.]]]], None),
        "pool9_stride1": (lambda aa: F.avg_pool2d(aa, 9, stride=1), [wide],
                          [[[[44 / 32, 45 / 32], [54 / 32, 55 / 32]]]], None),
        "masked_pool16": (
            lambda aa: F.avg_pool2d(aa * (aa > 0), 16),
            [torch.cat((torch.ones(1, 1, 16, 8), -torch.ones(1, 1, 16, 8)), -1).tolist()], [[[[.5]]]], None),
        "reflect_pad": (lambda aa: F.pad(aa, (1, 0, 0, 1), mode="reflect"), [grid_source],
                        [[[[3., 1., 3.], [7., 5., 7.], [3., 1., 3.]]]], None),
        "bilinear_border": (lambda aa, xx: bilinear(aa, xx, xx.new_zeros(xx.shape) + .5),
                            [grid_source, [[-.5, .5, 1.5]]], [[[[3., 4., 5.]]]], None),
        "half_grid_and_censor": (_unfold_probe, [spectrum.tolist()],
                                 [0., .5, .5, .5, 0., 0., 0.], None),
        "half_grid_offset_gradient": (
            _half_grid_offset, [[.25, .125]], [0., .1875], [[0., -1.5]]),
        "low_weight_fill": (lambda ss, ww: pipeline.fill(ss, ww, levels=0),
                            [near_zero, [[[[1e-8, 0.]]]]], [[[[.25, 0.]]]], None),
        "round_even": (lambda aa: aa.round().to(torch.int64), [[-1.5, -.5, .5, 1.5, 2.5]], [-2, 0, 0, 2, 2], None),
        "sort_lower_median": (lambda aa: aa.sort().values[..., (aa.shape[-1] - 1) // 2],
                              [[[7., 2., 2., 1.], [9., 6., 3., 1.]]], [2., 3.], None),
        "sort_lower_median_backward": (
            lambda aa: aa.sort().values[..., (aa.shape[-1] - 1) // 2],
            [[[7., 2., 4., 1.], [9., 6., 3., 1.]]], [2., 3.],
            [[[0., 1., 0., 0.], [0., 0., 1., 0.]]]),
        "sort_odd_median": (lambda aa: aa.sort().values[..., (aa.shape[-1] - 1) // 2],
                            [[[7., 2., 4.], [9., 6., 3.]]], [4., 6.], None),
        "searchsorted_probability_cdf": (
            lambda aa: torch.searchsorted(train.scenes.probability_cdf(aa.new_tensor([.25, .25, .5])), aa),
            [[0., .25, .3, .5, .9]], [0, 0, 1, 1, 2], None),
        "stable_argsort": (lambda aa: aa.argsort(stable=True), [[4., 1., 1., -2.]], [3, 1, 2, 0], None),
        "splitmix64": (lambda aa: train.scenes.Random.mix(aa.to(torch.int64)),
                       [[0, 1, -1, (1 << 63) - 1, -(1 << 63)]],
                       [0, 6238072747940578789, -5417735806833148549, 6514504133438201533, 2720858781877447050], None),
        "foreach_norm": (lambda aa: torch.stack(torch._foreach_norm([aa, aa * .5], 2.)), [[3., 4.]], [5., 2.5], None),
    }


def _unfold_probe(raw):
    kinds = torch.zeros_like(raw, dtype=torch.uint8)
    kinds[..., 0, 1] = 1
    kinds[..., 0, 2] = 3
    flow = raw.new_tensor([[[[[.25, 0.]]]]])
    cfa = torch.tensor([[0, 1, 1, 2]], dtype=torch.long, device=raw.device)
    stats = unfold(raw, kinds, flow, cfa)
    outside = unfold(raw, kinds, flow * 2, cfa)["W"][0, :, 0, -1].sum()
    return torch.stack((stats["W"][0, 0, 0, 1], stats["W"][0, 0, 0, 0],
                        stats["S"][0, 1, 0, 2], stats["C"][0, 1, 0, 2],
                        stats["W"][0, 0, 0, 4], outside,
                        stats["W"][0, 1, 0, 3]))


def _half_grid_offset(x_offset):
    raw = x_offset.new_full((1, 2, 2, 2), .5)
    kinds = torch.zeros_like(raw, dtype=torch.uint8)
    cfa = torch.tensor([[0, 1, 1, 2]], device=raw.device)
    offsets = torch.stack((x_offset, torch.zeros_like(x_offset)), 1).reshape(1, 2, 2, 1, 1)
    flow = raw.new_zeros(1, 2, 1, 1, 2)
    values = []
    for frame in range(2):
        stats = unfold(raw, kinds, flow, cfa, offset=offsets, frames=(frame,))
        values.append((stats["W"] + stats["S"])[0, 0, 1, 1])
    return torch.stack(values)


def _op_on_device(name, operation, inputs, device, *, sum_gradient=False):
    dtype = torch.int64 if name == "splitmix64" else torch.float32
    values = [torch.tensor(value, dtype=dtype, device=device, requires_grad=dtype.is_floating_point) for value in inputs]
    synchronize = train.synchronize
    synchronize(device)
    start = time.perf_counter()
    output = operation(*values)
    gradients = ()
    if output.requires_grad and name not in ("grid_sample", "foreach_norm", "sort_lower_median"):
        upstream = (torch.arange(output.numel(), device=device, dtype=output.dtype).remainder(7) + 1) / 8
        gradients = torch.autograd.grad(output, values, torch.ones_like(output) if sum_gradient else upstream.reshape_as(output))
    synchronize(device)
    if any(tensor.device != values[0].device for tensor in (output, *gradients)):
        raise RuntimeError("Operator output or gradient is on the wrong device")
    return [tensor.detach().cpu() for tensor in (output, *gradients)], time.perf_counter() - start


def _device_ops(device):
    operators = {}
    for name, (operation, inputs, expected_output, expected_gradients) in _known_ops().items():
        try:
            cpu, _ = _op_on_device(name, operation, inputs, torch.device("cpu"))
            actual, seconds = _op_on_device(name, operation, inputs, device)
            accumulation = {
                "masked_pool16": 256, "pool9_stride1": 81, "padded_conv3x3": 9,
                "grouped_prnu_conv": 9, "grouped_registration_conv": 3, "einsum": 2,
            }.get(name, 1)
            atol, rtol = (2e-6, 3e-6) if accumulation >= 9 else (1e-7, 1e-6)
            if name in {"bilinear_border", "half_grid_and_censor", "low_weight_fill"}:
                rtol = 0.
            if name in {"half_grid_offset_gradient", "sort_lower_median_backward"}:
                atol = rtol = 0.

            def compare(left, right):
                if left.shape != right.shape or left.dtype != right.dtype or not bool(torch.isfinite(left).all()):
                    return False, None
                if not left.is_floating_point():
                    return torch.equal(left, right), int(not torch.equal(left, right))
                return torch.allclose(left, right, rtol=rtol, atol=atol), float((left - right).abs().max())

            known = [torch.tensor(expected_output, dtype=cpu[0].dtype)]
            cpu_oracle, device_oracle = cpu[:1], actual[:1]
            if expected_gradients is not None:
                cpu_oracle, _ = _op_on_device(name, operation, inputs, torch.device("cpu"), sum_gradient=True)
                device_oracle, _ = _op_on_device(name, operation, inputs, device, sum_gradient=True)
                known.extend(torch.tensor(value, dtype=torch.float32) for value in expected_gradients)
            golden = [compare(value, expected) for value, expected in zip(cpu_oracle, known, strict=True)]
            device_golden = [compare(value, expected) for value, expected in zip(device_oracle, known, strict=True)]
            if name == "multidimensional_strided_gather":
                expected = torch.zeros_like(cpu[1])
                expected[..., 1, 0] = 1.
                expected[..., 2, 2] = 13 / 8.
                golden.append(compare(cpu[1], expected))
            parity = [compare(value, expected) for value, expected in zip(actual, cpu, strict=True)]
            operators[name] = dict(passed=all(item[0] for item in (*golden, *device_golden, *parity)), seconds=seconds,
                                   max_abs=[item[1] for item in parity], cpu_vs_known_max_abs=[item[1] for item in golden],
                                   device_vs_known_max_abs=[item[1] for item in device_golden],
                                   atol=atol if cpu[0].is_floating_point() else 0.,
                                   rtol=rtol if cpu[0].is_floating_point() else 0.,
                                   reduction_terms=accumulation, backward=len(cpu) > 1)
        except Exception as error:
            operators[name] = dict(passed=False, exception=type(error).__name__, error=str(error))
    return dict(passed=all(row["passed"] for row in operators.values()), operators=operators)


def _strict_update(args, device, weights, normalizers, *, deadline=None):
    from torch.utils._python_dispatch import TorchDispatchMode

    operators, rejected = set(), {}

    class Audit(TorchDispatchMode):
        def __torch_dispatch__(self, operation, types, args=(), kwargs=None):
            name = str(operation)
            operators.add(name)
            try:
                return operation(*args, **(kwargs or {}))
            except RuntimeError as error:
                rejected.setdefault(name, dict(exception=type(error).__name__, error=str(error)))
                if "determin" not in str(error).lower():
                    raise
                # Discover further strict-mode rejections in this disposable update only.
                torch.use_deterministic_algorithms(True, warn_only=True)
                try:
                    return operation(*args, **(kwargs or {}))
                finally:
                    torch.use_deterministic_algorithms(True)

    configs = {256: SimulatorConfig(native_size=32, context=0,
                                    offset_correction=args.offset and args.frame_check != "off")}
    failure = None
    try:
        with Audit():
            list(_train_rows(args, device, "S", configs, [256], {256: 1}, normalizers,
                             weights=weights, real_data=False, deadline=deadline))
    except DeadlineReached:
        raise
    except Exception as error:
        failure = dict(exception=type(error).__name__, error=str(error))
    return dict(passed=not rejected and failure is None, operators=sorted(operators), rejected=rejected, failure=failure)


def _sample_tensors(value, count, prefix=""):
    if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == count:
        return {prefix: value}
    if isinstance(value, dict):
        return {key: tensor for name, item in value.items()
                for key, tensor in _sample_tensors(item, count, f"{prefix}.{name}" if prefix else name).items()}
    return {}


def _first_tensor_difference(reference, actual):
    if reference.keys() != actual.keys():
        return dict(tensor=sorted(reference.keys() ^ actual.keys())[0], reason="missing tensor")
    for name, expected in reference.items():
        observed = actual[name]
        if observed.shape != expected.shape or observed.dtype != expected.dtype:
            return dict(tensor=name, reason="shape or dtype differs")
        if not torch.equal(_bytes(expected), _bytes(observed)):
            changed = (_bytes(expected) != _bytes(observed)).reshape(-1, expected.element_size()).any(1)
            index = tuple(int(value) for value in changed.cpu().reshape(expected.shape).nonzero()[0].tolist())
            if expected.is_floating_point():
                return dict(tensor=name, index=index, expected=train._number(expected[index]),
                            actual=train._number(observed[index]))
            return dict(tensor=name, index=index, expected=expected[index].item(), actual=observed[index].item())
    return None


def _simulator_checks(args, device, *, deadline=None):
    # native_size=96 (+ 2*16 context = 128 -> 8x8 = 64 flow blocks per sample, a power-of-two
    # multiple of CPU SIMD widths so batched B=2 and singleton B=1 avoid 1-ULP Sleef-vs-libm
    # tail rounding divergence in torch.atan2 on non-multiple-of-8 grids such as 6x6 = 36).
    config = SimulatorConfig(native_size=96, offset_correction=args.offset and args.frame_check != "off")
    registration_sha256 = args.registration_calibration_sha256
    simulator = step_simulator(train.make_simulator(config, registration_sha256=registration_sha256), args.seed, 0)
    source = _probe_source(config).to(device)
    sources = torch.stack((source, source.flip(-1)))
    addresses = batch_addresses(args.seed, 0, 2)
    results = {}
    for provider, _ in args.registration_mix_parsed:
        def capture(inputs, ids):
            if deadline is not None:
                deadline()
            return simulator.sample(inputs, seed=ids, source_linear=True, provider=provider)

        sample = capture(sources, addresses)
        check_registration_metadata(sample, registration_sha256)
        reference = _sample_tensors(sample, 2)
        replay = _first_tensor_difference(reference, _sample_tensors(capture(sources, addresses), 2))
        singles = [_sample_tensors(capture(sources[index:index + 1], [address]), 1)
                   for index, address in enumerate(addresses)]
        batch = _first_tensor_difference(reference, {name: torch.cat([row[name] for row in singles])
                                                       for name in singles[0] if name in singles[1]})
        results[provider] = dict(passed=replay is None and batch is None, replay_difference=replay,
                                 singleton_difference=batch, tensors=len(reference))
    return dict(passed=all(row["passed"] for row in results.values()), addresses=addresses,
                native_size=config.native_size, source_origin=simulator.config.source_origin,
                full_size=config.sensor_size, providers=results, includes_sensor_noise=True)


def memory_gate(rows, *, minimum=40, total_bytes=None):
    if len(rows) < minimum or any(not row["memory"].get(field)
                                  for row in rows for field in ("peak_reserved", "peak_allocated")):
        return dict(measured=False, passed=False, reason=f"{minimum} steps and positive allocator readings required")
    limits = {}
    for field in ("peak_allocated", "peak_reserved"):
        before = max(row["memory"][field] for row in rows[10:20])
        after = max(row["memory"][field] for row in rows[-10:])
        limits[field] = dict(steps_11_20=before, last_10=after, limit=1.02 * before,
                             passed=after <= 1.02 * before)
    peak = max(row["memory"]["peak_reserved"] for row in rows)
    reserve_share = peak / total_bytes if total_bytes else None
    return dict(measured=True, passed=all(row["passed"] for row in limits.values()) and
                (reserve_share is None or reserve_share <= .85), windows=limits,
                peak_reserved=peak, peak_reserved_fraction=reserve_share)


PHASES = ("data", "simulation", "forward", "backward", "optimization")


def timing_summary(rows):
    sizes = {}
    for size in sorted({row["native_size"] for row in rows}):
        selected = [row for row in rows if row["native_size"] == size]
        wait = sum(row["data"] for row in selected)
        seconds = sum(row["total"] for row in selected)
        samples = sum(row["batch_size"] for row in selected)
        timings = {}
        for key in (*PHASES, "total"):
            values = sorted(row[key] for row in selected)
            timings[key] = dict(p50=statistics.median(values), p95=values[math.ceil(.95 * len(values)) - 1],
                                seconds_per_sample=sum(values) / samples)
        sizes[str(size)] = dict(steps=len(selected), batch=selected[0]["batch_size"],
                                samples_per_wait_second=samples / wait if wait else None,
                                wait_fraction=wait / seconds, steps_per_second=len(selected) / seconds,
                                seconds_per_sample=seconds / samples, timings=timings,
                                peak_allocated=max((row["memory"].get("peak_allocated") or 0 for row in selected), default=0),
                                peak_reserved=max((row["memory"].get("peak_reserved") or 0 for row in selected), default=0))
    return sizes


def data_wait_gate(rows):
    if len(rows) < 20:
        return dict(measured=False, passed=False, reason="20 steps with a real data root required")
    phases = {key: sum(row[key] for row in rows) for key in PHASES}
    total = sum(phases.values())
    return dict(measured=True, passed=phases["data"] / total < .05, seconds=phases,
                fractions={key: value / total for key, value in phases.items()}, by_size=timing_summary(rows))


class DeadlineReached(TimeoutError):
    pass


def _host_peak_bytes():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if platform.system() == "Darwin" else 1024 * peak


def _train_rows(args, device, size, configs, lanes, batches, normalizers, *, weights, real_data,
                deadline=None, warmup=0, probe_source=None):
    if deadline is not None:
        deadline()
    torch.manual_seed(args.seed)
    model = train.make_pipeline(size, args.frame_check, args.offset).to(device).train()
    optimizer = train.make_optimizer(model, args.lr, args.weight_decay)
    ema = train.initial_ema(model)
    registration_sha256 = args.registration_calibration_sha256
    simulators = {lane: train.make_simulator(configs[lane], registration_sha256=registration_sha256)
                  for lane in set(lanes)}
    calibration_checked = set()
    readers = {}
    if real_data:
        schedule = DataSchedule(batches[256], batches[512], args.large_every)
        readers = make_loaders(args, configs, 0, len(lanes), pin_memory=device.type == "cuda", schedule=schedule)
    sources = ({} if real_data else {lane: probe_source if probe_source is not None else _probe_source(configs[lane])
                                     for lane in set(lanes)})
    for index, lane in enumerate(lanes):
        if deadline is not None:
            deadline()
        train.synchronize(device)
        train.reset_peak(device)
        start = time.perf_counter()
        if real_data:
            samples = next(readers[lane])
        else:
            samples = [dict(rgb=sources[lane], provider=choose_registration(args.registration_mix_parsed, address),
                            address=address)
                       for address in batch_addresses(args.seed, index, batches[lane])]
        wait = time.perf_counter() - start if real_data else 0.
        lr = train.learning_rate(args.lr, index + 1, max(2, len(lanes)), warmup)
        simulator = step_simulator(simulators[lane], args.seed, index)
        _, _, timing = train.train_step(model, optimizer, ema, samples, simulator, device=device,
                                        weights=weights, normalizers=normalizers, pooling=train.pool_offset(args.seed, index + 1),
                                        lr=lr, grad_clip=args.grad_clip, decay=args.ema, timed=True,
                                        registration_sha256=registration_sha256 if lane not in calibration_checked else None)
        if registration_sha256 and any(sample["provider"] != "external" for sample in samples):
            calibration_checked.add(lane)
        yield dict(step=index + 1, native_size=configs[lane].native_size, batch_size=len(samples),
                   source_origin=simulator.config.source_origin,
                   data=wait, **timing, total=wait + sum(timing.values()), memory=train.memory(device),
                   host_process_peak_bytes=_host_peak_bytes())


def _stress(args, device, configs, normalizers, rows, *, weights, deadline):
    schedule = DataSchedule(1, 1, args.large_every)
    lanes = [schedule.native_size(step) for step in range(50)]
    for row in _train_rows(args, device, "L", configs, lanes, {256: 1, 512: 1}, normalizers,
                           real_data=False, weights=weights, deadline=deadline):
        rows.append(row)
    return dict(measured=True, passed=len(rows) == 50 and lanes.count(512) >= 12,
                large_steps=lanes.count(512), rows=rows)


def _oom_error(error):
    return isinstance(error, torch.cuda.OutOfMemoryError) or bool(re.search(
        r"\b(?:(?:HIP|CUDA) (?:error:\s*)?out of memory|hipErrorOutOfMemory|cudaErrorMemoryAllocation|"
        r"MIOPEN_STATUS_ALLOC_FAILED|hipMalloc[^\n]*out of memory)\b", str(error), re.IGNORECASE))


def _attempt(work, device):
    """Return a recognized allocation failure only after the failed stack has unwound."""
    try:
        work()
        return None
    except RuntimeError as error:
        if not _oom_error(error):
            raise
        failure = dict(exception=type(error).__name__, error=str(error))
    gc.collect()
    try:
        torch.cuda.empty_cache()
        train.synchronize(device)
        failure["after_reclaim"] = train.memory(device)
    except RuntimeError as error:
        failure["reclaim_error"] = dict(exception=type(error).__name__, error=str(error))
    return failure


def _recover(args, device, size, configs, normalizers, weights, deadline, lane, failure):
    rows = []
    try:
        if "reclaim_error" in failure:
            raise RuntimeError(f"Device failed during OOM reclamation: {failure['reclaim_error']['error']}")
        rows.extend(_train_rows(args, device, size, configs, [lane], {lane: 1}, normalizers,
                                weights=weights, real_data=False, deadline=deadline))
    except Exception as error:
        failure["recovery"] = dict(passed=False, exception=type(error).__name__, error=str(error))
        raise
    failure["recovery"] = dict(passed=True, row=rows[0])


def _capacity(args, device, size, configs, normalizers, weights, stage, deadline, publish):
    total_bytes = torch.cuda.get_device_properties(device).total_memory
    candidates = {}
    stage.update(candidates=candidates, total_device_bytes=total_bytes)
    for lane in configs:
        attempts = stage["results"][str(lane)] = []
        candidates[str(lane)] = []
        for batch in (1, 2, 4, 8, 16):
            if batch > args.max_batch:
                break
            deadline()
            torch.cuda.empty_cache()
            rows = []
            entry = dict(batch=batch, status="running", rows=rows)
            attempts.append(entry)
            def run():
                rows.extend(_train_rows(args, device, size, configs, [lane] * 13, {lane: batch}, normalizers,
                                        weights=weights, real_data=False, deadline=deadline, warmup=3))
            try:
                failure = _attempt(run, device)
            except DeadlineReached as error:
                entry.update(status="incomplete", reason=str(error))
                raise
            except Exception as error:
                entry.update(status="failed", reason=str(error))
                raise
            if failure is not None:
                entry.update(status="oom", oom=failure)
                publish()
                _recover(args, device, size, configs, normalizers, weights, deadline, lane, failure)
                publish()
                break
            peaks = {key: max((row["memory"].get(key) or 0 for row in rows), default=0)
                     for key in ("peak_allocated", "peak_reserved")}
            entry.update(status="measured", warmup_steps=3, timed_steps=10,
                         timing=timing_summary(rows[3:]), **peaks)
            if all(peaks.values()) and peaks["peak_reserved"] <= .85 * total_bytes:
                candidates[str(lane)].append(batch)
            publish()
    complete = args.max_batch == 16
    stage.update(measured=complete, passed=complete and all(candidates.values()),
                 rule="single-size candidates only; peak reserved <= 85% device memory", source="procedural RGB")


def _mixed_capacity(args, device, size, configs, normalizers, weights, candidates, total_bytes, stage, deadline, publish):
    choices = {int(lane): [batch for batch in batches
                           if getattr(args, f"batch_{lane}") is None or batch <= getattr(args, f"batch_{lane}")]
               for lane, batches in candidates.items()}
    if not all(choices.values()):
        stage.update(measured=False, passed=False, reason="both lanes need a single-size candidate")
        return
    pairs = {(small, large): dict(batches={256: small, 512: large}, status="untried")
             for small in reversed(choices[256]) for large in reversed(choices[512])}
    stage["candidate_pairs"] = list(pairs.values())
    best_rate = 0.

    def attempt_pair(pair):
        nonlocal best_rate
        deadline()
        candidate = pairs[pair]
        batches = candidate["batches"]
        schedule = DataSchedule(batches[256], batches[512], args.large_every)
        rows = []
        attempt = dict(batches=batches, rows=rows, status="running")
        stage["attempts"].append(attempt)
        candidate["status"] = "running"
        def run():
            rows.extend(_train_rows(args, device, size, configs, [schedule.native_size(step) for step in range(40)],
                                    batches, normalizers, weights=weights, real_data=True, deadline=deadline))

        try:
            torch.cuda.empty_cache()
            failure = _attempt(run, device)
            if failure is not None:
                lane = schedule.native_size(len(rows))
                attempt.update(status="oom", oom=failure, failing_size=lane)
                candidate.update(status="failed", reason="device allocation failure")
                publish()
                _recover(args, device, size, configs, normalizers, weights, deadline, lane, failure)
                publish()
                return lane
            gate = memory_gate(rows, total_bytes=total_bytes)
            timings = timing_summary(rows[4:])
            if gate["passed"]:
                average = .75 / timings["256"]["steps_per_second"] + .25 / timings["512"]["steps_per_second"]
                tail = .75 * timings["256"]["timings"]["total"]["p95"] + .25 * timings["512"]["timings"]["total"]["p95"]
                rate = (.75 * batches[256] + .25 * batches[512]) / average
                candidate.update(status="passed", samples_per_second=rate)
                attempt.update(status="measured", memory=gate, timing=timings)
                if rate > best_rate:
                    best_rate = rate
                    stage.update(recommended_batch=batches, timing=timings,
                                 recommended_attempt=len(stage["attempts"]) - 1, samples_per_second=rate,
                                 estimated_20k_seconds=20000 * average, estimated_20k_p95_mix_seconds=20000 * tail,
                                 peak_reserved_fraction=gate["peak_reserved_fraction"])
                publish()
                return None
            candidate.update(status="failed", reason=gate.get("reason", "reserve or stability limit"))
            attempt.update(status="measured", memory=gate, timing=timings)
            lane = max(rows, key=lambda row: row["memory"]["peak_reserved"] or 0)["native_size"]
        except Exception as error:
            for entry in (candidate, attempt):
                if entry["status"] == "running":
                    entry.update(status="incomplete" if isinstance(error, DeadlineReached) else "failed",
                                 reason=str(error))
            raise
        publish()
        return lane

    current = {lane: len(available) - 1 for lane, available in choices.items()}
    while True:
        lane = attempt_pair((choices[256][current[256]], choices[512][current[512]]))
        if lane is None:
            break
        reducible = [side for side in choices if current[side]]
        if not reducible:
            break
        current[lane if lane in reducible else reducible[0]] -= 1
    if "recommended_batch" in stage:
        for small in reversed(choices[256]):
            pair = (small, choices[512][-1])
            if pairs[pair]["status"] == "untried":
                attempt_pair(pair)
        stage.update(measured=True, passed=True)
    else:
        stage.update(measured=True, passed=False, reason="no tested mixed pair passed reserve and stability gates")


def _finish(report):
    sections = report["checks"]
    report["unmeasured"] = [key for key in REQUIRED if not sections.get(key, {}).get("measured")]
    compares = ("reference",) if report.get("reference_only") and report["device"] == "cpu" else COMPARISONS
    ops = sections.get("device_ops", {})
    operator_passed = ops.get("operator_table_passed")
    verdicts = [operator_passed, *(sections.get(key, {}).get("passed") for key in compares)]
    report["comparison_passed"] = False if False in verdicts else True if all(verdicts) else None
    other = [key for key in REQUIRED if key not in (*COMPARISONS, "device_ops")]
    report["checks_passed"] = ("error" not in report and report.get("status") != "deadline"
                               and bool(ops.get("strict_update", {}).get("passed"))
                               and all(sections.get(key, {}).get("measured") and sections[key]["passed"] for key in other))
    report["passed"] = report["checks_passed"] and bool(report["comparison_passed"]) and not report.get("diagnostic", False)
    report["stage_status"] = {key: ("passed" if sections[key]["passed"] else "failed")
                              if sections.get(key, {}).get("measured") else
                              "incomplete" if key in sections else "unmeasured" for key in REQUIRED}
    if report.get("stopped_phase") in report["unmeasured"]:
        report["stage_status"][report["stopped_phase"]] = "incomplete"
    if report.get("error", {}).get("phase") in REQUIRED:
        report["stage_status"][report["error"]["phase"]] = "failed"
    for key, value in (("operator_table", operator_passed), ("strict_update", ops.get("strict_update", {}).get("passed")),
                       *((f"{name}_{gate}", sections.get(name, {}).get(gate, {}).get("passed"))
                         for name in COMPARISONS for gate in COMPARISON_GATES)):
        report["stage_status"][key] = "unmeasured" if value is None else "passed" if value else "failed"
    return report


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write-reference", type=Path)
    mode.add_argument("--reference", type=Path)
    parser.add_argument("--from-v6-reference", type=Path, help="reuse v6 input bytes and weights for a diagnostic replay")
    parser.add_argument("--reference-sha256")
    parser.add_argument("--output", type=Path, help="JSON report path")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "2")))
    parser.add_argument("--size", choices=("S", "M", "L"), default="M", help="CPU reference tier")
    parser.add_argument("--reference-native-size", type=int, default=512, help="smaller values are diagnostic")
    parser.add_argument("--reference-only", "--skip-performance", action="store_true")
    parser.add_argument("--perturb-weight", type=float, default=0., help="reference comparison fault injection")
    parser.add_argument("--seed", type=int, default=840521)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--mixed-manifest", type=Path)
    parser.add_argument("--loss-calibration", default=str(train.CALIBRATION / "loss.json"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--frame-check", choices=("plain", "blind", "off"), default="plain")
    parser.add_argument("--offset", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--registration", "--registration-mix", default="model:1.0")
    parser.add_argument("--allow-ideal-registration", action="store_true")
    train.add_registration_gate_arguments(parser)
    for name, value in vars(LossWeights()).items():
        parser.add_argument(f"--{name.replace('_', '-')}-weight", type=float, default=value)
    parser.add_argument("--batch-256", type=int, help="upper bound for real-data batch search")
    parser.add_argument("--batch-512", type=int, help="upper bound for real-data batch search")
    parser.add_argument("--max-batch", type=int, choices=(1, 2, 4, 8, 16), default=16)
    parser.add_argument("--deadline-seconds", type=float, default=27000.)
    args = parser.parse_args(argv)
    args.large_every = 4
    args.lr, args.weight_decay, args.grad_clip, args.ema = 2e-4, 1e-5, 1., .999
    args.registered_set, args.registered_fraction = None, 0.
    if bool(args.data) != bool(args.mixed_manifest):
        parser.error("--data and --mixed-manifest must be supplied together")
    if args.threads < 1 or any(batch is not None and batch < 1 for batch in (args.batch_256, args.batch_512)) or args.workers < 0:
        parser.error("threads and batches must be positive, workers nonnegative")
    input_path = args.reference or args.write_reference
    if (args.write_reference and args.device != "cpu") or (args.output and args.output.resolve() == input_path.resolve()):
        parser.error("reference generation is CPU-only; report path must be distinct")
    if not math.isfinite(args.deadline_seconds) or args.deadline_seconds <= 0:
        parser.error("--deadline-seconds must be finite and positive")
    if not 0 <= args.seed < 2**63:
        parser.error("seed must be a nonnegative 63-bit sample ID")
    if (args.write_reference or not args.reference_only) and args.output is None:
        parser.error("reference generation and full smoke require --output")
    if args.reference and not train.valid_sha256(args.reference_sha256):
        parser.error("--reference requires --reference-sha256 with 64 hex digits from the generation receipt")
    if args.from_v6_reference and (not args.write_reference or not train.valid_sha256(args.reference_sha256)
            or args.from_v6_reference.resolve() in {input_path.resolve(), args.output.resolve()}):
        parser.error("--from-v6-reference requires --write-reference, a distinct --output, and the v6 --reference-sha256")
    if not math.isfinite(args.perturb_weight) or args.perturb_weight and not args.reference_only:
        parser.error("weight fault injection requires --reference-only")
    try:
        args.registration_mix_parsed = parse_registration_mix(args.registration)
        train._loss_weights(args)
    except ValueError as error:
        parser.error(str(error))
    if "external" in dict(args.registration_mix_parsed):
        parser.error("smoke requires simulated registration providers")
    if "ideal" in dict(args.registration_mix_parsed) and not args.allow_ideal_registration:
        parser.error("ideal registration requires --allow-ideal-registration")
    return args


def main(argv=None):
    args = _parse_args(argv)
    torch.set_num_threads(args.threads)
    reasons = train.registration_diagnostic_reasons(args)
    report = dict(schema="n7-smoke-v11", device=args.device, reference_only=args.reference_only,
                  checks={}, deadline_seconds=args.deadline_seconds,
                  diagnostic=bool(reasons), diagnostic_reasons=reasons)
    checks = report["checks"]
    phase = "setup"
    started = time.monotonic()

    def publish():
        report["elapsed_seconds"] = time.monotonic() - started
        _finish(report)
        if args.output:
            train.write_json(args.output, report)

    def deadline():
        if time.monotonic() - started >= args.deadline_seconds:
            raise DeadlineReached("Smoke reached its internal deadline at a work boundary")

    def stage(name, work):
        nonlocal phase
        phase = name
        deadline()
        start = time.monotonic()
        result = work()
        if result is not None:
            checks[name] = dict(measured=True, **result)
        checks[name]["wall_seconds"] = time.monotonic() - start
        publish()
        deadline()

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    publish()
    try:
        if args.device.startswith("mps") and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
            raise ValueError("Disable PYTORCH_ENABLE_MPS_FALLBACK for smoke testing")
        device = train.setup_device(args.device)
        report["runtime"] = train._runtime_identity(device)
        weights = train._loss_weights(args)
        if args.write_reference:
            phase = "write_reference"
            normalizers, loss_sha = train.load_normalizers(args.loss_calibration)
            report.update(write_reference(args.write_reference, size=args.size, seed=args.seed,
                                          native_size=args.reference_native_size, normalizers=normalizers,
                                          weights=weights, loss_sha=loss_sha, frame_check=args.frame_check, offset=args.offset,
                                          registration_args=args, from_v6=(args.from_v6_reference, args.reference_sha256)
                                          if args.from_v6_reference else None))
        else:
            _qualification(args, device, weights, report, stage, deadline, publish)
    except DeadlineReached as error:
        report.update(status="deadline", stopped_phase=phase, stop_reason=str(error))
    except Exception as error:
        report.update(error=dict(phase=phase, type=type(error).__name__, message=str(error),
                                 traceback=traceback.format_exc()))
    publish()
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    return 0 if (report["checks_passed"] and report["comparison_passed"]) or report.get("status") == "written" else 1


def _qualification(args, device, weights, report, stage, deadline, publish):
    checks = report["checks"]
    formal = not args.reference_only
    reference = None

    def identity():
        nonlocal reference
        reference = _read(args.reference, args.reference_sha256)
        registration = train.registration_identity(args)
        info = reference["identity"]
        report.update(diagnostic=registration["diagnostic"], diagnostic_reasons=registration["diagnostic_reasons"])
        report["identity"] = dict(reference=info, reference_file_sha256=args.reference_sha256.lower(),
                                  runtime_torch=str(torch.__version__), runtime_numpy=np.__version__,
                                  sources_sha256=canonical_sha256(_reference_sources()), registration_gate=registration,
                                  same_loss_calibration_required=["reference", "smoke", "trial"],
                                  workers=args.workers, registration=args.registration_mix_parsed,
                                  ideal_registration=args.allow_ideal_registration)
        report["reference_boundary_audit"] = reference.get("boundary_audit", {})
        if formal:
            if device.type != "cuda" or not torch.version.hip or platform.machine() not in ("x86_64", "AMD64") or not args.data:
                raise ValueError("Full smoke requires an x86 HIP host, device allocator readings, and real v2 data")
            if "ideal" in dict(args.registration_mix_parsed):
                raise ValueError("Formal smoke requires model registration; ideal is diagnostic only")
            normalizers, loss_sha = train.load_normalizers(args.loss_calibration)
            report["identity"].update(loss_calibration_sha256=loss_sha, loss_weights=vars(weights),
                                      normalizers=vars(normalizers), source_snapshot=train._snapshot_identity())
            _require_reference(reference, train.make_pipeline("M", args.frame_check, args.offset),
                               args, normalizers, loss_sha, formal=True, registration=registration)
        else:
            _require_reference(reference, None, args, None, None, formal=False, registration=registration)
        return dict(passed=True)

    def operators():
        result = _device_ops(device)
        result["operator_table_passed"] = result["passed"]
        if formal:
            normalizers = LossNormalizers(**reference["identity"]["normalizers"])
            strict = _strict_update(args, device, weights, normalizers, deadline=deadline)
            result.update(strict_update=strict, passed=result["passed"] and strict["passed"])
        return result

    stage("identity", identity)
    stage("device_ops", operators)
    if formal or device.type != "cpu":
        stage("reference_cpu", lambda: compare_reference(reference, "cpu"))
    stage("reference", lambda: compare_reference(reference, device, weight_delta=args.perturb_weight,
                                                  baseline=checks.get("reference_cpu")))
    if not formal:
        return
    if not checks["device_ops"]["strict_update"]["passed"]:
        return
    stage("simulator", lambda: _simulator_checks(args, device, deadline=deadline))
    normalizers = LossNormalizers(**reference["identity"]["normalizers"])
    configs = {size: SimulatorConfig(native_size=size, offset_correction=args.offset and args.frame_check != "off")
               for size in (256, 512)}
    report["identity"].update(simulator={size: dict(asdict(cfg), sensor_size=cfg.sensor_size,
                                                   source_side=cfg.source_side) for size, cfg in configs.items()},
                              roi_policy="addressed-aligned-32-per-step-v1", large_every=args.large_every,
                              optimizer=dict(lr=args.lr, grad_clip=args.grad_clip, ema=args.ema,
                                             weight_decay=args.weight_decay))
    total_bytes = torch.cuda.get_device_properties(device).total_memory

    def pixels():
        identity = train.data_identity(args.data, args.mixed_manifest, source_sides=[cfg.source_side for cfg in configs.values()],
                                       verify_pixels=True, deadline=deadline)
        report["identity"]["data"] = identity
        return dict(passed=True)

    stage("data_identity", pixels)
    for tier in ("M", "L"):
        if tier == "L":
            rows = []
            checks["stress"] = dict(measured=False, passed=False, rows=rows)

            def stress():
                checks["stress"] = _stress(args, device, configs, normalizers, rows, weights=weights, deadline=deadline)

            def memory():
                checks["memory_stability"] = memory_gate(rows, minimum=50, total_bytes=total_bytes)

            stage("stress", stress)
            stage("memory_stability", memory)
        scan_name, mixed_name = f"capacity_{tier}", f"mixed_{tier}"
        scan = checks[scan_name] = dict(measured=False, passed=False, results={})
        stage(scan_name, lambda: _capacity(args, device, tier, configs, normalizers, weights, scan, deadline, publish))
        mixed = checks[mixed_name] = dict(measured=False, passed=False, attempts=[])
        stage(mixed_name, lambda: _mixed_capacity(args, device, tier, configs, normalizers, weights, scan["candidates"],
                                                  total_bytes, mixed, deadline, publish))
        if tier == "M" and mixed["passed"]:
            def wait():
                checks["data_wait"] = data_wait_gate(mixed["attempts"][mixed["recommended_attempt"]]["rows"][4:])
            stage("data_wait", wait)


if __name__ == "__main__":
    raise SystemExit(main())
