"""Measure the N7 training prerequisites on a single device."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from copy import copy
from dataclasses import asdict, replace
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
from time import perf_counter
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from n7 import data, gate, train
from n7.losses import LEVELS, LossNormalizers, LossWeights
from n7.scenes import FAMILIES
from n7.simulate import N7Simulator, SimulatorConfig, roi_origin
from n7.unfold import unfold

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = LossWeights()
TERMS = tuple(vars(WEIGHTS))
IMAGE_TERMS = tuple(term for term in TERMS if term != "frame")
SIZE_WEIGHTS = {256: .75, 512: .25}
RSE_LIMIT = .02
OVERFIT_LIMIT = .05
GRADIENT_GROUPS = ("deep_night", "day", "highlight")
STATUSES = ("passed", "failed", "error", "blocked")
OVERFIT_ATOL = 1e-6
RECEPTIVE_HEAD_SEED = 71053
MEASUREMENT_MODULES = ("preflight", "loss_checks", "simulation_checks", "flat_noise", "frozen",
                       "noise_statistics", "burst_evidence", "registration_error")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_value(value):
    if isinstance(value, torch.Tensor):
        return json_value(value.detach().cpu().tolist())
    if isinstance(value, (np.ndarray, np.generic)):
        return json_value(value.tolist())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def write_report(directory, name, report, *, announce=True):
    path = directory / name
    temporary = directory / f".{name}.{os.getpid()}.tmp"
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(json_value(report), stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    if announce:
        print(f"输出 {path}", flush=True)


@contextmanager
def new_output(directory):
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / ".preflight.lock"
    with lock.open("x"):
        try:
            for name in ("loss.json", "preflight.json"):
                path = directory / name
                if path.exists() or path.is_symlink():
                    raise FileExistsError(f"{path} already exists; use a fresh output directory")
            yield
        finally:
            lock.unlink()


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def release_cache(device):
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def runtime(device):
    return dict(device=str(device), device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                torch=str(torch.__version__), cuda=torch.version.cuda, hip=torch.version.hip,
                numpy=np.__version__, threads=torch.get_num_threads(), precision="fp32",
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled())


class FixtureSources:
    def __init__(self, side):
        axis = torch.linspace(.1, .8, side)
        rows, columns = torch.meshgrid(axis, axis, indexing="ij")
        self.image = torch.stack((rows, columns, .5 * (rows + columns)))

    def __getitem__(self, index):
        return dict(rgb=self.image.roll(index % self.image.shape[-1], dims=-1), source_linear=True,
                    source_family="fixture", source_id=f"fixture:{index}")


class TrainingInputs:
    def __init__(self, args, device):
        self.args, self.device = args, device
        self.schedule = data.DataSchedule(args.batch_256, args.batch_512)
        self.configs = {size: SimulatorConfig(native_size=size, recipe=args.recipe, context=args.context,
                                              render_margin=args.render_margin,
                                              offset_correction=args.offset and args.frame_check != "off")
                        for size in SIZE_WEIGHTS}
        self.simulators = {}
        self.registration = train.registration_identity(args)
        self.diagnostic_reasons = qualification_reasons(args, self.registration)
        self.registered = data.registered_identity(args.registered_set) if data.uses_registered(args) else None
        started = perf_counter()
        self.identity = None if args.fixture else data.data_identity(
            args.data, args.mixed_manifest, source_sides=[config.source_side for config in self.configs.values()],
            verify_pixels=True)
        self.pixel_verification_seconds = perf_counter() - started if not args.fixture else None
        print(f"数据像素身份与字节全量校验 wall_seconds={self.pixel_verification_seconds}", flush=True)

    def contract(self, model):
        args = self.args
        return gate.loss_contract(
            data=self.identity, calibration=train._calibration_identity(self.registration["sha256"]),
            registration=self.registration, configs=self.configs, large_every=self.schedule.large_every,
            registration_mix=args.registration_mix_parsed, model=model, frame_check=args.frame_check,
            device=args.contract_device or self.device, registered_fraction=args.registered_fraction,
            registered_set=self.registered)

    def simulator(self, lane):
        if lane not in self.simulators:
            self.simulators[lane] = train.make_simulator(
                self.configs[lane], registration_sha256=self.registration.get("sha256"),
                model=self.registration["model"])
        return self.simulators[lane]

    def sources(self, lane, *, source_side=None):
        side = self.configs[lane].source_side if source_side is None else source_side
        if self.args.fixture:
            return FixtureSources(side)
        return data.MixedSourceDataset(self.args.data, self.args.mixed_manifest, source_side=side, seed=self.args.seed)

    def addressed_batches(self, first, end, *, schedule=None, lanes=SIZE_WEIGHTS):
        schedule = self.schedule if schedule is None else schedule
        args = self.args
        configs = {lane: self.configs[lane] for lane in lanes}
        if args.fixture:
            datasets = {lane: data.AddressedDataset(self.sources(lane), None, args.registration_mix_parsed, 0.)
                        for lane in configs if any(schedule.native_size(step) == lane for step in range(first, end))}
        else:
            readers = data.make_loaders(args, configs, first, end, pin_memory=self.device.type == "cuda",
                                        schedule=schedule)
        for step in range(first, end):
            lane = schedule.native_size(step)
            if lane not in configs:
                continue
            if args.fixture:
                samples = [datasets[lane][address] for address in data.batch_addresses(args.seed, step, schedule.batch_size(step))]
            else:
                samples = next(readers[lane])
            yield step, lane, samples

    def batches(self, first, end, *, schedule=None, lanes=SIZE_WEIGHTS):
        for step, lane, samples in self.addressed_batches(first, end, schedule=schedule, lanes=lanes):
            simulator = data.step_simulator(self.simulator(lane), self.args.seed, step)
            batch, labels = data.assemble_batch(samples, simulator, self.device,
                                                registration_sha256=self.registration["sha256"])
            yield step, lane, batch, labels, samples


def qualification_reasons(args, registration):
    reasons = list(registration["diagnostic_reasons"])
    if not registration["accepted"]:
        reasons.append("registration calibration is not an accepted v2")
    if dict(args.registration_mix_parsed) != {"model": 1.} or args.registered_fraction:
        reasons.append("gate requires only model:1.0 registration and no external samples")
    for flag in ("fixture", "quick", "pilot"):
        if getattr(args, flag, False):
            reasons.append(f"--{flag} is diagnostic")
    return list(dict.fromkeys(reasons))


def pipeline(args, size=None):
    torch.manual_seed(args.seed)
    return train.make_pipeline(args.size if size is None else size, args.frame_check, args.offset)


def frame_auxiliary(model, sample, prediction):
    if not model.frame_check_enabled:
        return None
    return train.frame_auxiliary(sample, prediction, offset=model.offset_enabled,
                                 margin_cells=train.frame_margin_cells(model))[0]


def frame_entropy_tensor(model, sample):
    """Return the shared BCE floor; exact offset targets contribute zero L1."""
    if not model.frame_check_enabled:
        return sample["target"].new_zeros(())
    known = sample["confidence_valid"].bool()
    joint = torch.where(known, sample["confidence_target"], 1.).amin(dim=2, keepdim=True)
    prediction = dict(confidence=joint.expand_as(sample["confidence_target"]),
                      offset=sample["offset_target_limited"])
    return frame_auxiliary(model, sample, prediction)


def roi_simulator(simulator, seed):
    local = copy(simulator)
    local.config = replace(simulator.config, source_origin=roi_origin(seed, simulator.config))
    return local


class AddressedCheckSimulator(N7Simulator):
    """Supply batch ROI for upstream checks that still use a fixed origin."""

    def capture(self, source, *, seed, **options):
        first_id = seed if isinstance(seed, int) else seed[0]
        local = roi_simulator(self, int(first_id))
        return N7Simulator.capture(local, source, seed=seed, **options)


def checked_simulator(registration_sha256, *, addressed_roi=False):
    """Inject the training calibration into the existing measurement routines."""
    base = AddressedCheckSimulator if addressed_roi else N7Simulator

    class CheckedSimulator(base):
        def __init__(self, config):
            super().__init__(config, registration_calibration=train.REGISTRATION_CALIBRATION,
                             registration_calibration_sha256=registration_sha256)

        def assemble(self, capture, **options):
            result = super().assemble(capture, **options)
            data.check_registration_metadata(result, registration_sha256)
            return result

    return CheckedSimulator


def term_statistics(values):
    """Sample-level dispersion and concentration for a nonnegative loss."""
    values = np.asarray(values, dtype=np.float64)
    count = values.size
    if not count:
        return dict(count=0, mean=None, std=None, standard_error=None, relative_standard_error=None,
                    coefficient_of_variation=None, quantiles=None, max=None, top_one_percent_count=0, top_one_percent_share=None,
                    top_five_percent_count=0, top_five_percent_share=None)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("loss statistics require finite nonnegative observations")
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if count > 1 else None
    se = std / math.sqrt(count) if std is not None else None
    top_one, top_five = math.ceil(count * .01), math.ceil(count * .05)
    ranked = np.sort(values)
    return dict(count=count, mean=mean, std=std, standard_error=se,
                relative_standard_error=se / mean if se is not None and mean else None,
                coefficient_of_variation=std / mean if std is not None and mean else None,
                quantiles={str(q): float(np.quantile(values, q)) for q in (.1, .5, .9, .95, .99)},
                max=float(ranked[-1]), top_one_percent_count=top_one, top_five_percent_count=top_five,
                top_one_percent_share=float(ranked[-top_one:].sum()) / (mean * count) if mean else None,
                top_five_percent_share=float(ranked[-top_five:].sum()) / (mean * count) if mean else None)


def grouped_statistics(rows):
    """Combine the per-size means and independent-step SEs at the training mix."""
    def stats(items):
        return {term: term_statistics([row[term] for row in items]) for term in (*TERMS, "frame_entropy")}

    by_size = {size: stats([row for row in rows if row["native_size"] == size]) for size in SIZE_WEIGHTS}
    overall = stats(rows)
    for term, item in overall.items():
        strata = [(weight, by_size[size][term]) for size, weight in SIZE_WEIGHTS.items()]
        if all(stat["mean"] is not None for _, stat in strata):
            mean = sum(weight * stat["mean"] for weight, stat in strata)
            se = (math.sqrt(sum((weight * stat["standard_error"]) ** 2 for weight, stat in strata))
                  if all(stat["standard_error"] is not None for _, stat in strata) else None)
            item.update(mean=mean, standard_error=se, relative_standard_error=se / mean if mean and se is not None else None)
        else:
            item.update(mean=None, standard_error=None, relative_standard_error=None)
    by_group = {f"{family}/{light}": stats([row for row in rows
                                         if row["family"] == family and row["light"] == light])
                for family in FAMILIES for light in ("day", "night")}
    return dict(overall=overall, by_size=by_size, by_family_and_light=by_group)


def precision_passed(statistics, terms=TERMS):
    for term in terms:
        value = statistics.get("overall", {}).get(term, {}).get("relative_standard_error")
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value < RSE_LIMIT:
            return False
    return True


def field_rms(gradient, mask):
    mask = mask.expand_as(gradient)
    return (torch.where(mask, gradient.square(), 0.).sum() / mask.sum()).sqrt()


def raw_gradient_rms(model, result, sample, pool_offset):
    """Use derivatives in the weight direction to recover the live raw loss terms."""
    image = result["physical"].detach().requires_grad_(True)
    confidence = result["confidence"].detach().requires_grad_(True)
    offset = result["offset"].detach().requires_grad_(True)
    coefficients = [image.new_ones(()) for _ in TERMS]
    weights = LossWeights(**dict(zip(TERMS, coefficients)))
    for coefficient in coefficients:
        coefficient.requires_grad_(True)
    prediction = dict(output=image, confidence=confidence, offset=offset)
    loss, _ = train.training_loss(model, prediction, sample, weights, LossNormalizers(), pool_offset)
    live_terms = dict(zip(TERMS, torch.autograd.grad(loss, coefficients, create_graph=True)))
    fields = {}
    for index, term in enumerate(IMAGE_TERMS):
        retain = model.frame_check_enabled or index + 1 < len(IMAGE_TERMS)
        gradient, = torch.autograd.grad(live_terms[term], image, retain_graph=retain)
        fields[term] = field_rms(gradient, sample["target_valid"])
    fields.update(frame=image.new_zeros(()))
    if model.frame_check_enabled:
        trust_grad, offset_grad = torch.autograd.grad(live_terms["frame"], (confidence, offset))
        margin = train.frame_margin_cells(model)
        region = (slice(None), slice(1, None), slice(None),
                  slice(margin, -margin or None), slice(margin, -margin or None))
        fields["frame_confidence"] = field_rms(trust_grad[region][:, :, :1],
                                               sample["confidence_valid"][region].bool().any(dim=2, keepdim=True))
        if model.offset_enabled:
            fields["frame_offset"] = field_rms(offset_grad[region], sample["offset_valid"][region])
    values = torch.stack(tuple(fields.values())).detach().cpu().tolist()
    return {**dict.fromkeys(("frame_confidence", "frame_offset")),
            **{name: value if math.isfinite(value) else None for name, value in zip(fields, values)}}


def gradient_statistics(rows, normalizers):
    result = {}
    for group, samples in rows.items():
        fields = {}
        for field in (*TERMS, "frame_confidence", "frame_offset"):
            term = "frame" if field.startswith("frame_") else field
            values = [sample["rms"][field] for sample in samples if sample["rms"][field] is not None]
            rms = math.sqrt(sum(value ** 2 for value in values) / len(values)) if values else None
            divisor = getattr(normalizers, term)
            fields[field] = dict(count=len(values), raw=rms, normalized=None if rms is None else rms / divisor,
                                 weighted=None if rms is None else rms * getattr(WEIGHTS, term) / divisor)
        for values in fields.values():
            main = fields["main"]["weighted"]
            values["weighted_ratio_to_rgb_main"] = values["weighted"] / main if main and values["weighted"] is not None else None
            normalized_main = fields["main"]["normalized"]
            absolute = values["normalized"]
            values["normalized_ratio_to_rgb_main"] = absolute / normalized_main if normalized_main and absolute is not None else None
        result[group] = dict(fields=fields, samples=samples)
    return result


def physical_loss(model, prediction, sample, pooling):
    _, parts = train.training_loss(model, prediction, sample, WEIGHTS, LossNormalizers(), pooling)
    equal = (prediction["output"] == prediction["physical"]).all()
    return [parts[term] for term in TERMS] + [frame_entropy_tensor(model, sample), equal]


def pilot_estimates(statistics, active):
    result = {}
    for term in active:
        item = statistics["overall"][term]
        cv = item["coefficient_of_variation"]
        result[term] = dict(coefficient_of_variation=cv, top_one_percent_share=item["top_one_percent_share"],
                            suggested_steps=None if cv is None else max(8, math.ceil(1.5 * (cv / RSE_LIMIT) ** 2)))
    return result


def calibrate(args, device, inputs, output):
    model = pipeline(args).to(device).eval()
    contract = inputs.contract(model)
    active = tuple(term for term in TERMS if getattr(WEIGHTS, term) and (term != "frame" or model.frame_check_enabled))
    gradient_limit = 2 if args.quick or args.pilot else 16
    rows = []
    gradients = {group: [] for group in GRADIENT_GROUPS}
    source_counts = {native: {} for native in SIZE_WEIGHTS}
    provider_counts = {native: {} for native in SIZE_WEIGHTS}
    begin = perf_counter()
    for step, native, sample, labels, items in inputs.batches(0, args.samples):
        pooling = train.pool_offset(args.seed, step + 1)
        label, = labels
        item, = items
        label_keys = ("night", "family", "deep_dark", "highlight")
        with torch.no_grad():
            result = model(sample)
            parts = physical_loss(model, result, sample, pooling)
            scalars = [torch.as_tensor(label.get(key, False), device=device) for key in label_keys]
            night, family, deep_dark, highlight, *losses, equal = torch.stack(scalars + parts).cpu().tolist()
        if not equal:
            raise ValueError("initialized pipeline output differs from its physical image")
        for counts, key in ((source_counts[native], item["source_family"]),
                            (provider_counts[native], item["provider"])):
            counts[key] = counts.get(key, 0) + 1
        rows.append(dict(native_size=native, family=FAMILIES[int(family)], light="night" if night else "day",
                         **dict(zip((*TERMS, "frame_entropy"), losses))))
        categories = [name for name, selected in zip(GRADIENT_GROUPS, (night and deep_dark, not night, highlight))
                      if selected and len(gradients[name]) < gradient_limit]
        if categories:
            measured = raw_gradient_rms(model, result, sample, pooling)
            for name in categories:
                gradients[name].append(dict(step=step, slot=0, address=item["address"], native_size=native,
                                            source_id=item["source_id"], source_origin=sample["source_origin"],
                                            provider=item["provider"], pool_offset=pooling, rms=measured))
        del sample, result, parts, labels, label, scalars
        if (step + 1) % 128 == 0 or step + 1 == args.samples:
            print(f"标定 N={step+1}/{args.samples} 墙钟={perf_counter()-begin:.2f}s", flush=True)
    if len(rows) != args.samples:
        raise ValueError(f"expected {args.samples} calibration steps, measured {len(rows)}")
    statistics = grouped_statistics(rows)
    means = {term: statistics["overall"][term]["mean"] for term in TERMS}
    normalizers = LossNormalizers(**{term: means[term] or 1. for term in TERMS})
    precise = precision_passed(statistics, active)
    reasons = inputs.diagnostic_reasons
    valid = precise and not reasons
    concentration = {name: stats["display"]["top_one_percent_share"] for name, stats in
                     {"overall": statistics["overall"], **statistics["by_family_and_light"]}.items()}
    report = dict(schema=gate.LOSS_SCHEMA, contract=contract, contract_sha256=gate.contract_sha256(contract),
                  valid_for_gate=valid, quick=args.quick, fixture=args.fixture, pilot=args.pilot,
                  diagnostic=bool(reasons), diagnostic_reasons=reasons,
                  seed=args.seed, runtime=runtime(device), elapsed_seconds=perf_counter()-begin,
                  pixel_verification_seconds=inputs.pixel_verification_seconds, model=model.model_config(),
                  optics={size: simulator.optics for size, simulator in inputs.simulators.items()},
                  normalizer_definition=("Fixed scale constants: unweighted, undivided raw-term means under the "
                                         "training distribution at zero residual initialization, batch size one. "
                                         "Larger batches reduce over valid sites and need not equal the mean of "
                                         "per-image losses when valid masks differ. Zero or unavailable means use "
                                         "a unit placeholder and cannot qualify an active term."),
                  sampling=dict(count=len(rows), steps=len(rows), requested_steps=args.samples, batch_size=1,
                                size_weights=SIZE_WEIGHTS, partition="train", source_counts=source_counts,
                                provider_counts=provider_counts, address_space="low-62-bits-v1",
                                addressing="n7.data: zero-based (seed, step, slot)",
                                pooling="n7.train.pool_offset(seed, step + 1)",
                                overall_unit="one training loss reduction per step",
                                tail_and_cv_unit="observed steps, pooled across sizes",
                                relative_standard_error_limit=RSE_LIMIT, precision_passed=precise,
                                active_terms=list(active), inactive_terms=[term for term in TERMS if term not in active],
                                gradient_samples_per_category=gradient_limit,
                                gradient_sampling="first matching samples in training address order"),
                  statistics=statistics, normalizers=normalizers.to_dict(),
                  display_concentration=dict(top_one_percent_share=concentration, majority_threshold=.5,
                       majority_from_top_one_percent={key: None if share is None else share > .5
                                                      for key, share in concentration.items()}))
    if args.pilot:
        estimates = pilot_estimates(statistics, active)
        budgets = [item["suggested_steps"] for item in estimates.values()]
        report["pilot_estimates"] = dict(terms=estimates, suggested_steps=max(budgets) if all(budgets) else None)
        print(f"pilot {json.dumps(report['pilot_estimates'])}", flush=True)
    if all(means[term] is not None for term in TERMS):
        weighted = {term: getattr(WEIGHTS, term) * means[term] / getattr(normalizers, term) for term in TERMS}
        total = sum(weighted.values())
        report["weighted_shares"] = {term: value / total if total else None for term, value in weighted.items()}
    report["gradient_rms"] = gradient_statistics(gradients, normalizers)
    for name, stats in {"overall": statistics["overall"], **statistics["by_family_and_light"]}.items():
        print(f"{name} {json.dumps(json_value(stats), ensure_ascii=False, separators=(',', ':'))}", flush=True)
    print(f"标定 valid_for_gate={valid} normalizers={report['normalizers']}", flush=True)
    write_report(output, "loss.json", report)
    diagnostic_ok = (getattr(args, "allow_diagnostic_exit", False)
                     and all(means[term] is not None and math.isfinite(means[term]) and means[term] > 0 for term in active))
    return 0 if valid or args.pilot or diagnostic_ok else 1


def gradient_energy_radii(gradient, center, fractions=(.5, .95)):
    """Return radial gradient-energy quantiles in native input pixel units."""
    if gradient.ndim < 2 or not fractions or any(not 0 < value <= 1 for value in fractions):
        raise ValueError("expected spatial gradients and fractions in (0, 1]")
    values = gradient.detach().cpu().double()
    energy = values.square().reshape(-1, *values.shape[-2:]).sum(0)
    if not torch.isfinite(energy).all() or not bool(energy.sum() > 0):
        raise ValueError("gradient energy must be finite and nonzero")
    if len(center) != 2 or any(not math.isfinite(value) for value in center):
        raise ValueError("center must be a finite native (row, column) pair")
    rows = torch.arange(energy.shape[0], dtype=torch.float64) - center[0]
    columns = torch.arange(energy.shape[1], dtype=torch.float64) - center[1]
    distance = (rows[:, None].square() + columns.square()).flatten()
    order = distance.argsort()
    cumulative = energy.flatten()[order].cumsum(0)
    targets = cumulative[-1] * torch.tensor(fractions, dtype=torch.float64)
    return tuple(distance[order[torch.searchsorted(cumulative, targets)]].sqrt().tolist())


@torch.enable_grad()
def measure_receptive_field(model, evidence, *, channel=1, component="output"):
    """Measure one center output against the seven input RAW planes.

    The caller supplies weights and may select the learned residual explicitly.
    The output lattice center is j/2 - .25 in coordinates of the RAW window.
    """
    if component not in ("output", "residual", "both"):
        raise ValueError("component must be output, residual or both")
    raw = evidence["raw"].detach().requires_grad_(True)
    if raw.shape[0] != 1:
        raise ValueError("measure one burst per receptive-field call")
    components = ("output", "residual") if component == "both" else (component,)
    prior_outputs = []
    handle = model.prior.register_forward_hook(lambda _module, _inputs, output: prior_outputs.append(output))
    try:
        prediction = model(dict(evidence, raw=raw))
    finally:
        handle.remove()
    row, col = (side // 2 for side in prediction["output"].shape[-2:])
    fields = {"output": prediction["output"], "residual": prior_outputs[0]}
    measured = {}
    for name in components:
        site = fields[name][0, channel, row, col]
        gradient, = torch.autograd.grad(site, raw, retain_graph=len(components) > 1 and name == "output")
        radii = gradient_energy_radii(gradient, (row / 2 - .25, col / 2 - .25))
        measured[name] = dict(r50=radii[0], r95=radii[1], output_site=[channel, row, col],
                              native_shape=list(raw.shape[-2:]), component=name)
    return measured if component == "both" else measured[component]


def day_denoising_fixture(side=512, count=4):
    """Daytime flat sky above SNR-matched textured surface in linear sRGB."""
    yy, xx = torch.meshgrid(torch.arange(side).float(), torch.arange(side).float(), indexing="ij")
    texture = (.55 * torch.sin(.57 * xx + .19 * yy) + .30 * torch.cos(1.19 * yy - .27 * xx)
               + .15 * torch.sin(1.71 * xx + .83 * yy))
    flat = (yy < side * 15 // 64)[None, None]
    level = torch.where(flat[0, 0], .10, .225 + .009 * texture)
    target = level[None, None].expand(count, 3, -1, -1).contiguous()
    return dict(target=target, flat_mask=flat)


@torch.no_grad()
def denoising_check(args, device, normalizers, registration_sha256):
    from measurements.loss_checks import check_denoising, denoising_fixture

    model = pipeline(args).to(device).eval()

    def measure(config, target_batch, flat_mask, *, seed, expect_deep_dark, include_frame_aux=True):
        base = train.make_simulator(config, registration_sha256=registration_sha256)
        source = F.pad(target_batch, (2 * (config.render_margin + config.context),) * 4, mode="replicate")
        mask = F.pad(flat_mask, (2 * config.context,) * 4).to(device)
        simulator = roi_simulator(base, seed)
        sample = simulator.sample(source.to(device), seed=seed, source_linear=True)
        data.check_registration_metadata(sample, registration_sha256)
        valid = sample["target_valid"].bool()
        if not bool((valid & mask).any()) or not bool((valid & ~mask).any()):
            raise ValueError("denoising fixture needs both valid flat and textured sites")
        prediction = model(sample)
        auxiliary = frame_auxiliary(model, sample, prediction) if include_frame_aux else None
        result = check_denoising(prediction["physical"], sample["target"], mask, normalizers=normalizers,
                                 camera_to_linear=sample["camera_to_linear"], alpha=sample["sigma_alpha"],
                                 beta=sample["sigma_beta"], valid=sample["target_valid"], dark=sample["labels"]["night"],
                                 display_exposure=1., weights=WEIGHTS, frame_aux=auxiliary,
                                 support_frames=sample.get("support_frames"), white=sample.get("white", 1.))
        regime_ok = (bool(sample["labels"]["deep_dark"].all()) if expect_deep_dark
                     else not bool(sample["labels"]["night"].any()))
        result["passed"] = result["passed"] and regime_ok
        return dict(samples=len(target_batch), recipe=asdict(simulator.config),
                    source_origin=sample["source_origin"], full_size=sample["full_size"],
                    green_core_median=sample["metadata"]["green_core_median"],
                    frame_aux_included=include_frame_aux, **result)

    night_config = SimulatorConfig(
        scene_family="natural", camera_response=False, exposure_ev=0., night_probability=1.,
        deep_dark_probability=1., hdr_probability=0., occlusion_probability=0.,
        reference_event_probability=0., nonrigid_probability=0., offset_correction=model.offset_enabled)
    fixture = denoising_fixture(seed=args.seed, side=2 * night_config.native_size)
    count = 1 if args.quick else len(fixture["target"])
    night = measure(night_config, fixture["target"][:count], fixture["flat_mask"],
                    seed=args.seed, expect_deep_dark=True, include_frame_aux=True)

    day_config = SimulatorConfig(
        scene_family="natural", camera_response=True, exposure_ev=0., night_probability=0.,
        deep_dark_probability=0., hdr_probability=0., occlusion_probability=0.,
        reference_event_probability=0., nonrigid_probability=0., offset_correction=model.offset_enabled)
    day_fixture = day_denoising_fixture(side=2 * day_config.native_size, count=count)
    # Daytime check measures image-loss flat sensitivity without diluting by invariant frame_aux.
    day = measure(day_config, day_fixture["target"], day_fixture["flat_mask"],
                  seed=args.seed + 1, expect_deep_dark=False, include_frame_aux=False)

    passed = night["passed"] and day["passed"]
    return dict(night, status=verdict(passed), passed=passed, night_passed=night["passed"], day=day)


def chroma_check(args, device, normalizers):
    from measurements.loss_checks import check_chroma, chroma_fixture

    fixture, metadata = chroma_fixture(seed=args.seed)
    moved = {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in fixture.items()}
    result = check_chroma(**moved, normalizers=normalizers, weights=WEIGHTS)
    return dict(status=verdict(result["passed"]), samples=1, fixture=metadata, **result)


def bias_result(records):
    rows = []
    for row in records:
        level, bias, se, z = (row[key] for key in ("level", "bias", "se", "z"))
        valid = all(finite_number(value) for value in (level, bias, se)) and level > 0 and se >= 0
        relative_bias = abs(bias) / level if valid else None
        relative_se = se / level if valid else None
        passed = (valid and relative_bias <= .01
                  and (se == 0 or (finite_number(z) and abs(z) <= 3.5)))
        rows.append(dict(row, passed=passed, bias_over_signal=relative_bias, se_over_signal=relative_se,
                         z_applicable=valid and se > 0))
    expected = {(level, colour) for level in (.0005, .002, .006, .02) for colour in "RGB"}
    covered = {(row["level"], row["colour"]) for row in rows}
    return dict(status=verdict(len(rows) == 12 and covered == expected and all(row["passed"] for row in rows)),
                rows=rows)


@torch.no_grad()
def bias_check(args, device, registration_sha256):
    """Supply batch ROI to the legacy command and collect its burst-level SE."""
    from measurements import simulation_checks

    records = []
    options = SimpleNamespace(device=str(device), seed=args.seed, batch=args.batch, report=True,
                              bursts=8 if args.quick else 64, size=64)
    with patch.multiple(simulation_checks, N7Simulator=checked_simulator(registration_sha256, addressed_roi=True),
                        temporary_json=lambda _, value: records.extend(value)):
        simulation_checks.bias_command(options)
    return dict(samples=dict(per_level=options.bursts, levels=4),
                full_size=SimulatorConfig(native_size=options.size, context=0).sensor_size,
                roi_seed="first sample address in each burst batch", **bias_result(records))


def highlight_result(report):
    rows = []
    for row in report["rows"]:
        burst, reference = row["burst_on"], row["reference_on"]
        valid = all(finite_number(value) and 0 <= value <= 1 for value in (burst, reference))
        active = valid and max(burst, reference) > 0
        rows.append(dict(row, nonzero_activation=active, passed=bool(row["passed"] and active and burst >= reference)))
    passed = (report["passed"] is True and len(rows) == 2 and {row["mode"] for row in rows} == {"all", "partial"}
              and all(row["passed"] for row in rows))
    return dict(report, status=verdict(passed), passed=passed, rows=rows)


def simulation_row(args, device, name, registration_sha256):
    from measurements import simulation_checks

    bursts = (8 if args.quick else 64) if name == "highlights" else (4 if args.quick else 16)
    size = 128 if name == "highlights" else 64
    options = dict(device=str(device), size=size, bursts=bursts, batch=args.batch, seed=args.seed)
    with patch.object(simulation_checks, "N7Simulator", checked_simulator(registration_sha256)):
        report = getattr(simulation_checks, name)(**options)
    if name == "highlights":
        report = highlight_result(report)
    rows = report["rows"]
    passed = report["passed"] is True and bool(rows)
    if name == "labels":
        limits = dict(valid_fraction=.95, mean=.98, p05=.90)
        passed = (passed and len(rows) == 2 and {row.get("regime") for row in rows} == set(REGIMES)
                  and all(finite_number(row.get(key)) and limit <= row[key] <= 1
                          for row in rows for key, limit in limits.items()))
    return dict(report, status=verdict(passed), passed=passed,
                samples=dict(per_case=bursts, cases=len(report["rows"])))


def variance_ratio(weighted_sum, weight, equal):
    if not bool((torch.isfinite(weight) & (weight > 0)).all()):
        return None, "分母无效：展开权重为零或非有限"
    equal_var, fused_var = float(equal.var()), float((weighted_sum / weight).var())
    if not all(math.isfinite(value) and value > 0 for value in (equal_var, fused_var)):
        return None, "分母无效：等权或融合方差为零或非有限"
    return fused_var / equal_var, None


@torch.no_grad()
def confidence_check(args, device, registration_sha256):
    config = SimulatorConfig(native_size=128, context=0, scene_family="flat", flat_level=.004,
                             night_probability=1., motion_mode="zero", registration_provider="ideal",
                             offset_correction=args.offset, prnu_std=0., noise_jitter=(1., 1.))
    simulator = roi_simulator(checked_simulator(registration_sha256)(config), args.seed)
    count = 2 if args.quick else 8
    source = torch.full((count, 3, config.source_side, config.source_side), .2, device=device)
    sample = simulator.sample(source, seed=args.seed, source_linear=True)
    if bool((sample["kinds"] != 0).any()):
        raise ValueError("zero-motion comparison requires uncensored, valid RAW samples")
    equal = sample["raw"].mean(1)
    rows = []
    for label in ("plain", "blind"):
        for seed in range(args.seed, args.seed + (2 if args.quick else 4)):
            torch.manual_seed(seed)
            model = train.make_pipeline("M", label, args.offset).to(device).eval()
            for trust in (.99, .5):
                model.frame_check.head.bias[:-2].fill_(math.log(trust / (1 - trust)))
                prediction = model(sample)
                origin = sample["source_origin"]
                stats = unfold(sample["raw"], sample["kinds"], sample["flow"], sample["cfa"],
                               origin=origin, source_origin=origin,
                               confidence=prediction["confidence"], offset=prediction["offset"], compute_c=False)
                ratios, invalid = [], []
                for index, cfa in enumerate(sample["cfa"].tolist()):
                    by_phase = []
                    for phase, colour in enumerate(cfa):
                        row, col = divmod(phase, 2)
                        selection = (index, colour, slice(2 * row, None, 4), slice(2 * col, None, 4))
                        ratio, reason = variance_ratio(stats["S"][selection], stats["W"][selection],
                                                       equal[index, row::2, col::2])
                        by_phase.append(ratio)
                        if reason:
                            invalid.append(dict(burst=index, phase=phase, reason=reason))
                    ratios.append(by_phase)
                maximum = None if invalid else float(np.max(ratios))
                rows.append(dict(variant=label, model_seed=seed, support_confidence=trust, ratios=ratios,
                                 max_ratio=maximum, invalid=invalid,
                                 status=verdict(maximum is not None and maximum <= 1.1) if trust == .99 else "report_only"))
    return dict(status=verdict(all(row["status"] == "passed" for row in rows if row["support_confidence"] == .99)),
                samples=count, recipe=asdict(simulator.config), full_size=sample["full_size"], rows=rows)


def boundary_fixture_result(task):
    from measurements import loss_checks

    label, level, offset, assessed, one_dimensional, options, normalizers = task
    start = perf_counter()
    make_fixture = loss_checks.boundary_1d_fixture if one_dimensional else loss_checks.boundary_fixture
    fixture = make_fixture(level, **options)
    result = loss_checks.check_boundary(**fixture, amplitudes=(), normalizers=normalizers, weights=WEIGHTS,
                                       dtype=torch.float64, pool_offset=offset)
    starts = [dict(start=name, converged=solution["converged"], objective=solution["objective_value"],
                   gradient_inf=solution["gradient_inf"], gradient_tolerance=solution["gradient_tolerance"],
                   source_ratio=solution["flux"]["max_source_root_ratio"],
                   follower_ratio=solution["flux"]["max_follow_ratio"],
                   positive_fraction=solution["flux"]["positive_fraction"])
              for name, solution in zip(("zero", "negative", "positive"), result["total_starts"])]
    return dict(fixture=label, level=level, pool_offset=offset, assessed=assessed, starts=starts,
                endpoint_delta=result["endpoint_delta"], local_weight_max_error=result["local_weight_max_error"],
                main_verification=result["main_verification"], passed=result["passed"],
                wall_seconds=perf_counter()-start)


def boundary_tasks(args, normalizers):
    from measurements import loss_checks

    rng = random.Random(args.seed)
    aligned = (0, 0)
    yield "neutral_1d", .8, aligned, True, True, {}, normalizers
    if not args.quick:
        yield "neutral_2d", .8, aligned, True, False, {}, normalizers
    cases = ((0, 1, False), (1, 5, False), (2, 9, False), (0, 15, True))
    for channel, phase, masked in cases:
        levels = loss_checks.BOUNDARY_LEVELS if args.quick else (*loss_checks.BOUNDARY_LEVELS, 8.)
        for level in levels:
            options = dict(channel=channel, phase=phase, masked=masked)
            if args.quick:
                options["rows"] = 4
            name = f"{'RGB'[channel]}/phase{phase}/masked={masked}"
            yield name, level, aligned, level in loss_checks.BOUNDARY_LEVELS, args.quick, options, normalizers
            if channel == 1 and level in loss_checks.BOUNDARY_LEVELS:
                offset = (rng.randrange(1, LEVELS[-1]), rng.randrange(1, LEVELS[-1]))
                yield name, level, offset, False, args.quick, options, normalizers


def boundary_worker(threads):
    torch.set_num_threads(threads)
    train.setup_device("cpu")


def boundary_check(args, normalizers):
    import scipy

    tasks = list(boundary_tasks(args, normalizers))
    rows = []
    with patch.dict(os.environ, {key: str(args.threads) for key in
                   ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                    "BLIS_NUM_THREADS")}):
        def collect(measured):
            for row in measured:
                rows.append(row)
                print(json.dumps(json_value(row), ensure_ascii=False, separators=(",", ":")), flush=True)

        if args.jobs == 1:
            collect(map(boundary_fixture_result, tasks))
        else:
            with ProcessPoolExecutor(max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=boundary_worker, initargs=(args.threads,)) as workers:
                collect(workers.map(boundary_fixture_result, tasks))
    return dict(status=verdict(all(row["passed"] for row in rows if row["assessed"])), dtype="float64",
                samples=dict(fixtures=len(rows), assessed=sum(row["assessed"] for row in rows), solves_per_fixture=5),
                jobs=args.jobs, threads_per_job=args.threads, scipy=scipy.__version__,
                random_offsets_passed=all(row["passed"] for row in rows if row["pool_offset"] != (0, 0)), rows=rows)


NATURAL_DISTRIBUTION_METRICS = (
    "g_above", "rb_above", "g_empty", "rb_empty", "spread", "g_q10", "g_q50", "g_q90",
    "high_censored", "low_censored", "invalid", "flat", "textured", "neighbour",
    "confidence_one", "confidence_zero", "confidence_mean")
NOISE_DISTRIBUTION_METRICS = ("variance_ratio", "row_ratio", "column_ratio", "corr_1_h", "corr_1_v",
                              "corr_sqrt2", "corr_2_h", "corr_2_v")
REGIMES = ("night", "day")
NOISE_DISTRIBUTION_KEYS = {(regime, colour, metric)
                           for regime in REGIMES for colour in ("R", "G1", "G2", "B")
                           for metric in NOISE_DISTRIBUTION_METRICS} | {(regime, None, "green_cross") for regime in REGIMES}


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def distribution_key(row):
    return row.get("regime"), row.get("colour"), row.get("name")


def distribution_result(report, *, quick=False):
    ordinary_min = 4 if quick else 128
    minima = {(regime, None, metric): 4 if quick else 32
              for regime in REGIMES for metric in NATURAL_DISTRIBUTION_METRICS}
    minima.update(dict.fromkeys(NOISE_DISTRIBUTION_KEYS, 16 if quick else 128))
    issues, rows, seen, ordinary_counts = [], [], set(), {}
    samples = report["samples"]
    for regime in REGIMES:
        count = samples.get(regime, {}).get("ordinary") if isinstance(samples, dict) else None
        if type(count) is not int or count < ordinary_min:
            issues.append(f"{regime}: need at least {ordinary_min} ordinary bursts, got {count}")
        if type(count) is int:
            ordinary_counts[regime] = count
    for row in report["rows"]:
        key = distribution_key(row)
        minimum = minima.get(key)
        if minimum is not None:
            count, value, interval, se = (row.get(name) for name in ("samples", "simulated", "interval", "standard_error"))
            if key in seen:
                issues.append(f"{key}: duplicate comparison")
            seen.add(key)
            if type(count) is not int or count < minimum:
                issues.append(f"{key}: need at least {minimum} valid bursts, got {count}")
            elif key not in NOISE_DISTRIBUTION_KEYS and key[0] in ordinary_counts and count > ordinary_counts[key[0]]:
                issues.append(f"{key}: valid count exceeds ordinary burst count")
            if not (finite_number(value) and isinstance(interval, (list, tuple)) and len(interval) == 2
                    and all(finite_number(endpoint) for endpoint in interval) and interval[0] <= value <= interval[1]
                    and (se is None or finite_number(se) and se >= 0)
                    and row.get("status") in ("pass", "passed")):
                issues.append(f"{key}: invalid statistic or outside acceptance interval")
        rows.append(dict(row, minimum_valid_samples=minimum))
    missing = sorted(map(str, minima.keys() - seen))
    if missing:
        issues.append("missing comparisons: " + ", ".join(missing))
    return dict(status=verdict(report["passed"] is True and not issues), rows=rows, samples=samples,
                ordinary_min=ordinary_min, validation_errors=issues)


def distribution_noise_rows(simulation_checks, args, device, summary, registration_sha256):
    """Attach the existing separate noise comparison if distribution omits it."""
    from measurements import noise_statistics

    options = SimpleNamespace(device=str(device), seed=args.seed, batch=args.batch,
                              bursts=16 if args.quick else 256)
    calibration = summary["noise"]
    with patch.object(simulation_checks, "N7Simulator", checked_simulator(registration_sha256, addressed_roi=True)):
        failures, measured = simulation_checks.noise_comparison(options, calibration)
    rows = []
    for regime, result in measured.items():
        real = [calibration["scenes"][name] for name in calibration["profiles"][regime]["scenes"]]
        metrics = [(colour, metric) for colour in noise_statistics.COLORS for metric in noise_statistics.METRICS]
        for colour, metric in (*metrics, (None, "green_cross")):
            interval, _ = noise_statistics.acceptance_interval(real, colour, metric, result)
            stats = result["colors"][colour] if colour else result
            bootstrap = result["bootstrap_95"][colour] if colour else result["bootstrap_95"]
            value = stats[metric]
            count = result.get("samples", options.bursts)
            rows.append(dict(regime=regime, name=metric, colour=colour, simulated=value,
                             standard_error=None, bootstrap_95=bootstrap[metric], interval=interval,
                             status=verdict(interval[0] <= value <= interval[1]), samples=count))
    return failures, rows


def distribution_check(args, device, inputs, summary_path, summary_error):
    if summary_error:
        return dict(status="blocked", reason=summary_error)
    from measurements import simulation_checks

    if digest(summary_path) != args.real_summary_sha256:
        raise ValueError("real-summary.json changed before reading")
    summary = simulation_checks.read_real_summary(summary_path)
    if digest(summary_path) != args.real_summary_sha256:
        raise ValueError("real-summary.json changed while reading")
    native = summary["size"]
    if native not in SIZE_WEIGHTS:
        return dict(status="failed", reason="real summary must use a 256 or 512 native-pixel window")

    sha = inputs.registration["sha256"]
    config = replace(inputs.configs[native], source_origin=(0, 0))
    with patch.multiple(simulation_checks, N7Simulator=checked_simulator(sha),
                        distribution_config=lambda size: replace(config, native_size=size)):
        report = simulation_checks.distribution(
            summary, device=str(device), sources=inputs.sources(native, source_side=config.source_side),
            count=32 if args.quick else 512, ordinary_min=4 if args.quick else 128,
            seed=args.seed, batch=args.batch, overrides=None)
    if not NOISE_DISTRIBUTION_KEYS.issubset({distribution_key(row) for row in report["rows"]}):
        if not callable(getattr(simulation_checks, "noise_comparison", None)) or "noise" not in summary:
            report["passed"] = False
        else:
            failures, rows = distribution_noise_rows(simulation_checks, args, device, summary, sha)
            report["rows"] = [row for row in report["rows"] if distribution_key(row) not in NOISE_DISTRIBUTION_KEYS]
            report["rows"].extend(rows)
            report["passed"] = report["passed"] and failures == 0
    return dict(real_summary_sha256=args.real_summary_sha256, native_size=native,
                delivered_coverage=report.get("delivered_coverage"),
                nonrigid_stratified=report.get("nonrigid_stratified"),
                **distribution_result(report, quick=args.quick))


def receptive_check(args, device, inputs):
    step = inputs.schedule.large_every - 1
    _, _, sample, _, items = next(inputs.batches(step, step + 1, schedule=data.DataSchedule(1, 1)))
    rows = []
    for size in ("S", "M", "L"):
        model = pipeline(args, size).to(device).eval().requires_grad_(False)
        with torch.no_grad():
            generator = torch.Generator().manual_seed(RECEPTIVE_HEAD_SEED)
            weights = torch.randn(model.prior.head.weight.shape, generator=generator) * .001
            model.prior.head.weight.copy_(weights)
        measured = measure_receptive_field(model, sample, component="both")
        row = dict(size=size, output=measured["output"], learned_residual=measured["residual"],
                   assessed=size in ("M", "L"), residual_r95_exceeds_64=measured["residual"]["r95"] > 64)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        del model
    return dict(status=verdict(all(row["residual_r95_exceeds_64"] for row in rows if row["assessed"])),
                rows=rows, samples=1,
                source=items[0]["source_id"], address=items[0]["address"], step=step,
                source_origin=sample["source_origin"], full_size=sample["full_size"], provider=items[0]["provider"],
                head_init="zero bias, IID CPU normal weights with SD 0.001", head_seed=RECEPTIVE_HEAD_SEED)


def overfit_verdict(initial, final, entropy, *, active, supervision):
    """Test raw terms, allowing 1e-6 FP32 rounding near zero after BCE subtraction."""
    if not (initial.keys() == final.keys() and "total" in final and finite_number(entropy)
            and all(finite_number(value) for point in (initial, final) for value in point.values())):
        return {}, False
    results = {}
    for name in active:
        floor = entropy if name == "frame_confidence" else 0.
        before, after = initial[name] - floor, final[name] - floor
        assessed = supervision.get(name, 1) > 0
        near_zero = abs(before) <= OVERFIT_ATOL
        ratio = max(after, 0.) / before if before > OVERFIT_ATOL else None
        passed = (assessed and before >= -OVERFIT_ATOL and after >= -OVERFIT_ATOL
                  and (abs(after) <= OVERFIT_ATOL if near_zero else ratio is not None and ratio < OVERFIT_LIMIT))
        results[name] = dict(before=before, after=after, ratio=ratio, passed=passed,
                             criterion=dict(absolute_tolerance=OVERFIT_ATOL) if near_zero else dict(ratio_lt=OVERFIT_LIMIT),
                             supervised_sites=supervision.get(name), reason=None if assessed else "无监督量")
    return results, bool(results) and all(item["passed"] for item in results.values())


def active_overfit_terms(model):
    image_terms = tuple(term for term in IMAGE_TERMS if getattr(WEIGHTS, term))
    if not (WEIGHTS.frame and model.frame_check_enabled):
        return image_terms
    frame_terms = ("frame_confidence", "frame_offset") if model.offset_enabled else ("frame_confidence",)
    return image_terms + frame_terms


def frame_supervision(model, sample, active):
    margin = train.frame_margin_cells(model)
    result = {}
    for name in active:
        if not name.startswith("frame_"):
            continue
        valid = sample[f"{name[6:]}_valid"][:, 1:, :, margin:-margin or None, margin:-margin or None]
        if name == "frame_confidence":
            valid = valid.bool().any(dim=2, keepdim=True)
        result[name] = int(valid.sum())
    return result


class NoDayNightPair(ValueError):
    pass


def fixed_pair(inputs):
    """Try the first eight small steps, then continue through training step 64."""
    schedule = data.DataSchedule(2, 1)
    steps = []
    for step, lane, sample, labels, items in inputs.batches(0, 64, schedule=schedule, lanes=(256,)):
        steps.append(step)
        if {bool(label["night"]) for label in labels} == {False, True}:
            return sample, dict(step=step, native_size=lane, addresses=[item["address"] for item in items],
                                source_ids=[item["source_id"] for item in items],
                                providers=[item["provider"] for item in items], searched_steps=steps,
                                source_origin=sample["source_origin"], full_size=sample["full_size"])
        del sample
    raise NoDayNightPair(f"no day/night pair through training step 64 at fixed native-256 addresses {steps}")


def overfit_check(args, device, inputs, normalizers):
    try:
        sample, address = fixed_pair(inputs)
    except NoDayNightPair as error:
        return dict(status="failed", samples=0, reason=str(error))
    attempts = []
    limit = 4 if args.quick else args.overfit_steps
    model = pipeline(args).to(device).train()
    active = active_overfit_terms(model)
    supervision = frame_supervision(model, sample, active)
    entropy = float(frame_entropy_tensor(model, sample))
    if any(count == 0 for count in supervision.values()):
        return dict(status="failed", samples=2, size=args.size, address=address, frame_entropy=entropy,
                    supervision=supervision, unavailable_terms=[name for name, count in supervision.items() if not count],
                    reason="无监督量", attempts=attempts)
    for lr in (2e-4, 1e-3):
        if attempts:
            model = pipeline(args).to(device).train()
        optimizer = train.make_optimizer(model, lr, 1e-5)
        curve, passed = [], False
        termination = "step_limit"
        synchronize(device)
        start = perf_counter()
        for step in range(limit + 1):
            if step % max(1, limit // 20) == 0 or step == limit:
                with torch.no_grad():
                    _, measured = train.training_loss(model, model(sample), sample, WEIGHTS, normalizers, (0, 0))
                    names = tuple(measured)
                    values = dict(zip(names, torch.stack([measured[name] for name in names]).cpu().tolist()))
                    synchronize(device)
                    point = dict(step=step, wall_seconds=perf_counter()-start, losses=values)
                    point["terms"], passed = overfit_verdict(curve[0]["losses"] if curve else values, values, entropy,
                                                              active=active, supervision=supervision)
                    curve.append(point)
                    print(f"AdamW lr={lr:g} {json.dumps(json_value(point), separators=(',', ':'))}", flush=True)
                if not point["terms"]:
                    termination = "nonfinite_evaluation"
                    break
                if passed:
                    termination = "gate_reached"
                    break
                if step == limit:
                    break
            optimizer.zero_grad(set_to_none=True)
            total, parts = train.training_loss(model, model(sample), sample, WEIGHTS, normalizers,
                                               train.pool_offset(args.seed, step + 1))
            if not bool(torch.isfinite(torch.stack(tuple(parts.values()))).all()):
                termination = "nonfinite_training_loss"
                break
            total.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            if not bool(torch.isfinite(norm)):
                termination = "nonfinite_gradient"
                break
            optimizer.step()
            del total
        synchronize(device)
        attempts.append(dict(learning_rate=lr, step_limit=limit, steps_completed=step, passed=passed, curve=curve,
                             termination=termination, wall_seconds=perf_counter()-start))
        del model, optimizer
        if passed:
            break
    return dict(status=verdict(any(row["passed"] for row in attempts)), size=args.size, samples=2, address=address,
                frame_entropy=entropy, supervision=supervision, active_terms=active, attempts=attempts,
                optimizer=dict(kind="AdamW", weight_decay=1e-5, grad_clip=1.),
                training_pool_offset="seeded per step", assessment_pool_offset=[0, 0])


def verdict(passed):
    return "passed" if passed else "failed"


def validate_rows(rows):
    by_key = {}
    for row in rows:
        key = row.get("key")
        if key not in gate.REQUIRED_ROWS or key in by_key:
            raise ValueError(f"unknown or duplicate row {key!r}")
        if row.get("gate") is not True or row.get("status") not in STATUSES:
            raise ValueError(f"{key}: invalid gate flag or row status")
        by_key[key] = row
    return by_key


def gate_summary(rows, *, qualified_inputs, finished=True):
    by_key = validate_rows(rows)
    missing = [key for key in gate.REQUIRED_ROWS if key not in by_key]
    complete = finished and not missing
    checks_passed = complete and all(row["status"] == "passed" for row in rows)
    return dict(complete=complete, finished=finished, valid_for_gate=complete and qualified_inputs,
                checks_passed=checks_passed, passed=checks_passed and qualified_inputs, missing_rows=missing,
                counts={state: sum(row["status"] == state for row in rows) for state in STATUSES})


def staged_input(path):
    staged = os.environ.get("N7_CHECK_INPUTS")
    if staged and path.name == str(path):
        candidate = Path(staged) / path
        if candidate.is_file():
            return candidate
    return path


def evidence_identity(expected):
    from measurements.frozen import FROZEN_SHA256

    staged = os.environ.get("N7_CHECK_INPUTS")
    path = Path(staged) / "real-summary.json" if staged else None
    error = None
    try:
        actual = digest(path) if path is not None else None
    except FileNotFoundError:
        actual = None
    except OSError as exc:
        actual, error = None, f"cannot read real-summary.json: {exc}"
    if actual is None and error is None:
        error = "N7_CHECK_INPUTS/real-summary.json is missing"
    elif actual is not None and actual != expected:
        error = f"real-summary.json SHA-256 mismatch: expected {expected}, got {actual}"
    paths = {f"measurements/{name}.py": ROOT / "measurements" / f"{name}.py" for name in MEASUREMENT_MODULES}
    paths["route_b/learning/losses.py"] = Path(data.route_data().__file__).parents[1] / "learning/losses.py"
    return dict(measurement_code={name: digest(path) for name, path in paths.items()}, frozen=FROZEN_SHA256,
                real_summary_sha256=actual, expected_real_summary_sha256=expected), path, error


def run(args, device, inputs, output):
    model = pipeline(args)
    loss_contract = inputs.contract(model)
    normalizers, loss_sha, loss_reasons = gate.check_loss_calibration(args.loss_calibration, loss_contract)
    contract = gate.preflight_contract(loss_contract, size=args.size, model=model, weights=WEIGHTS, loss_sha256=loss_sha)
    del model
    evidence, summary_path, summary_error = evidence_identity(args.real_summary_sha256)
    sha = inputs.registration["sha256"]
    budget = dict(seed=args.seed, batch=args.batch, overfit_steps=args.overfit_steps, runtime=runtime(device),
                  pixel_verification_seconds=inputs.pixel_verification_seconds)
    selected = set(args.rows)
    checks = (
        ("denoising", "损失对降噪敏感", "昼夜仅替换有效平坦 RGB 后的总损失相对降幅 / 有效平坦面积份额均 ≥ 1",
         lambda: denoising_check(args, device, normalizers, sha)),
        ("chroma", "损失对色斑敏感", "方差匹配，粗频带 / 白噪声损失增量 > 1", lambda: chroma_check(args, device, normalizers)),
        ("bias", "物理初值无偏", "|偏差|/信号 ≤ 1%，SE > 0 时另需 |z| ≤ 3.5",
         lambda: bias_check(args, device, sha)),
        ("highlights", "高光初值到白位", "两种饱和夹具均有效且七帧完全激活率 ≥ 单帧，且激活率非零",
         lambda: simulation_row(args, device, "highlights", sha)),
        ("confidence", "可信度不丢平均", "初始化 0.99 时普通与盲区版的最坏方差比 ≤ 1.1，分母有效",
         lambda: confidence_check(args, device, sha)),
        ("boundary", "损失在明暗边界安全", "FP64 (0,0) 纯主项与同尺度校验通过，三起点收敛，"
         "压暗 ≤ 1.05，跟随 ≤ 1，正峰 ≤ 2%，终点差 < 1e-6",
         lambda: boundary_check(args, normalizers)),
        ("distribution", "模拟与实拍分布一致", "昼夜各必需指标有限、有效样本量足够且落入扩展验收区间",
         lambda: distribution_check(args, device, inputs, summary_path, summary_error)),
        ("labels", "软标签保真度", "理想配准纯平移昼夜各自有效比例 ≥ 0.95，均值 ≥ 0.98，P05 ≥ 0.90",
         lambda: simulation_row(args, device, "labels", sha)),
        ("receptive", "感受野", "M/L 的先验学习残差 r95 > 64 原生像素",
         lambda: receptive_check(args, device, inputs)),
        ("overfit", "单批过拟合", "活动项各 < 初值的 5%，近零时绝对误差 ≤ 1e-6，"
         "置信度扣除标签熵，启用位移时须有监督量，各项有限",
         lambda: overfit_check(args, device, inputs, normalizers)),
    )
    rows = []
    started = perf_counter()
    reasons = list(inputs.diagnostic_reasons) + loss_reasons + ([summary_error] if summary_error else [])
    qualified = not reasons
    record = dict(schema=gate.PREFLIGHT_SCHEMA, contract=contract, contract_sha256=gate.contract_sha256(contract),
                  evidence=evidence, loss_calibration_sha256=loss_sha, loss_calibration_reasons=loss_reasons,
                  selected_rows=list(args.rows), qualified_inputs=qualified, diagnostic=bool(reasons),
                  diagnostic_reasons=reasons, quick=args.quick, fixture=args.fixture, rows=rows, **budget)
    if reasons:
        print("预检不具放行资格：" + "、".join(reasons), flush=True)
    write_report(output, "preflight.json", dict(record, **gate_summary(rows, qualified_inputs=qualified, finished=False)),
                 announce=False)
    for key, name, criterion, function in checks:
        if key not in selected:
            continue
        dependencies = {}
        if key in ("distribution", "denoising") or (key in ("receptive", "overfit") and inputs.registration["model"]):
            dependencies["registration_model"] = (None if inputs.registration["accepted"]
                                                   else "registration calibration is not an accepted v2")
        if key in ("denoising", "chroma", "boundary", "overfit"):
            dependencies["loss_calibration"] = "; ".join(loss_reasons) or None
        if key == "distribution":
            dependencies["real_summary"] = summary_error
        row = measure_row(key, name, criterion, function, device, dependencies=dependencies)
        rows.append(row)
        print(json.dumps(json_value(row), ensure_ascii=False, separators=(",", ":")), flush=True)
        write_report(output, "preflight.json", dict(record, **gate_summary(rows, qualified_inputs=qualified, finished=False)),
                     announce=False)
    summary = gate_summary(rows, qualified_inputs=qualified)
    labels = dict(passed="通过", failed="不过", error="错误", blocked="受阻")
    print("\n检查 | 结果 | 墙钟（秒）")
    for row in rows:
        print(f"{row['name']} | {labels[row['status']]} | {row['wall_seconds']:.2f}")
    elapsed = perf_counter() - started
    print(f"完整={summary['complete']} 全部通过={summary['passed']} 墙钟={elapsed:.2f}s", flush=True)
    write_report(output, "preflight.json", dict(record, wall_seconds=elapsed, **summary))
    return 0 if qualified and selected == set(validate_rows(rows)) and all(row["status"] == "passed" for row in rows) else 1


def measure_row(key, name, criterion, function, device, *, dependencies):
    print(f"\n{name} | {criterion}", flush=True)
    start = perf_counter()
    measured = dict(samples=None, standard_error=None)
    try:
        measured.update(function())
        if measured.get("status") not in STATUSES:
            raise ValueError("measurement returned no valid status")
        synchronize(device)
        release_cache(device)
    except Exception as error:
        traceback.print_exc()
        measured.update(status="error", reason=f"{type(error).__name__}: {error}")
    unmet = {key: reason for key, reason in dependencies.items() if reason}
    if unmet and measured["status"] != "error":
        measured.update(observed_status=measured["status"], status="blocked")
    measured["passed"] = measured["status"] == "passed"
    return dict(key=key, name=name, criterion=criterion, gate=True, depends_on=list(dependencies),
                blocked_by=unmet, wall_seconds=perf_counter()-start, **measured)


def merge_reports(paths, output):
    shared = ("schema", "contract", "contract_sha256", "loss_calibration_sha256", "evidence")
    identity, by_key, parts, reasons = None, {}, [], []
    for path in paths:
        raw = path.read_bytes()
        report = json.loads(raw)
        if (report["schema"] != gate.PREFLIGHT_SCHEMA or report["finished"] is not True
                or report["complete"] is not False or report["contract_sha256"] != gate.contract_sha256(report["contract"])):
            raise ValueError(f"{path}: expected a finished partial report with a valid contract hash")
        if report["contract"].get("loss_calibration_sha256") != report["loss_calibration_sha256"]:
            raise ValueError(f"{path}: loss byte identity differs from the contract")
        actual = {key: report[key] for key in shared}
        if identity is None:
            identity = actual
        elif any(gate.contract_sha256(identity[key]) != gate.contract_sha256(actual[key]) for key in shared):
            mismatch = [key for key in shared if gate.contract_sha256(identity[key]) != gate.contract_sha256(actual[key])]
            raise ValueError(f"{path}: partial identity differs: {', '.join(mismatch)}")
        rows = validate_rows(report["rows"])
        if not rows or list(rows) != report["selected_rows"] or by_key.keys() & rows.keys():
            raise ValueError(f"{path}: rows do not match the selection or overlap another part")
        by_key.update(rows)
        reasons.extend(report["diagnostic_reasons"])
        if (report["qualified_inputs"] is not True or report["diagnostic"] is not False
                or report["quick"] is not False or report["fixture"] is not False):
            reasons.append(f"{path.name}: partial report is diagnostic or input qualification failed")
        parts.append({**{key: report[key] for key in ("seed", "batch", "overfit_steps", "selected_rows",
                       "runtime", "pixel_verification_seconds", "wall_seconds", "quick", "fixture")},
                      "sha256": hashlib.sha256(raw).hexdigest()})
    if missing := set(gate.REQUIRED_ROWS) - by_key.keys():
        raise ValueError("missing required rows: " + ", ".join(sorted(missing)))
    rows = [by_key[key] for key in gate.REQUIRED_ROWS]
    reasons = list(dict.fromkeys(reasons))
    summary = gate_summary(rows, qualified_inputs=not reasons)
    write_report(output, "preflight.json", dict(identity, rows=rows, parts=parts,
                 qualified_inputs=not reasons, diagnostic=bool(reasons), diagnostic_reasons=reasons,
                 quick=any(part["quick"] for part in parts), fixture=any(part["fixture"] for part in parts), **summary))
    return 0 if summary["passed"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    merge = commands.add_parser("merge", allow_abbrev=False)
    merge.add_argument("reports", nargs="+", type=Path)
    merge.add_argument("--output", type=Path)
    for name in ("calibrate-loss", "run"):
        command = commands.add_parser(name, allow_abbrev=False)
        command.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
        command.add_argument("--data", type=Path)
        command.add_argument("--mixed-manifest", type=Path)
        command.add_argument("--output", type=Path)
        command.add_argument("--fixture", action="store_true", help="explicit in-memory sources; never gate-valid")
        command.add_argument("--quick", action="store_true", help="reduced sample and step counts; never gate-valid")
        command.add_argument("--seed", type=int, default=71053)
        command.add_argument("--batch", type=int, default=2)
        command.add_argument("--workers", type=int, default=0)
        command.add_argument("--recipe", choices=("default", "stress"), default="default")
        command.add_argument("--context", type=int, default=16)
        command.add_argument("--render-margin", type=int, default=16)
        command.add_argument("--size", choices=("S", "M", "L"), default="M",
                             help="pipeline size for calibration, denoising and overfit")
        command.add_argument("--frame-check", choices=("plain", "blind", "off"), default="plain")
        command.add_argument("--offset", action=argparse.BooleanOptionalAction, default=True)
        command.add_argument("--registration-mix", default="model:1.0")
        command.add_argument("--allow-ideal-registration", action="store_true")
        command.add_argument("--registered-set", type=Path)
        command.add_argument("--registered-fraction", type=float, default=0.)
        train.add_registration_gate_arguments(command)
        if name == "run":
            command.add_argument("--loss-calibration", type=Path, required=True)
            command.add_argument("--real-summary-sha256", required=True)
            command.add_argument("--overfit-steps", type=int, default=1500)
            command.add_argument("--rows", help="comma-separated keys: " + ",".join(gate.REQUIRED_ROWS))
            command.add_argument("--jobs", type=int, default=1, help="parallel CPU workers for --rows boundary")
            command.add_argument("--threads", type=int, help="CPU threads per worker, default from job environment")
            command.add_argument("--contract-device", choices=("cuda",),
                                 help="target training runtime for --device cpu --rows boundary (same HIP wheel)")
        else:
            command.add_argument("--samples", type=int, required=True, help="exact number of batch-one training steps")
            command.add_argument("--pilot", action="store_true", help="estimate the fixed budget; never gate-valid")
            command.add_argument("--allow-diagnostic-exit", action="store_true",
                                 help="exit 0 after writing finite positive normalizers even when diagnostic or RSE >= 2%")
    args = parser.parse_args(argv)
    env_output = os.environ.get("N7_CHECK_OUTPUT")
    output = Path(env_output) if env_output else args.output
    if output is None:
        parser.error("set N7_CHECK_OUTPUT or pass --output")
    if args.command == "merge":
        if len(args.reports) < 2:
            parser.error("merge requires at least two partial reports")
        with new_output(output):
            return merge_reports([staged_input(path) for path in args.reports], output)
    args.batch_256 = args.batch_512 = 1
    if args.batch < 1 or args.workers < 0 or not 0 <= args.seed < 2**63 - 10**6:
        parser.error("expected positive batches, nonnegative workers and a 63-bit seed with room for sample IDs")
    if not args.fixture and (args.data is None or args.mixed_manifest is None):
        parser.error("formal preflight requires --data and --mixed-manifest")
    try:
        args.registration_mix_parsed = data.parse_registration_mix(args.registration_mix)
    except ValueError as error:
        parser.error(str(error))
    if "ideal" in dict(args.registration_mix_parsed) and not args.allow_ideal_registration:
        parser.error("ideal registration requires --allow-ideal-registration")
    if not 0 <= args.registered_fraction <= 1:
        parser.error("--registered-fraction must be in [0,1]")
    if data.uses_registered(args) and (args.fixture or args.registered_set is None):
        parser.error("external registration requires --registered-set and real data")
    if args.registered_fraction and not data.uses_registered(args):
        parser.error("--registered-fraction requires external in --registration-mix")
    env_threads = os.environ.get("OMP_NUM_THREADS") or os.environ.get("SLURM_CPUS_PER_TASK")
    threads = int(env_threads) if env_threads else torch.get_num_threads()
    if args.command == "run":
        keys = args.rows.split(",") if args.rows is not None else gate.REQUIRED_ROWS
        if len(set(keys)) != len(keys) or not set(keys) <= set(gate.REQUIRED_ROWS):
            parser.error("--rows requires distinct keys from: " + ",".join(gate.REQUIRED_ROWS))
        args.rows = tuple(key for key in gate.REQUIRED_ROWS if key in keys)
        boundary_cpu = args.rows == ("boundary",) and args.device == "cpu"
        args.threads = threads if args.threads is None else args.threads
        threads = args.threads
        if min(args.overfit_steps, args.jobs, threads) < 1:
            parser.error("overfit steps, jobs and threads must be positive")
        if (args.jobs != 1 or args.contract_device) and not boundary_cpu:
            parser.error("--jobs > 1 and --contract-device require --device cpu --rows boundary")
        allocated = os.environ.get("SLURM_CPUS_PER_TASK")
        if allocated and args.jobs * threads > int(allocated):
            parser.error("--jobs × --threads exceeds SLURM_CPUS_PER_TASK")
        if not train.valid_sha256(args.real_summary_sha256):
            parser.error("--real-summary-sha256 requires a 64-digit SHA-256")
        args.real_summary_sha256 = args.real_summary_sha256.lower()
        path = staged_input(args.loss_calibration)
        if not path.is_absolute() and not path.is_file():
            snapshot_path = ROOT / path
            if snapshot_path.is_file():
                path = snapshot_path
        args.loss_calibration = path
    else:
        args.contract_device = None
        if args.samples < 1:
            parser.error("--samples must be positive")
    with new_output(output):
        torch.set_num_threads(threads)
        device = train.setup_device(args.device)
        inputs = TrainingInputs(args, device)
        if inputs.diagnostic_reasons:
            print("仅作诊断，结果不具放行资格：" + "、".join(inputs.diagnostic_reasons), flush=True)
        print(json.dumps(json_value(dict(command=args.command, seed=args.seed, arguments=vars(args),
                                         runtime=runtime(device))), ensure_ascii=False), flush=True)
        function = calibrate if args.command == "calibrate-loss" else run
        return function(args, device, inputs, output)


if __name__ == "__main__":
    raise SystemExit(main())
