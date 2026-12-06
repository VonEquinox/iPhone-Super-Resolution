"""Profile the real N7 training update on one preloaded, addressed batch."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict
from functools import wraps
import json
from pathlib import Path
import re
from statistics import median
import time
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile, record_function, supported_activities

from n7 import data, losses, pipeline, train


PROFILE_PHASES = ("simulation", "forward_loss", "backward")
UPDATE_PHASES = (*PROFILE_PHASES, "clipping", "optimizer", "optimizer_checks", "ema", "ema_checks")
SCOPE_PREFIX = "n7.step_profile/"
STACK_LOCATION = re.compile(r"^(.*\.py)(?:\((\d+)\):|:(\d+)(?::|$))")


def _distribution(values):
    return dict(median=median(values), min=min(values), max=max(values), samples=values)


def _operator_table(events, *, device_profile, sources):
    rows = {}
    device_events = 0
    for event in events:
        if event.device_type != torch.autograd.DeviceType.CPU:
            device_events += 1
            continue
        if event.is_async or not event.name.startswith("aten::"):
            continue
        row = rows.setdefault(event.name, dict(name=event.name, calls=0, device_us=0., cpu_us=0.,
                                               stacks=Counter(), scopes=Counter()))
        row["calls"] += event.count
        cpu_time = event.self_cpu_time_total
        device_time = event.self_device_time_total if device_profile else 0.
        row["cpu_us"] += cpu_time
        row["device_us"] += device_time
        weight = (device_time if device_profile else cpu_time) or 1e-12
        parent = event
        while parent is not None and (not parent.name.startswith(SCOPE_PREFIX)):
            parent = parent.cpu_parent
        if parent is not None:
            scope = parent.name.removeprefix(SCOPE_PREFIX)
            row["scopes"][scope] += weight
        locations = [(match[1], int(match[2] or match[3])) for frame in (event.stack or ())
                     if (match := STACK_LOCATION.match(frame))]
        if locations:
            top = next((item for item in locations if item[0].startswith(("n7/", "reference/"))
                        or "/n7/" in item[0] or "/reference/" in item[0]), locations[0])
            row["stacks"][top] += weight

    device_us = sum(row["device_us"] for row in rows.values())
    cpu_us = sum(row["cpu_us"] for row in rows.values())
    rank = "device_us" if device_profile else "cpu_us"
    denominator = device_us if device_profile else cpu_us
    top_operators = []
    for row in sorted(rows.values(), key=lambda item: (-item[rank], -item["calls"], item["name"]))[:40]:
        stack = row.pop("stacks").most_common(1)
        scope = row.pop("scopes").most_common(1)
        row["stack_top"] = dict(zip(("file", "line"), stack[0][0])) if stack else None
        row["scope"] = dict(name=scope[0][0], **sources[scope[0][0]]) if scope else None
        row["share"] = row[rank] / denominator if denominator else None
        if not device_profile:
            row["device_us"] = None
        top_operators.append(row)
    return dict(operator_calls=sum(row["calls"] for row in rows.values()), unique_operators=len(rows),
                operators_with_self_device_time=sum(bool(row["device_us"]) for row in rows.values()),
                self_device_us=device_us if device_profile else None, self_cpu_us=cpu_us,
                device_events=device_events, ranking=rank, top_operators=top_operators,
                status=("ok" if device_us else "no_attributed_device_time") if device_profile else "cpu_only")


def _observe_step(update, model, optimizer, device, *, trace=False):
    phase_names, phases, sections, tables, sources = [], {}, {}, {}, {}
    device_profile = device.type == "cuda" and ProfilerActivity.CUDA in supported_activities() if trace else False
    activities = (ProfilerActivity.CPU, ProfilerActivity.CUDA) if device_profile else (ProfilerActivity.CPU,)
    experimental = getattr(torch.profiler, "_ExperimentalConfig", None)
    stack_options = dict(experimental_config=experimental(verbose=True)) if trace and experimental else {}
    pool_terms = iter(("loss.main", "loss.chroma"))

    @contextmanager
    def measure_phase(name):
        train.synchronize(device)
        if trace:
            if name in PROFILE_PHASES:
                with profile(activities=activities, with_stack=True, **stack_options) as recording:
                    yield
                    train.synchronize(device)
                tables[name] = _operator_table(recording.events(), device_profile=device_profile, sources=sources)
                if device.type == "cuda" and not device_profile:
                    tables[name]["status"] = "device_activity_unavailable"
            else:
                yield
        else:
            train.reset_peak(device)
            start_memory = train.memory(device)["allocated"]
            start = time.perf_counter()
            yield
            train.synchronize(device)
            seconds = time.perf_counter() - start
            mem = train.memory(device)
            peak = mem["peak_allocated"]
            phases[name] = dict(seconds=seconds, starting_allocated_bytes=start_memory,
                                peak_allocated_bytes=peak, peak_reserved_bytes=mem["peak_reserved"],
                                peak_above_start_bytes=peak - start_memory if peak is not None else None)

    @contextmanager
    def detail(name, function):
        if trace:
            sources[name] = dict(file=function.__code__.co_filename, line=function.__code__.co_firstlineno)
            with record_function(SCOPE_PREFIX + name):
                yield
        else:
            train.synchronize(device)
            start = time.perf_counter()
            yield
            train.synchronize(device)
            count, elapsed = sections.get(name, (0, 0.))
            sections[name] = (count + 1, elapsed + time.perf_counter() - start)

    with ExitStack() as hooks, ExitStack() as active:
        def switch(name):
            active.close()
            phase_names.append(name)
            active.enter_context(measure_phase(name))

        def wrap(owner, attribute, *, before=None, after=None, section=None):
            function = getattr(owner, attribute)

            @wraps(function)
            def measured(*args, **kwargs):
                if before is not None:
                    before()
                name = section() if callable(section) else section
                with detail(name, function) if name else nullcontext():
                    result = function(*args, **kwargs)
                if after is not None:
                    after()
                return result

            hooks.enter_context(patch.object(owner, attribute, measured))

        def before_finite():
            if phase_names[-1] == "ema":
                switch("ema_checks")

        def after_finite():
            if phase_names[-1] == "optimizer_checks":
                switch("ema")

        wrap(train, "assemble_batch", before=lambda: switch("simulation"), after=lambda: switch("forward_loss"),
             section="assemble_batch")
        wrap(torch.Tensor, "backward", before=lambda: switch("backward"), after=lambda: switch("clipping"))
        wrap(optimizer, "step", before=lambda: switch("optimizer"), after=lambda: switch("optimizer_checks"))
        wrap(train, "_finite", before=before_finite, after=after_finite, section="finite_check")
        for owner, attribute, section in (
            (pipeline, "frame_inputs", "frame_check.inputs"),
            (model.frame_check, "forward", "frame_check.network"),
            (pipeline, "unfold", "unfold"),
            (pipeline, "fill", "fill"),
            (pipeline, "normalize", "normalize"),
            (model.prior, "forward", "prior"),
            (train, "training_loss", "loss.total"),
            (train, "frame_auxiliary", "loss.frame"),
            (losses, "_display_loss", "loss.display"),
            (losses, "_pixel_snr_loss", "loss.pixel_snr"),
            (losses, "chroma_gradient_loss", "loss.chroma_gradient"),
            (losses, "luma_gradient_loss", "loss.luma_gradient"),
            (losses, "envelope_loss", "loss.envelope"),
            (losses, "multiscale_loss", lambda: next(pool_terms)),
        ):
            wrap(owner, attribute, section=section)
        update()

    if tuple(phase_names) != UPDATE_PHASES:
        raise RuntimeError(f"Training step phase order changed: {phase_names}")
    required_losses = {f"loss.{name}" for name in vars(losses.LossWeights())}
    if missing := required_losses.difference(sources if trace else sections):
        raise RuntimeError(f"Training loss profiling boundaries changed: missing {sorted(missing)}")
    return phases, sections, tables


def _measure(model, optimizer, ema, samples, simulator, device, *, repeats, seed, step, amp=False):
    def forward(*args, **kwargs):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            return original_forward(*args, **kwargs)

    def update(timed=False):
        return train.train_step(model, optimizer, ema, samples, simulator, device=device,
                                weights=losses.LossWeights(), normalizers=losses.LossNormalizers(),
                                pooling=train.pool_offset(seed, step + 1), lr=2e-4, grad_clip=1., decay=.999,
                                timed=timed, registration_sha256=simulator.registration_calibration_sha256)

    original_forward = model.forward
    with patch.object(model, "forward", forward) if amp else nullcontext():
        update()
        baseline = []
        for _ in range(repeats):
            _, _, times = update(timed=True)
            baseline.append(dict(times, forward_plus_backward=times["forward"] + times["backward"],
                                 total=sum(times.values())))
        observations = [_observe_step(update, model, optimizer, device) for _ in range(repeats)]
        _, _, tables = _observe_step(update, model, optimizer, device, trace=True)

    phases = {}
    for name in UPDATE_PHASES:
        readings = [phase[name] for phase, _, _ in observations]
        phases[name] = dict(seconds=_distribution([row["seconds"] for row in readings]))
        for key in readings[0].keys() - {"seconds"}:
            phases[name][key] = max((row[key] for row in readings if row[key] is not None), default=None)
    details = {}
    for name in observations[0][1]:
        counts, seconds = zip(*(sections[name] for _, sections, _ in observations), strict=True)
        details[name] = dict(calls_per_step=list(counts), seconds=_distribution(list(seconds)))
    if "frame_check.network" in details:
        frame_names = ("frame_check.inputs", "frame_check.network")
        details["frame_check"] = dict(seconds=_distribution([
            sum(sections[name][1] for name in frame_names) for _, sections, _ in observations]))
    return dict(baseline={name: _distribution([row[name] for row in baseline]) for name in baseline[0]},
                phases=phases, sections=details, operators=tables)


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--size", choices=("M",), default="M")
    parser.add_argument("--native-size", type=int, choices=(256, 512), required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--registration-parameters", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--mixed-manifest", type=Path, required=True)
    parser.add_argument("--amp", action="store_true", help="measure FP16 autocast in model forward, without loss scaling")
    parser.add_argument("--deterministic", action="store_true", help="use the trainer's strict backend settings")
    parser.add_argument("--output", type=Path, help="JSON destination (default: stdout)")
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        parser.error("--device must be cpu or cuda[:index], including HIP")
    if args.amp and device.type != "cuda":
        parser.error("--amp requires a CUDA/HIP device")
    if min(args.batch, args.repeats) < 1:
        parser.error("--batch and --repeats must be positive")
    return args


def main(argv=None):
    args = _parse_args(argv)
    device = train.setup_device(args.device)
    if not args.deterministic:
        torch.use_deterministic_algorithms(False)
        if device.type == "cuda":
            torch.backends.cudnn.deterministic = False
    seed = 840521
    torch.manual_seed(seed)
    schedule = data.DataSchedule(args.batch, args.batch)
    step = 0 if args.native_size == 256 else schedule.large_every - 1
    args.seed, args.workers = seed, 0
    args.registration_mix_parsed, args.registered_fraction = (("model", 1.),), 0.
    args.context, args.render_margin = 16, 16
    args.native_256, args.native_512 = 256, 512
    args.recipe, args.registration_provider, args.frame_check, args.offset = "default", "model", "plain", True
    config = train._simulator_configs(args)[args.native_size]
    simulator = train.N7Simulator(config, registration_calibration=args.registration_parameters)
    simulator = data.step_simulator(simulator, seed, step)
    starts = time.perf_counter()
    loaders = data.make_loaders(args, {args.native_size: config}, step, step + 1,
                                pin_memory=device.type == "cuda", schedule=schedule)
    samples = next(loaders[args.native_size])
    data_seconds = time.perf_counter() - starts
    with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
        model = train.make_pipeline(args.size, args.frame_check, args.offset).to(device).train()
        optimizer = train.make_optimizer(model, 2e-4, 1e-5)
        ema = train.initial_ema(model)
        measured = _measure(model, optimizer, ema, samples, simulator, device, repeats=args.repeats,
                            seed=seed, step=step, amp=args.amp)
        runtime = train._runtime_identity(device)
    report = dict(schema="n7-step-profile-v1", diagnostic=True, runtime=runtime, size=args.size,
                  native_size=args.native_size, observed_size=config.observed_size, batch=args.batch,
                  registration=dict(file=str(args.registration_parameters), **simulator.registration_identity()),
                  amp=dict(enabled=args.amp, dtype="float16" if args.amp else None, loss_scaling=False),
                  data=dict(root=str(args.data), manifest=str(args.mixed_manifest),
                            manifest_sha256=data.file_sha256(args.mixed_manifest), load_seconds=data_seconds,
                            step=step + 1, seed=seed, pool_offset=train.pool_offset(seed, step + 1),
                            samples=[{key: sample[key] for key in ("address", "source_family", "source_id")}
                                     for sample in samples]),
                  model=model.model_config(), simulator=asdict(simulator.config),
                  loss_weights=asdict(losses.LossWeights()), loss_normalizers=asdict(losses.LossNormalizers()),
                  measurement=dict(baseline="train_step(timed=True), without phase or operator hooks",
                                   phases="synchronized wall seconds; peak bytes from untraced steps",
                                   sections="synchronized inclusive wall seconds; nested sections overlap",
                                   operators="ATen host calls with exclusive attributed device time; share of all ATen self time",
                                   device_events="raw profiler device events, including copies"),
                  repeats=args.repeats, warmup_steps=1, traced_steps=1, **measured)
    if args.output is None:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        train.write_json(args.output, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
