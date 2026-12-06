"""Registration v2: generate, run the Metal frontend, then extract portable records.

Use the three stages for production. The integrated measure command is a small
local smoke check.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import replace
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from time import perf_counter
import warnings
from zipfile import BadZipFile

import numpy as np
import torch

from n7.registered import GENERATED_VALID_SEEDS, load_generated_sources
from n7.registration import (
    ACCEPTANCE_CRITERIA, CONFIDENCE_BINS, ERROR_CUTS, MISMATCH_CUT, PERIOD_CANDIDATES, PERIODIC_SCORE, SAMPLER_VERSION, SCHEMA,
    SHIFT_CUTS, SPATIAL_SIDES,
    TEXTURE_CUTS, confidence_class, confidence_physical_support, edge_blocks, features_from_primitives,
    frame_class, load_calibration, motion_basis, raw_primitives, region_class, sample_registration,
    validate_accepted_calibration, validate_calibration, visible_registration,
)

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = ROOT / "n7/calibration"
RECORD_SCHEMA = "n7-registration-record-v3"
PLAN_SCHEMA = "n7-registration-plan-v1"
CRITERIA = ACCEPTANCE_CRITERIA
TRUSTED_DIV2K = ROOT.parent / "GlassCam-SR-Context/tools/route_b/data/div2k-sources.json"
INSET = 64
BASE_BYTES = 12_000_000
CROP_BYTES = 20_000_000
LARGE_CROP_BYTES = 72_000_000
NATIVE_SCRATCH_BYTES = 128_000_000
PACKAGE_SCHEMA = "n7-registration-exchange-v1"
FRONTEND_POLICY = "frontend-policy.json"
GENERATED_SOURCES = "generated-sources.json"
PROBE_SIZE = 768
PROBE_MEDIAN_LIMIT = 1.
PROBE_FLOW_P95 = .1
PROBE_CONFIDENCE_DELTA = .05
PROBE_CONFIDENCE_FRACTION = .05
FRONTEND_KEYS = ("raw", "kinds", "noise_alpha", "noise_beta", "cfa")
FAMILIES = ("natural", "analytic", "flat")
MOTIONS = ("empirical", "spread", "tiny", "one_direction", "near_integer", "jump7",
           "rotation", "nonrigid_weak", "nonrigid_strong")
LIGHTS = ("night", "day")
REGISTRATION_KEYS = ("flat", "textured", "neighbour", "confidence_one", "confidence_zero", "confidence_mean")
INTERVALS = {"fit": (10_000_000, 20_000_000), "compare": (20_000_000, 30_000_000),
             "valid": GENERATED_VALID_SEEDS}
SUPPLEMENT_START, MAX_CASES = 21_000_000, 1100
FORMAL_CASES = 928
CORE, LARGE_CORE, CONTEXT_PIXELS = 256, 512, 16
SIZE = 1024
MIN_BURSTS = 8
REFERENCE_INSET = 64
EDGE_RISKS = {"small": ("tiny", "one_direction", "near_integer"),
              "wide_rigid": ("empirical", "spread", "jump7", "rotation"),
              "nonrigid": ("nonrigid_weak", "nonrigid_strong")}
FAILURE = 2.
STATES = 3
CONFIDENCE_CLASSES = 4 * (len(TEXTURE_CUTS)+1) * (len(ERROR_CUTS)+1)
CROP_FIELDS = ("raw", "kinds", "target", "target_valid", "flow_true", "flow_true_cells", "clean_raw",
               "reference_optical", "noise_alpha", "noise_beta", "noise_actual", "cfa",
               "camera_to_linear", "sigma_alpha", "sigma_beta", "sigma_prnu_std", "white",
               "display_gain", "occlusion_alpha", "reference_mask", "reference_presence",
               "highlight_mask", "motion", "labels", "source_origin", "full_size", "metadata")
REGISTERED_FIELDS = ("raw", "kinds", "flow", "reliability", "noise_alpha", "noise_beta", "cfa",
                     "target", "target_valid", "camera_to_linear", "sigma_alpha", "sigma_beta", "white",
                     "confidence_target", "confidence_valid", "offset_target", "offset_target_limited",
                     "offset_valid", "source_origin", "full_size", "labels", "highlight_mask",
                     "reference_mask", "occlusion_alpha", "display_gain", "sigma_prnu_std", "metadata",
                     "registration_metadata")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_digest(value):
    return (isinstance(value, str) and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def json_numeric_scalar(value):
    """Convert NumPy numeric and boolean scalars to their JSON value types."""
    if isinstance(value, np.generic):
        kind = value.dtype.kind
        if kind in "iu":
            return int(value)
        if kind == "f":
            return float(value)
        if kind == "b":
            return bool(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False,
                       default=json_numeric_scalar)+"\n").encode("utf-8")


def write_json(path, value):
    write_json_bytes(path, json_bytes(value))


def write_json_bytes(path, contents):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("wb") as stream:
        stream.write(contents)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    sync_directory(path.parent)


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def exclusive_work(directory):
    import fcntl

    directory.mkdir(parents=True, exist_ok=True)
    with (directory/".writer.lock").open("a") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"A writer is already active in {directory}") from error
        yield


def run_frontend(arrays, directory, build, *, timing=None):
    """Execute the existing frozen native export contract."""
    begin = perf_counter()
    source = directory / "source"
    source.mkdir(parents=True)
    payloads = {}
    for key, filename in (("raw", "raw.f32"), ("kinds", "kinds.u8")):
        arrays[key].tofile(source / filename)
        payloads[key] = dict(path=filename, bytes=arrays[key].nbytes)
    _, height, width = arrays["raw"].shape
    header = dict(width=width, height=height, frames=7, cfa=arrays["cfa"].tolist(),
                  noise_alpha=arrays["noise_alpha"].tolist(), noise_beta=arrays["noise_beta"].tolist(),
                  exposure_ratios=[1.] * 7, payloads=payloads)
    write_json(source / "source.json", header)
    native = directory / "native"
    runner = ROOT.parent / "GlassCam-SR-Context/tools/route_b/native/run.py"
    command = [sys.executable, "-B", str(runner), "--build", str(build.resolve()), "export",
               "--input", str(source / "source.json"), "--output", str(native)]
    wrote = perf_counter()
    result = subprocess.run(command, text=True, capture_output=True,
                            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    registered = perf_counter()
    if result.returncode:
        raise RuntimeError(f"Native export failed: {result.stdout}\n{result.stderr}")
    meta = json.loads((native / "metadata.json").read_text())
    shapes = dict(raw=(7, height, width), kinds=(7, height, width),
                  flow=(7, height//16, width//16, 2), reliability=(7, height//2, width//2))
    exported = {key: np.fromfile(native / meta["arrays"][key]["path"],
                                 "u1" if key == "kinds" else "<f4").reshape(shape)
                for key, shape in shapes.items()}
    for key in FRONTEND_KEYS:
        native_value = exported[key] if key in exported else np.asarray(meta[key], dtype=arrays[key].dtype)
        if not np.array_equal(native_value, arrays[key]):
            raise ValueError(f"{key} changed across the native boundary")
    if np.any(exported["flow"][0]) or not np.all(exported["reliability"][0] == 1):
        raise ValueError("Native reference is not the identity")
    if not all(np.isfinite(exported[key]).all() for key in ("flow", "reliability")):
        raise ValueError("Nonfinite native registration")
    if np.any((exported["reliability"] < 0) | (exported["reliability"] > 1)):
        raise ValueError("Native reliability outside [0,1]")
    if timing is not None:
        timing.update(export_seconds=wrote-begin, frontend_seconds=registered-wrote,
                      readback_seconds=perf_counter()-registered,
                      metal_seconds=meta["timing_seconds"]["registration"])
    return exported, meta, result.stdout.strip()


def correlation(left, right):
    if len(left) < 2:
        return None
    left, right = left-left.mean(0), right-right.mean(0)
    denominator = np.sqrt((left*left).sum()*(right*right).sum())
    return float((left*right).sum()/denominator) if denominator > 0 else None


def registration_evidence():
    threads = torch.get_num_threads()
    try:
        from measurements import burst_evidence
    finally:
        if torch.get_num_threads() != threads:
            torch.set_num_threads(threads)
    return burst_evidence


def benchmark_texture(raw, alpha, beta, shape):
    reference = registration_evidence().blur(torch.from_numpy(np.array(raw[0, 0::2, 1::2])).float(), 1.)
    sigma = torch.sqrt(alpha*reference.clamp_min(0)+beta)
    return (reference/sigma.mean()).reshape(shape[0], 8, shape[1], 8).permute(0, 2, 1, 3).reshape(*shape, 64).std(-1).numpy()


def benchmark_metrics(flow, trust, texture, one):
    """Reuse the polynomial, weighting and residual statistics from real bursts."""
    evidence = registration_evidence()
    shape = flow.shape[1:3]
    design = evidence.polynomial(shape[0]*16, shape[1]*16, shape)
    rows = []
    for frame in range(1, len(flow)):
        good = trust[frame] > .9
        row = dict(frame=frame, available=bool(good.sum() >= 4), good_blocks=int(good.sum()))
        if row["available"]:
            _, residual = evidence.robust_fit(design, flow[frame].reshape(-1, 2).astype(np.float64),
                                               trust[frame].reshape(-1).astype(np.float64))
            residual = residual.reshape(*shape, 2)
            size = np.linalg.norm(residual, axis=-1)
            low, high = np.quantile(texture[good], [.25, .75])
            flat, textured = good & (texture <= low), good & (texture > high)
            clipped = np.clip(residual, -3, 3)
            pairs = good[:, :-1] & good[:, 1:]
            row.update(flat=float(np.median(size[flat])) if flat.any() else None,
                       textured=float(np.median(size[textured])) if textured.any() else None,
                       neighbour=correlation(clipped[:, :-1][pairs], clipped[:, 1:][pairs]),
                       good_fraction=float(good.mean()))
        rows.append(row)
    summary = {key: average(rows, key) for key in ("flat", "textured", "neighbour", "good_fraction")}
    return dict(summary, confidence_one=float(one[1:].mean()), frames=rows,
                available_frames=sum(row["available"] for row in rows))


def average(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return float(np.mean(values)) if values else None


def real_command(args):
    from measurements.simulation_checks import REGIMES, burst_tools, distribution_interval, registration_values

    scenes, identities = {}, {}
    evidence = burst_tools()
    for name in evidence.SCENES:
        meta, raw, _, flow, reliability = evidence.load(args.evidence, name)
        row, _, _ = registration_values(raw, flow, reliability, meta["noise_alpha"], meta["noise_beta"], meta["cfa"])
        scenes[name] = {key: row[key] for key in REGISTRATION_KEYS}
        identities[name] = {key: sha(args.evidence / name / key) for key in ("metadata.json", "flow.f32", "reliability.f32")}
        print(name, json.dumps(scenes[name], sort_keys=True))
    bounds = {light: {key: list(distribution_interval([scenes[name][key] for name in names], light))
                      for key in REGISTRATION_KEYS} for light, names in REGIMES.items()}
    write_json(args.export_summary, dict(schema="n7-registration-real-v2", scenes=scenes,
                                         intervals=bounds, evidence=identities))


def strata():
    for light, motion, family in product(LIGHTS, MOTIONS, FAMILIES):
        if family != "flat" or not motion.startswith("nonrigid"):
            yield light, motion, family


def required_bins():
    return {key: MIN_BURSTS for light in LIGHTS for key in (
        *(f"interior/{light}/{motion}" for motion in MOTIONS),
        *(f"physical_edge/{light}/{risk}" for risk in EDGE_RISKS),
        f"ordinary/{light}")}


def edge_risk(motion):
    return next(risk for risk, motions in EDGE_RISKS.items() if motion in motions)


def planned_bins(case):
    if case["split"] != "compare":
        return ()
    light, motion = case["light"], case["motion"]
    if motion == "ordinary":
        return (f"ordinary/{light}",)
    interior = (f"interior/{light}/{motion}",)
    return (*interior, f"physical_edge/{light}/{edge_risk(motion)}") if case["edge"] else interior


def schedule(split, repeats=4, ordinary=64):
    """Each case reserves 1024 IDs for optional ordinary-natural rejection."""
    lower, upper = INTERVALS[split]
    recipes = ("default",) if split == "valid" else ("default", "stress")
    rows = tuple(strata())
    positions = {row: index for index, row in enumerate(rows)}
    cases = [(recipe, *row, repeat) for repeat, recipe, row in product(range(repeats), recipes, rows)]
    if split == "compare":
        cases += [("default", light, "ordinary", "natural", repeat)
                  for repeat, light in product(range(ordinary), LIGHTS)]
        cases.sort(key=lambda case: (case[-1], case[2] != "ordinary", case[:4]))
    if lower + 1024*len(cases) > upper:
        raise ValueError("Case count exhausts reserved seed interval")
    for index, (recipe, light, motion, family, repeat) in enumerate(cases):
        downstream = (split == "compare" and motion != "ordinary"
                      and repeat == (positions[light, motion, family]+4*recipes.index(recipe)) % repeats)
        yield dict(case=lower+1024*index, split=split, recipe=recipe, light=light, motion=motion, family=family,
                   repeat=repeat, downstream=downstream)


def source_images(folder, split):
    expected = {"fit": ("DIV2K_train_HR", 1, 640), "compare": ("DIV2K_train_HR", 641, 800),
                 "valid": ("DIV2K_valid_HR", 801, 850)}
    name, first, last = expected[split]
    folder = Path(folder)
    if folder.name != name:
        raise ValueError(f"{split} requires {name}")
    images = [path for identity in range(first, last+1)
              if (path := folder / f"{identity:04d}.png").is_file()]
    if not images:
        raise ValueError(f"No DIV2K {first:04d}–{last:04d} sources in {folder}")
    return images


def trusted_div2k(path):
    dataset = json.loads(path.read_text())
    if dataset["schema"] != "route-b-div2k-sources-v1":
        raise ValueError("Unexpected trusted DIV2K catalog")
    return {Path(row["path"]).name: row for row in dataset["entries"]}


def check_source_sets(groups):
    seen = {}
    for split, rows in groups.items():
        for row in rows:
            digest = row["sha256"]
            if seen.setdefault(digest, split) != split:
                raise ValueError(f"Source content SHA-256 overlaps {seen[digest]} and {split}: {digest}")


def source_groups(catalog):
    groups = {"fit": [], "compare": [], "valid": []}
    for row in sorted(catalog.values(), key=lambda item: item["id"]):
        identity = row["id"]
        if 1 <= identity <= 850:
            split = "fit" if identity <= 640 else "compare" if identity <= 800 else "valid"
            if row["partition"] != ("valid" if split == "valid" else "train"):
                raise ValueError(f"Unexpected DIV2K partition for {identity}")
            groups[split].append(row)
    check_source_sets(groups)
    return groups


def div2k_rgb(data):
    """Decode the trusted non-interlaced RGB8 DIV2K PNG format."""
    import struct
    import zlib

    if data[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" or data[24:29] != b"\x08\x02\x00\x00\x00":
        raise ValueError("Expected a non-interlaced RGB8 DIV2K PNG")
    width, height = struct.unpack_from(">II", data, 16)
    chunks = []
    position = 33
    while position+12 <= len(data):
        length, kind = struct.unpack_from(">I4s", data, position)
        end = position+12+length
        if end > len(data):
            raise ValueError("Truncated DIV2K PNG chunk")
        if kind == b"IDAT":
            chunks.append(memoryview(data)[position+8:end-4])
        if kind == b"IEND":
            break
        position = end
    else:
        raise ValueError("Missing DIV2K PNG end")
    scanlines = np.frombuffer(zlib.decompress(b"".join(chunks)), np.uint8).reshape(height, 1+3*width)
    filters = scanlines[:, 0]
    if (filters > 4).any():
        raise ValueError("Invalid DIV2K PNG filter")
    encoded = scanlines[:, 1:].reshape(height, width, 3)
    rgb = np.zeros((height+1, width+1, 3), np.uint8)
    if not np.any(filters >= 3):
        for row, mode in enumerate(filters):
            values = encoded[row]
            if mode == 1:
                values = values.cumsum(axis=0, dtype=np.uint8)
            elif mode == 2:
                values = values + rgb[row, 1:]
            rgb[row+1, 1:] = values
    else:
        # Pixels on a diagonal share no left, upper, or upper-left dependencies.
        for diagonal in range(2, height+width+1):
            rows = np.arange(max(1, diagonal-width), min(height, diagonal-1)+1)
            cols = diagonal-rows
            mode = filters[rows-1, None]
            left = rgb[rows, cols-1].astype(np.int16)
            above = rgb[rows-1, cols].astype(np.int16)
            corner = rgb[rows-1, cols-1].astype(np.int16)
            left_distance = np.abs(above-corner)
            above_distance = np.abs(left-corner)
            corner_distance = np.abs(left+above-2*corner)
            paeth = np.where((left_distance <= above_distance) & (left_distance <= corner_distance), left,
                             np.where(above_distance <= corner_distance, above, corner))
            predictor = np.select((mode == 1, mode == 2, mode == 3, mode == 4),
                                  (left, above, (left+above)//2, paeth))
            rgb[rows, cols] = (encoded[rows-1, cols-1]+predictor) & 255
    return rgb[1:, 1:]


def resize_div2k(rgb, side):
    """Match the existing 8-bit, two-pass bicubic upscale for the square crop."""
    size = rgb.shape[0]
    centers = (np.arange(side, dtype=np.float64)+.5)*(size/side)
    indices = (centers-1.5).astype(np.intp)[:, None]+np.arange(4)
    distance = np.abs(indices+.5-centers[:, None])
    weights = np.select((distance < 1, distance < 2),
                        ((1.5*distance-2.5)*distance*distance+1,
                         ((-.5*distance+2.5)*distance-4)*distance+2))
    weights *= (indices >= 0) & (indices < size)
    weights *= (1 << 22)/weights.sum(1, keepdims=True)
    weights = np.trunc(weights+np.copysign(.5, weights)).astype(np.int32)
    indices = indices.clip(0, size-1)
    for axis in (1, 0):
        data = rgb.swapaxes(axis, 1)
        total = np.full((data.shape[0], side, 3), 1 << 21, np.int32)
        for tap in range(4):
            total += data[:, indices[:, tap], :]*weights[None, :, tap, None]
        rgb = (total >> 22).clip(0, 255).astype(np.uint8).swapaxes(axis, 1)
    return rgb


def source_image(path, side, device, expected=None):
    if path is None:
        return torch.zeros(1, 3, side, side, dtype=torch.uint8, device=device), None
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f"Source content differs from trusted SHA-256: {path}")
    image = div2k_rgb(data)
    height, width = image.shape[:2]
    size = min(width, height, side)
    left, top = (width-size)//2, (height-size)//2
    image = image[top:top+size, left:left+size]
    if size != side:
        image = resize_div2k(image, side)
    data = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None].to(device)
    return data, dict(file=path.name, sha256=digest, original_wh=(width, height), source_crop=(top, left, size),
                      resized=size != side, partition="valid" if int(path.stem) > 800 else "train")


def simulator_config(case, *, core=None, context=0, origin=(0, 0), offset_correction=True):
    from n7.simulate import SimulatorConfig

    motion = case["motion"]
    options = dict(recipe=case["recipe"], night_probability=float(case["light"] == "night"),
                   scene_family=case["family"], offset_correction=offset_correction)
    if motion != "ordinary":
        options.update(motion_mode="spread" if motion.startswith("nonrigid") else motion,
                       nonrigid_probability=float(motion.startswith("nonrigid")))
    if case["split"] != "valid" and motion != "ordinary":
        options.update(occlusion_probability=float(case["occlusion"]), reference_event_probability=float(case["foreground"]))
    return SimulatorConfig(native_size=case["native_size"] if core is None else core,
                           context=context, full_size=tuple(case["full_size"]),
                           source_origin=tuple(origin), **options)


def plan_case(case, paths, catalog, *, forced_edge=None):
    from n7.simulate import N7Simulator, SimulatorConfig, roi_origin

    case = dict(case)
    ordinary = case["motion"] == "ordinary"
    split = case["split"]
    physical = tuple(SimulatorConfig(recipe=case["recipe"]).sensor_size)
    index = (case["case"]-INTERVALS[split][0])//1024
    stratum = (case["light"], case["motion"], case["family"])
    event = case["repeat"] % 4
    case.update(full_size=physical, native_size=SIZE, occlusion=bool(event & 1) if split != "valid" and not ordinary else None,
                foreground=bool(event & 2) if split != "valid" and not ordinary else None)
    big = simulator_config(case)
    small = simulator_config(case, core=CORE, context=CONTEXT_PIXELS)
    edge = forced_edge
    if split != "valid" and not ordinary:
        rank = tuple(strata()).index(stratum) + 50*(case["recipe"] == "stress")
        selector = np.random.default_rng(17381+rank+100*(split == "compare"))
        selected = int(selector.integers(4))
        if edge is None and case["repeat"] == selected:
            edge = ("top", "left", "right")[rank % 3]
    begin, end = case["case"], case["case"]+1024 if ordinary else case["case"]+1
    for seed in range(begin, end):
        window = None
        if split == "valid":
            window = tuple(roi_origin(seed, small))
            origin = tuple(max(0, min(((point - (SIZE-small.observed_size)//2)//32)*32,
                                      (full-SIZE)//32*32)) for point, full in zip(window, physical))
        else:
            origin = tuple(min(max(point, INSET), (full-SIZE-INSET)//32*32)
                           for point, full in zip(roi_origin(seed, big), physical))
            if edge == "top":
                origin = (0, origin[1])
            elif edge in ("left", "right"):
                origin = (origin[0], 0 if edge == "left" else (physical[1]-SIZE)//32*32)
        if not ordinary or bool(N7Simulator(replace(big, source_origin=origin)).parameters(
                1, seed=[seed], device="cpu")["labels"]["ordinary_natural"][0]):
            break
    else:
        raise ValueError(f"No ordinary-natural seed in case {case['case']}")
    if window is None:
        rng = np.random.default_rng(seed)
        offsets = rng.integers(1, (SIZE-small.observed_size)//32, size=2)*32
        window = tuple(int(point + offset) for point, offset in zip(origin, offsets))
    source = None
    if case["family"] == "natural":
        path = paths[index % len(paths)]
        source = {key: catalog[path.name][key] for key in ("id", "partition", "sha256")}
        source["file"] = path.name
    result = dict(case, seed=seed, source=source, source_origin=origin, crop_origin=window, edge=edge)
    if case["downstream"]:
        side = LARGE_CORE+2*CONTEXT_PIXELS
        result["large_crop_origin"] = tuple(
            min(max(point-((side-small.observed_size)//64)*32, start), start+SIZE-side)
            for point, start in zip(window, origin))
    return result


def acquisition(case, folder, device):
    from n7.scenes import make_scenes
    from n7.simulate import N7Simulator

    config = simulator_config(case, origin=case["source_origin"])
    simulator = N7Simulator(config)
    motion, seed = case["motion"], case["seed"]
    nonrigid = motion.startswith("nonrigid")
    if nonrigid:
        simulator.motion_calibration["nonrigid"]["strong_probability"] = float(motion.endswith("strong"))
    planned = case["source"]
    source, identity = source_image(folder/planned["file"] if planned else None, config.source_side,
                                    device, planned["sha256"] if planned else None)
    if planned:
        registered_source = dict(family="div2k", id=str(planned["id"]), scene=str(planned["id"]),
                                 sha256=planned["sha256"], partition=planned["partition"])
    elif case["split"] == "valid":
        parameters = simulator.parameters(1, seed=[seed], device=device)
        scene = make_scenes(source, False, config, parameters)["reference_scene"]
        identifier = "n7.scenes.make_scenes:" + json.dumps(
            {key: case[key] for key in ("family", "recipe", "light", "motion", "seed", "source_origin",
                                       "full_size", "native_size")}, sort_keys=True, separators=(",", ":"))
        registered_source = dict(family="generated", id=identifier, scene=identifier, partition="valid",
                                 sha256=hashlib.sha256(scene.detach().cpu().contiguous().numpy()).hexdigest())
        del scene
    else:
        registered_source = None
    capture = simulator.capture(source, seed=[seed])
    capture["metadata"].update(native_black=config.native_black, native_white=config.native_white)
    if motion == "ordinary" and not bool(capture["labels"]["ordinary_natural"][0]):
        raise ValueError(f"Ordinary-natural selection changed on {device} for planned seed {seed}")
    if nonrigid and (not bool(capture["labels"]["nonrigid"][0]) or
                     bool(capture["labels"]["strong_nonrigid"][0]) != motion.endswith("strong")):
        raise ValueError(f"Nonrigid stratum was not rendered for seed {seed}")
    labels = {key: value[0].item() for key, value in capture["labels"].items()}
    metadata = dict(case, source_details=identity, registered_source=registered_source, labels=labels,
                    seed_interval=INTERVALS[case["split"]],
                    actual_motion=capture["metadata"]["motion_names"][labels["motion"]])
    return capture, metadata


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    return value


def crop_registration(flow, reliability, origin, crop_origin, side):
    top, left = (new-old for new, old in zip(crop_origin, origin))
    if min(top, left) < 0 or top % 16 or left % 16 or top+side > reliability.shape[-2]*2 or left+side > reliability.shape[-1]*2:
        raise ValueError("Crop lies outside registration or off the block grid")
    return (flow[..., top//16:(top+side)//16, left//16:(left+side)//16, :],
            reliability[..., top//2:(top+side)//2, left//2:(left+side)//2])


def crop_capture(capture, origin, *, core=CORE, context=CONTEXT_PIXELS):
    """Keep assemble inputs at their original precision and absolute geometry."""
    old_origin = capture["source_origin"]
    top, left = (new-old for new, old in zip(origin, old_origin))
    side = core + 2*context
    if min(top, left) < 0 or top % 32 or left % 32 or top+side > capture["raw"].shape[-2] or left+side > capture["raw"].shape[-1]:
        raise ValueError("Crop lies outside capture or off the query grid")
    result = {key: capture[key] for key in CROP_FIELDS}
    del result["target_valid"]
    for field in ("raw", "kinds", "clean_raw", "occlusion_alpha"):
        result[field] = capture[field][..., top:top+side, left:left+side].contiguous()
    for field in ("target", "reference_optical", "reference_mask", "highlight_mask"):
        result[field] = capture[field][..., 2*top:2*(top+side), 2*left:2*(left+side)].contiguous()
    result["flow_true_cells"] = capture["flow_true_cells"][..., top//2:(top+side)//2, left//2:(left+side)//2, :].contiguous()
    result["flow_true"] = capture["flow_true"][..., top//16:(top+side)//16, left//16:(left+side)//16, :].contiguous()
    valid = torch.zeros_like(result["target"], dtype=torch.bool)
    valid[..., 2*context:2*(context+core), 2*context:2*(context+core)] = True
    result.update(target_valid=valid, source_origin=tuple(origin), metadata=dict(capture["metadata"],
                  core_origin=(context, context), core_size=core), registration_conditions={})
    return cpu_tree(result)


def pack_tree(value, arrays, prefix="crop"):
    """NPZ-only capture fields, with no object arrays or pickle."""
    if isinstance(value, torch.Tensor):
        arrays[prefix] = value.detach().cpu().numpy()
        return {"array": prefix}
    if isinstance(value, dict):
        return {key: pack_tree(item, arrays, prefix+"/"+key) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return {type(value).__name__: [pack_tree(item, arrays, f"{prefix}/{index}") for index, item in enumerate(value)]}
    return value


def unpack_tree(value, archive):
    if isinstance(value, dict):
        if set(value) == {"array"}:
            return torch.from_numpy(archive[value["array"]])
        if set(value) == {"tuple"}:
            return tuple(unpack_tree(item, archive) for item in value["tuple"])
        if set(value) == {"list"}:
            return [unpack_tree(item, archive) for item in value["list"]]
        return {key: unpack_tree(item, archive) for key, item in value.items()}
    return value


def block_cells(reliability):
    frames, height, width = reliability.shape
    return reliability.reshape(frames, height//8, 8, width//8, 8).transpose(0, 1, 3, 2, 4).reshape(
        frames, height//8, width//8, 64)


def confidence_record(reliability, valid=None):
    cells = block_cells(reliability)
    counts = np.stack(((cells == 0).sum(-1), (cells == 1).sum(-1)), -1).astype(np.uint8)
    result = dict(counts=counts, trust=cells.mean(-1, dtype=np.float64).astype(np.float32))
    if valid is not None:
        valid = block_cells(valid)
        bucket = np.where(cells == 0, 0, np.where(cells == 1, CONFIDENCE_BINS+1,
                         1+np.minimum((cells*CONFIDENCE_BINS).astype(np.int32), CONFIDENCE_BINS-1)))
        result["hist"] = np.stack([((bucket == which) & valid).sum(-1)
                                   for which in range(CONFIDENCE_BINS+2)], -1).astype(np.uint8)
    return result


def local_bounds(flow):
    from n7.simulate import frontend_bounds

    shape = tuple(size*16 for size in flow.shape[-3:-1])
    return frontend_bounds(flow, source_origin=(0, 0), full_size=shape, shape=shape)


def edge_distances(shape, source_origin, full_size):
    """Distances between block faces and the four edges, in top/bottom/left/right order."""
    height, width = shape
    yy, xx = np.meshgrid(16*np.arange(height), 16*np.arange(width), indexing="ij")
    oy, ox = source_origin
    return np.stack((yy+oy, full_size[0]-oy-yy-16, xx+ox, full_size[1]-ox-xx-16), -1).astype(np.uint16)


def edge_coverage(origin, full_size, window_size):
    oy, ox = origin
    height, width = window_size
    return dict(top=(width//16 if oy == 0 else 0), bottom=(width//16 if oy+height == full_size[0] else 0),
                left=(height//16 if ox == 0 else 0), right=(height//16 if ox+width == full_size[1] else 0))


def boundary_masks(flow, origin, full_size):
    packed = torch.as_tensor(flow)[None]
    physical = confidence_physical_support(packed, tuple(origin), tuple(full_size))
    return local_bounds(packed)[0].numpy(), physical[0].numpy()


def reference_core(shape, origin, acquisition_origin, acquisition_size, full_size, *, step):
    """Keep sensor edges while trimming all artificial acquisition-window sides."""
    result = np.ones(shape, dtype=bool)
    for axis, count in enumerate(shape):
        start = acquisition_origin[axis]
        end = start + acquisition_size[axis]
        lower = start + REFERENCE_INSET*(start > 0)
        upper = end - REFERENCE_INSET*(end < full_size[axis])
        faces = origin[axis] + step*np.arange(count)
        eligible = (faces >= lower) & (faces+step <= upper)
        result &= eligible[:, None] if axis == 0 else eligible[None, :]
    return result


def packed_mask(arrays, name, width):
    return np.unpackbits(arrays[name], count=width, axis=-1).astype(bool)


def content_confidence(arrays, *, reliability=None, flow=None, origin=None, full_size=None, recovered=False):
    """Collect content only where the full physical support was observable."""
    if reliability is None and "window_bounds" not in arrays:
        hist = arrays["hist"]
        return hist, dict(censored_blocks=0, unavailable_histogram_blocks=0)
    width = 8*arrays["truth"].shape[-2]
    if reliability is None or recovered:
        window = packed_mask(arrays, "window_bounds", width)
        physical = packed_mask(arrays, "physical_bounds", width)
    else:
        window, physical = boundary_masks(flow, origin, full_size)
    if reliability is None:
        remove = window & ~physical
        hist = arrays["in_window_hist"].copy()
        atoms = [block_cells(remove & packed_mask(arrays, name, width)).sum(-1)
                 for name in ("zero_map", "one_map")]
        unavailable = block_cells(remove).sum(-1) != atoms[0]+atoms[1]
        hist[..., 0] = np.maximum(hist[..., 0].astype(int)-atoms[0], 0)
        hist[..., -1] = np.maximum(hist[..., -1].astype(int)-atoms[1], 0)
    else:
        hist = confidence_record(reliability, physical & window)["hist"]
        unavailable = np.zeros(hist.shape[:-1], dtype=bool)
    censored = block_cells(physical & ~window).any(-1)
    hist[censored | unavailable] = 0
    return hist, dict(censored_blocks=int(censored[1:].sum()),
                      unavailable_histogram_blocks=int((unavailable & ~censored)[1:].sum()),
                      supported_blocks=int(hist[1:].any(-1).sum()),
                      supported_cells=int(hist[1:].sum()))


def select_interior(arrays, inset):
    if "window_distance" in arrays:
        arrays["window_edge"] = arrays["window_distance"].min(-1) < inset
    return arrays


def capture_arrays(capture, metadata):
    if metadata.get("split") == "valid":
        arrays = {}
        metadata["capture"] = pack_tree(crop_capture(capture, metadata["crop_origin"], core=CORE), arrays)
        return arrays
    origin, full_size = capture["source_origin"], capture["full_size"]
    visible = visible_registration(capture, full_size=full_size, source_origin=origin)
    primitives = cpu_tree(raw_primitives(visible, all_periods=True))
    cpu = cpu_tree({key: capture[key] for key in ("flow_true", "structure", "registration_conditions")})
    conditions = cpu["registration_conditions"]
    truth = cpu["flow_true"]
    shape = tuple(truth.shape[-3:-1])
    physical_distance = edge_distances(shape, origin, full_size)
    window_distance = edge_distances(shape, (0, 0), capture["raw"].shape[-2:])
    arrays = dict(truth=truth[0].numpy(), physical_edge=physical_distance.min(-1) < 32,
                  window_distance=window_distance, physical_distance=physical_distance,
                  cfa=visible.cfa[0].cpu().numpy(), noise_alpha=visible.noise_alpha[0].cpu().numpy(),
                  noise_beta=visible.noise_beta[0].cpu().numpy(),
                  support_frame=np.arange(1, 7, dtype=np.uint8))
    if "flow_true_halo" in capture:
        arrays["truth_halo"] = capture["flow_true_halo"][0].detach().cpu().numpy()
    if "motion" in capture:
        metadata["motion_truth"] = pack_tree(capture["motion"], arrays, prefix="motion_truth")
    arrays.update({key: value[0].numpy() for key, value in primitives.items()})
    arrays["period_candidates"] = np.asarray(PERIOD_CANDIDATES, np.int8)
    arrays.update({"clean_"+key: value[0].numpy() for key, value in cpu["structure"].items()})
    arrays.update({"audit_"+key: value[0].numpy() for key, value in conditions.items() if key != "structure"})
    metadata["physical_edge_coverage"] = edge_coverage(origin, full_size, capture["raw"].shape[-2:])
    if metadata["motion"] == "ordinary":
        raw = capture["raw"][0].detach().cpu().numpy()
        phase = arrays["cfa"].tolist().index(1)
        proxy = raw if phase == 1 else np.zeros((1, *raw.shape[-2:]), np.float32)
        if phase != 1:
            proxy[0, 0::2, 1::2] = raw[0, phase//2::2, phase%2::2]
        arrays["noisy_texture"] = benchmark_texture(
            proxy, arrays["noise_alpha"][0, phase], arrays["noise_beta"][0, phase], shape)
    if metadata["downstream"]:
        metadata["capture"] = pack_tree(crop_capture(capture, metadata["crop_origin"], core=CORE), arrays)
    if "large_crop_origin" in metadata:
        metadata["large_capture"] = pack_tree(
            crop_capture(capture, metadata["large_crop_origin"], core=LARGE_CORE), arrays, prefix="crop/large")
    return arrays


def finish_record(arrays, frontend, metadata):
    flow, reliability = frontend["flow"], frontend["reliability"]
    origin, full_size = metadata["source_origin"], metadata["full_size"]
    window_bounds, physical_bounds = boundary_masks(flow, origin, full_size)
    arrays.update(flow=flow, window_bounds=np.packbits(window_bounds, axis=-1),
                  physical_bounds=np.packbits(physical_bounds, axis=-1),
                  zero_map=np.packbits(reliability == 0, axis=-1), one_map=np.packbits(reliability == 1, axis=-1))
    arrays.update(confidence_record(reliability, np.ones_like(window_bounds)))
    arrays["in_window_hist"] = confidence_record(reliability, window_bounds)["hist"]
    select_interior(arrays, INSET)
    metadata["bound_mask_width"] = reliability.shape[-1]
    if "noisy_texture" in arrays:
        block_reliability = registration_evidence().block_reliability
        trust = np.stack([block_reliability(reliability, frame, flow.shape[1:3]) for frame in range(7)])
        one = np.array([(reliability[frame] == 1).mean() for frame in range(7)])
        row = benchmark_metrics(flow, trust, arrays["noisy_texture"], one)
        row.update(confidence_zero=float((reliability[1:] == 0).mean()),
                   confidence_mean=float(reliability[1:].mean()))
        metadata["distribution"] = {key: row[key] for key in REGISTRATION_KEYS}
    if metadata["downstream"]:
        arrays["crop_flow"], arrays["crop_reliability"] = crop_registration(
            flow, reliability, origin, metadata["crop_origin"], CORE+2*CONTEXT_PIXELS)
    if "large_crop_origin" in metadata:
        arrays["large_crop_flow"], arrays["large_crop_reliability"] = crop_registration(
            flow, reliability, origin, metadata["large_crop_origin"], LARGE_CORE+2*CONTEXT_PIXELS)
    if "probe_flow" in frontend:
        metadata["boundary_probe"] = boundary_probe(frontend, dict(
            flow=frontend["probe_flow"], reliability=frontend["probe_reliability"]), arrays["truth"])
    return arrays


def record_arrays(capture, frontend, metadata):
    metadata["source_origin"], metadata["full_size"] = capture["source_origin"], capture["full_size"]
    return finish_record(capture_arrays(capture, metadata), frontend, metadata)


def save_record(path, metadata, arrays, *, compressed=True):
    temporary = path.with_suffix(".partial")
    sidecar = path.with_suffix(".sha256")
    start = perf_counter()
    try:
        from io import BytesIO

        buffer = BytesIO()
        save = np.savez_compressed if compressed else np.savez
        save(buffer, __meta__=np.asarray(json.dumps(metadata, allow_nan=False, sort_keys=True)), **arrays)
        encoded = perf_counter()
        payload = buffer.getbuffer()
        digest = hashlib.sha256(payload).hexdigest()
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        write_json(sidecar, dict(sha256=digest, bytes=len(payload)))
        temporary.replace(path)
        sync_directory(path.parent)
        return dict(compression_seconds=encoded-start, write_seconds=perf_counter()-encoded,
                    uncompressed_array_bytes=sum(value.nbytes for value in arrays.values()))
    finally:
        temporary.unlink(missing_ok=True)


def check_shard(path):
    sidecar = path.with_suffix(".sha256")
    expected = json.loads(sidecar.read_text()) if sidecar.is_file() else {}
    if (path.is_symlink() or sidecar.is_symlink() or path.stat().st_size != expected.get("bytes")
            or sha(path) != expected.get("sha256")):
        raise ValueError(f"Shard size or SHA-256 mismatch: {path}")
    return expected


def clean_interrupted(directory, cases):
    removed = []
    for case in cases:
        stem = str(case["case"])
        path = directory / (stem+".npz")
        for suffix in (".partial", ".sha256.partial", ".timing.json.partial"):
            temporary = directory / (stem+suffix)
            if temporary.exists():
                temporary.unlink()
                removed.append(temporary.name)
        sidecar = path.with_suffix(".sha256")
        if sidecar.exists() and not path.exists():
            sidecar.unlink()
            removed.append(sidecar.name)
    if removed:
        print(f"Removed interrupted writes in {directory}: {', '.join(removed)}", flush=True)


def record_metadata(archive):
    return json.loads(archive["__meta__"].item())


def read_record(path, *, inset=INSET, crop_core=None, results=None):
    with np.load(path, allow_pickle=False) as archive:
        row = record_metadata(archive)
        crop_core = CORE if crop_core is None else crop_core
        if crop_core not in (CORE, LARGE_CORE):
            raise ValueError("Unknown replay crop core")
        large = crop_core == LARGE_CORE
        prefix = "large_" if large else ""
        arrays = {key: archive[key] for key in archive.files
                  if key != "__meta__" and not key.startswith(("crop/", "motion_truth/"))
                  and (key not in ("crop_flow", "crop_reliability", "large_crop_flow", "large_crop_reliability")
                       or key.startswith(prefix+"crop_"))}
        capture = unpack_tree(row[prefix+"capture"], archive) if prefix+"capture" in row else None
    if "debiased_j" in arrays:
        primitive_keys = ("debiased_j", "gradient_count", "noise_level", "period_lags", "aligned_difference",
                          "aligned_variance", "aligned_count")
        primitives = {key: torch.from_numpy(arrays[key])[None] for key in primitive_keys}
        structure, features = features_from_primitives(
            primitives, torch.from_numpy(arrays["truth"])[None], torch.from_numpy(arrays["physical_edge"])[None])
        arrays.update({key: value[0].numpy() for key, value in (structure | features).items()})
        arrays.update(window_translation=arrays["translation"], jump_frames=arrays["jump"])
        arrays.update({key.removeprefix("audit_"): value for key, value in arrays.copy().items()
                       if key.startswith("audit_") and key not in ("audit_window_translation", "audit_jump_frames")})
        arrays["hist"] = arrays["in_window_hist"]
    if "window_bounds" in arrays:
        shape = arrays["truth"].shape[1:3]
        arrays["content_hist"], arrays["content_support"] = content_confidence(arrays)
        if results is not None and arrays["content_support"]["unavailable_histogram_blocks"]:
            meta, frontend, _ = read_package(results/path.name, "result")
            check_case(meta, {"case": row["case"], "plan_sha256": row["plan_sha256"]}, frontend_build=row["frontend_build"])
            side = 16*shape[0]
            if shape[0] != shape[1] or row["native_size"] != side:
                raise ValueError(f"Invalid B2 record geometry for confidence recovery: {path}")
            check_result_arrays(frontend, meta.get("probe"), side)
            reliability = frontend["reliability"]
            if array_sha(reliability) != row["frontend_sha256"]["reliability"]:
                raise ValueError(f"Confidence recovery input differs from B2 record: {path}")
            missing = arrays["content_support"]["unavailable_histogram_blocks"]
            arrays["content_hist"], arrays["content_support"] = content_confidence(
                arrays, reliability=reliability, recovered=True)
            arrays["content_support"]["recovered_histogram_blocks"] = missing
        arrays["reference_core"] = reference_core(shape, row["source_origin"], row["source_origin"],
                                                  tuple(axis*16 for axis in shape), row["full_size"], step=16)
    return row, select_interior(arrays, inset), capture


def run_shards(directory, cases, acquire, *, limit=None, timings=False):
    """One atomic shard per capture. A completed case consumes no budget."""
    directory.mkdir(parents=True, exist_ok=True)
    cases = tuple(cases)
    clean_interrupted(directory, cases)
    done = 0
    for case in cases:
        path = directory / f"{case['case']}.npz"
        if path.is_file():
            check_shard(path)
            with np.load(path, allow_pickle=False) as archive:
                saved = record_metadata(archive)
            if any(saved.get(key) != value for key, value in case.items()):
                raise ValueError(f"Shard identity mismatch: {path}")
            continue
        if limit is not None and done >= limit:
            break
        begin = perf_counter()
        metadata, arrays = acquire(case)
        timing = save_record(path, metadata, arrays)
        if timings:
            measured = dict(metadata["seconds"], **timing, total_seconds=perf_counter()-begin,
                            bytes=path.stat().st_size)
            measured["projectable_seconds"] += timing["compression_seconds"]+timing["write_seconds"]
            write_json(path.with_suffix(".timing.json"), measured)
        done += 1
        print(f"{case['split']} {case['case']} {path.stat().st_size} B {perf_counter()-begin:.2f}s", flush=True)
    return done


def calibration_hashes():
    hashes = {name: sha(CALIBRATION/name) for name in ("camera.json", "motion.json", "noise.json")}
    if (CALIBRATION/"optics.json").is_file():
        hashes["optics.json"] = sha(CALIBRATION/"optics.json")
    return hashes


def freeze_plan(path, plan):
    plan = json.loads(json.dumps(plan))
    if path.exists():
        if json.loads(path.read_text()) != plan:
            raise ValueError(f"Acquisition settings changed for {path}; use a fresh directory")
    else:
        write_json(path, plan)


def pending_bytes(cases):
    return sum((0 if case["split"] == "valid" else BASE_BYTES)
               + CROP_BYTES*(case["downstream"] or case["split"] == "valid")
               + LARGE_CROP_BYTES*("large_crop_origin" in case) for case in cases)


def preflight_space(directory, work, pending):
    if directory.stat().st_dev == work.stat().st_dev:
        checks = [(directory, pending+NATIVE_SCRATCH_BYTES)]
    else:
        checks = [(directory, pending), (work, NATIVE_SCRATCH_BYTES)]
    for path, required in checks:
        if shutil.disk_usage(path).free < required:
            raise OSError(f"Insufficient space in {path}: need {required} free bytes")


def generator_hashes():
    names = ("n7/simulate.py", "n7/scenes.py", "n7/noise.py", "n7/registration.py", "measurements/registration_error.py")
    return {name: sha(ROOT/name) for name in names}


def check_device(device):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm requested but unavailable")
    if device == "mps":
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
            raise ValueError("Unset PYTORCH_ENABLE_MPS_FALLBACK or set it to 0 for measurement")
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but unavailable")


def build_plan(source_paths, catalog):
    cases = [
        plan_case(case, source_paths[case["split"]], catalog)
        for split in ("fit", "compare") for case in schedule(split)]
    capacity = dict.fromkeys(required_bins(), 0)
    for case in cases:
        for key in planned_bins(case):
            capacity[key] += 1
    if any(capacity[key] < minimum for key, minimum in required_bins().items()):
        raise ValueError("Formal plan has insufficient independent bursts")
    return dict(schema=PLAN_SCHEMA, inset=INSET, cases=cases,
                acceptance=dict(required_bursts=required_bins(), planned_bursts=capacity, physical_edge_risks=EDGE_RISKS,
                                minimum_blocks=1000,
                                report_only=["texture bins", "nonphysical window edge", "region and phase outcomes",
                                             "burst bias correlation", "conditional confidence states and sensitivities",
                                             "downstream replay"]),
                supplement=dict(seed_interval=[SUPPLEMENT_START, INTERVALS["compare"][1]],
                                max_total_cases=MAX_CASES, rule="Add held-out bursts to required bins below their floor"),
                notes={"physical_bottom": "3024 px sensor height leaves 16 px to the bottom at the last "
                       "32 px aligned origin for the 1024, 288 and 544 px windows."})


def formal_sources(sources):
    catalog = {Path(row["path"]).name: row for rows in sources.values() for row in rows}
    if source_groups(catalog) != sources or set(catalog) != {f"{identity:04d}.png" for identity in range(1, 851)}:
        raise ValueError("Formal plans require the complete trusted DIV2K source catalog")
    paths = {split: [Path(row["path"]) for row in rows] for split, rows in sources.items()}
    return paths, catalog


def supplement_plan(requests, offset, sources):
    if not isinstance(requests, dict) or not requests or not requests.keys() <= required_bins().keys():
        raise ValueError("Supplement requires counts keyed by predeclared required bins")
    if any(type(count) is not int or not 0 < count <= MAX_CASES for count in requests.values()):
        raise ValueError("Supplement counts must be positive integers")
    if offset + sum(requests.values()) > MAX_CASES-FORMAL_CASES:
        raise ValueError("Supplement would exceed the 1100 burst budget")
    paths, catalog = formal_sources(sources)
    cases = []
    for key, count in sorted(requests.items()):
        region, light, *category = key.split("/")
        motions = EDGE_RISKS[category[0]] if region == "physical_edge" else category or ["ordinary"]
        for index in range(count):
            slot = offset+len(cases)
            motion = motions[index % len(motions)]
            families = tuple(family for regime, name, family in strata() if regime == light and name == motion)
            family = "natural" if motion == "ordinary" else families[(slot+index//len(motions)) % len(families)]
            recipe = "default" if motion == "ordinary" or slot % 2 == 0 else "stress"
            case = dict(case=SUPPLEMENT_START+1024*slot, split="compare", light=light, motion=motion, family=family,
                        recipe=recipe, repeat=slot, downstream=False)
            edge = ("top", "left", "right")[slot % 3] if region == "physical_edge" else None
            cases.append(plan_case(case, paths["compare"], catalog, forced_edge=edge))
    return dict(schema=PLAN_SCHEMA, requests=requests, offset=offset, cases=cases)


def check_formal_plan(directory, manifest):
    paths, catalog = formal_sources(manifest["sources"])
    if json.loads((directory/"plan.json").read_text()) != json.loads(json.dumps(build_plan(paths, catalog))):
        raise ValueError("Expected the code-generated formal base plan")
    offset = 0
    rounds = set()
    for name in manifest["plans"][1:]:
        plan = json.loads((directory/name).read_text())
        round_id = plan.get("round")
        if not isinstance(round_id, str) or not round_id.strip() or round_id in rounds:
            raise ValueError(f"Invalid or duplicate supplement round: {name}")
        rounds.add(round_id)
        expected = dict(supplement_plan(plan.get("requests"), offset, manifest["sources"]), round=round_id)
        if plan != json.loads(json.dumps(expected)):
            raise ValueError(f"Unexpected registered supplement: {name}")
        offset += len(plan["cases"])


def validate_plan(cases, sources):
    check_source_sets(sources)
    allowed = {split: {Path(row["path"]).name: row for row in rows} for split, rows in sources.items()}
    case_ids, seeds = set(), set()
    for case in cases:
        split, identity, seed = (case[key] for key in ("split", "case", "seed"))
        if (split not in INTERVALS or type(identity) is not int or type(seed) is not int
                or identity in case_ids or seed in seeds or not INTERVALS[split][0] <= identity <= seed
                or not seed < min(identity+1024, INTERVALS[split][1])
                or case["native_size"] != SIZE or case["recipe"] not in ("default", "stress")
                or case["light"] not in LIGHTS or case["family"] not in FAMILIES
                or case["motion"] not in (*MOTIONS, "ordinary")
                or type(case["downstream"]) is not bool):
            raise ValueError(f"Invalid or duplicated case/seed: {identity}/{seed}")
        if split == "valid":
            if case["recipe"] != "default" or seed != identity or case["motion"] == "ordinary":
                raise ValueError(f"Invalid validation case: {identity}")
        elif case["motion"] == "ordinary":
            if case["family"] != "natural" or case["recipe"] != "default" or split != "compare":
                raise ValueError(f"Invalid ordinary case: {identity}")
        elif any(type(case[key]) is not bool for key in ("occlusion", "foreground")):
            raise ValueError(f"Missing event probabilities in case {identity}")
        origin, full, crop = (case[key] for key in ("source_origin", "full_size", "crop_origin"))
        if (any(len(pair) != 2 or any(type(value) is not int for value in pair) for pair in (origin, full, crop))
                or any(start < 0 or start % 32 or stop % 32 or start+SIZE > length or stop < start
                       or stop+CORE+2*CONTEXT_PIXELS > start+SIZE for start, length, stop in zip(origin, full, crop))):
            raise ValueError(f"Invalid geometry in case {identity}")
        if "large_crop_origin" in case:
            large = case["large_crop_origin"]
            if (not case["downstream"] or len(large) != 2 or
                    any(type(stop) is not int or stop % 32 or stop < start
                        or stop+LARGE_CORE+2*CONTEXT_PIXELS > start+SIZE for start, stop in zip(origin, large))):
                raise ValueError(f"Invalid large crop geometry in case {identity}")
        source = case["source"]
        if case["family"] == "natural":
            trusted = allowed[split].get(source["file"]) if isinstance(source, dict) else None
            if not trusted or any(source.get(key) != trusted[key] for key in ("id", "partition", "sha256")):
                raise ValueError(f"Untrusted or cross-split source for case {identity}")
        elif source is not None:
            raise ValueError(f"Generated case {identity} cannot name a natural source")
        case_ids.add(identity)
        seeds.add(seed)


def planned_cases(directory, manifest):
    rows = []
    identities = {}
    names = manifest["plans"]
    if not names or names[0] != "plan.json" or len(set(names)) != len(names):
        raise ValueError("Expected one base plan followed by unique supplements")
    for name in names:
        path = directory/name
        if name != "plan.json" and not (Path(name).parent == Path("plans") and Path(name).name == sha(path)+".json"):
            raise ValueError(f"Invalid supplemental plan name {name}")
        document = json.loads(path.read_text())
        if document["schema"] != PLAN_SCHEMA:
            raise ValueError(f"Unexpected plan schema in {path}")
        digest = sha(path)
        if name == "plan.json" and digest != manifest["base_plan_sha256"]:
            raise ValueError("Base plan content differs from the manifest")
        identities[name] = digest
        rows.extend(dict(case, plan_sha256=digest) for case in document["cases"])
    validate_plan(rows, manifest["sources"])
    return rows, identities


def pilot_cases(cases):
    remaining = list(cases)
    selected, seen = [], set()
    def attributes(case):
        mode = "ordinary" if case["motion"] == "ordinary" else "stratified"
        return {(case["light"], case["family"], case["recipe"]),
                (case["light"], case["edge"], case["downstream"]),
                (mode, case["light"]), ("split_motion", case["split"], case["motion"]),
                ("event", case["occlusion"], case["foreground"])}

    while remaining and len(selected) < 36:
        index = max(range(len(remaining)), key=lambda slot: (
            len(attributes(remaining[slot])-seen),
            -sum(row["edge"] == remaining[slot]["edge"] and row["family"] == remaining[slot]["family"]
                 and row["light"] == remaining[slot]["light"] for row in selected)))
        case = remaining.pop(index)
        selected.append(case)
        seen.update(attributes(case))
    return selected


def boundary_probe(big, small, truth):
    """Compare the same block centres and classify support frames on a shared interior."""
    side = small["reliability"].shape[-1]*2
    large_side = big["reliability"].shape[-1]*2
    offset = (large_side-side)//2
    flow, reliability = crop_registration(big["flow"], big["reliability"], (0, 0), (offset, offset), side)
    first, second = flow[1:], small["flow"][1:]
    start, stop = offset//16, (offset+side)//16
    truth = truth[1:, start:stop, start:stop]
    block_delta = np.linalg.norm(first-second, axis=-1)
    confidence_delta = block_cells(np.abs(reliability[1:]-small["reliability"][1:]))
    distance = edge_distances(block_delta.shape[-2:], (0, 0), (side, side)).min(-1)
    interior_inset = min(INSET, (min(distance.shape)-1)//2*16)
    interior = distance >= interior_inset
    failed_large, _ = frame_failures(first-truth, interior)
    failed_small, _ = frame_failures(second-truth, interior)
    median_large = np.median(first[:, interior], axis=1)
    median_small = np.median(second[:, interior], axis=1)
    median_delta = median_small-median_large
    median_shift = np.linalg.norm(median_delta, axis=-1)
    status_changed = failed_large != failed_small
    frames = [dict(frame=index+1, failed_large=bool(failed_large[index]), failed_small=bool(failed_small[index]),
                   median_large_xy=median_large[index].tolist(), median_small_xy=median_small[index].tolist(),
                   median_delta_small_minus_large_xy=median_delta[index].tolist(), median_shift_px=float(shift))
              for index, shift in enumerate(median_shift)]
    bands = []
    edges = [value for value in (0, 16, 32, 48, 64, 96, 128, 192, 256) if value < side//2]+[side//2]
    for low, high in zip(edges, edges[1:]):
        keep = (distance >= low) & (distance < high)
        epe, confidence = block_delta[:, keep], confidence_delta[:, keep]
        p50, p95 = np.quantile(epe, (.5, .95))
        confidence_fraction = float((confidence > PROBE_CONFIDENCE_DELTA).mean())
        bands.append(dict(lo=low, hi=high, blocks=epe.size, flow_p50=float(p50), flow_p95=float(p95),
                          confidence_gt_005=confidence_fraction,
                          passed=bool(p95 <= PROBE_FLOW_P95 and confidence_fraction <= PROBE_CONFIDENCE_FRACTION)))
    return dict(bands=bands, frames=frames, sides_px=dict(large=large_side, small=side),
                frame_inset_px=interior_inset, frame_blocks=int(interior.sum()),
                failed_frames_large=int(failed_large.sum()), failed_frames_small=int(failed_small.sum()),
                failure_disagrees_frames=(np.flatnonzero(status_changed)+1).tolist(),
                max_median_shift_px=float(median_shift.max()),
                size_sensitive=bool(status_changed.any() or (median_shift > PROBE_MEDIAN_LIMIT).any()))


def boundary_summary(bursts, expected):
    """Estimate how far the same burst must clear every remaining distance band."""
    by_stratum = defaultdict(lambda: dict(bursts=0, size_sensitive=0, eligible=0))
    sensitive, eligible = [], []
    for burst in bursts:
        key = (burst["family"], burst["motion"])
        counts = by_stratum[key]
        counts["bursts"] += 1
        if burst["size_sensitive"]:
            sensitive.append(burst["case"])
            counts["size_sensitive"] += 1
        else:
            eligible.append(burst)
            counts["eligible"] += 1
    rows, deepest_failures = [], []
    suggestion_90 = suggestion_100 = None
    complete = len(bursts) == expected
    if eligible:
        bands = [(row["lo"], row["hi"]) for row in eligible[0]["bands"]]
        if any([(row["lo"], row["hi"]) for row in burst["bands"]] != bands for burst in eligible):
            raise ValueError("Inconsistent boundary probe distance bands")
        passes = np.array([[row["passed"] for row in burst["bands"]] for burst in eligible], dtype=bool)
        interior_passes = np.logical_and.accumulate(passes[:, ::-1], axis=1)[:, ::-1]
        for index, (low, high) in enumerate(bands):
            statistics = {}
            for metric in ("flow_p50", "flow_p95", "confidence_gt_005"):
                values = [burst["bands"][index][metric] for burst in eligible]
                median, p90 = np.quantile(values, (.5, .9))
                statistics[metric] = dict(median=float(median), p90=float(p90), max=max(values))
            passed_inside = int(interior_passes[:, index].sum())
            rows.append(dict(lo=low, hi=high, bursts=len(eligible), passing_bursts=int(passes[:, index].sum()),
                             passing_at_or_beyond=passed_inside, fraction_at_or_beyond=passed_inside/len(eligible),
                             **statistics))
            if complete and suggestion_90 is None and 10*passed_inside >= 9*len(eligible):
                suggestion_90 = low
            if complete and suggestion_100 is None and passed_inside == len(eligible):
                suggestion_100 = low
        for burst, passed in zip(eligible, passes[:, -1]):
            if not passed:
                last = burst["bands"][-1]
                deepest_failures.append({key: burst[key] for key in ("case", "family", "light", "motion")} | {
                    "flow_p95": last["flow_p95"], "confidence_gt_005": last["confidence_gt_005"],
                    "failed_limits": [key for key, limit in (("flow_p95", PROBE_FLOW_P95),
                                                             ("confidence_gt_005", PROBE_CONFIDENCE_FRACTION))
                                      if last[key] > limit]})
    status = ("incomplete" if not complete else "no_eligible_bursts" if not eligible else
              "no_90pct_inset" if suggestion_90 is None else "available")
    return dict(status=status, expected_bursts=expected, observed_bursts=len(bursts), diagnostic_only=True,
                bursts=bursts, size_sensitive_bursts=len(sensitive), size_sensitive_cases=sensitive,
                eligible_bursts=len(eligible), strata=[dict(family=family, motion=motion, **counts)
                    for (family, motion), counts in sorted(by_stratum.items())],
                bands=rows, deepest_band_failures=deepest_failures,
                suggested_inset=suggestion_90, suggested_inset_100pct=suggestion_100,
                rule=dict(median_shift_px=PROBE_MEDIAN_LIMIT, frame_failure_threshold_px=FAILURE,
                          flow_p95_px=PROBE_FLOW_P95, confidence_delta=PROBE_CONFIDENCE_DELTA,
                          max_confidence_exceedance_fraction=PROBE_CONFIDENCE_FRACTION,
                          required_burst_fraction=.9, all_bands_at_or_beyond=True))


def pilot_report(directory, cases, selected, *, probe, verified_cases=None):
    timings, probes = [], []
    for case in selected:
        if verified_cases is not None and case["case"] not in verified_cases:
            continue
        path = directory/case["split"]/f"{case['case']}.npz"
        stats = path.with_suffix(".timing.json")
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as archive:
            metadata = record_metadata(archive)
        row = metadata.get("boundary_probe")
        if probe and not isinstance(row, dict):
            raise ValueError("This pilot root has shards without the requested boundary probe")
        timing = json.loads(stats.read_text()) if stats.exists() else {}
        timing["physical_edge_coverage"] = metadata["physical_edge_coverage"]
        timings.append(dict(timing, bytes=path.stat().st_size, case=case["case"], downstream=case["downstream"]))
        if isinstance(row, dict):
            probes.append(dict(case=case["case"], family=case["family"], light=case["light"], motion=case["motion"],
                               actual_motion=metadata.get("actual_motion"), **row))

    def forecast(key):
        totals = np.zeros(3)
        for downstream in (False, True):
            values = [row[key] for row in timings if row["downstream"] == downstream and row.get(key) is not None]
            if not values:
                return None
            totals += sum(case["downstream"] == downstream for case in cases)*np.array(
                [np.quantile(values, .1), np.mean(values), np.quantile(values, .9)])
        return dict(zip(("p10_case_projection", "mean_projection", "p90_case_projection"), totals.tolist()))

    boundary = boundary_summary(probes, len(selected)) if probe or probes else None
    report = dict(target_cases=len(cases), pilot_cases=len(selected), observed=len(timings), timings=timings,
                  projected_bytes=forecast("bytes"), projected_generation_seconds=forecast("generation_seconds"),
                  projected_frontend_seconds=forecast("frontend_total_seconds"),
                  projected_extraction_seconds=forecast("total_seconds"),
                  projected_input_bytes=forecast("input_bytes"), projected_capture_bytes=forecast("capture_bytes"),
                  boundary_probe=boundary, suggested_inset=boundary["suggested_inset"] if boundary else None,
                  suggested_inset_100pct=boundary["suggested_inset_100pct"] if boundary else None,
                  physical_edge_coverage={edge: sum(row["physical_edge_coverage"][edge] for row in timings)
                                          for edge in ("top", "bottom", "left", "right")},
                  memory_note="Frontend RSS reports separate process and child high-water marks.")
    write_json(directory/"pilot.json", report)


def complete_receipt(directory, cases, identities):
    entries = []
    for case in cases:
        name = f"{case['split']}/{case['case']}.npz"
        path = directory/name
        if not path.is_file():
            return None
        entries.append(dict(file=name, **check_shard(path)))
    coverage = [edge_coverage(case["source_origin"], case["full_size"], (SIZE, SIZE)) for case in cases]
    receipt = dict(schema=RECORD_SCHEMA, complete=True, plans=identities, manifest_sha256=sha(directory/"manifest.json"),
                   shard_count=len(entries), total_bytes=sum(row["bytes"] for row in entries), shards=entries,
                   physical_edge_coverage={edge: sum(row[edge] for row in coverage)
                                           for edge in ("top", "bottom", "left", "right")})
    write_json(directory/"complete.json", receipt)
    return receipt


def prepare_plan(args, directory, *, validation=False, build=None):
    catalog = trusted_div2k(args.catalog)
    sources = source_groups(catalog)
    plan_path = directory/"plan.json"
    if validation:
        if args.repeats < 2:
            raise ValueError("Validation requires at least two repeats")
        paths = source_images(args.sources, "valid")
        if not plan_path.exists():
            write_json(plan_path, dict(schema=PLAN_SCHEMA, repeats=args.repeats, cases=[
                plan_case(case, paths, catalog) for case in schedule("valid", args.repeats)]))
        elif json.loads(plan_path.read_text())["repeats"] != args.repeats:
            raise ValueError("Validation repeats changed; use a fresh directory")
    elif not plan_path.exists():
        paths = ({split: source_images(args.sources, split) for split in ("fit", "compare")}
                 if args.pilot else formal_sources(sources)[0])
        write_json(plan_path, build_plan(paths, catalog))
    settings = dict(schema=RECORD_SCHEMA, device=args.device, torch=str(torch.__version__),
                    intervals=INTERVALS, native_size=SIZE, calibration=calibration_hashes(),
                    sources=sources, pilot=args.pilot,
                    base_plan_sha256=sha(plan_path),
                    trusted_div2k_sha256=sha(args.catalog), generator=generator_hashes())
    if build is not None:
        settings["build"] = sha(build/"build.json")
    manifest_path = directory/"manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if previous and {key: value for key, value in previous.items() if key != "plans"} != json.loads(json.dumps(settings)):
        raise ValueError("Acquisition settings changed; use a fresh record directory")
    names = list(previous["plans"]) if previous else ["plan.json"]
    if not (validation or args.pilot):
        check_formal_plan(directory, dict(settings, plans=names))
    if getattr(args, "supplement", None):
        if validation or args.pilot:
            raise ValueError("Supplements require a formal measurement plan")
        request = json.loads(args.supplement.read_text())
        if (not isinstance(request, dict) or request.keys() != {"round", "counts"}
                or not isinstance(request["round"], str) or not request["round"].strip()):
            raise ValueError("Supplement requires a unique round name and counts by required bin")
        existing = [json.loads((directory/name).read_text()) for name in names[1:]]
        previous_round = next((row for row in existing if row["round"] == request["round"]), None)
        if previous_round:
            if previous_round["requests"] != request["counts"]:
                raise ValueError("Supplement round already exists with different counts")
        else:
            offset = sum(len(plan["cases"]) for plan in existing)
            supplement = dict(supplement_plan(request["counts"], offset, sources), round=request["round"])
            with TemporaryDirectory(dir=directory, prefix="supplement-") as temporary:
                candidate = Path(temporary)/"plan.json"
                write_json(candidate, supplement)
                name = f"plans/{sha(candidate)}.json"
                validate_plan(planned_cases(directory, dict(settings, plans=names))[0]+supplement["cases"], sources)
                write_json(directory/name, supplement)
                names.append(name)
                (directory/"complete.json").unlink(missing_ok=True)
    settings["plans"] = names
    cases, identities = planned_cases(directory, settings)
    if any((case["split"] == "valid") != validation for case in cases):
        raise ValueError("Plan partition differs from the requested stage")
    if previous != json.loads(json.dumps(settings)):
        write_json(manifest_path, settings)
    return settings, cases, identities


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def decode_adc(adc, phase_white, black, white, normalization):
    span = white-black
    raw = adc.astype("<f4")
    raw -= black
    if normalization == "divide":
        raw /= span
    elif normalization == "reciprocal":
        raw *= np.float32(1/span)
    else:
        raise ValueError("Unknown ADC normalization")
    for phase, scale in enumerate(phase_white):
        raw[:, phase//2::2, phase%2::2] *= scale
    return raw


def input_package(capture, case, settings):
    """Preserve backend FP32 rounding, except for the registered CPU ADC contract."""
    frontend = {key: capture[key][0].detach().cpu().numpy() for key in FRONTEND_KEYS}
    raw = np.asarray(frontend.pop("raw"), dtype="<f4")
    cfa = frontend["cfa"]
    phase_white = capture["white"][0].detach().cpu().numpy()[cfa].astype("<f4")
    black, white = (capture["metadata"][key] for key in ("native_black", "native_white"))
    adc = np.empty(raw.shape, dtype="<u2")
    for phase, scale in enumerate(phase_white):
        codes = np.rint(raw[:, phase//2::2, phase%2::2]/scale*(white-black)+black)
        if not np.isfinite(codes).all() or np.any((codes < 0) | (codes > white)):
            raise ValueError("Capture RAW is outside the declared ADC range")
        adc[:, phase//2::2, phase%2::2] = codes
    digest = array_sha(raw)
    for normalization in ("divide", "reciprocal"):
        if array_sha(decode_adc(adc, phase_white, black, white, normalization)) == digest:
            break
    else:
        raise ValueError("Capture is not bitwise representable by its declared quantized ADC")
    if case.get("split") == "valid" and normalization == "reciprocal":
        normalization = "divide"
        raw = decode_adc(adc, phase_white, black, white, normalization)
        capture["raw"] = torch.from_numpy(raw)[None]
        digest = array_sha(raw)
    metadata = dict(schema=PACKAGE_SCHEMA, kind="input", case=case["case"], plan_sha256=case["plan_sha256"],
                    generation_device=settings["device"], torch=settings["torch"], native_black=black,
                    native_white=white, normalization=normalization, raw_fp32_sha256=digest)
    return metadata, dict(adc=adc, phase_white=phase_white, **frontend)


def decode_input(meta, arrays, *, size=SIZE):
    if set(arrays) != {"adc", "phase_white", "kinds", "cfa", "noise_alpha", "noise_beta"}:
        raise ValueError("Unexpected frontend input fields")
    adc, phase_white, kinds, cfa = (arrays[key] for key in ("adc", "phase_white", "kinds", "cfa"))
    black, white = meta["native_black"], meta["native_white"]
    if (type(black) is not int or type(white) is not int or not 0 <= black < white < 2**14
            or adc.dtype != np.dtype("<u2") or adc.shape != (7, size, size) or adc.max() > white
            or kinds.shape != adc.shape or kinds.dtype != np.uint8 or kinds.max() > 3
            or phase_white.shape != (4,) or phase_white.dtype != np.dtype("<f4")
            or not np.isfinite(phase_white).all() or np.any(phase_white <= 0)
            or cfa.shape != (4,) or cfa.dtype.kind not in "iu" or sorted(cfa.tolist()) != [0, 1, 1, 2]):
        raise ValueError("Invalid frontend ADC, kinds or CFA")
    result = dict(raw=decode_adc(adc, phase_white, black, white, meta["normalization"]), kinds=kinds, cfa=cfa)
    if array_sha(result["raw"]) != meta["raw_fp32_sha256"]:
        raise ValueError("Frontend FP32 SHA-256 does not match the generating device")
    for key in ("noise_alpha", "noise_beta"):
        value = arrays[key]
        if value.shape != (7, 4) or value.dtype != np.dtype("<f4") or not np.isfinite(value).all() or np.any(value < 0):
            raise ValueError(f"Invalid frontend {key}")
        result[key] = value
    return result


def read_package(path, kind, *, fields=True):
    identity = check_shard(path)
    with np.load(path, allow_pickle=False) as archive:
        meta = record_metadata(archive)
        if (not isinstance(meta, dict) or meta.get("schema") != PACKAGE_SCHEMA or meta.get("kind") != kind
                or type(meta.get("case")) is not int or str(meta["case"]) != path.stem
                or not is_digest(meta.get("plan_sha256")) or len(set(archive.files)) != len(archive.files)):
            raise ValueError(f"Package schema, case or plan identity mismatch: {path}")
        arrays = {key: archive[key] for key in archive.files if key != "__meta__"} if fields else None
    return meta, arrays, identity


def package_inventory(directory, expected=None):
    paths = {}
    for path in sorted(directory.glob("*.npz")):
        if (not path.stem.isascii() or not path.stem.isdecimal() or str(int(path.stem)) != path.stem
                or (expected is not None and int(path.stem) not in expected)):
            raise ValueError(f"Unexpected or duplicate package: {path}")
        paths[int(path.stem)] = path
    return paths


def stage_space(checks):
    devices = {}
    for path, count in checks:
        device = path.stat().st_dev
        local, reserved = devices.get(device, (path, 0))
        devices[device] = local, reserved+count
    for path, reserved in devices.values():
        if reserved and shutil.disk_usage(path).free < reserved:
            raise OSError(f"Insufficient space in {path}: need {reserved} free bytes")


def stage_receipt(directory, kind, cases, identities, rows):
    files = [dict(file=f"{case['case']}.npz", **rows[case["case"]]) for case in cases if case["case"] in rows]
    receipt = dict(schema=PACKAGE_SCHEMA, kind=kind, complete=len(files) == len(cases), plans=identities,
                   package_count=len(files), total_bytes=sum(row["bytes"] for row in files), packages=files)
    write_json(directory/"complete.json", receipt)
    return receipt


def check_case(meta, case, **identity):
    if any(meta.get(key) != value for key, value in (case | identity).items()):
        raise ValueError(f"Package case/plan or pairing identity mismatch: {case['case']}")


def check_directories(*paths):
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("Stage directories must be distinct")


def generate_command(args, *, validation=False):
    check_directories(args.captures, args.spool)
    if not args.plan_only:
        check_device(args.device)
    with exclusive_work(args.captures), exclusive_work(args.spool):
        settings, cases, identities = prepare_plan(args, args.captures, validation=validation)
        selected = pilot_cases(cases) if args.pilot else cases
        if args.plan_only:
            print(f"Planned {len(selected)} of {len(cases)} cases", flush=True)
            return 0
        unavailable = sorted({case["source"]["file"] for case in selected if case["source"]
                              and not (args.sources/case["source"]["file"]).is_file()})
        if unavailable:
            raise ValueError(f"Missing {len(unavailable)} planned source images in {args.sources}: {unavailable[:8]}")
        return generate_packages(args, settings, selected, identities)


def generate_valset_command(args):
    return generate_command(args, validation=True)


def generate_packages(args, settings, cases, identities):
    expected = {case["case"] for case in cases}
    inputs, archives = package_inventory(args.spool, expected), package_inventory(args.captures, expected)
    saved_inputs, saved_archives, generated, pending = {}, {}, [], []
    for directory in (args.spool, args.captures):
        clean_interrupted(directory, cases)
    for case in cases:
        identity = case["case"]
        header = {key: case[key] for key in ("case", "plan_sha256")}
        generation = dict(generation_device=settings["device"], torch=settings["torch"])
        if identity in inputs:
            meta, _, saved_inputs[identity] = read_package(inputs[identity], "input", fields=False)
            check_case(meta, header, **generation)
        if identity in archives:
            if identity not in saved_inputs:
                raise ValueError(f"Capture {identity} has no spool input; restore that input from backup")
            meta, _, saved_archives[identity] = read_package(archives[identity], "capture", fields=False)
            check_case(meta["record"], case, **generation, record_schema=RECORD_SCHEMA)
            check_case(meta, header, input_sha256=saved_inputs[identity]["sha256"])
            if case["split"] == "valid" and case["family"] != "natural":
                generated.append(generated_source_entry(meta["record"], saved_archives[identity]["sha256"]))
        else:
            pending.append(case)
    pending = pending[:args.limit]
    stage_space(((args.spool, sum(3*7*SIZE**2+64_000 for case in pending if case["case"] not in inputs)),
                 (args.captures, pending_bytes(pending))))
    (args.spool/"complete.json").unlink(missing_ok=True)
    (args.captures/"complete.json").unlink(missing_ok=True)
    for case in pending:
        begin = perf_counter()
        capture, record = acquisition(case, args.sources, settings["device"])
        if settings["device"] == "cuda":
            torch.cuda.synchronize()
        rendered = perf_counter()
        metadata, arrays = input_package(capture, case, settings)
        identity = case["case"]
        path = args.spool/f"{identity}.npz"
        input_timing = {}
        if identity in inputs:
            previous, payload, _ = read_package(path, "input")
            if previous != metadata or any(not np.array_equal(value, payload[key]) for key, value in arrays.items()):
                raise ValueError(f"Interrupted capture could not reproduce spool input: {path}")
        else:
            input_timing = save_record(path, metadata, arrays)
            saved_inputs[identity] = check_shard(path)
        input_digest = saved_inputs[identity]["sha256"]
        record.update(generation_device=settings["device"], torch=settings["torch"], record_schema=RECORD_SCHEMA,
                      input_sha256=dict(raw=metadata["raw_fp32_sha256"],
                                        **{key: array_sha(arrays[key]) for key in FRONTEND_KEYS if key != "raw"}))
        arrays = capture_arrays(capture, record)
        del capture
        path = args.captures/f"{identity}.npz"
        capture_timing = save_record(path, capture_header(case, input_digest, record), arrays)
        saved_archives[identity] = check_shard(path)
        if case["split"] == "valid" and case["family"] != "natural":
            generated.append(generated_source_entry(record, saved_archives[identity]["sha256"]))
        if settings["pilot"]:
            write_json(path.with_suffix(".timing.json"),
                       dict(render_seconds=rendered-begin, generation_seconds=perf_counter()-begin,
                            input_write=input_timing, capture_write=capture_timing,
                            input_bytes=saved_inputs[identity]["bytes"], capture_bytes=saved_archives[identity]["bytes"]))
        print(f"generate {identity} render={rendered-begin:.2f}s total={perf_counter()-begin:.2f}s "
              f"input={saved_inputs[identity]['bytes']} B capture={saved_archives[identity]['bytes']} B", flush=True)
    if len(saved_archives) == len(cases) and cases and cases[0]["split"] == "valid":
        path = args.captures/GENERATED_SOURCES
        freeze_plan(path, dict(schema="n7-generated-sources-v1", generator="n7.scenes.make_scenes",
                               seed_interval=GENERATED_VALID_SEEDS, entries=sorted(generated, key=lambda row: row["seed"])))
        load_generated_sources(path, sha256=sha(path))
    for directory, kind, rows in ((args.spool, "input", saved_inputs), (args.captures, "capture", saved_archives)):
        receipt = stage_receipt(directory, kind, cases, identities, rows)
        print(f"{kind} {receipt['package_count']}/{len(cases)} packages, {receipt['total_bytes']} bytes", flush=True)
    return 0


def capture_header(case, input_digest, record):
    return dict(schema=PACKAGE_SCHEMA, kind="capture", case=case["case"], plan_sha256=case["plan_sha256"],
                input_sha256=input_digest, record=record)


def generated_source_entry(record, capture_digest):
    source = record["registered_source"]
    if source["family"] != "generated":
        raise ValueError("Expected a generated validation source")
    return {key: source[key] for key in ("id", "scene", "sha256", "partition")} | dict(
        seed=record["seed"], capture_sha256=capture_digest)


def check_registration(arrays, side, *, probe=False):
    prefix = "probe_" if probe else ""
    flow, trust = arrays[prefix+"flow"], arrays[prefix+"reliability"]
    if (flow.shape != (7, side//16, side//16, 2) or trust.shape != (7, side//2, side//2)
            or flow.dtype != np.dtype("<f4") or trust.dtype != np.dtype("<f4")
            or not np.isfinite(flow).all() or not np.isfinite(trust).all() or np.any((trust < 0) | (trust > 1))
            or np.any(flow[0]) or np.any(trust[0] != 1)):
        raise ValueError("Invalid frontend output geometry, values or reference")


def register_input(frontend, work, build, *, probe, runner):
    timing, probe_timing = {}, {}

    def call(arrays, measured):
        begin = perf_counter()
        with TemporaryDirectory(prefix="frontend-", dir=work) as exchange:
            registered, _, _ = runner(arrays, Path(exchange), build, timing=measured)
        measured["call_seconds"] = perf_counter()-begin
        return {key: registered[key] for key in ("flow", "reliability")}

    results = call(frontend, timing)
    check_registration(results, frontend["raw"].shape[-1])
    if probe:
        margin = (frontend["raw"].shape[-1]-PROBE_SIZE)//2
        centered = dict(frontend, **{key: np.ascontiguousarray(
            frontend[key][..., margin:margin+PROBE_SIZE, margin:margin+PROBE_SIZE]) for key in ("raw", "kinds")})
        results.update({"probe_"+key: value for key, value in call(centered, probe_timing).items()})
        check_registration(results, PROBE_SIZE, probe=True)
    return results, dict(frontend=timing, boundary_frontend=probe_timing)


def frontend_command(args):
    if not args.input.is_dir():
        raise FileNotFoundError(args.input)
    check_directories(args.input, args.results, args.work)
    args.work.mkdir(parents=True, exist_ok=True)
    with exclusive_work(args.input), exclusive_work(args.results), exclusive_work(args.work):
        return frontend_packages(args, runner=run_frontend)


def frontend_packages(args, *, runner):
    build = sha(args.build/"build.json")
    policy_path = args.results/FRONTEND_POLICY
    policy = dict(schema=PACKAGE_SCHEMA, frontend_build=build, probe=args.boundary_probe)
    scratch = args.work/"native-exchange"
    scratch.mkdir(exist_ok=True)
    for path in scratch.glob("frontend-*"):
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
    inputs = package_inventory(args.input)
    results = package_inventory(args.results)
    if not policy_path.exists():
        for path in results.values():
            meta, _, _ = read_package(path, "result", fields=False)
            check_case(meta, {"case": int(path.stem)}, frontend_build=build, probe=args.boundary_probe)
    freeze_plan(policy_path, policy)
    clean_interrupted(args.results, [{"case": identity} for identity in inputs])
    pending = [identity for identity in inputs if identity not in results][:args.limit]
    estimated = 7*(SIZE**2+PROBE_SIZE**2*args.boundary_probe)*4*(1/128+1/4)+64_000
    if pending:
        stage_space(((args.results, math.ceil(len(pending)*estimated)), (scratch, NATIVE_SCRATCH_BYTES)))
    for identity, path in inputs.items():
        if identity not in results and identity not in pending:
            continue
        begin = perf_counter()
        meta, arrays, checked = read_package(path, "input")
        decoded = decode_input(meta, arrays, size=SIZE)
        del arrays
        result_path = args.results/path.name
        header = {key: meta[key] for key in ("case", "plan_sha256")}
        expected = dict(header, input_sha256=checked["sha256"], frontend_build=build, probe=args.boundary_probe)
        if identity in results:
            registered, saved_arrays, _ = read_package(result_path, "result")
            check_case(registered, expected)
            check_result_arrays(saved_arrays, args.boundary_probe, SIZE)
        else:
            decode_seconds = perf_counter()-begin
            registered, timing = register_input(decoded, scratch, args.build, probe=args.boundary_probe, runner=runner)
            rss_scale = 1 if sys.platform == "darwin" else 1024
            timing.update(decode_seconds=decode_seconds,
                          rss_high_water_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*rss_scale,
                          child_rss_high_water_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*rss_scale)
            saved = save_record(result_path, dict(schema=PACKAGE_SCHEMA, kind="result", **expected, seconds=timing),
                                registered, compressed=False)
            checked_result = check_shard(result_path)
            write_json(result_path.with_suffix(".timing.json"),
                       dict(timing, **saved, bytes=checked_result["bytes"], total_seconds=perf_counter()-begin))
            calls_seconds = timing["frontend"]["call_seconds"]+timing["boundary_frontend"].get("call_seconds", 0)
            print(f"frontend {identity} {checked_result['bytes']} B decode={decode_seconds:.3f}s "
                  f"call={calls_seconds:.3f}s write={saved['write_seconds']:.3f}s "
                  f"RSS={timing['rss_high_water_bytes']} B child_RSS={timing['child_rss_high_water_bytes']} B", flush=True)
        if args.consume:
            if check_shard(path) != checked:
                raise ValueError(f"Input changed during processing: {path}")
            path.unlink()
            path.with_suffix(".sha256").unlink()
            sync_directory(path.parent)
    return 0


def load_stage_plan(args, *, validation):
    settings = json.loads((args.captures/"manifest.json").read_text())
    if settings["schema"] != RECORD_SCHEMA or settings["native_size"] != SIZE:
        raise ValueError("Incompatible capture manifest")
    cases, identities = planned_cases(args.captures, settings)
    if any((case["split"] == "valid") != validation for case in cases):
        raise ValueError("Capture partition differs from extraction mode")
    return settings, cases, identities


def check_result_arrays(frontend, probe, size):
    if type(probe) is not bool:
        raise ValueError("Invalid frontend boundary probe flag")
    expected = {"flow", "reliability"}
    if probe:
        expected |= {"probe_flow", "probe_reliability"}
    if set(frontend) != expected:
        raise ValueError("Unexpected frontend output fields")
    if probe:
        check_registration(frontend, PROBE_SIZE, probe=True)
    check_registration(frontend, size)


def frontend_policy(directory):
    policy = json.loads((directory/FRONTEND_POLICY).read_text())
    if (policy.get("schema") != PACKAGE_SCHEMA or set(policy) != {"schema", "frontend_build", "probe"}
            or not is_digest(policy.get("frontend_build")) or type(policy.get("probe")) is not bool):
        raise ValueError("Invalid frontend batch policy")
    return policy


def extraction_frontend_policy(directory, settings, results):
    try:
        return frontend_policy(directory)
    except FileNotFoundError:
        calibration_keys = settings["calibration"].keys()
        legacy_pilot = (settings["pilot"] is True and {"camera", "noise", "motion"} <= calibration_keys
                        and calibration_keys <= {"camera", "noise", "motion", "optics"})
        if not legacy_pilot or not results:
            raise
    # Pre-B1 pilots had no policy file. Pair validation checks this policy against every package.
    meta, _, _ = read_package(next(iter(results.values())), "result", fields=False)
    if not is_digest(meta.get("frontend_build")) or meta.get("probe") is not True:
        raise ValueError("Legacy pilot results require one frontend build and boundary probes")
    return dict(schema=PACKAGE_SCHEMA, frontend_build=meta["frontend_build"], probe=True)


def paired_packages(case, settings, captures, results, policy):
    identity = case["case"]
    capture, arrays, checked = read_package(captures[identity], "capture")
    check_case(capture, {key: case[key] for key in ("case", "plan_sha256")})
    metadata = capture["record"]
    check_case(metadata, case, generation_device=settings["device"], torch=settings["torch"], record_schema=RECORD_SCHEMA)
    result, frontend, _ = read_package(results[identity], "result")
    check_case(result, {key: case[key] for key in ("case", "plan_sha256")}, input_sha256=capture["input_sha256"],
               **policy)
    if not is_digest(capture["input_sha256"]) or not is_digest(result.get("frontend_build")) or type(result.get("probe")) is not bool:
        raise ValueError("Invalid package pairing or build hash")
    check_result_arrays(frontend, result["probe"], case["native_size"])
    metadata["capture_sha256"] = checked["sha256"]
    return metadata, arrays, result, frontend


def record_frontend_identity(metadata, frontend, build):
    metadata.update(frontend_build=build, frontend_sha256={key: array_sha(value) for key, value in frontend.items()})


def extract_command(args):
    check_directories(args.captures, args.results, args.records)
    with exclusive_work(args.records):
        return extract_records(args)


def extract_records(args):
    settings, cases, identities = load_stage_plan(args, validation=False)
    selected = pilot_cases(cases) if settings["pilot"] else cases
    expected = {case["case"] for case in selected}
    receipt_path = args.records/"complete.json"
    write_json(receipt_path, dict(schema=RECORD_SCHEMA, complete=False, plans=identities, in_progress=True))
    try:
        captures, results = (package_inventory(path, expected) for path in (args.captures, args.results))
        policy = extraction_frontend_policy(args.results, settings, results)
        if settings["pilot"] and not policy["probe"]:
            raise ValueError("Pilot extraction requires the boundary probe for all 36 cases")
    except (OSError, ValueError) as error:
        write_json(receipt_path, dict(schema=RECORD_SCHEMA, complete=False, plans=identities,
                                      expected_count=len(selected), issues=[dict(error=str(error))]))
        raise
    build = policy["frontend_build"]
    manifest_path = args.records/"manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if previous and (previous["build"] != build or previous.get("frontend_policy") != policy):
        raise ValueError("Frontend batch policy changed; use a fresh record directory")
    if previous and {key: value for key, value in previous.items() if key not in ("build", "plans", "frontend_policy")} != {
            key: value for key, value in settings.items() if key != "plans"}:
        raise ValueError("Capture manifest changed; use a fresh record directory")
    if previous and settings["plans"][:len(previous["plans"])] != previous["plans"]:
        raise ValueError("Active plans changed; use a fresh record directory")
    for name in settings["plans"]:
        freeze_plan(args.records/name, json.loads((args.captures/name).read_text()))
        if sha(args.records/name) != identities[name]:
            raise ValueError(f"Plan bytes differ after copying {name}")
    written, issues, verified_cases = [], [], set()
    ready = [case for case in selected if case["case"] in captures and case["case"] in results]
    stage_space(((args.records, pending_bytes(case for case in ready if not (
        args.records/case["split"]/f"{case['case']}.npz").exists())),))
    for split in ("fit", "compare"):
        directory = args.records/split
        directory.mkdir(exist_ok=True)
        clean_interrupted(directory, [case for case in selected if case["split"] == split])
    for case in selected:
        begin = perf_counter()
        identity = case["case"]
        missing = [name for name, paths in (("capture", captures), ("frontend result", results)) if identity not in paths]
        if missing:
            issues.append(dict(case=identity, missing=missing))
            continue
        path = args.records/case["split"]/f"{identity}.npz"
        try:
            metadata, arrays, result, frontend = paired_packages(case, settings, captures, results, policy)
            record_frontend_identity(metadata, frontend, build)
            if path.exists():
                check_shard(path)
                with np.load(path, allow_pickle=False) as archive:
                    saved = record_metadata(archive)
                    check_case(saved, metadata)
                    if policy["probe"] and not isinstance(saved.get("boundary_probe"), dict):
                        raise ValueError("Old boundary probe record; extract into a fresh --records directory")
            else:
                finish_record(arrays, frontend, metadata)
                extracted = perf_counter()
                timing = save_record(path, metadata, arrays)
                if settings["pilot"]:
                    capture_stats = captures[identity].with_suffix(".timing.json")
                    frontend_stats = results[identity].with_suffix(".timing.json")
                    generation = json.loads(capture_stats.read_text()) if capture_stats.exists() else {}
                    native = json.loads(frontend_stats.read_text()) if frontend_stats.exists() else result["seconds"]
                    write_json(path.with_suffix(".timing.json"), dict(generation, **timing, native=native,
                               frontend_total_seconds=native.get("total_seconds"),
                               extraction_and_read_seconds=extracted-begin, total_seconds=perf_counter()-begin))
        except (OSError, ValueError, KeyError, TypeError, BadZipFile) as error:
            issues.append(dict(case=identity, error=str(error)))
            continue
        written.append(dict(file=str(path.relative_to(args.records)), **check_shard(path)))
        verified_cases.add(identity)
    write_json(manifest_path, dict(settings, build=build, frontend_policy=policy))
    if issues:
        write_json(receipt_path, dict(schema=RECORD_SCHEMA, complete=False, plans=identities,
                   manifest_sha256=sha(manifest_path), expected_count=len(selected), shard_count=len(written),
                   total_bytes=sum(row["bytes"] for row in written), shards=written, issues=issues))
        for issue in issues:
            print(f"extract incomplete: {issue}", file=sys.stderr)
    else:
        complete_receipt(args.records, selected, identities)
    if settings["pilot"]:
        pilot_report(args.records, cases, selected, probe=True, verified_cases=verified_cases)
    print(f"extract {len(written)}/{len(selected)} records, {sum(row['bytes'] for row in written)} bytes", flush=True)
    return int(bool(issues))


def measure_command(args):
    """Run the same record builders and frontend exchange in one small smoke test."""
    check_device(args.device)
    if args.limit is None or not 0 <= args.limit <= 4:
        raise ValueError("Integrated measure requires --limit of at most 4; use generate/frontend/extract for production")
    check_directories(args.records, args.work)
    args.work.mkdir(parents=True, exist_ok=True)
    with exclusive_work(args.records), exclusive_work(args.work):
        return measure_locked(args)


def measure_locked(args, *, runner=run_frontend):
    settings, cases, _ = prepare_plan(args, args.records, build=args.build)
    selected = [case for case in pilot_cases(cases) if args.split in ("both", case["split"])]
    preflight_space(args.records, args.work, pending_bytes(selected[:args.limit]))

    def acquire(case):
        capture, metadata = acquisition(case, args.sources, args.device)
        input_meta, payload = input_package(capture, case, settings)
        decoded = decode_input(input_meta, payload, size=SIZE)
        metadata.update(generation_device=settings["device"], torch=settings["torch"], record_schema=RECORD_SCHEMA,
                        input_sha256={key: array_sha(decoded[key]) for key in FRONTEND_KEYS})
        arrays = capture_arrays(capture, metadata)
        with TemporaryDirectory(dir=args.work, prefix="capture-") as folder:
            temporary = Path(folder)/"input.npz"
            save_record(temporary, input_meta, payload)
            archive = Path(folder)/"capture.npz"
            save_record(archive, capture_header(case, sha(temporary), metadata), arrays)
            metadata["capture_sha256"] = sha(archive)
        frontend, _ = register_input(decoded, args.work, args.build, probe=args.boundary_probe, runner=runner)
        record_frontend_identity(metadata, frontend, settings["build"])
        return metadata, finish_record(arrays, frontend, metadata)

    limit = args.limit
    for split in ("fit", "compare"):
        limit -= run_shards(args.records/split, [case for case in selected if case["split"] == split], acquire, limit=limit)
    pilot_report(args.records, cases, selected, probe=args.boundary_probe)
    return 0


def verified_receipt(directory, manifest):
    cases, plans = planned_cases(directory, manifest)
    path = directory/"complete.json"
    if not path.is_file():
        raise ValueError("Record set is incomplete: no completion receipt")
    receipt = json.loads(path.read_text())
    if receipt.get("complete") is not True:
        raise ValueError(f"Record set is incomplete: see {path}")
    if (receipt["schema"] != RECORD_SCHEMA or receipt["plans"] != plans or manifest["pilot"]
            or receipt["manifest_sha256"] != sha(directory/"manifest.json")):
        raise ValueError("Completion receipt does not bind the active plans")
    expected = {f"{case['split']}/{case['case']}.npz" for case in cases}
    listed = [row["file"] for row in receipt["shards"]]
    if (len(listed) != receipt["shard_count"] or len(listed) != len(expected)
            or set(listed) != expected or receipt["total_bytes"] != sum(row["bytes"] for row in receipt["shards"])):
        raise ValueError("Completion receipt has incomplete or duplicate shards")
    for row in receipt["shards"]:
        if check_shard(directory/row["file"]) != {key: row[key] for key in ("sha256", "bytes")}:
            raise ValueError(f"Completion receipt SHA-256 mismatch: {row['file']}")
    return receipt


def record_paths(directory, split, *, allow_partial=False):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["schema"] != RECORD_SCHEMA or manifest["intervals"][split] != list(INTERVALS[split]):
        raise ValueError("Incompatible record manifest")
    receipt = None if allow_partial else verified_receipt(directory, manifest)
    if receipt is not None:
        check_formal_plan(directory, manifest)
    return checked_record_paths(directory, split, manifest, receipt), manifest


def checked_record_paths(directory, split, manifest, receipt):
    cases, _ = planned_cases(directory, manifest)
    want = {case["case"]: case for case in cases if case["split"] == split}
    if receipt is not None:
        paths = tuple(directory/row["file"] for row in receipt["shards"] if row["file"].startswith(split+"/"))
    else:
        paths = tuple(sorted((directory/split).glob("*.npz")))
    if not paths:
        raise ValueError(f"No {split} records")
    for path in paths:
        if receipt is None:
            check_shard(path)
        with np.load(path, allow_pickle=False) as archive:
            meta = record_metadata(archive)
        case = want.get(int(path.stem))
        if (case is None or any(meta.get(key) != value for key, value in case.items())
                or meta["generation_device"] != manifest["device"] or meta["torch"] != manifest["torch"]
                or meta["frontend_build"] != manifest["build"] or meta["record_schema"] != RECORD_SCHEMA
                or receipt is not None and "frontend_policy" in manifest and not is_digest(meta.get("capture_sha256"))):
            raise ValueError(f"Record identity differs from plan: {path}")
    return paths


def pack_command(args):
    with exclusive_work(args.records):
        return pack_locked(args)


def read_real_registration_summary(path, *, expected_sha256=None, diagnostic=False, allow_full=False):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Real summary must be a regular JSON file")
    contents = path.read_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    if expected_sha256 is not None and (not is_digest(expected_sha256) or expected_sha256 != digest):
        raise ValueError("Real summary SHA-256 mismatch")
    summary = json.loads(contents)
    if not isinstance(summary, dict):
        raise ValueError("Expected the aggregate real registration summary")
    keys = {"schema", "scenes", "intervals", "evidence"}
    evidence_keys = {"metadata.json", "flow.f32", "reliability.f32"}
    metric_keys = set(REGISTRATION_KEYS)
    if allow_full and summary.get("schema") == "n7-real-summary-v1":
        from measurements.simulation_checks import GATE_KEYS, REAL_RULES

        keys |= {"coverage_windows", "noise", "rules", "size"}
        evidence_keys = {"metadata_sha256", "flow_sha256"}
        metric_keys = set(GATE_KEYS)
        size = summary.get("size")
        if type(size) is not int or size < 16 or size % 16 or summary.get("rules") != REAL_RULES:
            raise ValueError("Invalid full real summary size or rules")
        exact_scene_keys = False
    elif summary.get("schema") == "n7-registration-real-v2":
        if diagnostic and expected_sha256 is None and "evidence" not in summary:
            keys.remove("evidence")
        exact_scene_keys = True
    else:
        raise ValueError("Unexpected real summary schema")

    def exact_keys(value, expected):
        return isinstance(value, dict) and value.keys() == expected

    def finite_number(value):
        return type(value) in (int, float) and math.isfinite(value)

    scenes = summary.get("scenes")
    if (not exact_keys(summary, keys) or not exact_keys(scenes, {"night", "scene-1", "scene-2", "scene-3"})
            or any(not isinstance(row, dict) or not metric_keys <= row.keys()
                   or (exact_scene_keys and row.keys() != metric_keys)
                   or not all(finite_number(row[key]) for key in metric_keys) for row in scenes.values())):
        raise ValueError("Expected the aggregate real registration summary with all four scenes and evidence")
    if "evidence" in keys:
        evidence = summary["evidence"]
        if not exact_keys(evidence, scenes.keys()) or any(
                not exact_keys(row, evidence_keys) or not all(map(is_digest, row.values())) for row in evidence.values()):
            raise ValueError("Invalid real summary evidence identities")
    intervals = summary["intervals"]
    if not exact_keys(intervals, set(LIGHTS)) or any(
            not exact_keys(row, metric_keys) or any(
                not isinstance(bounds, list) or len(bounds) != 2 or not all(map(finite_number, bounds))
                or bounds[0] > bounds[1] for bounds in row.values()) for row in intervals.values()):
        raise ValueError("Invalid real summary intervals")
    return summary, contents, digest


def pack_locked(args):
    manifest = json.loads((args.records/"manifest.json").read_text())
    receipt = verified_receipt(args.records, manifest)
    _, summary_bytes, _ = read_real_registration_summary(args.real_summary)
    for split in ("fit", "compare"):
        checked_record_paths(args.records, split, manifest, receipt)
    names = ["manifest.json", "complete.json", *manifest["plans"]]
    for row in receipt["shards"]:
        names.extend((row["file"], str(Path(row["file"]).with_suffix(".sha256"))))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.output.parent).free < receipt["total_bytes"]+2_000_000:
        raise OSError("Insufficient space for upload archive")
    temporary = args.output.with_suffix(args.output.suffix+".partial")
    try:
        from io import BytesIO

        with temporary.open("xb") as stream:
            with tarfile.open(fileobj=stream, mode="w") as archive:
                for name in names:
                    archive.add(args.records/name, arcname="records/"+name, recursive=False)
                item = tarfile.TarInfo("real-summary.json")
                item.size = len(summary_bytes)
                archive.addfile(item, BytesIO(summary_bytes))
            stream.flush()
            os.fsync(stream.fileno())
        with tarfile.open(temporary) as archive:
            for row in receipt["shards"]:
                digest = hashlib.sha256()
                with archive.extractfile("records/"+row["file"]) as stream:
                    for chunk in iter(lambda: stream.read(1024**2), b""):
                        digest.update(chunk)
                if digest.hexdigest() != row["sha256"]:
                    raise ValueError(f"Archived shard SHA-256 mismatch: {row['file']}")
        temporary.replace(args.output)
        sync_directory(args.output.parent)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Packed {receipt['shard_count']} checked shards into {args.output}, {args.output.stat().st_size} bytes")


def fit_mixture(normal, tangent, coherence):
    """EM estimate of tangential/normal variance, with a nested one-Gaussian null."""
    from scipy.optimize import minimize_scalar

    normal2, tangent2, coherence = (np.asarray(value, dtype=np.float64) for value in
                                    (normal**2, tangent**2, coherence))
    total = normal2+tangent2

    def profile(weight):
        norm = max(weight.sum(), 1e-20)

        def objective(anisotropy):
            adjusted = anisotropy*coherence
            variance = np.dot(weight, normal2/(1-adjusted)+tangent2/(1+adjusted))/(2*norm)
            variance = max(variance, 1e-10)
            loss = np.log(variance) + .5*np.dot(weight, np.log1p(-adjusted**2))/norm
            return loss, variance

        anisotropy = minimize_scalar(lambda value: objective(value)[0], bounds=(0., .975),
                                     method="bounded", options={"xatol": .001}).x
        return objective(anisotropy)[1], float(anisotropy if anisotropy > .01 and coherence.mean() > .01 else 0.)

    def density(variance, anisotropy):
        normal_variance = variance*(1-anisotropy*coherence)
        tangent_variance = variance*(1+anisotropy*coherence)
        return -.5*(np.log(normal_variance*tangent_variance)+normal2/normal_variance+tangent2/tangent_variance)

    single = profile(np.ones(len(normal)))
    if len(normal) < 100 or total.mean() < 1e-10:
        return [single[0]]*2, [single[1]]*2, 0.
    core, tail = (max(np.median(total)/(2*np.log(2)), 1e-10), single[1]), (max(total.mean()*2, 1e-9), single[1])
    probability, old = .15, -np.inf
    for _ in range(45):
        small = density(*core)+np.log1p(-probability)
        large = density(*tail)+np.log(probability)
        norm = np.logaddexp(small, large)
        posterior = np.exp(large-norm)
        if norm.mean()-old < 2e-6:
            break
        old = norm.mean()
        core, tail = profile(1-posterior), profile(posterior)
        probability = float(np.clip(posterior.mean(), .001, .999))
    if core[0] > tail[0]:
        core, tail, probability = tail, core, 1-probability
    likelihood = np.logaddexp(density(*core)+np.log1p(-probability), density(*tail)+np.log(probability)).sum()
    if min(probability, 1-probability)*len(normal) < 12 or (
            2*(likelihood-density(*single).sum()) <= 3*np.log(len(normal))):
        return [single[0]]*2, [single[1]]*2, 0.
    return [core[0], tail[0]], [core[1], tail[1]], probability


def frame_failures(error, mask):
    area = np.linalg.norm(error[:, mask], axis=-1) > FAILURE
    centre = np.median(error[:, mask], axis=1)
    return ((area.mean(1) >= .5) & (np.linalg.norm(centre, axis=-1) > FAILURE)), centre


def components(mask):
    from scipy.ndimage import find_objects, label

    indices, _ = label(mask)
    for index, box in enumerate(find_objects(indices), 1):
        region = indices[box] == index
        yield box, region, int(region.sum())


def region_position(box, region):
    yy, xx = np.nonzero(region)
    closest = np.argmin((yy-yy.mean())**2+(xx-xx.mean())**2)
    return yy[closest]+box[0].start, xx[closest]+box[1].start


def phase_match(shift, period):
    return min(np.linalg.norm(shift-sign*period) for sign in (-1, 1)) < max(.75, .2*np.linalg.norm(period))


def projections(error, normal):
    perpendicular = np.stack((-normal[..., 1], normal[..., 0]), -1)
    return (error*normal).sum(-1), (error*perpendicular).sum(-1)


def tensor_class(function, *arrays):
    return function(*(torch.from_numpy(array) for array in arrays)).numpy()


def features_from_record(arrays):
    features = {key: torch.from_numpy(arrays[key])[None] for key in ("mismatch", "periodic_score", "period_vector")}
    return dict(features, translation=torch.from_numpy(arrays["window_translation"])[None],
                jump=torch.from_numpy(arrays["jump_frames"])[None], edge=torch.from_numpy(arrays["physical_edge"])[None])


def simulate_record(arrays, metadata, parameters):
    from n7.simulate import REGISTRATION_STAGE, stage_seed

    structure = {key: torch.from_numpy(arrays[key])[None] for key in ("strength", "coherence", "normal")}
    result = sample_registration(torch.from_numpy(arrays["truth"])[None], structure,
                                 seed=stage_seed(metadata["seed"], REGISTRATION_STAGE),
                                 parameters=parameters, features=features_from_record(arrays),
                                 source_origin=metadata["source_origin"], full_size=metadata["full_size"])
    return {key: value[0].numpy() for key, value in result.items()}


def estimate_bias(centres, local_mean_variance=None):
    centres = np.asarray(centres)
    with np.errstate(invalid="ignore", divide="ignore"):
        counts = np.isfinite(centres).sum(0)
        mean = np.divide(np.nansum(centres, 0), counts, out=np.zeros((6, 2)), where=counts > 0)
        residual = centres-mean
        variance = np.divide(np.nansum(residual**2, 0), counts-1,
                             out=np.zeros((6, 2)), where=counts > 1)
        firm = (np.abs(mean) > np.maximum(.005, 3*np.sqrt(variance/np.maximum(1, counts)))) & (counts >= 12)
    pair = np.array([residual[:, left]*residual[:, right] for left in range(6) for right in range(left+1, 6)])
    shared = np.zeros(2)
    for axis in range(2):
        products = pair[..., axis][np.isfinite(pair[..., axis])]
        if len(products) >= 30 and products.mean() > max(.005**2, 3*products.std()/math.sqrt(len(products))):
            shared[axis] = products.mean()
    means = mean * firm
    local_variance = 0 if local_mean_variance is None else local_mean_variance
    frame_sd = np.sqrt(np.maximum(0, np.median(variance-local_variance, axis=0)-shared))
    frame_sd = np.where((counts >= 12).sum(0) >= 4, frame_sd, 0.)
    return dict(enabled=bool(firm.any() or (shared > 0).any() or (frame_sd > .005).any()),
                mean=means.tolist(), shared_sd=np.sqrt(shared).tolist(), frame_sd=frame_sd.tolist())


class LagMoments:
    def __init__(self, lags=(1, 2, 4)):
        self.lags = lags
        self.moments = np.zeros((len(lags), 6), dtype=np.float64)

    def update(self, error, good):
        for index, lag in enumerate(self.lags):
            for axis in (1, 2):
                left, right = [slice(None)]*3, [slice(None)]*3
                left[axis], right[axis] = slice(lag, None), slice(None, -lag)
                left, right = tuple(left), tuple(right)
                pair = good[left] & good[right]
                before, after = error[left][pair].astype(np.float64), error[right][pair].astype(np.float64)
                self.moments[index] += (before.size, before.sum(), after.sum(),
                                        (before**2).sum(), (after**2).sum(), (before*after).sum())

    def values(self):
        result = []
        for count, left, right, left2, right2, cross in self.moments:
            if count == 0:
                result.append(None)
                continue
            denominator = math.sqrt(max(0., (left2-left**2/count)*(right2-right**2/count)))
            result.append(float((cross-left*right/count)/denominator) if denominator > 0 else None)
        return result


def cdf(values):
    cumulative = np.cumsum(values, axis=-1, dtype=np.float64)
    return (cumulative/cumulative[..., -1:]).tolist()


def confidence_sensitivity(arrays, hist, epe):
    """Pairs of exposure-stratum sums for observable-matched standardization."""
    texture = np.searchsorted(TEXTURE_CUTS, arrays["strength"], side="right")
    mismatch = arrays["mismatch"][1:] >= MISMATCH_CUT
    index = texture + (len(TEXTURE_CUTS)+1)*mismatch
    cells = hist.sum(-1)
    mask = ~arrays["window_edge"] & ~arrays["physical_edge"] & (cells > 0)
    zero, one = (hist[..., index]/np.maximum(1, cells) for index in (0, -1))
    foreground = np.broadcast_to(arrays["reference_foreground_fraction"], epe.shape)
    conditions = (arrays["occlusion_fraction"][1:] >= .25, foreground >= .25,
                  arrays["local_motion_rms"][1:] >= .25)
    clear = ((arrays["occlusion_fraction"][1:] <= .01), (foreground <= .01),
             (arrays["local_motion_rms"][1:] <= .05))
    result = np.zeros((3, 2, 2*(len(TEXTURE_CUTS)+1), 5))
    for condition, (affected, clean) in enumerate(zip(conditions, clear)):
        for exposed, event in enumerate((clean, affected)):
            select = event & mask
            bins = index[select]
            for metric, values in enumerate((np.ones_like(epe), zero, one, zero >= 58/64, epe > FAILURE)):
                result[condition, exposed, :, metric] = np.bincount(bins, weights=values[select], minlength=result.shape[-2])
    return result


def sensitivity_report(frontend, model):
    rows = {}
    for index, condition in enumerate(("occlusion", "foreground", "local_motion")):
        eligible = (np.min(frontend[index, ..., 0], axis=0) >= 32) & (np.min(model[index, ..., 0], axis=0) > 0)
        weights = np.min(frontend[index][:, eligible, 0], axis=0)
        metrics = {}
        for column, name in enumerate(("confidence_zero", "confidence_one", "almost_all_zero", "epe_gt2"), 1):
            values = []
            for source in (frontend, model):
                matching = source[index][:, eligible]
                values.append((matching[..., column]/matching[..., 0]*weights).sum(-1)/weights.sum()
                              if weights.size else np.full(2, np.nan))
            native, simulated = values
            tolerance = .05 if name == "almost_all_zero" else .08
            metrics[name] = dict(frontend=native.tolist() if weights.size else None,
                                 model=simulated.tolist() if weights.size else None,
                                 frontend_delta=float(native[1]-native[0]) if weights.size else None,
                                 model_delta=float(simulated[1]-simulated[0]) if weights.size else None,
                                 passed=bool(abs((native[1]-native[0])-(simulated[1]-simulated[0])) <= tolerance
                                             and abs(native[1]-simulated[1]) <= tolerance))
        rows[condition] = dict(matched_blocks=int(weights.sum()), metrics=metrics,
                               status="evaluated" if weights.size else "undetermined")
    return rows


def fallback_table(counts, minimum, parents):
    largest = int(np.argmax(counts))
    return [dict(samples=int(count), target=next(
        (int(other) for other in parents(index) if counts[other] >= minimum), largest),
        sparse=bool(count < minimum)) for index, count in enumerate(counts)]


def residual_record(arrays):
    error = arrays["flow"][1:]-arrays["truth"][1:]
    edge = arrays["physical_edge"]
    interior = ~arrays["window_edge"] & ~edge
    if not interior.any():
        raise ValueError("Fit record has no uncontaminated interior")
    failed, centre = frame_failures(error, interior)
    epe = np.linalg.norm(error, axis=-1)
    excluded = np.zeros_like(epe, dtype=bool)
    events = []
    available_radii = {}
    for frame in np.flatnonzero(~failed):
        for box, region, size in components((epe[frame] > FAILURE) & interior):
            if size < 4:
                continue
            vectors = error[frame][box][region]
            shift = np.median(vectors, axis=0)
            if np.linalg.norm(shift) <= FAILURE or (np.linalg.norm(vectors-shift, axis=-1) <= 1.5).mean() < .6:
                continue
            excluded[frame][box] |= region
            point = region_position(box, region)
            radius = max(1, min(16, round((np.sqrt(size)-1)/2)))
            if radius not in available_radii:
                available_radii[radius] = square_support(interior, radius)
            if not available_radii[radius][point]:
                continue
            phase = arrays["periodic_score"][point] >= PERIODIC_SCORE
            locked = bool(phase and phase_match(shift, arrays["period_vector"][point]))
            events.append((frame, point, radius, shift, bool(phase), locked))
    good = (interior | edge) & ~failed[:, None, None] & ~excluded
    for frame in np.flatnonzero(~failed):
        support = good[frame] & interior
        centre[frame] = error[frame][support].mean(0) if support.any() else np.nan
    return error, epe, interior, failed, centre, good, events


def square_support(interior, radius):
    from scipy.ndimage import minimum_filter

    return minimum_filter(interior, size=2*radius+1, mode="constant")


def ordered_pairs(lag, axis):
    first, second = [slice(None)]*3, [slice(None)]*3
    first[axis], second[axis] = slice(lag, None), slice(None, -lag)
    return tuple(first), tuple(second)


FIT_LAGS = (1, 2, 4, 8, 16)


def spatial_observations(residual, good, rms, transform, motion):
    """Observe centred products and predict them after the same finite-window centring."""
    from scipy.ndimage import correlate1d

    sides = (1, *SPATIAL_SIDES)
    stats = np.zeros((2, len(FIT_LAGS), 2+len(sides)), dtype=np.float64)
    matrix = transform*rms[..., None, None]
    size = np.maximum(1, good.sum((1, 2), keepdims=True))
    mix_diag = (2*rms**2-np.square(matrix).sum((-1, -2))).clip(0.)*good
    mean_transform = np.where(good[..., None, None], matrix, 0.)/size[..., None, None]
    mean_variances = []
    covariances = []
    for side in sides:
        axis = np.arange(1-side, side)
        kernel = 1-np.abs(axis)/side
        nearby = correlate1d(correlate1d(mean_transform, kernel, axis=1, mode="constant"),
                             kernel, axis=2, mode="constant")
        cov = (nearby*matrix).sum((-1, -2))+mix_diag/size
        var_mean = np.sum(cov*good, axis=(1, 2), keepdims=True)/size
        mean_diag = (nearby*matrix).sum(-1)+mix_diag[..., None]/(2*size[..., None])
        mean_variances.append((mean_diag*good[..., None]).sum((1, 2))/size.reshape(-1, 1))
        covariances.append((cov, var_mean))
    dominant_x = np.abs(motion[:, 0]) >= np.abs(motion[:, 1])
    for index, lag in enumerate(FIT_LAGS):
        for axis in (1, 2):
            first, second = ordered_pairs(lag, axis)
            available = good[first] & good[second]
            left, right = first[1:], second[1:]
            transform_inner = (transform[left]*transform[right]).sum((-1, -2))
            scale = rms[left]*rms[right]
            expected = [max(0, 1-lag/side)*transform_inner - (cov[first]+cov[second]-var)/scale
                        for side, (cov, var) in zip(sides, covariances)]
            for direction, frames in enumerate((dominant_x == (axis == 2), dominant_x != (axis == 2))):
                select = available & frames[:, None, None]
                a, b = residual[first][select], residual[second][select]
                stats[direction, index] += ((a*b).sum(dtype=np.float64), len(a),
                                            *(value[select].sum(dtype=np.float64) for value in expected))
    return stats, np.asarray(mean_variances)


def mixture_transform(arrays, parameters):
    local = parameters["local"]
    texture = np.searchsorted(TEXTURE_CUTS, arrays["strength"], side="right")
    fallback = parameters.get("fallback", {}).get("local")
    if fallback is not None:
        texture = np.asarray([row["target"] for row in fallback])[texture]
    variance = np.asarray(local["variance"])[texture]
    anisotropy = np.asarray(local["anisotropy"])[texture]*arrays["coherence"][..., None]
    tail = np.asarray(local["tail_probability"])[texture]
    weights = np.stack((1-tail, tail), -1)
    rms = np.sqrt((variance*weights).sum(-1)).clip(1e-6)
    normal = arrays["normal"]
    ns = (np.sqrt(variance*(1-anisotropy))*weights).sum(-1)/rms
    ts = (np.sqrt(variance*(1+anisotropy))*weights).sum(-1)/rms
    root = ts[..., None, None]*np.eye(2)+(ns-ts)[..., None, None]*normal[..., None]*normal[..., None, :]
    return rms, root


def fit_addressed_spatial(stats):
    from scipy.optimize import nnls

    observed, counts, white, *basis = stats.transpose(2, 0, 1)
    weight = np.sqrt(counts).clip(1)
    matrix = ((np.stack(basis, -1)-white[..., None])/weight[..., None]).reshape(-1, len(SPATIAL_SIDES))
    target = ((observed-white)/weight).ravel()
    if not counts.any():
        values = np.zeros(len(SPATIAL_SIDES))
    else:
        values, _ = nnls(matrix, target)
    if values.sum() > 1:
        values /= values.sum()
    if values.sum() < .03:
        values[:] = 0.
    return dict(enabled=bool(values.any()), sides=list(SPATIAL_SIDES), weights=[1-float(values.sum()), *values.tolist()])


def frame_count_fit(indices, outcomes, probabilities):
    observed = np.bincount(np.asarray(outcomes).sum(1), minlength=7).astype(float)
    independent, common = np.zeros(7), np.zeros(7)
    for row in probabilities[np.asarray(indices)]:
        mass = np.array([1.])
        for probability in row:
            mass = np.convolve(mass, [1-probability, probability])
        independent += mass
        common += np.diff(np.r_[0., np.sort(1-row), 1.])
    direction = common-independent
    mixing = float(np.clip(np.dot(observed-independent, direction)/max(1e-12, np.dot(direction, direction)), 0, 1))
    if sum(observed[2:]) < 10 or mixing < .05:
        mixing = 0.
    fitted = independent+mixing*direction
    return mixing, dict(observed=observed.tolist(), independent=independent.tolist(), fitted=fitted.tolist(),
                        independent_squared_error=float(np.square(observed-independent).sum()),
                        fitted_squared_error=float(np.square(observed-fitted).sum()),
                        shared_probability=mixing)


def confidence_observations(arrays, epe, interior):
    physical = arrays["physical_edge"]
    eligible = (interior | physical) & arrays.get("reference_core", True)
    index = tensor_class(confidence_class, arrays["strength"], epe, arrays["mismatch"][1:], physical)
    hist = (arrays["content_hist"] if "content_hist" in arrays else arrays["hist"])[1:]
    available = hist.sum(-1, dtype=np.int64)
    keep = eligible & (available > 0)
    fractions = hist[..., (0, -1)]/np.maximum(1, available[..., None])
    state = np.searchsorted((.25, .95), fractions[..., 1], side="right")
    return index, hist, fractions, state, keep


def confidence_parents(index):
    return sorted(range(CONFIDENCE_CLASSES), key=lambda other: (index//30 != other//30,
                  abs(index%30//6-other%30//6), abs(index%6-other%6)))


def confidence_tables(states, cells, atoms, state_bursts, continuous_blocks, continuous_bursts, catalog):
    state_prior = states.copy()
    histograms = cells.copy()
    atom_targets, continuous_targets = np.zeros_like(states, dtype=int), np.zeros_like(states, dtype=int)
    continuous_supported = np.zeros_like(states, dtype=bool)
    lineage = []
    for state in range(STATES):
        for name, counts, bursts, targets in (
            ("atom", states[:, state], state_bursts[:, state], atom_targets),
            ("continuous", continuous_blocks[:, state], continuous_bursts[:, state], continuous_targets),
        ):
            adequate = (counts >= 32) & (bursts >= 3)
            pooled = not adequate.any() and counts.sum() >= 32 and bursts.max() >= 3
            representative = int(np.argmax(counts))
            if pooled:
                adequate[representative] = True
                if name == "atom":
                    atoms[representative*STATES+state] = [
                        row for index in range(CONFIDENCE_CLASSES) for row in atoms[index*STATES+state]]
                else:
                    histograms[representative, state, 1:-1] = cells[:, state, 1:-1].sum(0)
            if not adequate.any():
                if name == "atom":
                    state_prior[:, state] = 0
                else:
                    histograms[:, state, 1:-1] = 0
            for index in range(CONFIDENCE_CLASSES):
                target = next((parent for parent in confidence_parents(index) if adequate[parent]), index)
                targets[index, state] = target
                if name == "continuous":
                    continuous_supported[index, state] = adequate[target]
                lineage.append(dict(kind=name, condition=index, state=state, blocks=int(counts[index]),
                                    bursts=int(bursts[index]), target=int(target) if adequate[target] else None,
                                    pooled=bool(pooled and target == representative)))
    fallback = fallback_table(state_prior.sum(1).astype(int), 32, confidence_parents)
    default = state_prior.sum(0)
    if not default.any():
        default[-1] = 1
    state_prior[state_prior.sum(1) == 0] = default
    confidence = dict(enabled=bool(cells.sum() > cells[..., -1].sum() and any(row["target"] is not None
                           for row in lineage if row["kind"] == "atom")),
                      state_cdf=cdf(state_prior), cell_cdf=cdf(histograms+1e-8),
                      atom_target=atom_targets.tolist(), continuous_target=continuous_targets.tolist(),
                      continuous_supported=continuous_supported.tolist())
    confidence["atom_catalogs"] = [[catalog(atoms[index*STATES+state],
        [[0., (0., .5, 1.)[state]]], maximum=64) for state in range(STATES)] for index in range(CONFIDENCE_CLASSES)]
    return confidence, fallback, lineage


def region_replay(get_records, parameters, bursts):
    """Calibrate detectable centre count using the same ROI and detector."""
    if not parameters["region"]["enabled"]:
        return None
    count = np.zeros((2, 2), dtype=np.int64)
    selected = set(np.linspace(0, bursts-1, min(48, bursts), dtype=int))
    draws = {**parameters, "confidence": {"enabled": False}}
    for slot, arrays in enumerate(get_records()):
        if slot not in selected:
            continue
        structure = {key: torch.from_numpy(arrays[key])[None] for key in ("strength", "coherence", "normal")}
        truth = torch.from_numpy(arrays["truth"])[None]
        features = features_from_record(arrays)
        native = residual_record(arrays)[-1]
        simulated = sample_registration(truth, structure, features=features, seed=86039+slot,
                                        source_origin=arrays.get("fit_source_origin", (0, 0)),
                                        parameters=draws, return_reliability=False)["flow"][0].numpy()
        modeled = residual_record(dict(arrays, flow=simulated))[-1]
        for side, rows in enumerate((native, modeled)):
            for event in rows:
                count[side, int(event[-1])] += 1
    observed, simulated = count.sum(1)
    correction = float(np.clip(observed/simulated, .5, 2.)) if min(observed, simulated) >= 10 else 1.
    region = parameters["region"]
    region["rates"] = np.clip(np.asarray(region["rates"])*correction, 0, 1).tolist()
    return dict(bursts=len(selected), observed_ordinary_and_locked=count[0].tolist(),
                modeled_ordinary_and_locked=count[1].tolist(), rate_correction=correction)


def fit_records(get_records):
    rng = np.random.default_rng(716)
    fault_counts = np.zeros((2, 4*(len(SHIFT_CUTS)+1)), dtype=np.int64)
    training = [[] for _ in range(len(TEXTURE_CUTS)+1)]
    region_counts, region_exposure = np.zeros(8), np.zeros(8)
    frame_vectors, regions, phase_radii, centres = [[] for _ in range(16)], [], [], []
    frame_indices, frame_outcomes = [], []
    failed_energy, failed_blocks = np.zeros(len(training)), np.zeros(len(training))
    periodic_count, phase_count = 0, 0
    frame_bursts, region_bursts = 0, 0
    states = np.zeros((CONFIDENCE_CLASSES, STATES), np.float64)
    cells = np.zeros((*states.shape, CONFIDENCE_BINS+2), np.float64)
    state_bursts = np.zeros_like(states, dtype=int)
    continuous_blocks, continuous_bursts = np.zeros_like(state_bursts), np.zeros_like(state_bursts)
    confidence_support = defaultdict(int)
    atoms = defaultdict(list)
    atom_moments = np.zeros((CONFIDENCE_CLASSES, 3))
    for arrays in get_records():
        error, epe, interior, failed, centre, good, events = residual_record(arrays)
        frame_bursts += bool(failed.any())
        strength, coherence, normal = (arrays[key] for key in ("strength", "coherence", "normal"))
        translation, jump = arrays["window_translation"][1:], arrays["jump_frames"][1:]
        class_frame = tensor_class(frame_class, translation, jump, strength)
        fault_counts[0] += np.bincount(class_frame, minlength=fault_counts.shape[1])
        fault_counts[1] += np.bincount(class_frame[failed], minlength=fault_counts.shape[1])
        frame_indices.append(class_frame)
        frame_outcomes.append(failed)
        axis = motion_basis(torch.from_numpy(translation)).numpy()
        for frame in np.flatnonzero(failed):
            frame_vectors[class_frame[frame]].append(np.stack(projections(centre[frame], axis[frame])))
            texture = np.searchsorted(TEXTURE_CUTS, strength[interior], side="right")
            failed_energy += np.bincount(texture, weights=np.square(error[frame, interior]-centre[frame]).sum(-1),
                                         minlength=len(training))
            failed_blocks += np.bincount(texture, minlength=len(training))
        centres.append(np.where(failed[:, None], np.nan, centre))
        centre_clean = np.nan_to_num(centre)
        region_category = tensor_class(region_class, strength, arrays["mismatch"][1:], arrays["periodic_score"])
        unaffected = interior & ~failed[:, None, None]
        region_exposure += np.bincount(region_category[unaffected], minlength=8)
        for frame, (row, col), radius, shift, periodic, locked in events:
            region_counts[region_category[frame, row, col]] += 1
            periodic_count += periodic
            phase_count += locked
            if locked:
                phase_radii.append([radius, radius])
            else:
                regions.append([radius, radius, *shift])
        region_bursts += bool(events)
        residual = error - centre_clean[:, None, None]
        en, et = projections(residual, normal)
        texture = np.searchsorted(TEXTURE_CUTS, strength, side="right")
        core = good & interior
        for index in range(len(training)):
            select = core & (texture == index)
            match = np.column_stack((en[select], et[select], np.broadcast_to(coherence, epe.shape)[select]))
            if len(match):
                training[index].append(match[rng.choice(len(match), min(256, len(match)), replace=False)])
        index, hist, fractions, block_state, keep = confidence_observations(arrays, epe, interior)
        keys = index[keep]*STATES + block_state[keep]
        selected_hist = hist[keep]
        fraction = fractions[keep]
        state_counts = np.bincount(keys, minlength=states.size).reshape(states.shape)
        continuous_counts = np.bincount(keys[selected_hist[:, 1:-1].any(1)],
                                        minlength=states.size).reshape(states.shape)
        states += state_counts
        state_bursts += state_counts > 0
        continuous_blocks += continuous_counts
        continuous_bursts += continuous_counts > 0
        for name, count in arrays.get("content_support", {}).items():
            confidence_support[name] += count
        for column in range(hist.shape[-1]):
            cells[..., column] += np.bincount(keys, weights=selected_hist[:, column], minlength=states.size).reshape(states.shape)
        for column, values in enumerate((np.ones(len(keys)), fraction[:, 0], fraction[:, 0]**2)):
            atom_moments[:, column] += np.bincount(index[keep], weights=values, minlength=CONFIDENCE_CLASSES)
        for key in np.unique(keys):
            rows = fraction[keys == key]
            atoms[int(key)].extend(rows[rng.choice(len(rows), min(12, len(rows)), replace=False)].tolist())
    if not centres or not any(training):
        raise ValueError("No usable fit observations")
    local_counts = np.asarray([sum(map(len, group)) for group in training])
    fallback = {"local": fallback_table(local_counts, 100,
                lambda index: sorted(range(len(training)), key=lambda other: abs(other-index)))}
    fits = []
    for index, entry in enumerate(fallback["local"]):
        if entry["target"] != index:
            fits.append(([1., 1.], [0., 0.], 0.))
            continue
        rows = np.concatenate(training[index])
        if len(rows) > 60_000:
            rows = rows[rng.choice(len(rows), 60_000, replace=False)]
        fits.append(fit_mixture(*rows.T))
    variance, anisotropy, probability = (np.asarray(values).tolist() for values in zip(*fits))
    def catalog(rows, default, maximum=128):
        if len(rows) > maximum:
            return np.asarray(rows)[rng.choice(len(rows), maximum, replace=False)].tolist()
        return np.asarray(rows if len(rows) else default).tolist()

    frame_events = fault_counts[1]
    fallback["frame"] = fallback_table(frame_events, 10, lambda index: sorted(range(16), key=lambda other: (
        index//8 != other//8, abs(index%4-other%4), index//4 != other//4)))
    frame_rate = frame_events/np.maximum(1, fault_counts[0])
    pooled_frames = frame_events.sum() >= 10 and frame_bursts >= 3
    targets = np.asarray([row["target"] for row in fallback["frame"]])
    if pooled_frames:
        for parent in np.unique(targets):
            pool = targets == parent
            frame_rate[parent] = frame_events[pool].sum()/max(1, fault_counts[0, pool].sum())
            if len(frame_vectors[parent]) < 10:
                frame_vectors[parent] = [vector for index in np.flatnonzero(pool) for vector in frame_vectors[index]]
    shared, count_fit = frame_count_fit(frame_indices, frame_outcomes, frame_rate[targets])
    rates = region_counts/np.maximum(1., region_exposure)
    fallback["region"] = fallback_table(region_counts, 10, lambda index: sorted(range(8), key=lambda other: (
        ((index ^ other) & 4) != 0, (index ^ other).bit_count())))
    if region_counts.sum() >= 10 and region_counts.max() < 10:
        rates[fallback["region"][0]["target"]] = region_counts.sum()/max(1., region_exposure.sum())
    confidence, fallback["confidence"], confidence_lineage = confidence_tables(
        states, cells, atoms, state_bursts, continuous_blocks, continuous_bursts, catalog)
    parameters = dict(schema=SCHEMA, sampler_version=SAMPLER_VERSION,
                      local=dict(enabled=bool(any(np.max(fits[row["target"]][0]) > 1e-8 for row in fallback["local"])),
                                 variance=variance, anisotropy=anisotropy, tail_probability=probability),
                      bias=dict(enabled=False, mean=[[0., 0.]]*6, shared_sd=[0., 0.], frame_sd=[0., 0.]),
                      fallback=fallback,
                      frame=dict(enabled=bool(pooled_frames), probability=frame_rate.tolist(), vectors=[[0., 0.]],
                                 vector_catalogs=[catalog(group, [[0., 0.]]) for group in frame_vectors],
                                 shared_probability=shared),
                      region=dict(enabled=bool((len(regions) >= 10 or phase_count >= 10) and region_bursts >= 3),
                                  rates=rates.tolist(), regions=catalog(regions if len(regions) >= 10 else [], [[1, 1, 0., 0.]]),
                                  phase_radii=catalog(phase_radii, [[1, 1]]),
                                  phase_probability=float(phase_count/periodic_count) if phase_count >= 10 else 0.),
                      confidence=confidence)
    spatial_stats = np.zeros((2, len(FIT_LAGS), 3+len(SPATIAL_SIDES)))
    edge_stats, confidence_pairs = np.zeros((2, 2)), np.zeros(3)
    centre_variance = []
    detectable_exposure = np.zeros(8)
    region = parameters["region"]
    normal_radii = np.bincount([round(row[0]) for row in region["regions"]], minlength=17)
    phase_hist = np.bincount([round(row[0]) for row in region["phase_radii"]], minlength=17)
    normal_radii = normal_radii/normal_radii.sum() if len(regions) >= 10 else normal_radii*0.
    phase_hist = phase_hist/phase_hist.sum()
    means = atom_moments[:, 1]/np.maximum(1, atom_moments[:, 0])
    sd = np.sqrt(np.maximum(0., atom_moments[:, 2]/np.maximum(1, atom_moments[:, 0])-means**2))
    for arrays in get_records():
        error, epe, interior, failed, centre, good, _ = residual_record(arrays)
        rms, transform = mixture_transform(arrays, parameters)
        residual = (error-np.nan_to_num(centre)[:, None, None])/rms[..., None]
        stats, centre_floor = spatial_observations(residual, good & interior, rms, transform,
                                                   arrays["window_translation"][1:])
        spatial_stats += stats
        centre_variance.append(centre_floor)
        for index, mask in enumerate((interior, arrays["physical_edge"])):
            select = good & mask
            edge_stats[index] += (np.square(residual[select]).sum(dtype=np.float64), select.sum())
        if region["enabled"]:
            classes = tensor_class(region_class, arrays["strength"], arrays["mismatch"][1:], arrays["periodic_score"])
            for radius in np.flatnonzero(normal_radii+phase_hist*region["phase_probability"]):
                support = ~failed[:, None, None] & square_support(interior, int(radius))
                eligible = np.bincount(classes[support], minlength=8)
                rates_at_radius = np.full(8, normal_radii[radius])
                lock = region["phase_probability"]
                rates_at_radius[4:] = (1-lock)*normal_radii[radius]+lock*phase_hist[radius]
                detectable_exposure += eligible*rates_at_radius
        index, _, fractions, _, keep = confidence_observations(arrays, epe, interior)
        standardized = (fractions[..., 0]-means[index])/np.maximum(sd[index], 1e-6)
        first, second = ordered_pairs(1, 2)
        select = (keep[first] & keep[second] & (index[first] == index[second])
                  & (sd[index[first]] > 1e-4))
        left, right = standardized[first][select], standardized[second][select]
        confidence_pairs += ((left*right).sum(dtype=np.float64), (.5*(left**2+right**2)).sum(dtype=np.float64), len(left))
    parameters["spatial"] = fit_addressed_spatial(spatial_stats)
    weights = np.asarray(parameters["spatial"]["weights"])
    variance_floor = np.einsum("s,bsfd->bfd", weights, np.asarray(centre_variance))
    centre_support = np.isfinite(centres)
    local_centre_variance = (variance_floor*centre_support).sum(0)/np.maximum(1, centre_support.sum(0))
    parameters["bias"] = estimate_bias(centres, local_centre_variance)
    if min(edge_stats[:, 1]) >= 1000 and min(edge_stats[:, 0]) > 0:
        parameters["local"]["edge_scale"] = float(np.clip(np.sqrt(
            (edge_stats[1, 0]/edge_stats[1, 1])/(edge_stats[0, 0]/edge_stats[0, 1])), .5, 3.))
    if region["enabled"]:
        targets = np.asarray([row["target"] for row in fallback["region"]])
        for target in np.unique(targets):
            pool = targets == target
            region["rates"][target] = float(min(1., region_counts[pool].sum()/max(1., detectable_exposure[pool].sum())))
    if frame_events.sum() >= 10 and parameters["local"]["enabled"]:
        component_variance = np.asarray(variance)[[row["target"] for row in fallback["local"]]]
        mix = np.asarray(probability)[[row["target"] for row in fallback["local"]]]
        marginal = ((1-mix)*component_variance[:, 0]+mix*component_variance[:, 1])
        parameters["frame"]["residual_scale"] = float(np.sqrt((failed_energy/marginal).sum()/(2*failed_blocks.sum())))
    confidence["adjacent_share"] = float(np.clip(2*confidence_pairs[0]/max(1., confidence_pairs[1]), 0, 1))
    if confidence_pairs[2] < 1000 or confidence["adjacent_share"] < .05:
        confidence["adjacent_share"] = 0.
    replay = region_replay(get_records, parameters, len(centres))
    support = (("frame_failure", pooled_frames, int(frame_events.sum()), "Needs 10 frames in at least three bursts"),
               ("frame_failure_residual", "residual_scale" in parameters["frame"], int(frame_events.sum()),
                "Needs 10 frames and nonzero baseline local variance"),
               ("ordinary_regions", len(regions) >= 10 and region["enabled"], len(regions),
                "Needs 10 events and at least three region-failure bursts"),
               ("phase_lock", phase_count >= 10 and region["enabled"], int(phase_count),
                "Needs 10 phase-locked events and at least three region-failure bursts"),
               ("correlated_frame_failure", shared > 0, int(sum(count_fit["observed"][2:])),
                "Needs 10 multiple-failure bursts and a fitted shared fraction of at least 0.05"),
               ("adjacent_zero_atoms", confidence["adjacent_share"] > 0, int(confidence_pairs[2]),
                "Needs 1000 matched horizontal pairs and a fitted share of at least 0.05"))
    unmodeled = [dict(component=name, samples=samples, reason=reason)
                 for name, enabled, samples, reason in support if not enabled]
    report = dict(bursts=len(centres), local_fit_samples=[sum(map(len, group)) for group in training],
                  spatial_pair_sums=spatial_stats.tolist(), lags=FIT_LAGS,
                  bias_local_centre_variance=local_centre_variance.tolist(),
                  frame_events=fault_counts.tolist(), frame_failure_bursts=frame_bursts, frame_count_fit=count_fit,
                  region_centres=region_counts.tolist(), region_failure_bursts=region_bursts,
                  region_replay=replay,
                  region_exposure=region_exposure.tolist(), detectable_phase_candidates=int(periodic_count),
                  detectable_region_exposure=detectable_exposure.tolist(), failed_frame_residual_blocks=int(failed_blocks.sum()),
                  phase_matches=int(phase_count), physical_edge_samples=edge_stats[:, 1].astype(int).tolist(),
                  confidence_blocks=int(states.sum()), confidence_content_support=dict(confidence_support),
                  confidence_state_fallback=confidence_lineage, fallback=fallback, unmodeled=unmodeled)
    return parameters, report


def fit_command(args):
    paths, manifest = record_paths(args.records, "fit", allow_partial=args.allow_partial)
    results = getattr(args, "results", None)

    def records():
        for path in paths:
            meta, arrays, _ = read_record(path, inset=args.inset, results=results)
            yield dict(arrays, fit_source_origin=tuple(meta["source_origin"]))

    parameters, report = fit_records(records)
    native_stats = defaultdict(lambda: np.zeros((3, 2, 2*(len(TEXTURE_CUTS)+1), 5)))
    model_stats = defaultdict(lambda: np.zeros((3, 2, 2*(len(TEXTURE_CUTS)+1), 5)))
    for path in paths:
        row, arrays, _ = read_record(path, inset=args.inset, results=results)
        modeled = simulate_record(arrays, row, parameters)
        group = row["recipe"]+"/"+row["light"]
        epe = np.linalg.norm(arrays["flow"][1:]-arrays["truth"][1:], axis=-1)
        hist, _ = content_confidence(arrays, reliability=modeled["reliability"], flow=modeled["flow"],
                                     origin=row["source_origin"], full_size=row["full_size"])
        native_stats[group] += confidence_sensitivity(arrays, arrays["content_hist"][1:], epe)
        model_stats[group] += confidence_sensitivity(arrays, hist[1:], np.linalg.norm(modeled["error"][1:], axis=-1))
    report["sensitivity_in_sample"] = {group: sensitivity_report(native_stats[group], model_stats[group])
                                        for group in native_stats}
    parameters.update(record_manifest_sha256=sha(args.records / "manifest.json"),
                      acquisition_calibration=manifest["calibration"], partial=bool(args.allow_partial),
                      fit_receipt_sha256=sha(args.records/"complete.json") if not args.allow_partial else None,
                      inset=args.inset,
                      trusted_div2k_sha256=manifest["trusted_div2k_sha256"],
                      provenance=dict(fit_seed_interval=INTERVALS["fit"], fit_bursts=len(paths), source_partition="train",
                                      reason="在没有 Metal 的训练环境中生成前端配准误差和置信度",
                                      iteration_value="可按同一记录口径重新拟合并验收",
                                      consumer="n7.registration.model_registration"))
    validate_calibration(parameters)
    write_json(args.output / "registration.json", parameters)
    write_json(args.output / "fit-report.json", report)
    print(f"fit: {len(paths)} bursts, {args.output/'registration.json'}")


class BlockMetrics:
    """Pooled exact EPE quantiles and streaming projected first/second moments."""

    def __init__(self):
        self.epe = []
        self.bursts = 0
        self.moments = np.zeros((2, 2), dtype=np.float64)
        self.atoms = np.zeros(3, dtype=np.int64)

    def update(self, epe, normal, tangent, counts):
        if not len(epe):
            return
        self.epe.append(epe)
        self.bursts += 1
        for index, value in enumerate((normal, tangent)):
            value = value.astype(np.float64)
            self.moments[index] += (value.sum(), np.square(value).sum())
        self.atoms += (counts[:, 0].sum(dtype=np.int64), counts[:, 1].sum(dtype=np.int64),
                       counts[epe > FAILURE, 1].sum(dtype=np.int64))

    def values(self):
        if not self.epe:
            return dict(blocks=0, bursts=0, **{key: None for key in ("normal_sd", "tangent_sd", "p50", "p95", "p99",
                                                           "confidence_zero", "confidence_one", "joint_one_epe_gt2")})
        data = np.concatenate(self.epe)
        count = len(data)
        variance = self.moments[:, 1]/count - np.square(self.moments[:, 0]/count)
        normal, tangent = np.sqrt(np.maximum(variance, 0))
        p50, p95, p99 = np.quantile(data, [.5, .95, .99])
        zero, one, joint = self.atoms/(64*count)
        return dict(blocks=count, bursts=self.bursts, normal_sd=float(normal), tangent_sd=float(tangent),
                    p50=float(p50), p95=float(p95), p99=float(p99), confidence_zero=float(zero),
                    confidence_one=float(one), joint_one_epe_gt2=float(joint))


AREA_CUTS = (2, 4, 16, 64, 256)


def failure_areas(error, interior, failed=None):
    if failed is None:
        failed, _ = frame_failures(error, interior)
    epe = np.linalg.norm(error, axis=-1)
    areas = [area for frame in np.flatnonzero(~failed)
             for _, _, area in components((epe[frame] > FAILURE) & interior)]
    return failed, areas


class SpatialMetrics:
    def __init__(self):
        self.lag = LagMoments()
        self.frames = self.failed_frames = self.bursts = self.failed_bursts = 0
        self.blocks = self.failed_area = 0
        self.areas = []
        self.centres = []
        self.periodic_faults = self.phase_matches = 0

    def update(self, error, keep, periodic_score=None, period_vector=None):
        good = np.broadcast_to(keep, error.shape[:-1])
        self.lag.update(np.clip(error, -3., 3.), good)
        failed, centre = frame_failures(error, keep)
        areas = []
        epe = np.linalg.norm(error, axis=-1)
        for frame in np.flatnonzero(~failed):
            for box, region, area in components((epe[frame] > FAILURE) & keep):
                areas.append(area)
                if area < 4 or periodic_score is None:
                    continue
                centre_y, centre_x = region_position(box, region)
                if periodic_score[centre_y, centre_x] >= PERIODIC_SCORE:
                    vectors = error[frame][box][region]
                    shift = np.median(vectors, axis=0)
                    if np.linalg.norm(shift) > FAILURE and (np.linalg.norm(vectors-shift, axis=-1) <= 1.5).mean() >= .6:
                        self.periodic_faults += 1
                        self.phase_matches += phase_match(shift, period_vector[centre_y, centre_x])
        centre[failed] = np.nan
        self.centres.append(centre)
        self.frames += len(failed)
        self.failed_frames += int(failed.sum())
        self.bursts += 1
        self.failed_bursts += bool(failed.any())
        self.blocks += int(keep.sum())*int((~failed).sum())
        self.failed_area += sum(areas)
        self.areas.extend(areas)

    def values(self):
        area = np.asarray(self.areas, dtype=np.int64)
        histogram = np.bincount(np.searchsorted(AREA_CUTS, area, side="right"), minlength=len(AREA_CUTS)+1)
        zero_event_upper = 1 - .05**(1/self.bursts) if self.bursts and not self.failed_bursts else None
        lag = []
        if self.centres:
            centres = np.asarray(self.centres)
            for first in range(centres.shape[1]-1):
                before, after = centres[:, first], centres[:, first+1]
                valid = np.isfinite(before).all(-1) & np.isfinite(after).all(-1)
                value = correlation(before[valid], after[valid])
                if value is not None:
                    lag.append(value)
        return dict(bursts=self.bursts, frames=self.frames, failed_frames=self.failed_frames,
                    frame_failure=self.failed_frames/self.frames if self.frames else None, failed_bursts=self.failed_bursts,
                    zero_failure_burst_upper95=zero_event_upper,
                    region_area=self.failed_area/self.blocks if self.blocks else None,
                    region_count=len(area), region_median=float(np.median(area)) if len(area) else None,
                    region_p95=float(np.quantile(area, .95)) if len(area) else None,
                    frame_centre_lag1=float(np.mean(lag)) if lag else None,
                    region_sizes=histogram.tolist(), periodic_faults=self.periodic_faults,
                    phase_matches=self.phase_matches,
                    **dict(zip(("lag1", "lag2", "lag4"), self.lag.values())))


def agreement(frontend, model, *, relative, absolute):
    valid = frontend is not None and model is not None
    delta = abs(frontend-model) if valid else None
    return dict(frontend=frontend, model=model, abs_delta=delta,
                relative_delta=delta/abs(frontend) if valid and frontend != 0 else None,
                tolerance=max(absolute, relative*abs(frontend)) if valid else None,
                passed=bool(valid and delta <= max(absolute, relative*abs(frontend))),
                status=("pass" if delta <= max(absolute, relative*abs(frontend)) else "fail") if valid else "undetermined")


def block_agreement(frontend, model, *, minimum=MIN_BURSTS):
    native, simulated = frontend.values(), model.values()
    metrics = {}
    for key in native.keys() - {"blocks", "bursts"}:
        if key == "joint_one_epe_gt2":
            tolerance = (.35, .01)
        elif key.startswith("confidence"):
            tolerance = (0., .06)
        else:
            tolerance = (.35 if key == "p99" else .25, .035)
        metrics[key] = agreement(native[key], simulated[key], relative=tolerance[0], absolute=tolerance[1])
    return dict(blocks=native["blocks"], bursts=native["bursts"],
                status="evaluated" if native["blocks"] >= 1000 and native["bursts"] >= minimum else "undetermined",
                metrics=metrics)


def confidence_bin_histograms(arrays, epe, hist):
    classes, hist, _, state, keep = confidence_observations(
        dict(arrays, content_hist=hist), epe, ~arrays["window_edge"] & ~arrays["physical_edge"])
    codes = classes[keep]*STATES + state[keep]
    counts = np.bincount(codes, minlength=CONFIDENCE_CLASSES*STATES).reshape(CONFIDENCE_CLASSES, STATES)
    cells = np.stack([np.bincount(codes, weights=values, minlength=counts.size)
                      for values in hist[keep].T], -1).reshape(*counts.shape, CONFIDENCE_BINS+2)
    return counts, cells.astype(np.int64)


def confidence_support_report(blocks, bursts, histograms, parameters):
    rows = []
    fallback = parameters.get("fallback", {}).get("confidence")
    confidence = parameters["confidence"]
    for index, state in product(range(CONFIDENCE_CLASSES), range(STATES)):
        parent = fallback[index]["target"] if fallback else index
        counts = histograms[:, index, state]
        totals = counts.sum(-1)
        frequencies = counts/np.maximum(1, totals[:, None])
        adequate = min(bursts[:, index, state]) >= MIN_BURSTS
        continuous_supported = confidence.get("continuous_supported")
        continuous_target = confidence["continuous_target"][parent][state] if "continuous_target" in confidence else parent
        rows.append(dict(condition=index, state=state, prior_target=parent,
                         atom_target=confidence["atom_target"][parent][state] if "atom_target" in confidence else parent,
                         continuous_target=continuous_target
                         if continuous_supported is None or continuous_supported[parent][state] else None,
                         frontend_blocks=int(blocks[0, index, state]),
                         model_blocks=int(blocks[1, index, state]), frontend_bursts=int(bursts[0, index, state]),
                         model_bursts=int(bursts[1, index, state]), required=False,
                         frontend_histogram=counts[0].tolist(), model_histogram=counts[1].tolist(),
                         total_variation=float(.5*np.abs(frequencies[0]-frequencies[1]).sum()) if adequate else None,
                         status="evaluated" if adequate else "undetermined"))
    return rows


def spatial_agreement(frontend, model):
    native, simulated = frontend.values(), model.values()
    metrics = {key: agreement(native[key], simulated[key], relative=.35 if key in ("frame_failure", "region_area") else 0.,
                              absolute=.12 if key.startswith("lag") else .02)
               for key in ("lag1", "lag2", "lag4", "frame_failure", "region_area")}
    metrics["frame_centre_lag1"] = agreement(native["frame_centre_lag1"], simulated["frame_centre_lag1"],
                                            relative=0., absolute=.22)
    if native["region_count"] >= 10 or simulated["region_count"] >= 10:
        left, right = (np.asarray(row["region_sizes"])/max(1, row["region_count"]) for row in (native, simulated))
        distance = float(.5*np.abs(left-right).sum()) if min(native["region_count"], simulated["region_count"]) else 1.
        both_observed = min(native["region_count"], simulated["region_count"]) >= 10
        metrics["region_size_tv"] = dict(value=distance, tolerance=.20, passed=bool(both_observed and distance <= .20),
                                         status=("pass" if distance <= .20 else "fail") if both_observed else "undetermined")
    else:
        metrics["region_size_tv"] = dict(status="undetermined", passed=False)
    if min(native["periodic_faults"], simulated["periodic_faults"]) >= 10:
        left, right = (row["phase_matches"]/row["periodic_faults"] if row["periodic_faults"] else None
                       for row in (native, simulated))
        metrics["periodic_phase_match"] = agreement(left, right, relative=.35, absolute=.12)
    else:
        metrics["periodic_phase_match"] = dict(status="undetermined", passed=False)
    return dict(frontend=native, model=simulated, metrics=metrics)


def assemble_crop(capture, flow, reliability, recipe, *, offset_correction=True, parameters=None, parameter_sha=None):
    from n7.simulate import N7Simulator, SimulatorConfig

    side = capture["raw"].shape[-1]
    core = capture["metadata"]["core_size"]
    context = (side-core)//2
    config = SimulatorConfig(native_size=core, context=context, full_size=capture["full_size"],
                             source_origin=capture["source_origin"], recipe=recipe, offset_correction=offset_correction)
    simulator = N7Simulator(config, registration_calibration=parameters, registration_calibration_sha256=parameter_sha)
    if flow is None:
        return simulator.assemble(capture, provider="model")
    return simulator.assemble(capture, provider="external", flow=flow[None], reliability=reliability[None])


def downstream_core(capture, acquisition_size, acquisition_origin):
    shape = tuple(axis//2 for axis in capture["raw"].shape[-2:])
    core = reference_core(shape, capture["source_origin"], acquisition_origin, acquisition_size,
                          capture["full_size"], step=2)
    top, left = (axis//2 for axis in capture["metadata"]["core_origin"])
    size = capture["metadata"]["core_size"]//2
    inside = np.zeros(shape, dtype=bool)
    inside[top:top+size, left:left+size] = True
    return core & inside


def downstream_stats(sample, pipeline, core=None, content=None, common_labels=None):
    with torch.inference_mode():
        physical = pipeline(sample)["physical"]
    valid = sample["target_valid"]
    if core is not None:
        output_core = torch.from_numpy(core).repeat_interleave(4, 0).repeat_interleave(4, 1)
        valid = valid & output_core
    error = (physical-sample["target"])[valid]
    top, left = sample["metadata"]["core_origin"]
    size = sample["metadata"]["core_size"]
    if content is None:
        content = torch.zeros_like(sample["offset_valid"][:, 1:])
        content[..., top//2:(top+size)//2, left//2:(left+size)//2] = True
    confidence = sample["confidence_target"][:, 1:]
    valid_confidence = content & sample["confidence_valid"][:, 1:]
    labels = valid_confidence if common_labels is None else common_labels
    values = confidence[labels].numpy()
    edges = np.linspace(0., 1., 21)
    hist = np.histogram(values, bins=edges)[0]
    supported = int(content.sum())
    return dict(physical_mse=error.square().mean().item() if error.numel() else None,
                confidence_target_mean=float(values.mean()) if len(values) else None,
                confidence_valid=int(valid_confidence.sum())/(3*supported) if supported else None, confidence_hist=hist,
                offset_valid=float(sample["offset_valid"][:, 1:][content].float().mean()) if supported else None,
                blocks=int(block_cells(content[0, :, 0].numpy()).any(-1).sum()),
                frames=int(content[0, :, 0].any(dim=(-1, -2)).sum()))


FC_CUTS = (0., .125, .25, .375, .5, .625, .75, .875, math.nextafter(1., 0.))
FC_CONDITIONS = ("all", "continuous", "epe_le_2", "epe_gt_2", "label_lt_05", "label_ge_05")
FC_CDF_TOLERANCE = .06
FC_UNIT_ATOM_ULPS = 8
FC_UNIT_ATOM_MIN = 1. - FC_UNIT_ATOM_ULPS*2**-24


def framecheck_confidence(sample, content, common_labels):
    from n7.pipeline import frame_inputs

    with torch.inference_mode():
        channel = frame_inputs(sample)["inputs"][0, 1:, 12].numpy()
    valid = content[0, :, 0].numpy()
    reliability = sample["reliability"][0, 1:].numpy()
    channel = np.where((reliability == 1.) & (channel >= FC_UNIT_ATOM_MIN), 1., channel)
    epe = sample["offset_target"][0, 1:].norm(dim=1).numpy()
    label_count = common_labels[0].sum(1)
    label = ((sample["confidence_target"][0, 1:]*common_labels[0]).sum(1)/label_count.clamp_min(1)).numpy()
    labelled = label_count.numpy() > 0
    subsets = (valid, valid & (reliability > 0) & (reliability < 1) & (channel > 0),
               valid & (epe <= FAILURE), valid & (epe > FAILURE),
               valid & labelled & (label < .5), valid & labelled & (label >= .5))
    rows = {}
    for name, support in zip(FC_CONDITIONS, subsets):
        values = channel[support]
        bins = np.searchsorted(FC_CUTS, values, side="left")
        cdf_counts = np.bincount(bins, minlength=len(FC_CUTS)+1).cumsum()[:-1]
        rows[name] = dict(cdf=cdf_counts, cells=values.size, blocks=int(block_cells(support).any(-1).sum()),
                          frames=int(support.any(axis=(-1, -2)).sum()))
    return rows


def common_replay_support(samples, core, acquisition_window):
    front, model = samples
    supports = [boundary_masks(sample["flow"][0], sample["source_origin"], sample["full_size"]) for sample in samples]
    roi_available = supports[0][0] & supports[1][0]
    physical = supports[0][1] & supports[1][1]
    content = torch.from_numpy((core & acquisition_window & roi_available & physical)[None, 1:, None])
    labels = content & front["confidence_valid"][:, 1:] & model["confidence_valid"][:, 1:]
    status = dict(qualified_core_cells=int(core.sum()), artificial_censored_cells=int(
        (core & ~(acquisition_window & roi_available))[1:].sum()),
        physical_censored_cells_by_side=[int((core & ~support[1])[1:].sum()) for support in supports],
        common_content_cells=int(content.sum()))
    return content, labels, status


def framecheck_components(rows, core):
    components = {}
    for condition, (index, cut) in product(FC_CONDITIONS, enumerate(FC_CUTS)):
        values = []
        for source, front, model, case in rows:
            a, b = front["framecheck"][condition], model["framecheck"][condition]
            if a["cells"] or b["cells"]:
                values.append((source, ((a["cdf"][index], a["cells"]), (b["cdf"][index], b["cells"])),
                               max(a["blocks"], b["blocks"]), min(a["frames"], b["frames"]), case,
                               (a["blocks"], b["blocks"])))
        name = "lt_1" if index == len(FC_CUTS)-1 else f"le_{cut:g}"
        components[f"{core}/{condition}/{name}"] = (values, 0., FC_CDF_TOLERANCE, dict(min_side_support=True))
    return components


def replay_supplement(primary, replay_coverage):
    requests = {}
    for regime, rows in primary.items():
        if not regime.startswith("default/"):
            continue
        joint = rows["downstream_both_geometries"]["components"]
        for core in (CORE, LARGE_CORE):
            groups = {}
            for name, row in joint.items():
                if not name.startswith(f"{core}/") or row["status"] != "undetermined":
                    continue
                condition = name.split("/")[1]
                group = groups.setdefault(condition, dict(additional_bursts=0, minimum_new_sources=0,
                                          observed_min_side_bursts=row["bursts"], observed_min_side_blocks=row["blocks"]))
                group["additional_bursts"] = max(group["additional_bursts"], row["additional_bursts"])
                sources = min(row.get("side_sources", [row["sources"]]))
                group["minimum_new_sources"] = max(group["minimum_new_sources"], 4-sources)
                group["observed_min_side_bursts"] = min(row.get("side_bursts", [row["bursts"]]))
                group["observed_min_side_blocks"] = min(row.get("side_blocks", [row["blocks"]]))
            if groups:
                requests[f"{regime}/{core+2*CONTEXT_PIXELS}"] = dict(
                    conditions=groups, planned_replays=len(replay_coverage[regime, core]),
                    source_requirement="distinct held-out source identities with support on both paired sides",
                    geometry_requirement="training ROI with a common core 64 native pixels from artificial acquisition edges",
                    requires_replay_windows=True)
    return requests


def downstream_agreement(rows):
    specs = dict(physical_mse=(.20, 0.), confidence_target_mean=(.10, .005),
                 offset_valid=(.20, .01), confidence_valid=(.10, .01))
    result = {key: agreement(average([row[0] for row in rows], key), average([row[1] for row in rows], key),
                             relative=relative, absolute=absolute)
              for key, (relative, absolute) in specs.items()}
    counts = [np.sum([row[side]["confidence_hist"] for row in rows], axis=0) for side in (0, 1)]
    distributions = [count/max(1, count.sum()) for count in counts]
    distance = float(.5*np.abs(distributions[0]-distributions[1]).sum())
    result["confidence_target_hist"] = dict(frontend=distributions[0].tolist(), model=distributions[1].tolist(),
                                             tv=distance, tolerance=.10,
                                             passed=bool(min(count.sum() for count in counts) > 0 and distance <= .10),
                                             status=("pass" if distance <= .10 else "fail")
                                             if min(count.sum() for count in counts) > 0 else "undetermined")
    return dict(bursts=len(rows), metrics=result)


def evaluate_real(summary, ordinary):
    from measurements.simulation_checks import REGIMES, distribution_interval

    result = []
    for light, names in REGIMES.items():
        for key in REGISTRATION_KEYS:
            bounds = list(distribution_interval([summary["scenes"][name][key] for name in names], light))
            if summary["intervals"][light][key] != bounds:
                raise ValueError("Inconsistent real summary intervals")
            for side, source in enumerate(("frontend", "model"), 1):
                rows = [(pair[0], pair[side][key]) for pair in ordinary[light] if pair[side][key] is not None]
                metric = ordinary_envelope(rows, bounds)
                result.append(dict(metric, regime=light, name=key, source=source, required=True))
    return result


def interval_status(interval, bound):
    if interval is None:
        return "undetermined"
    if interval[0] >= bound[0] and interval[1] <= bound[1]:
        return "pass"
    if interval[0] > bound[1] or interval[1] < bound[0]:
        return "fail"
    return "undetermined"


def ordinary_envelope(rows, bounds):
    samples = len(rows)
    sources = len({row[0] for row in rows})
    interval = None
    additional = max(MIN_BURSTS-samples, 4-sources, 1)
    point = float(np.mean([row[1] for row in rows])) if rows else None
    if samples >= MIN_BURSTS and sources >= 4:
        weights = paired_source_weights([row[0] for row in rows], BOOTSTRAP_REPLICATES, np.random.default_rng(1409))
        means = (weights @ np.asarray([row[1] for row in rows]))/weights.sum(1)
        interval = np.quantile(means, (.05, .95)).tolist()
        additional = equivalence_sample_deficit(samples, point, interval, bounds)
    status = interval_status(interval, bounds)
    return dict(simulated=point, interval=bounds, interval90=interval, status=status, passed=status == "pass",
                samples=samples, sources=sources, additional_bursts=additional if status == "undetermined" else 0,
                undetermined_reason=("insufficient_sources_or_bursts" if interval is None else "interval_crosses_bound")
                if status == "undetermined" else None)


def publish_comparison(directory, parameters, identities, output, gates, *, diagnostic):
    """Write the evaluation before any validated accepted calibration."""
    with exclusive_work(directory):
        return publish_checked_comparison(directory, parameters, identities, output, gates, diagnostic=diagnostic)


def publish_checked_comparison(directory, parameters, identities, output, gates, *, diagnostic):
    if (directory/"registration-accepted.json").exists():
        raise FileExistsError("Use a fresh comparison directory when an accepted calibration already exists")
    counts = {status: 0 for status in ("pass", "fail", "undetermined")}
    for gate in gates:
        status = gate.get("status")
        if status in ("edge", "insufficient") or status is None and "passed" not in gate:
            status = "undetermined"
        elif status is None:
            status = "pass" if gate["passed"] is True else "fail"
        if status not in counts or status == "pass" and gate.get("passed") is not True:
            status = "undetermined"
        gate["status"] = status
        gate["passed"] = status == "pass"
        counts[status] += 1
    status = "fail" if counts["fail"] else "undetermined" if counts["undetermined"] or not any(counts.values()) else "pass"
    passed = status == "pass" and not diagnostic
    if "records" in output:
        print(f"compare: {output['records']} bursts evaluated, status={status}, "
              f"gates pass={counts['pass']} fail={counts['fail']} undetermined={counts['undetermined']}, "
              f"diagnostic={diagnostic}", flush=True)
    report = directory/"comparison.json"
    contents = json_bytes(dict(output, **identities, acceptance_status=status, diagnostic=diagnostic, passed=passed,
                               criteria=CRITERIA, gate_counts=counts))
    if passed:
        acceptance = dict(passed=True, report_sha256=hashlib.sha256(contents).hexdigest(), criteria=CRITERIA)
        accepted = validate_accepted_calibration(
            dict(parameters, acceptance=acceptance, frontend_build=identities["frontend_build"]),
            acquisition_calibration=identities.get("acquisition_calibration"))
    write_json_bytes(report, contents)
    if passed:
        write_json(directory/"registration-accepted.json", accepted)
    return passed


EPE_GRID = np.r_[0., np.geomspace(.0005, 8192., 2048)]
PRIMARY_TEXTURE = (.1, 10.)
BOOTSTRAP_REPLICATES = 600


def paired_source_weights(sources, replicates, rng):
    """Resample original sources, then paired bursts within each drawn source."""
    groups = defaultdict(list)
    for index, source in enumerate(sources):
        groups[source].append(index)
    clusters = tuple(groups.values())
    draws = rng.integers(0, len(clusters), size=(replicates, len(clusters)))
    weights = np.zeros((replicates, len(sources)), dtype=np.float64)
    for index, group in enumerate(clusters):
        repetitions = (draws == index).sum(1)
        for count in np.unique(repetitions[repetitions > 0]):
            selected = np.flatnonzero(repetitions == count)
            weights[np.ix_(selected, group)] = rng.multinomial(
                count*len(group), np.full(len(group), 1/len(group)), size=len(selected))
    return weights


def equivalence_sample_deficit(bursts, delta, interval, bound):
    """Approximate additional bursts under fixed effect and inverse-root-N interval width."""
    width = max(delta-interval[0], interval[1]-delta)
    distance = min(abs(delta-edge) for edge in bound)
    if distance <= 1e-12:
        return MAX_CASES-FORMAL_CASES
    return max(1, math.ceil(bursts*((width/distance)**2-1)))


def equivalent_metric(rows, relative, absolute, *, quantile=None, min_events=0, min_blocks=1000,
                      weights=None, tail=.05, min_side_support=False):
    if not rows:
        support = {key: [0, 0] for key in ("side_bursts", "side_sources", "side_blocks", "side_cells")} if min_side_support else {}
        return dict(status="undetermined", passed=False, frontend=None, model=None, delta=None, interval90=None,
                    bound=[-absolute, absolute], bursts=0, sources=0, frames=0, blocks=0, **support,
                    additional_bursts=MIN_BURSTS, undetermined_reason="no_observations")
    sources, values, blocks, frames = zip(*(row[:4] for row in rows))
    data = np.asarray(values, dtype=np.float64)
    sample_count = dict(bursts=len(rows), sources=len(set(sources)), frames=sum(frames), blocks=sum(blocks))

    def evaluate(totals):
        if quantile is not None:
            cumulative = totals.cumsum(-1)
            total = cumulative[..., -1]
            index = (cumulative < total[..., None]*quantile).sum(-1).clip(max=len(EPE_GRID)-1)
            return np.where(total > 0, EPE_GRID[index], np.nan)
        numerator, denominator = totals[..., 0], totals[..., 1]
        return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)

    point = evaluate(data.sum(0))
    left, right = (float(value) if np.isfinite(value) else None for value in point)
    delta = right-left if left is not None and right is not None else None
    margin = max(absolute, relative*abs(left)) if left is not None else absolute
    interval = None
    status = "undetermined"
    deficit = max(0, MIN_BURSTS-len(rows), 4-sample_count["sources"],
                  math.ceil((min_blocks-sample_count["blocks"])*len(rows)/max(1, sample_count["blocks"])))
    if min_side_support:
        occupied = data[..., 1] > 0
        side_bursts = occupied.sum(0)
        side_sources = [len({source for source, present in zip(sources, side) if present}) for side in occupied.T]
        side_blocks = sum(np.asarray(row[5]) for row in rows)
        sample_count.update(side_bursts=side_bursts.tolist(), side_sources=side_sources,
                            side_blocks=side_blocks.tolist(), side_cells=data[..., 1].sum(0).astype(int).tolist())
        for count in side_blocks:
            deficit = max(deficit, math.ceil((min_blocks-count)*len(rows)/max(1, count)))
        deficit = max(deficit, MIN_BURSTS-int(min(side_bursts)), 4-min(side_sources))
    if min_events:
        observed = np.asarray([row[5] for row in rows]).sum(0)
        exposure = int(observed.min())
        event_sources = [len({source for source, count in zip(sources, data[:, side, 1]) if count})
                         for side in (0, 1)]
        sample_count["large_error_blocks"] = observed.tolist()
        sample_count["large_error_sources"] = event_sources
        if exposure < min_events:
            deficit = max(deficit, math.ceil((min_events-exposure)*len(rows)/max(exposure, 1)))
        deficit = max(deficit, 4-min(event_sources))
    reason = "insufficient_condition_support" if deficit or delta is None else "insufficient_bootstrap_support"
    if not deficit and delta is not None:
        if weights is None:
            weights = paired_source_weights(sources, BOOTSTRAP_REPLICATES, np.random.default_rng(9907))
        totals = (weights @ data.reshape(len(rows), -1)).reshape(-1, *data.shape[1:])
        estimate = evaluate(totals)
        differences = estimate[:, 1]-estimate[:, 0]
        finite = np.sort(differences[np.isfinite(differences)])
        missing = len(differences)-len(finite)
        rank = math.floor(tail*(len(differences)-1))
        if missing <= rank and len(finite):
            lo, hi = float(finite[rank-missing]), float(finite[len(differences)-1-rank])
            interval = [lo, hi]
            status = interval_status(interval, (-margin, margin))
            if status == "undetermined":
                deficit = equivalence_sample_deficit(len(rows), delta, interval, (-margin, margin))
                reason = "interval_crosses_bound"
    return dict(status=status, passed=status == "pass", frontend=left, model=right, delta=delta, interval90=interval,
                bound=[-margin, margin], additional_bursts=max(1, deficit) if status == "undetermined" else 0,
                undetermined_reason=reason if status == "undetermined" else None, **sample_count)


def quantile_hist(values):
    bins = np.searchsorted(EPE_GRID, values, side="right")-1
    return np.bincount(bins, minlength=len(EPE_GRID))


def comparison_lags(arrays, flow, rms):
    """Within-burst correlations of the same local residual used by the fit."""
    error, _, interior, failed, centre, good, _ = residual_record(dict(arrays, flow=flow))
    residual = (error-np.nan_to_num(centre)[:, None, None])/rms[..., None]
    stats = LagMoments(FIT_LAGS)
    stats.update(residual, good & interior)
    return failed, dict(zip(FIT_LAGS, stats.values()))


def joint_equivalent_metrics(components):
    """Signed paired percentile intervals with Bonferroni familywise coverage."""
    population = sorted({(row[0], row[4]) for rows, *_ in components.values() for row in rows})
    positions = {identity: index for index, identity in enumerate(population)}
    replicates = max(BOOTSTRAP_REPLICATES, 400*len(components))
    tail = .05/len(components)
    paired_weights = paired_source_weights([source for source, _ in population], replicates,
                                           np.random.default_rng(1389)) if population else np.empty((replicates, 0))
    individual = {}
    for key, (rows, relative, absolute, *options) in components.items():
        weights = paired_weights[:, [positions[row[0], row[4]] for row in rows]]
        individual[key] = equivalent_metric(rows, relative, absolute, weights=weights, tail=tail,
                                            **(options[0] if options else {}))
    states = {item["status"] for item in individual.values()}
    status = "fail" if "fail" in states else "pass" if states == {"pass"} else "undetermined"
    return dict(components=individual, status=status, passed=status == "pass", interval_method="paired_percentile_bonferroni",
                simultaneous_coverage=.9, component_tail=tail, bootstrap_replicates=replicates,
                additional_bursts=max(item["additional_bursts"] for item in individual.values()),
                **{key: min(item[key] for item in individual.values()) for key in ("bursts", "sources", "frames", "blocks")})


def compare_command(args):
    from n7.pipeline import N7Pipeline

    parameter_sha = sha(args.parameters)
    parameters = load_calibration(args.parameters)
    if sha(args.parameters) != parameter_sha:
        raise ValueError("Calibration changed during loading")
    if parameters.get("schema") != SCHEMA or parameters["record_manifest_sha256"] != sha(args.records / "manifest.json"):
        raise ValueError("Calibration was not fitted to this record manifest")
    diagnostic = bool(args.allow_partial or args.no_offset)
    if parameters.get("partial") is not False and not diagnostic:
        raise ValueError("Formal compare requires calibration partial=false")
    if parameters.get("inset") != args.inset:
        raise ValueError("Fit and compare must use the same window inset")
    expected_summary = getattr(args, "real_summary_sha256", None)
    if not diagnostic and expected_summary is None:
        raise ValueError("Formal compare requires --real-summary-sha256")
    summary, _, real_sha = read_real_registration_summary(
        args.real_summary, expected_sha256=expected_summary, diagnostic=diagnostic, allow_full=True)
    paths, manifest = record_paths(args.records, "compare", allow_partial=args.allow_partial)
    results = getattr(args, "results", None)
    if manifest["calibration"] != calibration_hashes():
        raise ValueError("CPU replay calibration differs from the acquisition record")
    receipt = args.records/"complete.json"
    receipt_sha = sha(receipt) if receipt.is_file() else None
    if not args.allow_partial and parameters.get("fit_receipt_sha256") != receipt_sha:
        raise ValueError("Calibration was not fitted to this completion receipt")
    if not args.allow_partial and parameters.get("acquisition_calibration") != manifest["calibration"]:
        raise ValueError("Calibration does not bind the acquisition calibration")
    required = required_bins()
    required_blocks = {key: (BlockMetrics(), BlockMetrics()) for key in required if not key.startswith("ordinary/")}
    groups = defaultdict(lambda: (BlockMetrics(), BlockMetrics()))
    spatial = defaultdict(lambda: (SpatialMetrics(), SpatialMetrics()))
    sensitivity = defaultdict(lambda: np.zeros((2, 3, 2, 2*(len(TEXTURE_CUTS)+1), 5)))
    confidence_blocks = defaultdict(lambda: np.zeros((2, CONFIDENCE_CLASSES, STATES), dtype=np.int64))
    confidence_bursts = defaultdict(lambda: np.zeros((2, CONFIDENCE_CLASSES, STATES), dtype=np.int64))
    confidence_histograms = defaultdict(
        lambda: np.zeros((2, CONFIDENCE_CLASSES, STATES, CONFIDENCE_BINS+2), dtype=np.int64))
    ordinary = {light: [] for light in LIGHTS}
    downstream = defaultdict(list)
    size_sensitive = defaultdict(list)
    replay_coverage = defaultdict(list)
    content_censoring = defaultdict(lambda: {"frontend": defaultdict(int), "model": defaultdict(int)})
    metrics = defaultdict(list)
    fallback_metrics = defaultdict(lambda: (BlockMetrics(), BlockMetrics()))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        pipeline = N7Pipeline(frame_check=False).eval()
    for index, path in enumerate(paths):
        meta, arrays, capture = read_record(path, inset=args.inset, results=results)
        model = simulate_record(arrays, meta, parameters)
        counts = (arrays["counts"], confidence_record(model["reliability"])["counts"])
        light, motion = meta["light"], meta["motion"]
        source = (meta.get("source") or {}).get("sha256", f"generated/{meta['case']}")
        bucket_name = f"{meta['recipe']}/{light}"
        model_hist, model_censoring = content_confidence(
            arrays, reliability=model["reliability"], flow=model["flow"],
            origin=meta["source_origin"], full_size=meta["full_size"])
        content_histograms = (arrays["content_hist"], model_hist)
        for name, support in (("frontend", arrays["content_support"]), ("model", model_censoring)):
            for field, count in support.items():
                content_censoring[bucket_name][name][field] += count
        if motion == "ordinary":
            if meta["family"] != "natural" or meta["recipe"] != "default" or not is_digest(source):
                raise ValueError("Ordinary acceptance requires default natural source records")
            margin = max(args.inset, REFERENCE_INSET)//16
            core = (slice(None), slice(margin, -margin or None), slice(margin, -margin or None))
            texture = arrays["noisy_texture"][core[1:]]
            common = (content_histograms[0][core].sum(-1) == 64) & (content_histograms[1][core].sum(-1) == 64)
            eligible = common[1:]
            summaries = []
            for side, (flow, trust) in enumerate((
                (arrays["flow"], arrays["trust"]),
                (model["flow"], block_cells(model["reliability"]).mean(-1)),
            )):
                atoms = counts[side][core]/64
                trust = trust[core]
                row = benchmark_metrics(flow[core], np.where(common, trust, 0.), texture, atoms[..., 1])
                row.update(confidence_zero=float(atoms[1:, ..., 0][eligible].mean()) if eligible.any() else None,
                           confidence_one=float(atoms[1:, ..., 1][eligible].mean()) if eligible.any() else None,
                           confidence_mean=float(trust[1:][eligible].mean()) if eligible.any() else None)
                summaries.append(row)
            ordinary[light].append((source, *summaries))
            continue
        epe_by_side = []
        error_by_side = []
        category = f"{light}/{motion}"
        texture = np.searchsorted(TEXTURE_CUTS, arrays["strength"], side="right")
        physical = arrays["physical_edge"]
        window = arrays["window_edge"]
        masks = dict(interior=~window & ~physical, window_edge=window & ~physical,
                     physical_edge=physical & arrays["reference_core"])
        for side, flow in enumerate((arrays["flow"], model["flow"])):
            error = flow[1:]-arrays["truth"][1:]
            error_by_side.append(error)
            epe = np.linalg.norm(error, axis=-1)
            epe_by_side.append(epe)
            normal, tangent = projections(error, arrays["normal"])
            if masks["interior"].any():
                spatial[category][side].update(error, masks["interior"], arrays["periodic_score"], arrays["period_vector"])
            for name in ("interior", "physical_edge"):
                population = motion if name == "interior" else edge_risk(motion)
                mask = masks[name]
                required_blocks[f"{name}/{light}/{population}"][side].update(
                    epe[:, mask].ravel(), normal[:, mask].ravel(), tangent[:, mask].ravel(),
                    counts[side][1:, mask].reshape(-1, 2))
            for name, mask in masks.items():
                for strength_bin in range(len(TEXTURE_CUTS)+1):
                    select = mask & (texture == strength_bin)
                    if not select.any():
                        continue
                    stats = groups[f"{category}/{name}/texture_{strength_bin}"][side]
                    stats.update(epe[:, select].reshape(-1), normal[:, select].reshape(-1),
                                 tangent[:, select].reshape(-1), counts[side][1:, select].reshape(-1, 2))
        interior_mask = masks["interior"]
        edge_mask = masks["physical_edge"]
        texture_three = np.searchsorted(PRIMARY_TEXTURE, arrays["strength"], side="right")
        for label, mask in [(f"texture_{index}", interior_mask & (texture_three == index)) for index in range(3)
                            ]+[("edge", edge_mask)]:
            if mask.any():
                values = [quantile_hist(epe[:, mask].ravel()) for epe in epe_by_side]
                metrics[bucket_name, label].append((source, values, int(mask.sum())*6, 6))
        if interior_mask.any():
            frame_rows, danger_rows, zero_rows = [], [], []
            lags = []
            rms, _ = mixture_transform(arrays, parameters)
            common = interior_mask & (content_histograms[0][1:].any(-1) & content_histograms[1][1:].any(-1))
            event_blocks = []
            for side, (epe, flow) in enumerate(zip(epe_by_side, (arrays["flow"], model["flow"]))):
                hist = content_histograms[side][1:]
                large_error = common & (epe > FAILURE)
                failed, local_lags = comparison_lags(arrays, flow, rms)
                lags.append(local_lags)
                frame_rows.append((int(failed.sum()), len(failed)))
                danger_rows.append((int(hist[..., -1][large_error].sum()), int(hist[large_error].sum())))
                zero_rows.append((int(hist[..., 0][common].sum()), int(hist[common].sum())))
                event_blocks.append(int(large_error.sum()))
            blocks = int(interior_mask.sum())*6
            metrics[bucket_name, "frame_failure"].append((source, frame_rows, blocks, 6))
            if common.any():
                support = (int(common.sum()), int(common.any(axis=(1, 2)).sum()), meta["case"])
                metrics[bucket_name, "danger"].append((source, danger_rows, *support, event_blocks))
                metrics[bucket_name, "zero"].append((source, zero_rows, *support))
            for distance in (2, 8):
                correlations = [row[distance] for row in lags]
                if None not in correlations:
                    metrics[bucket_name, f"lag{distance}"].append(
                        (source, [(value, 1) for value in correlations], blocks, 6, meta["case"]))
        for side in range(2):
            sensitivity[bucket_name][side] += confidence_sensitivity(arrays, content_histograms[side][1:], epe_by_side[side])
            support, histograms = confidence_bin_histograms(arrays, epe_by_side[side], content_histograms[side])
            confidence_blocks[bucket_name][side] += support
            confidence_bursts[bucket_name][side] += support > 0
            confidence_histograms[bucket_name][side] += histograms
            fallback = parameters.get("fallback", {})
            if fallback:
                conditions = tensor_class(confidence_class, arrays["strength"], epe_by_side[side],
                                          arrays["mismatch"][1:], arrays["physical_edge"])
                local_sparse = np.asarray([row["sparse"] for row in fallback["local"]])[texture]
                conf_sparse = np.asarray([row["sparse"] for row in fallback["confidence"]])[conditions]
                frame_index = tensor_class(frame_class, arrays["window_translation"][1:], arrays["jump_frames"][1:],
                                           arrays["strength"])
                frame_sparse = np.asarray([row["sparse"] for row in fallback["frame"]])[frame_index]
                region_index = tensor_class(region_class, arrays["strength"], arrays["mismatch"][1:], arrays["periodic_score"])
                region_sparse = np.asarray([row["sparse"] for row in fallback["region"]])[region_index]
                normal, tangent = projections(error_by_side[side], arrays["normal"])
                for name, sparse in (("local", local_sparse), ("confidence", conf_sparse),
                                     ("frame", frame_sparse[:, None, None]), ("region", region_sparse)):
                    mask = interior_mask & sparse
                    mask = np.broadcast_to(mask, normal.shape)
                    fallback_metrics[bucket_name, name][side].update(
                        epe_by_side[side][mask], normal[mask], tangent[mask], counts[side][1:][mask])
        if capture is not None:
            geometries = [(capture, arrays["crop_flow"], arrays["crop_reliability"])]
            if "large_capture" in meta:
                with np.load(path, allow_pickle=False) as archive:
                    geometries.append((unpack_tree(meta["large_capture"], archive),
                                       archive["large_crop_flow"], archive["large_crop_reliability"]))
            for cropped, field, reliability in geometries:
                acquisition_size = tuple(16*axis for axis in arrays["truth"].shape[1:3])
                core = downstream_core(cropped, acquisition_size, meta["source_origin"])
                geometry = cropped["metadata"]["core_size"]
                probe = meta.get("boundary_probe")
                row = dict(case=meta["case"], source=source, family=meta["family"], motion=motion,
                           native_side=int(cropped["raw"].shape[-1]), core_cells=int(core.sum()),
                           amplitude_probe_status=("size_sensitive" if probe["size_sensitive"] else "stable")
                           if probe is not None else "unprobed",
                           reference="large_window_crop" if core.any() and not (probe and probe["size_sensitive"])
                           else "diagnostic_only")
                replay_coverage[bucket_name, geometry].append(row)
                if not core.any():
                    continue
                samples = [assemble_crop(cropped, flow, trust, meta["recipe"], offset_correction=not args.no_offset,
                            parameters=parameters, parameter_sha=parameter_sha)
                           for flow, trust in ((field, reliability), (None, None))]
                full_window = packed_mask(arrays, "window_bounds", acquisition_size[1]//2)
                top, left = ((point-start)//2 for point, start in zip(cropped["source_origin"], meta["source_origin"]))
                window = full_window[:, top:top+core.shape[0], left:left+core.shape[1]]
                content, labels, support = common_replay_support(samples, core, window)
                row.update(support)
                stats = [dict(downstream_stats(sample, pipeline, core, content, labels),
                              framecheck=framecheck_confidence(sample, content, labels)) for sample in samples]
                target = downstream if row["reference"] == "large_window_crop" else size_sensitive
                target[bucket_name, geometry].append((source, *stats, meta["case"]))
        if (index+1) % 100 == 0:
            print(f"compare: {index+1}/{len(paths)}", flush=True)
    block_report = {}
    for light, motion, name, strength_bin in product(
            LIGHTS, MOTIONS, ("interior", "physical_edge", "window_edge"), range(len(TEXTURE_CUTS)+1)):
        key = f"{light}/{motion}/{name}/texture_{strength_bin}"
        block_report[key] = dict(block_agreement(*groups[key]), required=False)
    space_report = {f"{light}/{motion}": spatial_agreement(*spatial[f"{light}/{motion}"])
                    for light, motion in product(LIGHTS, MOTIONS)}
    strata_keys = [f"{recipe}/{light}" for recipe, light in product(("default", "stress"), LIGHTS)]
    downstream_report = {}
    for key in strata_keys:
        for core in (CORE, LARGE_CORE):
            rows = downstream[key, core]
            diagnostic = size_sensitive[key, core]
            downstream_report[f"{key}/{core}"] = dict(
                downstream_agreement([row[1:3] for row in rows]) if rows else dict(bursts=0, metrics={}),
                reference="crop_of_large_window_frontend", native_side=core+2*CONTEXT_PIXELS, inset_px=REFERENCE_INSET,
                observed=replay_coverage[key, core],
                diagnostic_size_sensitive=downstream_agreement([row[1:3] for row in diagnostic]) if diagnostic else None)
    sensitivity_result = {key: sensitivity_report(*sensitivity[key]) for key in strata_keys}
    confidence_report = {key: confidence_support_report(confidence_blocks[key], confidence_bursts[key],
                                                        confidence_histograms[key], parameters)
                         for key in strata_keys}
    real = evaluate_real(summary, ordinary)
    coverage = {}
    gates = list(real)
    for key, minimum in required.items():
        region, light, *motion = key.split("/")
        if region == "ordinary":
            bursts = len(ordinary[light])
            count = min([bursts, *(row["samples"] for row in real if row["regime"] == light)])
            coverage[key] = dict(bursts=bursts, effective_bursts=count)
            met = count >= minimum
        else:
            row = block_agreement(*required_blocks[key], minimum=minimum)
            coverage[key] = dict(row, effective_bursts=row["bursts"])
            met = row["status"] == "evaluated"
        coverage[key].update(minimum_bursts=minimum, passed=met, status="pass" if met else "undetermined")
        if region == "ordinary":
            gates.append(coverage[key])
    for row in real:
        if row["additional_bursts"]:
            key = f"ordinary/{row['regime']}"
            coverage[key]["additional_bursts"] = max(coverage[key].get("additional_bursts", 0), row["additional_bursts"])
    primary, supplemental = {}, {}
    for key in strata_keys:
        rows = {}
        for index in range(3):
            for label, quantile, tolerance in (("p50", .5, .25), ("p95", .95, .35)):
                rows[f"{label}/texture_{index}"] = equivalent_metric(metrics[key, f"texture_{index}"], tolerance, .035,
                                                                  quantile=quantile)
        for label, relative, absolute in (("frame_failure", .35, .02), ("danger", 0., .01), ("zero", 0., .06)):
            rows[label] = equivalent_metric(metrics[key, label], relative, absolute, min_events=10 if label == "danger" else 0)
        rows["lag2_and_8"] = joint_equivalent_metrics({name: (metrics[key, name], 0., .12)
                                                        for name in ("lag2", "lag8")})
        rows["edge_p95"] = equivalent_metric(metrics[key, "edge"], .35, .035, quantile=.95)
        joint = {}
        for core in (CORE, LARGE_CORE):
            for name, relative, absolute in (("physical_mse", .20, 1e-6), ("confidence_target_mean", .10, .005),
                                              ("offset_valid", .20, .01)):
                values = [(source, [[left[name], 1], [right[name], 1]], left["blocks"], left["frames"], case)
                          for source, left, right, case in downstream[key, core]
                          if left[name] is not None and right[name] is not None]
                joint[f"{core}/{name}"] = (values, relative, absolute)
            joint.update(framecheck_components(downstream[key, core], core))
        rows["downstream_both_geometries"] = joint_equivalent_metrics(joint)
        for row in rows.values():
            row["required"] = key.startswith("default/")
        primary[key] = rows
        if key.startswith("default/"):
            gates.extend(rows.values())
            light = key.split("/")[1]
            for name, row in rows.items():
                if row["additional_bursts"] and name != "downstream_both_geometries":
                    target = (f"physical_edge/{light}/nonrigid" if name == "edge_p95" else
                              f"interior/{light}/jump7" if name == "danger" else
                              f"interior/{light}/tiny" if "texture_0" in name else f"interior/{light}/spread")
                    supplemental[target] = max(supplemental.get(target, 0), 2*row["additional_bursts"])
    for key, item in coverage.items():
        if key.startswith("ordinary/") and item.get("additional_bursts"):
            supplemental[key] = item["additional_bursts"]
    active_cases, _ = planned_cases(args.records, manifest)
    remaining = max(0, MAX_CASES-max(FORMAL_CASES, len(active_cases)))
    supplement = defaultdict(int)
    while remaining:
        eligible = [key for key in sorted(supplemental) if supplement.get(key, 0) < supplemental[key]]
        if not eligible:
            break
        for key in eligible[:remaining]:
            supplement[key] += 1
            remaining -= 1
    supplement = dict(supplement)
    output = dict(partial=bool(args.allow_partial), records=len(paths), coverage=coverage, supplement=supplement,
                  supplement_request=dict(round=f"equivalence-{len(active_cases)}", counts=supplement),
                  supplement_uncapped_counts=supplemental,
                  downstream_supplement=replay_supplement(primary, replay_coverage),
                  inset=args.inset,
                  texture_cuts=TEXTURE_CUTS, area_cuts=AREA_CUTS, blocks=block_report, spatial=space_report,
                  confidence_sensitivity=sensitivity_result, confidence_support=confidence_report,
                  confidence_content_censoring=dict(content_censoring), downstream=downstream_report,
                  primary=primary, primary_texture_cuts=PRIMARY_TEXTURE, bootstrap_replicates=BOOTSTRAP_REPLICATES,
                  bootstrap_minimum=dict(bursts=MIN_BURSTS, sources=4, blocks=1000,
                                         danger_blocks_per_side=10, danger_sources_per_side=4),
                  fallback={f"{group}/{name}": block_agreement(*pair) for (group, name), pair in fallback_metrics.items()},
                  offset_correction=not args.no_offset, real_distribution=real, real_summary_schema=summary["schema"],
                  framecheck_unit_atom=dict(channel_min=FC_UNIT_ATOM_MIN, fp32_ulps_below_one=FC_UNIT_ATOM_ULPS,
                      raw_reliability=1., basis="FP32 roundoff allowance for four bilinear taps and four CFA phases"))
    identities = dict(input_calibration_sha256=parameter_sha,
                      completion_receipt_sha256=receipt_sha, fit_receipt_sha256=parameters.get("fit_receipt_sha256"),
                      sampler_version=SAMPLER_VERSION, acquisition_calibration=manifest["calibration"],
                      real_summary_sha256=real_sha, frontend_build=manifest["build"])
    passed = publish_comparison(args.output, parameters, identities, output, gates,
                                diagnostic=diagnostic)
    print(f"compare: {len(paths)} bursts, {'PASS' if passed else 'FAIL'}, {args.output/'comparison.json'}")
    return int(not passed)


def accepted_parameters(path, digest):
    data = path.read_bytes()
    if not is_digest(digest) or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Accepted calibration SHA-256 mismatch")
    return validate_accepted_calibration(json.loads(data))


def registered_payload(sample, **receipt):
    """Normalize singleton views before the registered writer's byte comparison."""
    def dense(value):
        if isinstance(value, torch.Tensor):
            return torch.empty_like(value, memory_format=torch.contiguous_format).copy_(value)
        if isinstance(value, dict):
            return {key: dense(item) for key, item in value.items()}
        return value

    saved = {key: sample[key] for key in REGISTERED_FIELDS}
    saved["metadata"] = dense(dict(sample["metadata"], **receipt))
    if "capture_sha256" in receipt:
        saved["capture_sha256"] = receipt["capture_sha256"]
    return saved


def extract_valset_command(args):
    parameters = accepted_parameters(args.parameters, args.parameters_sha256)
    check_directories(args.captures, args.results, args.work, args.output)
    if args.output.exists() or args.work.resolve().is_relative_to(args.output.resolve()):
        raise ValueError("Use a fresh output path and a separate staging directory")
    with exclusive_work(args.work/"valid-staging"):
        return stage_valset(args, parameters)


def stage_valset(args, parameters):
    from n7.registered import check_pair, load_sample, publish_set, save_sample

    settings, cases, identities = load_stage_plan(args, validation=True)
    if (parameters.get("acquisition_calibration") != settings["calibration"]
            or settings["calibration"] != calibration_hashes()
            or parameters.get("trusted_div2k_sha256") != settings["trusted_div2k_sha256"]):
        raise ValueError("Validation calibration or trusted source catalog differs from fitting")
    expected = {case["case"] for case in cases}
    captures, results = (package_inventory(path, expected) for path in (args.captures, args.results))
    policy = frontend_policy(args.results)
    build = policy["frontend_build"]
    if parameters["frontend_build"] != build:
        raise ValueError("Validation frontend build differs from the accepted calibration")
    source_path = args.captures/GENERATED_SOURCES
    source_digest = sha(source_path)
    load_generated_sources(source_path, sha256=source_digest)
    source_receipt = json.loads(source_path.read_text())
    generated = {row["seed"]: row for row in source_receipt["entries"]}
    if set(generated) != {case["seed"] for case in cases if case["family"] != "natural"}:
        raise ValueError("Generated source receipt differs from the validation plan")
    staging = args.work/"valid-staging"
    freeze_plan(staging/"plan.json", dict(plans=identities, manifest=sha(args.captures/"manifest.json"),
                                         registration=args.parameters_sha256, frontend_policy=policy))
    completed, issues, done = [], [], 0
    for case in cases:
        pair = case["case"]
        files = [staging/f"{pair}-{name}.npz" for name in ("frontend", "model")]
        receipt_path = staging/f"{pair}.json"
        if pair not in captures or pair not in results:
            issues.append(dict(case=pair, missing=[kind for kind, paths in (
                ("capture", captures), ("frontend result", results)) if pair not in paths]))
            continue
        if not receipt_path.exists() and args.limit is not None and done >= args.limit:
            continue
        try:
            meta, arrays, _, frontend = paired_packages(case, settings, captures, results, policy)
            if case["family"] != "natural":
                if generated_source_entry(meta, meta["capture_sha256"]) != generated[case["seed"]]:
                    raise ValueError(f"Generated source or capture SHA-256 mismatch for {pair}")
        except (OSError, ValueError, KeyError, TypeError, BadZipFile) as error:
            issues.append(dict(case=pair, error=str(error)))
            continue
        inputs = dict(capture=meta["capture_sha256"], result=check_shard(results[pair])["sha256"])
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if receipt != dict(inputs=inputs, samples={path.name: sha(path) for path in files}):
                raise ValueError(f"Invalid staged validation pair: {pair}")
            completed.extend(files)
            continue
        cropped = unpack_tree(meta["capture"], arrays)
        flow, reliability = crop_registration(frontend["flow"], frontend["reliability"], meta["source_origin"],
                                               meta["crop_origin"], CORE+2*CONTEXT_PIXELS)
        hashes = settings["calibration"] | {"registration.json": args.parameters_sha256, "frontend_build": build}
        samples = []
        for name, field, trust in (("frontend", flow, reliability), ("model", None, None)):
            sample = assemble_crop(cropped, field, trust, "default", parameters=parameters, parameter_sha=args.parameters_sha256)
            samples.append(registered_payload(sample, sample_id=f"{pair}-{name}", pair=pair, registration=name,
                           capture_sha256=meta["capture_sha256"],
                           capture_source_origin=meta["source_origin"], capture_native_size=meta["native_size"],
                           light=case["light"], scene_family=case["family"], motion=case["motion"],
                           native_size=CORE, recipe="default", source=meta["registered_source"], calibration_hashes=hashes))
        check_pair(*samples, pair)
        for sample, path in zip(samples, files):
            path.with_suffix(path.suffix+".partial").unlink(missing_ok=True)
            path.unlink(missing_ok=True)
            save_sample(path, sample)
        write_json(receipt_path, dict(inputs=inputs, samples={path.name: sha(path) for path in files}))
        completed.extend(files)
        done += 1
        print(f"valset staged pair {pair}", flush=True)
    if len(completed) != len(cases)*2:
        write_json(staging/"status.json", dict(complete=False, expected=len(cases), pairs=len(completed)//2, issues=issues))
        print(f"valset: {len(completed)//2}/{len(cases)} pairs staged")
        for issue in issues:
            print(f"valset incomplete: {issue}", file=sys.stderr)
        return int(bool(issues))
    total = sum(path.stat().st_size for path in completed)
    if total > 1_500_000_000:
        raise ValueError(f"Validation payload exceeds 1.5 GB budget: {total} bytes")
    sidecar = args.output.with_name(args.output.name+"."+GENERATED_SOURCES)
    freeze_plan(sidecar, source_receipt)
    if sha(sidecar) != source_digest:
        raise ValueError("Published generated source receipt bytes differ from capture receipt")
    publish_set(args.output, (load_sample(path) for path in completed), partition="valid")
    write_json(staging/"status.json", dict(complete=True, pairs=len(cases), bytes=total,
                                          generated_sources_sha256=source_digest,
                                          index_sha256=sha(args.output/"index.json")))
    print(f"valset: {len(cases)} pairs published, {sidecar} SHA-256 {source_digest}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    real = commands.add_parser("real")
    real.add_argument("--evidence", type=Path, required=True)
    real.add_argument("--export-summary", type=Path, required=True)
    for name in ("generate", "generate-valset", "measure"):
        stage = commands.add_parser(name, help="Small integrated smoke test" if name == "measure" else None)
        stage.add_argument("--sources", type=Path, required=True)
        stage.add_argument("--catalog", type=Path, default=Path(os.environ.get("N7_DIV2K_MANIFEST", TRUSTED_DIV2K)))
        stage.add_argument("--limit", type=int)
        if name != "measure":
            stage.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
            stage.add_argument("--spool", type=Path, required=True)
            stage.add_argument("--captures", type=Path, required=True)
            stage.add_argument("--plan-only", action="store_true")
            if name == "generate":
                stage.add_argument("--pilot", action="store_true")
                stage.add_argument("--supplement", type=Path, help="JSON file with round name and counts by required bin")
            else:
                stage.set_defaults(pilot=False)
                stage.add_argument("--repeats", type=int, default=2)
        else:
            stage.set_defaults(pilot=True)
            stage.add_argument("--pilot", action="store_true", help=argparse.SUPPRESS)
            stage.add_argument("--device", choices=("mps", "cpu"), default="cpu")
            stage.add_argument("--threads", type=int)
            for name in ("build", "work", "records"):
                stage.add_argument("--"+name, type=Path, required=True)
            stage.add_argument("--split", choices=("fit", "compare", "both"), default="both")
            stage.add_argument("--boundary-probe", action="store_true")
    native = commands.add_parser("frontend")
    for name in ("input", "results", "work", "build"):
        native.add_argument("--"+name, type=Path, required=True)
    native.add_argument("--threads", type=int, choices=(1, 2), default=2)
    native.add_argument("--limit", type=int)
    native.add_argument("--boundary-probe", action="store_true")
    native.add_argument("--consume", action="store_true")
    for name in ("extract", "extract-valset"):
        stage = commands.add_parser(name)
        stage.add_argument("--captures", type=Path, required=True)
        stage.add_argument("--results", type=Path, required=True)
        if name == "extract":
            stage.add_argument("--records", type=Path, required=True)
        else:
            stage.add_argument("--work", type=Path, required=True)
            stage.add_argument("--output", type=Path, required=True)
            stage.add_argument("--parameters", type=Path, required=True)
            stage.add_argument("--parameters-sha256", required=True)
            stage.add_argument("--limit", type=int)
    pack = commands.add_parser("pack")
    pack.add_argument("--records", type=Path, required=True)
    pack.add_argument("--real-summary", type=Path, required=True)
    pack.add_argument("--output", type=Path, required=True)
    for name in ("fit", "compare"):
        portable = commands.add_parser(name)
        portable.add_argument("--records", type=Path, required=True)
        portable.add_argument("--results", type=Path, help="Recover ambiguous B2 confidence histograms from frozen frontend packages")
        portable.add_argument("--output", type=Path)
        portable.add_argument("--allow-partial", action="store_true")
        portable.add_argument("--inset", type=int, default=INSET)
        if name == "compare":
            portable.add_argument("--parameters", type=Path, required=True)
            portable.add_argument("--real-summary", type=Path, required=True)
            portable.add_argument("--real-summary-sha256", help="Independently approved SHA-256 required for formal compare")
            portable.add_argument("--no-offset", action="store_true")
    args = parser.parse_args()
    threads = (getattr(args, "threads", None) or int(os.environ.get("OMP_NUM_THREADS")
               or os.environ.get("SLURM_CPUS_PER_TASK") or torch.get_num_threads()))
    if args.command == "frontend":
        for name in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[name] = str(threads)
    torch.set_num_threads(threads)
    if args.command in ("fit", "compare"):
        args.output = Path(os.environ["N7_CHECK_OUTPUT"]) if os.environ.get("N7_CHECK_OUTPUT") else args.output
        if args.output is None:
            parser.error("fit/compare require N7_CHECK_OUTPUT or --output")
    if (getattr(args, "limit", None) is not None and args.limit < 0) or getattr(args, "repeats", 1) <= 0:
        parser.error("limit must be nonnegative and repeats positive")
    if args.command in ("fit", "compare") and not (0 <= args.inset < SIZE//2 and args.inset % 16 == 0):
        parser.error("--inset must be a multiple of 16 in [0, 512)")
    with warnings.catch_warnings():
        if getattr(args, "device", None) == "mps":
            warnings.filterwarnings("error", message=r".*(?:MPS.*fall.*CPU|fall.*CPU.*MPS).*")
        return globals()[args.command.replace("-", "_")+"_command"](args)


if __name__ == "__main__":
    raise SystemExit(main())
