"""Calibrated registration errors on the frozen front end's 16-pixel grid.

The provider sees only frontend RAW, censoring codes, CFA, declared noise,
true displacement, sensor/window geometry and sample IDs. True displacement
is the starting placement, and any motion summaries come from that field.
Clean images/structure, scene labels, visibility masks and simulator motion
parameters are never provider inputs.

V2 decomposes errors into a texture-conditioned elliptical mixture, spatial
fields, burst/frame bias, frame failures and coherent regional failures.
The latter can lock to observed periodic texture. The confidence law draws
block-level states and cell-level atoms/continuous bins conditional on error,
observable mismatch, texture and the physical sensor edge.

Legacy v1 calibration remains supported until held-out v2 fitting is complete.

The conditioning image uses the two observed green CFA phases. Central
differences are in native pixels. Their tensor is debiased using declared noise
and projected onto the positive semidefinite cone for sampling. Blocks with
insufficient valid gradients have a separate estimability flag and a negative
strength sentinel. The legacy table maps that sentinel to its lowest bin.

The v1 error law is a zero-mean two-Gaussian mixture. For component k (core/tail),
sigma_n^2 = V_k(s) * (1 - a_k(s)*c), sigma_t^2 = V_k(s) * (1 + a_k(s)*c).
V is log-interpolated; a and the tail probability p are linearly interpolated
in log1p(s/texture_offset) between JSON knots, with constant extrapolation.
Thus flat blocks are isotropic and coherent edges have smaller normal errors.
The unconditional variance is (1-p)*sigma_core^2 + p*sigma_tail^2.

A separable, L2-normalized FIR filters independent Cartesian Gaussian fields.
The symmetric square root sigma_t*I + (sigma_n-sigma_t)*n*n.T then rotates and
scales that field. This avoids eigenvector-sign seams. Tail labels are independent
between blocks. At constant features, lag-one component correlation is
rho_kernel * ((1-p)*sigma_core+p*sigma_tail)^2 / E[sigma^2].
Valid convolution of a halo of fresh random numbers preserves boundary variance.

Confidence uses the same s and sampled mixture component. A block first draws
its good/poor-confidence state, then its 64 half-density cells independently draw
an atom at zero, an atom at one, or a piecewise-linear empirical quantile curve.
This retains cell-level saturation and block-level heterogeneity. It does not
reproduce the front end's deterministic confidence/RAW coupling, phase locking,
frame-wide failures, or correlated outlier regions. The reference has zero error
and unit confidence. All random draws use a local, device-specific generator;
repeatability is promised on the same device/backend, not across CPU and CUDA.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import torch
import torch.nn.functional as F

from .scenes import lower_median, sample_seeds


def load_calibration(path=None):
    """Load the small JSON fitted by measurements/registration_error.py."""
    path = Path(path) if path is not None else Path(__file__).with_name("calibration") / "registration.json"
    return validate_calibration(json.loads(path.read_text()))


def block_structure(green, alpha, beta):
    """Clean green [B,H/2,W/2] -> strength/coherence [B,H/16,W/16], normal [...,2].

    alpha and beta are scalars or one scalar per image, in this green phase's
    normalized RAW domain. H and W must be multiples of 16. Noisy observations
    need a separately calibrated, noise-debiased gradient estimator.
    """
    if green.ndim != 3 or min(green.shape[-2:]) < 8 or any(n % 8 for n in green.shape[-2:]):
        raise ValueError("green must be Bx(H/2)x(W/2), with H,W multiples of 16")
    if not green.is_floating_point():
        raise ValueError("green must be floating point camera radiance")
    image = green if green.dtype == torch.float64 else green.float()
    p = F.pad(image[:, None], (1,) * 4, mode="reflect")
    gx = (p[:, :, 1:-1, 2:] - p[:, :, 1:-1, :-2]) / 4
    gy = (p[:, :, 2:, 1:-1] - p[:, :, :-2, 1:-1]) / 4
    moments = F.avg_pool2d(torch.cat((gx.square(), gy.square(), gx * gy, image[:, None]), 1), 8)
    xx, yy, xy, mean = moments.unbind(1)
    a = torch.as_tensor(alpha, device=image.device, dtype=image.dtype).reshape(-1, 1, 1)
    b = torch.as_tensor(beta, device=image.device, dtype=image.dtype).reshape(-1, 1, 1)
    if a.shape[0] not in (1, len(image)) or b.shape[0] not in (1, len(image)):
        raise ValueError("alpha and beta must be scalar or have one value per image")
    variance = (a * mean.clamp_min(0) + b).clamp_min(torch.finfo(image.dtype).tiny)
    trace = xx + yy
    delta = ((xx - yy).square() + 4 * xy.square()).sqrt()
    angle = .5 * torch.atan2(2 * xy, xx - yy)
    return dict(strength=trace / variance,
                coherence=torch.where(trace > 0, (delta / trace.clamp_min(1e-30)).clamp(0, 1), 0.),
                normal=torch.stack((angle.cos(), angle.sin()), -1))


def _lookup_index(strength, parameters):
    knots = strength.new_tensor(parameters["texture_knots"])
    offset = parameters["texture_offset"]
    axis = torch.log1p(knots / offset)
    x = torch.log1p(strength.clamp_min(0) / offset).clamp(axis[0], axis[-1])
    upper = torch.searchsorted(axis, x.contiguous()).clamp(1, len(axis) - 1)
    weight = (x - axis[upper - 1]) / (axis[upper] - axis[upper - 1])
    return upper, weight


def _lookup_with_index(upper, weight, values, logarithmic=False):
    table = weight.new_tensor(values)
    if logarithmic:
        table = table.log()
    w = weight.reshape(*weight.shape, *((1,) * (table.ndim - 1)))
    value = table[upper - 1] * (1 - w) + table[upper] * w
    return value.exp() if logarithmic else value


def _lookup(strength, values, parameters, logarithmic=False):
    upper, weight = _lookup_index(strength, parameters)
    return _lookup_with_index(upper, weight, values, logarithmic=logarithmic)


def conditional_parameters(structure, parameters, *, _index=None):
    """Conditional component variances and probabilities, without drawing errors."""
    strength, coherence = structure["strength"], structure["coherence"].clamp(0, 1)
    upper, weight = _lookup_index(strength, parameters) if _index is None else _index
    variance = _lookup_with_index(upper, weight, parameters["variance"], logarithmic=True)
    anisotropy = _lookup_with_index(upper, weight, parameters["anisotropy"])
    normal_variance = variance * (1 - anisotropy * coherence[..., None])
    tangent_variance = variance * (1 + anisotropy * coherence[..., None])
    probability = _lookup_with_index(upper, weight, parameters["tail_probability"])
    return normal_variance, tangent_variance, probability


def _sample_v1(flow_true, structure, *, seed, parameters=None, return_reliability=True):
    """Add calibrated error to [B,F,GH,GW,2] true flow, in native-pixel units.

    structure comes from block_structure and is shared by the support frames.
    Return flow/error and, by default, reliability [B,F,8*GH,8*GW]. Inputs are not
    mutated. The function is pure PyTorch after optional JSON loading, supports
    batches on CPU/CUDA, and needs neither the native front end nor NumPy.
    """
    if flow_true.ndim != 5 or flow_true.shape[-1] != 2 or flow_true.shape[1] < 1:
        raise ValueError("flow_true must be BxFxGHxGWx2")
    if flow_true.dtype not in (torch.float32, torch.float64):
        raise ValueError("flow_true must be float32 or float64; disable AMP for acquisition")
    batch, frames, gh, gw, _ = flow_true.shape
    if (structure["strength"].shape != (batch, gh, gw) or structure["coherence"].shape != (batch, gh, gw)
            or structure["normal"].shape != (batch, gh, gw, 2)):
        raise ValueError("structure and flow grids disagree")
    if any(value.device != flow_true.device for value in structure.values()):
        raise ValueError("structure and flow must be on the same device")
    structure = {key: value.to(dtype=flow_true.dtype) for key, value in structure.items()}
    parameters = load_calibration() if parameters is None else parameters
    random_device = "cpu" if flow_true.device.type == "mps" else flow_true.device
    per_sample = isinstance(seed, (list, tuple))
    if per_sample:
        if len(seed) != batch:
            raise ValueError("registration requires one ID per sample")
        generators = [torch.Generator(device=random_device).manual_seed(int(s)) for s in seed]
    else:
        generators = [torch.Generator(device=random_device).manual_seed(int(seed))]

    def draw(fn, shape):
        if not per_sample or batch == 1:
            return fn(shape, dtype=flow_true.dtype, device=random_device, generator=generators[0]).to(flow_true.device)
        block = (shape[0] // batch, *shape[1:])
        return torch.cat([fn(block, dtype=flow_true.dtype, device=random_device, generator=g)
                          for g in generators]).to(flow_true.device)

    lookup_index = _lookup_index(structure["strength"], parameters)
    normal_variance, tangent_variance, probability = conditional_parameters(structure, parameters, _index=lookup_index)
    support_shape = (batch, frames - 1, gh, gw)
    rand = lambda shape: draw(torch.rand, shape)
    tail = rand(support_shape) < probability[:, None]

    def component(table):
        return torch.where(tail, table[..., 1][:, None], table[..., 0][:, None])

    raw_kernel = parameters["spatial"]["kernel_1d"]
    norm = math.sqrt(sum(v * v for v in raw_kernel))
    weights = [v / norm for v in raw_kernel]
    halo = len(weights) - 1
    field = draw(torch.randn, (batch * (frames - 1), 2, gh + halo, gw + halo))
    if frames > 1:
        with torch.autocast(device_type=flow_true.device.type, enabled=False):
            horiz = field[..., :gw] * weights[0]
            for tap in range(1, len(weights)):
                horiz = horiz + field[..., tap:tap + gw] * weights[tap]
            vert = horiz[..., :gh, :] * weights[0]
            for tap in range(1, len(weights)):
                vert = vert + horiz[..., tap:tap + gh, :] * weights[tap]
            field = vert
    field = field.reshape(batch, frames - 1, 2, gh, gw).permute(0, 1, 3, 4, 2)
    sigma_n, sigma_t = component(normal_variance).sqrt(), component(tangent_variance).sqrt()
    normal = structure["normal"][:, None]
    error = sigma_t[..., None] * field + (sigma_n - sigma_t)[..., None] * (field * normal).sum(-1, keepdim=True) * normal
    error = torch.cat((flow_true.new_zeros(batch, 1, gh, gw, 2), error), 1)
    result = dict(flow=flow_true + error, error=error)
    if not return_reliability:
        return result

    confidence = parameters["confidence"]
    upper, weight = lookup_index
    p_good = component(_lookup_with_index(upper, weight, confidence["good_probability"]))
    good = rand(support_shape) < p_good

    def state(values):
        table = _lookup_with_index(upper, weight, values)
        flat = table.reshape(batch, gh, gw, 4, *table.shape[5:])
        index = (2 * tail.long() + good.long())[..., None]
        if flat.ndim == 5:
            index = index[..., None].expand(*index.shape, flat.shape[-1])
        expanded = flat[:, None].expand(batch, frames - 1, *flat.shape[1:])
        return expanded.gather(4, index).squeeze(4)

    p_zero, p_one = state(confidence["zero_probability"]), state(confidence["one_probability"])
    quantiles = state(confidence["continuous_quantiles"])
    u, v = rand((*support_shape, 64)), rand((*support_shape, 64))
    location = v * (quantiles.shape[-1] - 1)
    lower = location.long().clamp(max=quantiles.shape[-1] - 2)
    fraction = location - lower
    cells = quantiles.gather(-1, lower) * (1 - fraction) + quantiles.gather(-1, lower + 1) * fraction
    cells = torch.where(u < p_zero[..., None], 0., torch.where(u < (p_zero + p_one)[..., None], 1., cells))
    cells = cells.reshape(batch, frames - 1, gh, gw, 8, 8).permute(0, 1, 2, 4, 3, 5).reshape(batch, frames - 1, gh * 8, gw * 8)
    result["reliability"] = torch.cat((flow_true.new_ones(batch, 1, gh * 8, gw * 8), cells), 1)
    return result


SCHEMA = "n7-registration-v2"
LEGACY_SCHEMA = "n7-registration-error-v1"
TEXTURE_CUTS = (.01, .1, 1., 10., 100.)
ERROR_CUTS = (.125, .5, 2., 4.)
SHIFT_CUTS = (.5, 2., 6.)
PERIODIC_SCORE = .55
MISMATCH_CUT = 3.
CONFIDENCE_BINS = 8
PERIOD_CANDIDATES = tuple((dx, dy, half) for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1))
                          for half in (1, 2, 3, 4, 6, 8, 12))


SAMPLER_VERSION = "n7-registration-counter-v2"
ACCEPTANCE_CRITERIA = "n7-registration-criteria-b4"
SPATIAL_SIDES = (4, 8, 16, 32)


def validate_sampler_version(parameters):
    if parameters["schema"] == SCHEMA and parameters.get("sampler_version") != SAMPLER_VERSION:
        raise ValueError(f"Invalid registration calibration sampler version, expected {SAMPLER_VERSION}")


def validate_accepted_calibration(parameters, *, acquisition_calibration=None):
    """Validate formal identities after verifying the independently approved file digest."""
    parameters = validate_calibration(parameters)
    acceptance = parameters.get("acceptance")

    def digest(value):
        return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)

    if (parameters["schema"] != SCHEMA or parameters.get("partial") is not False
            or not isinstance(acceptance, dict) or acceptance.get("passed") is not True
            or acceptance.get("criteria") != ACCEPTANCE_CRITERIA or not digest(acceptance.get("report_sha256"))
            or not digest(parameters.get("frontend_build")) or not digest(parameters.get("fit_receipt_sha256"))):
        raise ValueError("Requires a formally accepted v2 calibration")
    if acquisition_calibration is not None and parameters.get("acquisition_calibration") != acquisition_calibration:
        raise ValueError("Accepted registration calibration does not match current acquisition calibration")
    return parameters


def validate_calibration(parameters):
    """Check calibration tables at the JSON boundary."""
    if not isinstance(parameters, dict) or parameters.get("schema") not in (SCHEMA, LEGACY_SCHEMA):
        raise ValueError("Unknown registration calibration schema")

    def finite(value):
        if isinstance(value, (list, tuple)):
            return all(map(finite, value))
        if isinstance(value, dict):
            return all(map(finite, value.values()))
        return not isinstance(value, float) or math.isfinite(value)

    def table(value, shape, low=-math.inf, high=math.inf):
        if not shape:
            return type(value) in (int, float) and low <= value <= high
        return isinstance(value, list) and len(value) == shape[0] and all(
            table(item, shape[1:], low, high) for item in value)

    def cdf(value, shape):
        def ordered(rows):
            if isinstance(rows[0], list):
                return all(map(ordered, rows))
            return abs(rows[-1]-1) <= 1e-6 and all(left <= right for left, right in zip(rows, rows[1:]))

        return table(value, shape, 0, 1) and ordered(value)

    if not finite(parameters):
        raise ValueError("Nonfinite registration calibration")
    if parameters["schema"] == LEGACY_SCHEMA:
        try:
            knots = parameters["texture_knots"]
            count = len(knots)
            confidence = parameters["confidence"]
            kernel = parameters["spatial"]["kernel_1d"]
            quantiles = confidence["continuous_quantiles"]
            quantile_count = len(quantiles[0][0][0])
            valid = (count >= 2 and table(knots, (count,), 0.)
                     and all(left < right for left, right in zip(knots, knots[1:]))
                     and table(parameters["texture_offset"], (), 1e-12)
                     and table(parameters["variance"], (count, 2), 1e-12)
                     and table(parameters["anisotropy"], (count, 2), -.999, .999)
                     and table(parameters["tail_probability"], (count,), 0, 1)
                     and table(kernel, (len(kernel),)) and any(kernel)
                     and table(confidence["good_probability"], (count, 2), 0, 1)
                     and all(table(confidence[key], (count, 2, 2), 0, 1)
                             for key in ("zero_probability", "one_probability"))
                     and quantile_count >= 2 and table(quantiles, (count, 2, 2, quantile_count), 0, 1))
            if valid:
                for zero, one, curve in zip(confidence["zero_probability"], confidence["one_probability"], quantiles):
                    for atom_zero, atom_one, component in zip(zero, one, curve):
                        valid &= all(left+right <= 1+1e-6 for left, right in zip(atom_zero, atom_one))
                        valid &= all(all(left <= right for left, right in zip(row, row[1:])) for row in component)
        except (KeyError, TypeError, IndexError) as error:
            raise ValueError("Malformed legacy registration calibration") from error
        if not valid:
            raise ValueError("Invalid legacy registration calibration")
        return parameters
    validate_sampler_version(parameters)
    try:
        local, spatial, bias, frame, region, confidence = (
            parameters[key] for key in ("local", "spatial", "bias", "frame", "region", "confidence"))
        sides = spatial["sides"]
        checks = {
            "enabled": all(type(group["enabled"]) is bool for group in (local, spatial, bias, frame, region, confidence)),
            "local": (table(local["variance"], (6, 2), 1e-12) and table(local["anisotropy"], (6, 2), -.999, .999)
                      and table(local["tail_probability"], (6,), 0, 1)
                      and table(local.get("edge_scale", 1.), (), 1e-6)),
            "spatial": (isinstance(sides, list) and len(sides) <= 16
                        and all(type(side) is int and 1 <= side <= 128 for side in sides)
                        and table(spatial["weights"], (len(sides)+1,), 0, 1)
                        and abs(sum(spatial["weights"])-1) <= 1e-6),
            "bias": (table(bias["mean"], (6, 2)) and table(bias["frame_sd"], (2,), 0)
                     and table(bias["shared_sd"], (2,), 0)),
            "frame": (table(frame["probability"], (16,), 0, 1) and bool(frame["vectors"])
                      and table(frame["vectors"], (len(frame["vectors"]), 2))
                      and table(frame.get("shared_probability", 0.), (), 0, 1)
                      and table(frame.get("residual_scale", 0.), (), 0)),
            "region": (table(region["rates"], (8,), 0, 1)
                       and table(region["phase_probability"], (), 0, 1) and bool(region["regions"])
                       and table(region["regions"], (len(region["regions"]), 4))
                       and all(1 <= row[0] <= 16 and row[0] == row[1] and row[0] == round(row[0])
                               for row in region["regions"])),
            "confidence": (cdf(confidence["state_cdf"], (120, 3))
                           and cdf(confidence["cell_cdf"], (120, 3, CONFIDENCE_BINS+2))),
        }
        for group, count in (("local", 6), ("frame", 16), ("region", 8), ("confidence", 120)):
            rows = parameters.get("fallback", {}).get(group)
            if rows is not None:
                checks[group] &= (len(rows) == count and all(
                    type(row["target"]) is int and 0 <= row["target"] < count
                    and type(row["samples"]) is int and row["samples"] >= 0
                    and type(row["sparse"]) is bool for row in rows))
        if "vector_catalogs" in frame:
            checks["frame"] &= (len(frame["vector_catalogs"]) == 16 and all(
                rows and table(rows, (len(rows), 2)) for rows in frame["vector_catalogs"]))
        if "phase_radii" in region:
            checks["region"] &= bool(region["phase_radii"]) and table(
                region["phase_radii"], (len(region["phase_radii"]), 2), 1, 16) and all(
                    row[0] == row[1] and row[0] == round(row[0]) for row in region["phase_radii"])
        if "atom_catalogs" in confidence:
            catalogs = confidence["atom_catalogs"]
            lower, upper = (0, .25, .95), (.25, .95, 2)
            checks["confidence"] &= (len(catalogs) == 120 and all(len(states) == 3 and all(
                rows and all(table(row, (2,), 0, 1) and sum(row) <= 1+1e-6
                             and lower[state] <= row[1] < upper[state] for row in rows)
                for state, rows in enumerate(states)) for states in catalogs))
        checks["confidence"] &= table(confidence.get("adjacent_share", 0.), (), 0, 1)
        for name in ("atom_target", "continuous_target"):
            if name in confidence:
                checks["confidence"] &= (table(confidence[name], (120, 3), 0, 119)
                                         and all(type(value) is int for row in confidence[name] for value in row))
        if "continuous_supported" in confidence:
            rows = confidence["continuous_supported"]
            checks["confidence"] &= (len(rows) == 120 and all(len(row) == 3 and all(
                type(value) is bool for value in row) for row in rows))
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError("Malformed registration calibration tables") from error
    if invalid := [key for key, valid in checks.items() if not valid]:
        raise ValueError(f"Invalid registration calibration tables: {', '.join(invalid)}")
    return parameters


def bucket(value, cuts):
    return (value[..., None] >= value.new_tensor(cuts)).sum(-1)


@dataclass(frozen=True)
class VisibleRegistration:
    raw: torch.Tensor
    kinds: torch.Tensor
    cfa: torch.Tensor
    noise_alpha: torch.Tensor
    noise_beta: torch.Tensor
    flow_true: torch.Tensor
    full_size: tuple
    source_origin: tuple


def visible_registration(capture, *, full_size, source_origin):
    keys = ("raw", "kinds", "cfa", "noise_alpha", "noise_beta", "flow_true")
    return VisibleRegistration(*(capture[key] for key in keys), full_size, source_origin)


def block_mean(value):
    return F.avg_pool2d(value, 8, stride=8)


def raw_structure(green, valid, variance):
    """Green phases [B,F,2,H/2,W/2]. Central-difference null assumes independent noise."""
    padded = F.pad(green, (1, 1, 1, 1))
    keep = F.pad(valid, (1, 1, 1, 1))
    variance = F.pad(variance, (1, 1, 1, 1))
    left, right = (..., slice(1, -1), slice(None, -2)), (..., slice(1, -1), slice(2, None))
    top, bottom = (..., slice(None, -2), slice(1, -1)), (..., slice(2, None), slice(1, -1))
    select = valid & keep[left] & keep[right] & keep[top] & keep[bottom]
    gx, gy = (padded[right]-padded[left])*.25, (padded[bottom]-padded[top])*.25
    nx, ny = (variance[left]+variance[right])/16, (variance[top]+variance[bottom])/16

    gradients = torch.stack((gx.square(), gx*gy, gy.square(), nx, ny), 3)
    moments = torch.cat((select[:, :, :, None].float(), torch.where(select[:, :, :, None], gradients, 0.),
                         valid[:, :, :, None].float(), torch.where(valid, green, 0.)[:, :, :, None]), 3)
    pooled = block_mean(moments.flatten(0, 1).flatten(1, 2)).reshape(
        *green.shape[:3], moments.shape[3], green.shape[-2]//8, green.shape[-1]//8).sum(2)
    weight, xx, xy, yy, nx, ny, pixels, level = pooled.unbind(2)
    count = weight*64
    denominator = weight.clamp_min(1/64)[..., None]
    observed = torch.stack((xx, xy, yy), -1)/denominator
    correction = torch.stack((nx, torch.zeros_like(weight), ny), -1)/denominator
    mean = level/pixels.clamp_min(1/64)
    return dict(raw_j=observed, debiased_j=observed-correction, gradient_count=count.to(torch.uint8),
                mean_level=mean, green_count=(pixels*64).to(torch.uint8))


def raw_primitives(visible, *, all_periods=False):
    raw, kinds = visible.raw, visible.kinds
    batch, frames, height, width = raw.shape
    shape = (height//2, width//2)
    phases = (visible.cfa == 1).to(torch.int64).sort(dim=-1, descending=True, stable=True).indices[:, :2]
    packed = F.pixel_unshuffle(raw, 2).reshape(batch, frames, 4, *shape)
    kind = F.pixel_unshuffle(kinds, 2).reshape_as(packed)
    indices = phases[:, None, :, None, None].expand(batch, frames, 2, *shape)
    green = packed.gather(2, indices)
    valid = kind.gather(2, indices) == 0
    index = phases[:, None].expand(batch, frames, 2)
    alpha, beta = (value.gather(-1, index)[..., None, None] for value in (visible.noise_alpha, visible.noise_beta))
    variance = alpha*green.clamp_min(0)+beta
    result = raw_structure(green, valid, variance)
    result["noise_level"] = (block_mean((variance*valid).flatten(0, 1)).reshape(
        batch, frames, 2, height//16, width//16).sum(2)*64/result["green_count"].clamp_min(1))
    result["censored"] = torch.stack([F.avg_pool2d(mask.float(), 16) for mask in
                                    (kinds == 1, kinds == 2, kinds >= 3)], -1)
    qy, qx = torch.meshgrid(*(torch.arange(axis, device=raw.device, dtype=raw.dtype) for axis in shape), indexing="ij")
    field = visible.flow_true.repeat_interleave(8, 2).repeat_interleave(8, 3)/2
    grid = (torch.stack((qx, qy), -1) + field + .5)*raw.new_tensor((2/shape[1], 2/shape[0]))-1
    aligned, good, aligned_noise = F.grid_sample(torch.cat((green, valid.to(raw.dtype), variance), 2).flatten(0, 1),
        grid.flatten(0, 1), align_corners=False).reshape(batch, frames, 6, *shape).split(2, 2)
    common = (good >= 1-1e-6) & valid[:, :1]
    def aligned_sum(value):
        pooled = block_mean(torch.where(common, value, 0.).flatten(0, 1)).sum(1)
        return pooled.reshape(batch, frames, height//16, width//16)*64

    count = block_mean(common.flatten(0, 1).to(raw.dtype)).sum(1).reshape(
        batch, frames, height//16, width//16)*64
    result.update(aligned_count=count.to(torch.uint8),
                  aligned_difference=aligned_sum(aligned-green[:, :1])/count.clamp_min(1),
                  aligned_variance=aligned_sum(aligned_noise+variance[:, :1])/count.clamp_min(1))
    if all_periods:
        result["period_lags"] = torch.cat([period_lags(green[:, frame:frame+1], valid[:, frame:frame+1],
            result["noise_level"][:, frame:frame+1], frozen=True) for frame in range(frames)], 1)
    else:
        result["period_lags"] = period_lags(green[:, :1], valid[:, :1], result["noise_level"])
    return result


def period_lags(green, valid, noise_level, *, frozen=False):
    """Signed half/full-period correlations, one per candidate and frame."""
    batch, frames, _, height, width = green.shape
    plane = green.mean(2).reshape(-1, 1, height, width)
    keep = valid.all(2).reshape_as(plane)
    padded = F.pad(plane, (24,)*4)
    square = plane.square()
    square_pad = F.pad(square, (24,)*4)
    valid_pad = F.pad(keep, (24,)*4)
    noise2 = (noise_level[:, :frames].flatten(0, 1)[:, None]*.5).square()
    keys = tuple(dict.fromkeys((dx, dy, lag) for dx, dy, half in PERIOD_CANDIDATES for lag in (half, 2*half)))

    def score(fraction, sums):
        denominator = fraction.clamp_min(1/64)
        first, second, square_first, square_second, cross = (value/denominator for value in sums)
        energy = (square_first-first.square()).clamp_min(0)
        shifted_energy = (square_second-second.square()).clamp_min(0)
        correlation = (cross-first*second)/(energy*shifted_energy+noise2).clamp_min(1e-24).sqrt()
        return torch.where(fraction >= .5, correlation.clamp(-1, 1), 0.)

    def shifted(array, dx, dy, lag):
        top, left = 24+dy*lag, 24+dx*lag
        return array[..., top:top+height, left:left+width]

    scores = []
    if frozen:
        for key in keys:
            view = shifted(padded, *key)
            mask = keep & shifted(valid_pad, *key)
            moments = (plane, view, square, shifted(square_pad, *key), plane*view)
            scores.append(score(block_mean(mask.float()), [block_mean(torch.where(mask, value, 0.)) for value in moments]))
    else:
        for start in range(0, len(keys), 4):
            group = keys[start:start+4]
            views = torch.cat([shifted(padded, *key) for key in group], 1)
            squares = torch.cat([shifted(square_pad, *key) for key in group], 1)
            mask = keep & torch.cat([shifted(valid_pad, *key) for key in group], 1)
            moments = torch.stack((mask.float(), plane.expand_as(views), views, square.expand_as(views),
                                   squares, plane*views), 2)
            fraction, *sums = block_mean(torch.where(mask[:, :, None], moments, 0.).flatten(1, 2)).unflatten(
                1, (len(group), 6)).unbind(2)
            scores.append(score(fraction, sums))
    ordered = torch.cat(scores, 1)
    indices = torch.tensor([keys.index((dx, dy, lag)) for dx, dy, half in PERIOD_CANDIDATES
                            for lag in (half, 2*half)], device=green.device)
    return ordered.index_select(1, indices).movedim(1, -1).unflatten(-1, (-1, 2)).unflatten(0, (batch, frames))


def features_from_primitives(primitives, truth, edge):
    xx, xy, yy = primitives["debiased_j"][:, 0].unbind(-1)
    trace = xx+yy
    delta = ((xx-yy).square()+4*xy.square()).sqrt()
    major, minor = ((trace+delta)*.5).clamp_min(0), ((trace-delta)*.5).clamp_min(0)
    energy = major+minor
    angle = .5*torch.atan2(2*xy, xx-yy)
    estimable = primitives["gradient_count"][:, 0] >= 32
    strength = torch.where(estimable, energy/primitives["noise_level"][:, 0].clamp_min(1e-12), -1.)
    coherence = torch.where(estimable, (major-minor)/energy.clamp_min(1e-24), 0.)
    normal = torch.stack((angle.cos(), angle.sin()), -1)
    score = primitives["period_lags"][:, 0]
    ambiguity = torch.minimum(-score[..., 0], score[..., 1])
    best, which = ambiguity.max(-1)
    vectors = truth.new_tensor([(4*dx*half, 4*dy*half) for dx, dy, half in PERIOD_CANDIDATES])
    period = torch.where((best > 0)[..., None], vectors[which], 0.)
    mismatch = primitives["aligned_difference"].abs()/primitives["aligned_variance"].clamp_min(1e-12).sqrt()
    mismatch = torch.where(primitives["aligned_count"] >= 32, mismatch, -1.)
    translation = lower_median(truth.flatten(2, 3).movedim(-1, -2))
    features = dict(mismatch=mismatch, periodic_score=best.clamp_min(0), period_vector=period, translation=translation,
                    jump=translation.norm(dim=-1) > 6, edge=edge)
    return dict(strength=strength, coherence=coherence, normal=normal, estimable=estimable), features


def edge_blocks(flow, source_origin, full_size, margin=32):
    """Physical edge blocks, independent of ROI boundaries."""
    height, width = flow.shape[-3:-1]
    yy = torch.arange(height, device=flow.device) * 16 + source_origin[0]
    xx = torch.arange(width, device=flow.device) * 16 + source_origin[1]
    return ((yy < margin) | (yy + 16 > full_size[0] - margin))[:, None] | (
        (xx < margin) | (xx + 16 > full_size[1] - margin))[None, :]


def frame_class(translation, jump, strength):
    width = len(SHIFT_CUTS) + 1
    weak = lower_median(strength.flatten(-2)) < .1
    return bucket(translation.norm(dim=-1), SHIFT_CUTS) + width * (
        jump.long() + 2 * weak[..., None].long())


def region_class(strength, mismatch, periodic_score):
    return ((strength < .1).long() + 2 * (mismatch >= MISMATCH_CUT).long()
            + 4 * (periodic_score >= PERIODIC_SCORE).long())


def confidence_class(strength, error, mismatch, edge):
    return (bucket(strength, TEXTURE_CUTS) + (len(TEXTURE_CUTS)+1) *
            (bucket(error, ERROR_CUTS) + (len(ERROR_CUTS)+1) *
             ((mismatch >= MISMATCH_CUT).long() + 2 * edge.long())))


def confidence_physical_support(flow, source_origin, full_size):
    from .simulate import frontend_bounds

    return frontend_bounds(flow, source_origin=source_origin, full_size=full_size,
                           shape=tuple(axis*16 for axis in flow.shape[-3:-1]))


def motion_basis(translation):
    axis = translation / translation.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return torch.where(translation.norm(dim=-1, keepdim=True) > .05, axis, axis.new_tensor((1., 0.)))


def mix64(value):
    """SplitMix64 finalizer on signed int64 with logical shifts and wrapping products."""
    value = (value ^ ((value >> 30) & 0x3ffffffff)) * -4658895280553007687
    value = (value ^ ((value >> 27) & 0x1fffffffff)) * -7723592293110705685
    return value ^ ((value >> 31) & 0x1ffffffff)


def counter_bits(ids, domain, layer, frame, row, col, lane):
    """Address a stream with signed 16-bit block coordinates and 8-bit frame/lane."""
    address = (((((row & 65535) << 16) | (col & 65535)) << 8 | frame) << 8) | lane
    namespace = domain*256+layer
    counter = torch.as_tensor(address | (namespace << 48), device=ids.device, dtype=torch.int64)
    return mix64(mix64(ids ^ 0x365673214ab51903) ^ mix64(counter))


class _Counter:
    def __init__(self, reference, ids, origin):
        self.reference = reference
        self.device = torch.device("cpu") if reference.device.type == "mps" else reference.device
        self.ids = sample_seeds(ids, len(reference), self.device)[:, None, None, None, None]
        self.origin = tuple(axis//16 for axis in origin)

    def uniform(self, domain, *, layer=0, frames=1, height=None, width=None, lanes=1, halo=0, pair=False):
        def axis(length):
            return torch.arange(length, device=self.device, dtype=torch.int64)

        frame = axis(frames)[None, :, None, None, None]
        row = (axis(height)+self.origin[0]-halo)[None, None, :, None, None] if height is not None else 0
        col = (axis(width)+self.origin[1]-halo)[None, None, None, :, None] if width is not None else 0
        if pair:
            parity = self.uniform(12) >= .5
            parity = parity.to(self.device, torch.int64)
            col = ((col+parity)//2)*2-parity
        bits = counter_bits(self.ids, domain, layer, frame, row, col, axis(lanes))
        high = ((bits >> 40) & 0xffffff).to(self.reference.dtype)
        return (high*2**-24).clamp_min(2**-25).to(self.reference.device)

    def normal(self, domain, **options):
        first, second = self.uniform(domain, lanes=2, **options).unbind(-1)
        radius = (-2*first.log()).sqrt()
        angle = (2*math.pi)*second
        return torch.stack((radius*angle.cos(), radius*angle.sin()), -1)


def local_white(flow, seed, source_origin=(0, 0), *, side=1, layer=0):
    """Unfiltered Cartesian white field at absolute sensor block addresses."""
    _, frames, height, width, _ = flow.shape
    return _Counter(flow, seed, source_origin).normal(1, layer=layer, frames=frames,
        height=height+side-1, width=width+side-1, halo=side//2)


def _fallback(parameters, name, index):
    rows = parameters.get("fallback", {}).get(name)
    return index if rows is None else index.new_tensor([row["target"] for row in rows])[index]


def _catalog(reference, rows, uniform, index=None):
    if index is None:
        return reference.new_tensor(rows)[(uniform*len(rows)).long()]
    lengths = index.new_tensor([len(values) for values in rows])
    offsets = lengths.cumsum(0)-lengths
    flat = reference.new_tensor([row for values in rows for row in values])
    return flat[offsets[index]+(uniform*lengths[index]).long()]


def _local_error(flow, structure, edge, parameters, draw):
    batch, frames, height, width, _ = flow.shape
    local = parameters["local"]
    if not local["enabled"]:
        return torch.zeros_like(flow)
    strength, coherence, normal = (structure[key] for key in ("strength", "coherence", "normal"))
    texture = _fallback(parameters, "local", bucket(strength, TEXTURE_CUTS))
    variances, anisotropy, probability = (flow.new_tensor(local[key])[texture]
                                          for key in ("variance", "anisotropy", "tail_probability"))
    tail = draw.uniform(2, frames=frames, height=height, width=width)[..., 0] < probability[:, None]
    variance = torch.where(tail, variances[:, None, ..., 1], variances[:, None, ..., 0])
    elongation = torch.where(tail, anisotropy[:, None, ..., 1], anisotropy[:, None, ..., 0])*coherence[:, None]
    scale = variance.sqrt()*torch.where(edge[:, None], local.get("edge_scale", 1.), 1.)
    sigma_n, sigma_t = scale * (1-elongation).sqrt(), scale * (1+elongation).sqrt()
    spatial = parameters["spatial"]
    field = draw.normal(1, frames=frames, height=height, width=width)
    if spatial["enabled"]:
        weights = spatial["weights"]
        field = field * math.sqrt(weights[0])
        for side, weight in zip(spatial["sides"], weights[1:]):
            if weight > 0:
                white = draw.normal(1, layer=side, frames=frames, height=height+side-1,
                                    width=width+side-1, halo=side//2)
                pooled = F.avg_pool2d(white.flatten(0, 1).movedim(-1, 1), side, stride=1)
                field = field + (math.sqrt(weight)*side)*pooled.movedim(1, -1).reshape(batch, frames, height, width, 2)
    normal = normal[:, None]
    return sigma_t[..., None]*field + (sigma_n-sigma_t)[..., None]*(field*normal).sum(-1, keepdim=True)*normal


def _frame_states(flow, translation, jump, strength, parameters, draw):
    batch, frames = flow.shape[:2]
    bias_error = flow.new_zeros(batch, frames, 2)
    fault_error = torch.zeros_like(bias_error)
    failed = torch.zeros(batch, frames, dtype=torch.bool, device=flow.device)
    bias = parameters["bias"]
    if bias["enabled"]:
        bias_error = (flow.new_tensor(bias["mean"])[:frames]
                      + draw.normal(3)[:, :, 0, 0]*flow.new_tensor(bias["shared_sd"])
                      + draw.normal(4, frames=frames)[:, :, 0, 0]*flow.new_tensor(bias["frame_sd"]))
    fault = parameters["frame"]
    if fault["enabled"]:
        index = frame_class(translation, jump, strength)
        target = _fallback(parameters, "frame", index)
        occurrence = draw.uniform(5, frames=frames)[:, :, 0, 0, 0]
        if fault.get("shared_probability", 0.) > 0:
            shared = draw.uniform(5, layer=1, lanes=2)[:, :, 0, 0]
            occurrence = torch.where(shared[..., 0] < fault["shared_probability"], shared[..., 1], occurrence)
        failed = occurrence < flow.new_tensor(fault["probability"])[target]
        uniform = draw.uniform(5, layer=2, frames=frames)[:, :, 0, 0, 0]
        vectors = (_catalog(flow, fault["vector_catalogs"], uniform, target) if "vector_catalogs" in fault
                   else _catalog(flow, fault["vectors"], uniform))
        along, across = vectors.unbind(-1)
        axis = motion_basis(translation)
        perpendicular = torch.stack((-axis[..., 1], axis[..., 0]), -1)
        fault_error = along[..., None]*axis + across[..., None]*perpendicular
    return bias_error[:, :, None, None], fault_error[:, :, None, None], failed


def _regions(flow, strength, features, parameters, draw, failed):
    fault = parameters["region"]
    batch, frames, height, width, _ = flow.shape
    error = torch.zeros_like(flow)
    if not fault["enabled"]:
        return error
    classes = region_class(strength[:, None], features["mismatch"], features["periodic_score"][:, None])
    rates = flow.new_tensor(fault["rates"])[_fallback(parameters, "region", classes)]
    options = dict(frames=frames, height=height, width=width)
    occurrence, choice, priority = draw.uniform(6, lanes=3, **options).unbind(-1)
    active = (occurrence < rates) & ~failed[..., None, None]
    regions = _catalog(flow, fault["regions"], choice)
    radius = regions[..., 0].round().long()
    shifts = regions[..., 2:]
    if fault["phase_probability"] > 0:
        phase_draw, sign, shape_draw = draw.uniform(7, lanes=3, **options).unbind(-1)
        periodic = (features["periodic_score"][:, None] >= PERIODIC_SCORE) & (phase_draw < fault["phase_probability"])
        phase = torch.where(sign[..., None] < .5, -1., 1.)*features["period_vector"][:, None]
        shifts = torch.where(periodic[..., None], phase, shifts)
        if "phase_radii" in fault:
            radius = torch.where(periodic, _catalog(flow, fault["phase_radii"], shape_draw)[..., 0].round().long(), radius)
    active &= shifts.square().sum(-1) > 4.
    accepted = torch.zeros_like(priority)
    flat = shifts.reshape(batch*frames, height*width, 2)
    radii = {round(row[0]) for row in fault["regions"]+fault.get("phase_radii", [])}
    for size in sorted(radii):
        score = torch.where(active & (radius == size), priority, 0.)
        horizontal, x_index = F.max_pool2d(score.reshape(-1, 1, height, width), (1, 2*size+1), stride=1,
                                             padding=(0, size), return_indices=True)
        strongest, y_index = F.max_pool2d(horizontal, (2*size+1, 1), stride=1, padding=(size, 0),
                                          return_indices=True)
        indices = x_index.flatten(1).gather(1, y_index.flatten(1))
        placed = flat.gather(1, indices[..., None].expand(-1, -1, 2)).reshape_as(flow)
        strongest = strongest.reshape_as(accepted)
        error = torch.where((strongest > accepted)[..., None], placed, error)
        accepted = torch.maximum(accepted, strongest)
    return error


def _confidence(flow, strength, epe, features, edge, parameters, draw, valid=None):
    batch, frames, height, width, _ = flow.shape
    confidence = parameters["confidence"]
    if not confidence["enabled"]:
        return flow.new_ones(batch, frames, 8*height, 8*width) if valid is None else valid.to(flow.dtype)
    index = _fallback(parameters, "confidence", confidence_class(strength[:, None], epe, features["mismatch"], edge[:, None]))
    options = dict(frames=frames, height=height, width=width)
    uniforms = draw.uniform(8, lanes=2, **options)
    share = confidence.get("adjacent_share", 0.)
    if share > 0:
        pair = draw.uniform(9, pair=True, lanes=3, **options)
        uniforms = torch.where(pair[..., :1] < share, pair[..., 1:], uniforms)
    states = flow.new_tensor(confidence["state_cdf"])[index]
    state = (states <= uniforms[..., :1]).sum(-1).clamp_max(2)
    ranking = (draw.uniform(10, lanes=2, **options)*64).long()
    lane = torch.arange(64, device=flow.device)
    rank = (ranking[..., :1]+(ranking[..., 1:] | 1)*lane) & 63
    count = torch.full_like(state, 64)
    if valid is not None:
        mask = valid.reshape(batch, frames, height, 8, width, 8).transpose(3, 4).reshape_as(rank)
        count = mask.sum(-1)
        ordered = torch.empty_like(rank).scatter_(-1, rank, mask.long())
        rank = ordered.cumsum(-1).gather(-1, rank)-1
    low_mid, low_high = (count+3)//4, (95*count+99)//100
    redistribution = states[..., 0] + 1-states[..., 1]
    low_probability = torch.where(redistribution > 0, states[..., 0]/redistribution.clamp_min(1e-12), .5)
    state = torch.where((state == 1) & (low_mid == low_high),
                        torch.where(uniforms[..., 1] < low_probability, 0, 2), state)
    table = flow.new_tensor(confidence["cell_cdf"])
    atom_index = index if "atom_target" not in confidence else index.new_tensor(confidence["atom_target"])[index, state]
    continuous_index = (index if "continuous_target" not in confidence
                        else index.new_tensor(confidence["continuous_target"])[index, state])
    if "atom_catalogs" in confidence:
        atoms = _catalog(flow, [row for group in confidence["atom_catalogs"] for row in group],
                         uniforms[..., 1], atom_index*3+state)
    else:
        atom_cdf = table[atom_index, state]
        atoms = torch.stack((atom_cdf[..., 0], 1-atom_cdf[..., -2]), -1)
    minimum = torch.where(state == 0, 0, torch.where(state == 1, low_mid, low_high))
    maximum = torch.where(state == 0, low_mid-1, torch.where(state == 1, low_high-1, count)).clamp_min(0)
    zero, one = (atoms*count[..., None]).round().long().unbind(-1)
    one = torch.maximum(torch.minimum(one, maximum), minimum)
    zero = torch.minimum(zero, count-one)
    cdf = table[continuous_index, state]
    continuous = cdf[..., 1:-1]-cdf[..., :1]
    draws = draw.uniform(11, lanes=64, **options)
    if cdf.device.type == "mps":
        bins = (draws[..., None]*continuous[..., -1:, None] >= continuous[..., None, :]).sum(-1)
    else:
        bins = torch.searchsorted(continuous.contiguous(), draws*continuous[..., -1:], right=True)
    bins = bins.clamp_max(CONFIDENCE_BINS-1)
    inside = (bins + .5) / CONFIDENCE_BINS
    if "continuous_supported" in confidence:
        supported = torch.as_tensor(confidence["continuous_supported"], device=index.device)[index, state]
        inside = torch.where(supported[..., None], inside, 0.)
    cells = torch.where(rank < zero[..., None], 0., torch.where(rank >= (count-one)[..., None], 1., inside))
    if valid is not None:
        cells = torch.where(mask, cells, 0.)
    return cells.reshape(batch, frames, height, width, 8, 8).transpose(3, 4).reshape(batch, frames, 8*height, 8*width)


def _sample_v2(flow, structure, features, seed, parameters, return_reliability, source_origin, full_size):
    if flow.shape[1] == 1:
        result = dict(flow=flow, error=torch.zeros_like(flow))
        if return_reliability:
            result["reliability"] = flow.new_ones(len(flow), 1, flow.shape[2]*8, flow.shape[3]*8)
        return result
    truth = flow[:, 1:]
    draw = _Counter(truth, seed, source_origin)
    local = _local_error(truth, structure, features["edge"], parameters, draw)
    bias, fault, failed = _frame_states(truth, features["translation"][:, 1:], features["jump"][:, 1:],
                                      structure["strength"], parameters, draw)
    observed = dict(features, mismatch=features["mismatch"][:, 1:])
    region = _regions(truth, structure["strength"], observed, parameters, draw, failed)
    error = torch.where(failed[..., None, None, None], fault + local*parameters["frame"].get("residual_scale", 0.),
                        local + bias + region)
    placed = torch.cat((flow[:, :1], truth+error), 1)
    result = dict(flow=placed, error=torch.cat((torch.zeros_like(flow[:, :1]), error), 1))
    if return_reliability:
        valid = None
        if full_size is not None:
            valid = confidence_physical_support(placed, source_origin, full_size)[:, 1:]
        cells = _confidence(truth, structure["strength"], error.norm(dim=-1), observed, features["edge"],
                            parameters, draw, valid)
        result["reliability"] = torch.cat((torch.ones_like(cells[:, :1]), cells), 1)
    return result


def sample_registration(flow_true, structure, *, seed, parameters=None, features=None, return_reliability=True,
                        source_origin=(0, 0), full_size=None):
    """Sample by ID on the input device. The v1 calibration is still readable."""
    parameters = load_calibration() if parameters is None else parameters
    if parameters.get("schema") not in (SCHEMA, LEGACY_SCHEMA):
        raise ValueError("Unknown registration calibration schema")
    batch = len(flow_true)
    if not batch:
        raise ValueError("registration requires one ID per sample")
    if parameters["schema"] == SCHEMA:
        validate_sampler_version(parameters)
        if features is None:
            raise ValueError("v2 needs observed features and sensor bounds")
        return _sample_v2(flow_true, structure, features, seed, parameters, return_reliability, source_origin, full_size)
    seeds = (range(int(seed), int(seed)+batch) if isinstance(seed, Integral)
             else torch.as_tensor(seed).reshape(-1).tolist())
    seeds = [int(value) & (2**63-1) for value in seeds]
    if len(seeds) != batch or not batch:
        raise ValueError("registration requires one ID per sample")
    return _sample_v1(flow_true, structure, seed=seeds, parameters=parameters,
                      return_reliability=return_reliability)


def _v1_structure(visible):
    """Reference-frame structure for legacy v1, skipping unused 7-frame warping and period_lags."""
    raw, kinds = visible.raw[:, :1], visible.kinds[:, :1]
    batch, _, height, width = raw.shape
    shape = (height // 2, width // 2)
    phases = (visible.cfa == 1).to(torch.int64).sort(dim=-1, descending=True, stable=True).indices[:, :2]
    packed = F.pixel_unshuffle(raw, 2).reshape(batch, 1, 4, *shape)
    kind = F.pixel_unshuffle(kinds, 2).reshape_as(packed)
    indices = phases[:, None, :, None, None].expand(batch, 1, 2, *shape)
    green = packed.gather(2, indices)
    valid = kind.gather(2, indices) == 0
    index = phases[:, None].expand(batch, 1, 2)
    alpha = visible.noise_alpha[:, :1].gather(-1, index)[..., None, None]
    beta = visible.noise_beta[:, :1].gather(-1, index)[..., None, None]
    variance = alpha * green.clamp_min(0) + beta
    result = raw_structure(green, valid, variance)
    noise_level = (block_mean((variance * valid).flatten(0, 1)).reshape(
        batch, 1, 2, height // 16, width // 16).sum(2) * 64 / result["green_count"].clamp_min(1))
    xx, xy, yy = result["debiased_j"][:, 0].unbind(-1)
    trace = xx + yy
    delta = ((xx - yy).square() + 4 * xy.square()).sqrt()
    major, minor = ((trace + delta) * .5).clamp_min(0), ((trace - delta) * .5).clamp_min(0)
    energy = major + minor
    angle = .5 * torch.atan2(2 * xy, xx - yy)
    estimable = result["gradient_count"][:, 0] >= 32
    strength = torch.where(estimable, energy / noise_level[:, 0].clamp_min(1e-12), -1.)
    coherence = torch.where(estimable, (major - minor) / energy.clamp_min(1e-24), 0.)
    normal = torch.stack((angle.cos(), angle.sin()), -1)
    return dict(strength=strength, coherence=coherence, normal=normal, estimable=estimable)


def apply_frontend_bounds(result, *, full_size, source_origin, halo=None):
    """Apply physical sensor bounds, with replicated predicted halo errors."""
    from .simulate import frontend_bounds

    if halo is not None:
        error = F.pad(result["error"].flatten(0, 1).movedim(-1, 1), (1,)*4, mode="replicate")
        halo = halo + error.movedim(1, -1).reshape_as(halo)
    result["reliability"] *= frontend_bounds(
        result["flow"], source_origin=source_origin, full_size=full_size,
        shape=tuple(axis*16 for axis in result["flow"].shape[-3:-1]), halo_flow=halo)
    return result


@torch.no_grad()
def sample_visible(visible, *, seed, parameters):
    truth = visible.flow_true
    if parameters["schema"] == SCHEMA:
        edge = edge_blocks(truth, visible.source_origin, visible.full_size)[None]
        validate_sampler_version(parameters)
        structure, features = features_from_primitives(raw_primitives(visible), truth, edge)
        features["edge"] = edge.expand(len(truth), -1, -1)
        result = sample_registration(truth, structure, seed=seed, parameters=parameters, features=features,
                                     source_origin=visible.source_origin, full_size=visible.full_size)
        return result
    structure = _v1_structure(visible)
    result = sample_registration(truth, structure, seed=seed, parameters=parameters)
    return apply_frontend_bounds(result, full_size=visible.full_size, source_origin=visible.source_origin)


@torch.no_grad()
def model_registration(capture, *, seed, parameters, full_size, source_origin, motion, conditions=None):
    """N7Simulator provider ABI. The extra simulator arguments are ignored."""
    return sample_visible(visible_registration(capture, full_size=full_size, source_origin=source_origin),
                          seed=seed, parameters=parameters)
