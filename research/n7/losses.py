"""Tensor-only FP32 losses for N7, in camera-linear units on the 2x lattice.

Fixed, nested pooling is a ratio of masked sums; each block's contribution is
weighted by its valid population. No spatial prefilter mixes errors across
different scales. All scales and edge weights depend only on clean supervision.
Boundary flux diagnostics test compensation amplification by the bright/dark
scale ratio, not visual edge quality. The strict per-colour theorem applies
only to the main term. Full-loss diagnostics separate source-channel flux
from other channels' relative darkening; RGB sums can include hue-following
compensation. The supervised boundary sweep stops at white level 3.36;
G=8 is an out-of-range diagnostic. The loss itself never clips supervision.
Trained boundary quality belongs to the synthetic-window model-selection gate.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from numbers import Real
from pathlib import Path

import torch
import torch.nn.functional as F

LEVELS = (1, 2, 4, 8, 16)
LEVEL_WEIGHTS = (1.3, 1.15, 1.0, 1.0, 1.0)
PIXEL_SNR_KNEE = .03
PIXEL_SNR_KNEE_LOW = .08
NARROW_RIDGE_MAX_WIDTH = 4
NARROW_RIDGE_CONTRAST = 2.5
NARROW_RIDGE_COMPAT_FLOOR = .05
STRIDE2_GRADIENT_WEIGHT = .25
DIAG_GRADIENT_WEIGHT = .15
LUMA_EDGE_BOOST = 2.0
ENVELOPE_SPAN_SLACK = .02
ENVELOPE_SCALE_SLACK = .5
PARTIAL_SAT_WEIGHT = .35
DARK_MEDIAN_THRESHOLD = .012
DARK_LIFT_EXPOSURE = 8.
LUMA = (.2126, .7152, .0722)
EPSILON = .001
SRGB_TOE = .0031308


@dataclass(frozen=True)
class LossWeights:
    main: float = 1.
    chroma: float = .5
    display: float = .5
    pixel_snr: float = .65
    frame: float = .2
    chroma_gradient: float = .30
    luma_gradient: float = .35
    envelope: float = .05

    def __post_init__(self):
        if any(not math.isfinite(value) or value < 0 for value in vars(self).values()):
            raise ValueError("loss weights must be finite and nonnegative")


@dataclass(frozen=True)
class LossNormalizers:
    main: float = 1.
    chroma: float = 1.
    display: float = 1.
    pixel_snr: float = 1.
    frame: float = 1.
    chroma_gradient: float = 1.
    luma_gradient: float = 1.
    envelope: float = 1.

    def __post_init__(self):
        for name, value in vars(self).items():
            if isinstance(value, torch.Tensor) and value.ndim == 0:
                value = value.detach().item()
            if (not isinstance(value, Real) or isinstance(value, bool)
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(f"loss normalizer {name} must be a finite positive scalar")
            object.__setattr__(self, name, float(value))

    @classmethod
    def from_json(cls, path):
        """Load the eight calibrated divisors from the calibration record."""
        values = json.loads(Path(path).read_text(encoding="utf-8"))["normalizers"]
        if not isinstance(values, dict) or values.keys() != vars(cls()).keys():
            raise ValueError("calibration must contain all eight loss normalizers")
        return cls(**values)

    def to_dict(self):
        """Return a JSON-serializable copy for the training run record."""
        return dict(vars(self))


def _crop(value, margin):
    if not isinstance(margin, int) or margin < 0 or 2 * margin >= min(value.shape[-2:]):
        raise ValueError("margin must leave at least one supervised site")
    return value if margin == 0 else value[..., margin:-margin, margin:-margin]


def _field(value, reference, name):
    """Scalars, [C], [B,C], or tensors broadcastable to [B,C,H,W]."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must not be boolean")
    value = torch.as_tensor(value, device=reference.device, dtype=reference.dtype)
    if value.dtype == torch.bool:
        raise ValueError(f"{name} must not be boolean")
    if value.ndim == 1:
        value = value[None, :, None, None]
    elif value.ndim == 2:
        value = value[:, :, None, None]
    try:
        return torch.broadcast_to(value, reference.shape)
    except RuntimeError as error:
        raise ValueError(f"{name} does not broadcast to {tuple(reference.shape)}") from error


def _support_map(support_frames, reference):
    """Broadcast optional clean frame support counts to [B,1,H,W]."""
    if isinstance(support_frames, bool):
        raise ValueError("support_frames must not be boolean")
    value = torch.as_tensor(support_frames, device=reference.device, dtype=reference.dtype).detach()
    if value.dtype == torch.bool:
        raise ValueError("support_frames must not be boolean")
    shape = (reference.shape[0], 1, reference.shape[2], reference.shape[3])
    if value.ndim == 1:
        value = value[:, None, None, None]
    elif value.ndim == 3:
        value = value.unsqueeze(1)
    try:
        return torch.broadcast_to(value, shape)
    except RuntimeError as error:
        raise ValueError(f"support_frames does not broadcast to {shape}") from error


def _mask(valid, reference):
    if valid is None:
        return torch.ones_like(reference)
    valid = torch.as_tensor(valid, device=reference.device).detach()
    if valid.ndim == reference.ndim - 1:
        valid = valid.unsqueeze(-3)
    if not bool(((valid == 0) | (valid == 1)).all()):
        raise ValueError("valid must be a binary mask")
    try:
        return torch.broadcast_to(valid.to(reference.dtype), reference.shape)
    except RuntimeError as error:
        raise ValueError("valid does not broadcast to the supervised tensor") from error


def _mean(value, mask, denominator=None):
    mask = mask.expand_as(value)
    count = mask.sum() if denominator is None else denominator
    return torch.where(mask != 0, value, 0.).mul(mask).sum() / count.clamp_min(1)


def charbonnier(value, epsilon=EPSILON):
    """Zero at zero, including errors much smaller than epsilon."""
    square = value.square()
    return square / (torch.sqrt(square + epsilon * epsilon) + epsilon)


def _noise(target, sigma, alpha, beta):
    if sigma is not None:
        if alpha is not None or beta is not None:
            raise ValueError("supply sigma or (alpha, beta), not both")
        noise = _field(sigma, target, "sigma")
    else:
        if alpha is None or beta is None:
            raise ValueError("supply single-sample sigma or both alpha and beta")
        a, b = _field(alpha, target, "alpha"), _field(beta, target, "beta")
        if not bool(torch.isfinite(a).all() & torch.isfinite(b).all() & (a >= 0).all() & (b >= 0).all()):
            raise ValueError("alpha and beta must be finite and nonnegative")
        noise = (a * target.clamp_min(0) + b).sqrt()
    if not bool(torch.isfinite(noise).all() & (noise >= 0).all()):
        raise ValueError("sigma must be finite and nonnegative")
    return noise.detach()


def _snr_scale(amplitude, noise_eff):
    """SNR-gated Weber knee k_snr in [0.03, 0.08] with multi-frame effective sigma."""
    mag = amplitude.abs()
    denom = mag + 6. * noise_eff
    gate = torch.where(mag > 0, mag / denom.clamp_min(1e-16), 0.)
    knee = PIXEL_SNR_KNEE_LOW - (PIXEL_SNR_KNEE_LOW - PIXEL_SNR_KNEE) * gate
    return (2. * noise_eff + knee * mag).clamp_min(1e-8)


def normalization_scale(target, *, sigma=None, alpha=None, beta=None, dtype=torch.float32):
    """Per-site |clean target| + 2 * single-sample sigma; no spatial smoothing.

    A 1e-8 floor only resolves the noiseless, exactly black case. Noise parameters
    are in camera units, per colour; burst/fill variance is not used here.
    """
    with torch.autocast(device_type=target.device.type, enabled=False):
        target = target.detach().to(dtype)
        return (target.abs() + 2 * _noise(target, sigma, alpha, beta)).clamp_min(1e-8)


def _pool_padding(pool_offset, root):
    if len(pool_offset) != 2 or any(type(offset) is not int or not 0 <= offset < root for offset in pool_offset):
        raise ValueError(f"pool_offset must contain two integers in [0,{root - 1}]")
    return (-pool_offset[0]) % root, (-pool_offset[1]) % root


def _level_weights(levels, level_weights):
    if level_weights is None:
        return (1.,) * len(levels)
    weights = tuple(level_weights)
    if (len(weights) != len(levels)
            or any(not isinstance(weight, Real) or isinstance(weight, bool)
                   or not math.isfinite(weight) or weight < 0 for weight in weights)):
        raise ValueError("level_weights must match levels with finite nonnegative real weights")
    weights = tuple(float(weight) for weight in weights)
    if sum(weights) <= 0:
        raise ValueError("level_weights must have positive sum")
    return weights


def multiscale_loss(error, scale, valid=None, *, levels=LEVELS, level_weights=None, pool_offset=(0, 0),
                    site_weight=None, denominator=None, dtype=torch.float32):
    """Weighted mean of Charbonnier(Pool_k(e) / Pool_k(s)) over nested scales.

    Mask both sums before pooling. Weight the mean by valid block population
    (optionally scaled per site by site_weight for low-support fallback islands),
    including partial blocks at the image edge; empty blocks contribute zero.
    level_weights defaults to equal weights (1., 1., 1., 1., 1.) for LEVELS and
    divides by sum(level_weights). Levels strictly increase and each divides the
    next. Each pool_offset component is in [0, levels[-1]) and sets the shared
    grid origin modulo the largest level. Zero/mask padding shifts the nested
    tree without wraparound or phase averaging.
    """
    levels = tuple(levels)
    if (not levels or any(type(level) is not int or level < 1 for level in levels)
            or any(larger <= smaller or larger % smaller for smaller, larger in zip(levels, levels[1:]))):
        raise ValueError("levels must be increasing positive integer pooling factors, each dividing the next")
    weights = _level_weights(levels, level_weights)
    top, left = _pool_padding(pool_offset, levels[-1])
    with torch.autocast(device_type=error.device.type, enabled=False):
        error, scale = error.to(dtype), scale.to(dtype)
        mask = _mask(valid, error)
        error = torch.where(mask.bool(), error, 0.)
        scale = torch.where(mask.bool(), scale, 0.)
        total = error.sum() * 0
        if site_weight is None:
            values = F.pad(torch.cat((error * mask, scale * mask, mask), 1), (left, 0, top, 0))
        else:
            weighted_mask = mask * site_weight.detach().to(dtype).expand_as(mask)
            values = F.pad(torch.cat((error * mask, scale * mask, mask, weighted_mask), 1), (left, 0, top, 0))
        base_denom = mask.sum() if denominator is None else denominator
        for k, weight in zip(levels, weights):
            if weight == 0:
                continue
            pad = (0, (-values.shape[-1]) % k, 0, (-values.shape[-2]) % k)
            pooled = F.avg_pool2d(F.pad(values, pad), k) * (k * k)
            if site_weight is None:
                numerator, denominator_k, population = pooled.chunk(3, 1)
                block_weight = population
            else:
                numerator, denominator_k, population, weighted_pop = pooled.chunk(4, 1)
                block_weight = torch.where(population > 0, weighted_pop, 0.)
            # Use sums so the floor does not dilute a sparse, nearly black block.
            ratio = numerator / denominator_k.clamp_min(1e-8)
            total = total + weight * _mean(charbonnier(ratio), block_weight, base_denom)
        return total / sum(weights)


def _matrix(value, reference):
    value = torch.as_tensor(value, device=reference.device, dtype=reference.dtype).detach()
    if value.shape == (3, 3):
        value = value[None].expand(reference.shape[0], -1, -1)
    if value.shape != (reference.shape[0], 3, 3) or not bool(torch.isfinite(value).all()):
        raise ValueError("camera/display matrix must be finite [3,3] or [B,3,3]")
    return value


def _opponent(rgb):
    return torch.stack((rgb[:, 0] - rgb[:, 1], rgb[:, 2] - rgb[:, 1], rgb[:, 0] - rgb[:, 2]), 1)


def _dark_samples(target, mask):
    values = torch.where(mask[:, 1].bool(), target[:, 1], float("inf")).flatten(1).sort(1).values
    count = mask[:, 1].flatten(1).sum(1).long()
    median = values.gather(1, ((count - 1).clamp_min(0) // 2)[:, None])[:, 0]
    return (count > 0) & (median <= DARK_MEDIAN_THRESHOLD)


def _exposure(value, reference):
    value = torch.as_tensor(value, device=reference.device, dtype=reference.dtype).detach()
    if value.ndim == 0:
        value = value.expand(reference.shape[0])
    if value.shape != (reference.shape[0],) or not bool(torch.isfinite(value).all() & (value > 0).all()):
        raise ValueError("display_exposure must be a positive scalar or [B], not a spatial/colour gain map")
    return value


def _display_compression(value):
    luminance = (value * value.new_tensor(LUMA)[None, :, None, None]).sum(1, keepdim=True)
    factor = torch.where(luminance >= 0, 1 / (1 + luminance.clamp_min(0)), 1 - luminance.clamp_max(0))
    return luminance, factor


def common_display(linear, display_exposure=1., *, dtype=torch.float32):
    """Differentiable proxy for the common display kernel, with a signed extension.

    Apply scalar exposure, shared luminance compression and sRGB, in [0,1] on
    nonnegative input. The full benchmark also uses a Stage3 gain map,
    highlight colour processing and Lanczos resizing, all omitted here.
    For Y<0, extend 1/(1+Y) as 1-Y: it matches value and first derivative at
    zero and avoids a pole at Y=-1. A negative tone value v is encoded as
    12.92*t*asinh(v/t), t=.0031308, matching the sRGB toe's value and slope at
    zero with a finite, nonzero negative-side derivative. Positive values retain
    the frozen sRGB knee and upper clipping exactly; no negative lower clipping.
    """
    with torch.autocast(device_type=linear.device.type, enabled=False):
        linear = linear.to(dtype)
        exposure = _exposure(display_exposure, linear)
        value = linear * exposure[:, None, None, None]
        _, factor = _display_compression(value)
        tone = value * factor
        toe = SRGB_TOE
        power = 1.055 * tone.clamp_min(toe).pow(1 / 2.4) - .055
        positive = torch.where(tone <= toe, 12.92 * tone, power).clamp_max(1)
        negative = 12.92 * toe * torch.asinh(tone / toe)
        return torch.where(tone < 0, negative, positive)


def _display_residual(truth, error, exposure):
    """Apply the common kernel's Jacobian at detached clean linear RGB.

    At the clean clipping point and above, the sRGB slope is zero.
    Below it the same clean slope applies to residuals of any sign or size,
    so the proxy has no prediction-dependent branch or clipping knee.
    """
    exposure = exposure[:, None, None, None]
    value, delta = truth * exposure, error * exposure
    luminance, factor = _display_compression(value)
    tone = value * factor
    delta_y = (delta * delta.new_tensor(LUMA)[None, :, None, None]).sum(1, keepdim=True)
    coupling = torch.where(luminance >= 0, tone * factor, value)
    delta_tone = factor * delta - coupling * delta_y
    toe = SRGB_TOE
    power_slope = (1.055 / 2.4) * tone.clamp_min(toe).pow(1 / 2.4 - 1)
    positive_slope = torch.where(tone >= 1, 0., torch.where(tone <= toe, 12.92, power_slope))
    negative_slope = 12.92 * torch.rsqrt(1 + (tone.clamp_max(0) / toe).square())
    slope = torch.where(tone < 0, negative_slope, positive_slope)
    return slope * delta_tone


def _display_loss(prediction, target, matrix, gain, mask, opp_weight, dark, *,
                  safe_error=None, denominator=None):
    truth = torch.einsum("bij,bjhw->bihw", matrix, target.detach())
    linear_error = torch.einsum("bij,bjhw->bihw", matrix, prediction - target.detach())
    safe_linear_error = (linear_error if safe_error is None
                         else torch.einsum("bij,bjhw->bihw", matrix, safe_error))
    denom = mask.sum() if denominator is None else denominator
    terms = []
    for exposure, selection in ((1., torch.ones_like(dark)), (DARK_LIFT_EXPOSURE, dark)):
        error = _display_residual(truth, linear_error, gain * exposure)
        opp_error = error if safe_error is None else _display_residual(truth, safe_linear_error, gain * exposure)
        selected = mask * selection[:, None, None, None]
        opp_energy = _opponent(opp_error).square().sum(1, keepdim=True) * opp_weight
        energy = (error.square().sum(1, keepdim=True) + 1.5 * opp_energy) / 3
        terms.append(_mean(energy / ((energy + EPSILON ** 2).sqrt() + EPSILON), selected, denom))
    return terms[0] + terms[1], terms[0], terms[1]


def _pixel_snr_loss(error, snr_scale, chroma_error, c_snr_scale, mask, color_mask, *,
                    color_weight=None, camera_denominator=None, color_denominator=None):
    """Strictly pointwise (k=1) noise-anchored camera + opponent Charbonnier."""
    camera = _mean(charbonnier(error / snr_scale), mask, camera_denominator)
    chroma_term = charbonnier(chroma_error / c_snr_scale)
    if color_weight is not None:
        chroma_term = chroma_term * color_weight.detach().to(chroma_term.dtype)
    chroma = _mean(chroma_term, color_mask, color_denominator)
    return .5 * camera + .5 * chroma


def _root_interior_mask(shape, axis, pool_offset, root, device, dtype, *, step=1):
    """Mask out stride-`step` pairs crossing nested pooling roots."""
    top, left = _pool_padding(pool_offset, root)
    pad = top if axis == -2 else left
    length = shape[axis]
    indices = torch.arange(length - step, device=device)
    interior = ((indices + pad) % root) < (root - step)
    view = [1, 1, 1, 1]
    view[axis] = length - step
    return interior.to(dtype).view(*view)


def _narrow_dark_ridge_mask(compat_ref, mask, axis, pool_offset, root, dtype):
    """Detect <=4-site dark valleys flanked on BOTH sides by bright sites inside a root.

    Wide monotone step edges are only bright on ONE side within <=4 sites, so
    their mask is identically False and their 400x boundary suppression stays intact.
    """
    amp = compat_ref.mean(1, keepdim=True)
    site_ok = mask.amin(1, keepdim=True) > 0
    val = torch.where(site_ok, amp, 0.)
    left_max = torch.zeros_like(val)
    right_max = torch.zeros_like(val)
    length = val.shape[axis]
    for dist in range(1, NARROW_RIDGE_MAX_WIDTH + 1):
        if length <= dist:
            break
        lo = [slice(None)] * 4
        hi = [slice(None)] * 4
        lo[axis], hi[axis] = slice(None, -dist), slice(dist, None)
        lo, hi = tuple(lo), tuple(hi)
        seam = (_root_interior_mask(val.shape, axis, pool_offset, root, val.device, dtype, step=dist)
                if pool_offset is not None else 1.)
        left_max[hi] = torch.maximum(left_max[hi], val[lo] * seam)
        right_max[lo] = torch.maximum(right_max[lo], val[hi] * seam)
    return site_ok & (amp > 0) & (left_max >= NARROW_RIDGE_CONTRAST * amp) & (right_max >= NARROW_RIDGE_CONTRAST * amp)


def _highlight_safe_error(prediction, target, white_field):
    """One-sided error on white-saturated channels; exact error on unsaturated channels.

    On channels where target >= white*(1 - 1e-4), clamping both prediction and target
    above cap = min(target, white) penalises downward collapse below white (killing
    single-R-clipped acid-green ringing) while exerting identically zero penalty on
    valid above-white headroom (zero fake magenta on single-G-clipped highlights) and
    remaining bitwise zero at prediction == target.
    """
    error = prediction - target
    if white_field is None:
        return error, torch.ones_like(target, dtype=torch.bool)
    unsat_c = target < white_field * (1. - 1e-4)
    cap_c = torch.minimum(target, white_field)
    safe_error = torch.where(unsat_c, error, (prediction - cap_c).clamp_max(0.))
    return safe_error, unsat_c


def chroma_gradient_loss(error, clean_chroma, scale, valid=None, *, compat_scale=None,
                         ridge_valid=None, site_weight=None,
                         pool_offset=None, root=LEVELS[-1], denominators=None, dtype=torch.float32):
    """Signed colour-difference gradient supervision (cardinal stride-1/2 + diagonal stride-1).

    Each endpoint pair normalises differences by pair_scale = 0.5*(s_left + s_right)
    and multiplies by clean scale-compatibility weight
    compat = (2*c_left*c_right / max(c_left^2 + c_right^2, 1e-16))^2 computed
    from compat_scale (defaulting to scale). Narrow <=4-site dark ridges flanked
    on both sides by bright background inside a root floor compat at 0.05; wide
    monotone step boundaries drop compat by ~40,000x. Clean chroma slope raises
    weight continuously from 1 to 5. Root-interior diagonal stride-1 pairs
    (y+1,x+1)-(y,x) and (y+1,x-1)-(y,x) peak at |H|=2 on diagonal Bayer quincunx
    f_2x=(+/-0.25, +/-0.25) with zero cross-root leakage.
    """
    with torch.autocast(device_type=error.device.type, enabled=False):
        error = error.to(dtype)
        clean_chroma = clean_chroma.detach().to(dtype)
        scale = scale.detach().to(dtype)
        compat_ref = scale if compat_scale is None else compat_scale.detach().to(dtype)
        mask = _mask(valid, error)
        ridge_mask = mask if ridge_valid is None else _mask(ridge_valid, error)
        weight_map = None if site_weight is None else site_weight.detach().to(dtype)
        total = error.sum() * 0
        narrow_axes = []
        for index, axis in enumerate((-2, -1)):
            if error.shape[axis] < 2:
                narrow_axes.append(None)
                continue
            narrow_dark = _narrow_dark_ridge_mask(compat_ref, ridge_mask, axis, pool_offset, root, dtype)
            narrow_axes.append(narrow_dark)
            left = [slice(None)] * 4
            right = list(left)
            left[axis], right[axis] = slice(None, -1), slice(1, None)
            left, right = tuple(left), tuple(right)
            s_left, s_right = scale[left], scale[right]
            pair_scale = ((s_left + s_right) * .5).clamp_min(1e-8)
            c_left, c_right = compat_ref[left], compat_ref[right]
            compat_raw = (2 * c_left * c_right / (c_left.square() + c_right.square()).clamp_min(1e-16)).square()
            ridge1 = narrow_dark[left] | narrow_dark[right]
            compat1 = torch.where(ridge1, compat_raw.clamp_min(NARROW_RIDGE_COMPAT_FLOOR), compat_raw)
            edge1 = (torch.diff(clean_chroma, dim=axis).abs() / pair_scale).clamp(0, 1)
            difference1 = torch.diff(error, dim=axis) / pair_scale
            pair_mask1 = mask[left] * mask[right]
            if pool_offset is not None:
                pair_mask1 = pair_mask1 * _root_interior_mask(error.shape, axis, pool_offset, root, error.device, dtype, step=1)
            pair_w1 = 1. if weight_map is None else torch.minimum(weight_map[left], weight_map[right])
            denom1 = None if denominators is None else denominators[index]
            total = total + .5 * _mean(charbonnier(difference1) * (1 + 4 * edge1) * compat1 * pair_w1, pair_mask1, denom1)

            if error.shape[axis] >= 3 and STRIDE2_GRADIENT_WEIGHT > 0:
                left2, mid2, right2 = [slice(None)] * 4, [slice(None)] * 4, [slice(None)] * 4
                left2[axis], mid2[axis], right2[axis] = slice(None, -2), slice(1, -1), slice(2, None)
                left2, mid2, right2 = tuple(left2), tuple(mid2), tuple(right2)
                c1_a, c1_b = [slice(None)] * 4, [slice(None)] * 4
                c1_a[axis], c1_b[axis] = slice(None, -1), slice(1, None)
                pair_scale2 = ((scale[left2] + scale[right2]) * .5).clamp_min(1e-8)
                cl2, cr2 = compat_ref[left2], compat_ref[right2]
                compat_end = (2 * cl2 * cr2 / (cl2.square() + cr2.square()).clamp_min(1e-16)).square()
                compat2_raw = torch.minimum(compat_end, torch.minimum(compat_raw[tuple(c1_a)], compat_raw[tuple(c1_b)]))
                ridge2 = narrow_dark[left2] | narrow_dark[mid2] | narrow_dark[right2]
                compat2 = torch.where(ridge2, compat2_raw.clamp_min(NARROW_RIDGE_COMPAT_FLOOR), compat2_raw)
                edge2 = ((clean_chroma[right2] - clean_chroma[left2]).abs() / (2. * pair_scale2)).clamp(0, 1)
                difference2 = (error[right2] - error[left2]) / pair_scale2
                pair_mask2 = mask[left2] * mask[mid2] * mask[right2]
                if pool_offset is not None:
                    pair_mask2 = pair_mask2 * _root_interior_mask(error.shape, axis, pool_offset, root, error.device, dtype, step=2)
                pair_w2 = 1. if weight_map is None else torch.minimum(weight_map[left2], weight_map[right2])
                denom2 = None if denominators is None or len(denominators) < 4 else denominators[2 + index]
                total = total + STRIDE2_GRADIENT_WEIGHT * .5 * _mean(
                    charbonnier(difference2) * (1 + 4 * edge2) * compat2 * pair_w2, pair_mask2, denom2)

        if error.shape[-2] >= 2 and error.shape[-1] >= 2 and DIAG_GRADIENT_WEIGHT > 0:
            narrow_any = narrow_axes[0] | narrow_axes[1]
            seam_diag = (
                _root_interior_mask(error.shape, -2, pool_offset, root, error.device, dtype, step=1)
                * _root_interior_mask(error.shape, -1, pool_offset, root, error.device, dtype, step=1)
                if pool_offset is not None else 1.
            )
            diag_pairs = (
                ((slice(None), slice(None), slice(None, -1), slice(None, -1)),
                 (slice(None), slice(None), slice(1, None), slice(1, None))),
                ((slice(None), slice(None), slice(None, -1), slice(1, None)),
                 (slice(None), slice(None), slice(1, None), slice(None, -1))),
            )
            for d_idx, (a, b) in enumerate(diag_pairs):
                pair_scale_d = ((scale[a] + scale[b]) * .5).clamp_min(1e-8)
                ca, cb = compat_ref[a], compat_ref[b]
                compat_d_raw = (2 * ca * cb / (ca.square() + cb.square()).clamp_min(1e-16)).square()
                ridge_d = narrow_any[a] | narrow_any[b]
                compat_d = torch.where(ridge_d, compat_d_raw.clamp_min(NARROW_RIDGE_COMPAT_FLOOR), compat_d_raw)
                edge_d = ((clean_chroma[b] - clean_chroma[a]).abs() / pair_scale_d).clamp(0, 1)
                diff_d = (error[b] - error[a]) / pair_scale_d
                pair_mask_d = mask[a] * mask[b] * seam_diag
                pair_w_d = 1. if weight_map is None else torch.minimum(weight_map[a], weight_map[b])
                denom_d = None if denominators is None or len(denominators) < 6 else denominators[4 + d_idx]
                total = total + DIAG_GRADIENT_WEIGHT * .5 * _mean(
                    charbonnier(diff_d) * (1 + 4 * edge_d) * compat_d * pair_w_d, pair_mask_d, denom_d)
        return total / (1. + STRIDE2_GRADIENT_WEIGHT + DIAG_GRADIENT_WEIGHT)


def luma_gradient_loss(error, scale, valid=None, *, clean_luma=None, compat_scale=None,
                       endpoint_valid=None,
                       pool_offset=None, root=LEVELS[-1], denominators=None, dtype=torch.float32):
    """Signed luminance-difference gradient supervision (cardinal stride-1/2 + diagonal stride-1).

    Normalises differences by pair_scale = 0.5*(s_left + s_right), gates with
    clean scale-compatibility weight compat (floored at 0.05 on <=4-site dark
    ridges flanked on both sides by bright pixels inside a root, never on wide
    monotone step edges), and applies bounded clean-luma edge boost
    1 + LUMA_EDGE_BOOST*clamp(|dY_clean|/pair_scale, 0, 1) when clean_luma is supplied.
    When endpoint_valid is supplied, ridge detection uses full valid while gradient
    pairs stay active whenever at least one endpoint is in endpoint_valid.
    """
    with torch.autocast(device_type=error.device.type, enabled=False):
        error = error.to(dtype)
        scale = scale.detach().to(dtype)
        compat_ref = scale if compat_scale is None else compat_scale.detach().to(dtype)
        clean_y = None if clean_luma is None else clean_luma.detach().to(dtype)
        mask = _mask(valid, error)
        ep_mask = None if endpoint_valid is None else _mask(endpoint_valid, error).bool()
        total = error.sum() * 0
        narrow_axes = []
        for index, axis in enumerate((-2, -1)):
            if error.shape[axis] < 2:
                narrow_axes.append(None)
                continue
            narrow_dark = _narrow_dark_ridge_mask(compat_ref, mask, axis, pool_offset, root, dtype)
            narrow_axes.append(narrow_dark)
            left = [slice(None)] * 4
            right = list(left)
            left[axis], right[axis] = slice(None, -1), slice(1, None)
            left, right = tuple(left), tuple(right)
            s_left, s_right = scale[left], scale[right]
            pair_scale = ((s_left + s_right) * .5).clamp_min(1e-8)
            c_left, c_right = compat_ref[left], compat_ref[right]
            compat_raw = (2 * c_left * c_right / (c_left.square() + c_right.square()).clamp_min(1e-16)).square()
            ridge1 = narrow_dark[left] | narrow_dark[right]
            compat1 = torch.where(ridge1, compat_raw.clamp_min(NARROW_RIDGE_COMPAT_FLOOR), compat_raw)
            edge1 = 1. if clean_y is None else (1. + LUMA_EDGE_BOOST * (torch.diff(clean_y, dim=axis).abs() / pair_scale).clamp(0, 1))
            difference1 = torch.diff(error, dim=axis) / pair_scale
            pair_mask1 = mask[left] * mask[right]
            if ep_mask is not None:
                pair_mask1 = pair_mask1 * (ep_mask[left] | ep_mask[right]).to(dtype)
            if pool_offset is not None:
                pair_mask1 = pair_mask1 * _root_interior_mask(error.shape, axis, pool_offset, root, error.device, dtype, step=1)
            denom1 = None if denominators is None else denominators[index]
            total = total + .5 * _mean(charbonnier(difference1) * edge1 * compat1, pair_mask1, denom1)

            if error.shape[axis] >= 3 and STRIDE2_GRADIENT_WEIGHT > 0:
                left2, mid2, right2 = [slice(None)] * 4, [slice(None)] * 4, [slice(None)] * 4
                left2[axis], mid2[axis], right2[axis] = slice(None, -2), slice(1, -1), slice(2, None)
                left2, mid2, right2 = tuple(left2), tuple(mid2), tuple(right2)
                c1_a, c1_b = [slice(None)] * 4, [slice(None)] * 4
                c1_a[axis], c1_b[axis] = slice(None, -1), slice(1, None)
                pair_scale2 = ((scale[left2] + scale[right2]) * .5).clamp_min(1e-8)
                cl2, cr2 = compat_ref[left2], compat_ref[right2]
                compat_end = (2 * cl2 * cr2 / (cl2.square() + cr2.square()).clamp_min(1e-16)).square()
                compat2_raw = torch.minimum(compat_end, torch.minimum(compat_raw[tuple(c1_a)], compat_raw[tuple(c1_b)]))
                ridge2 = narrow_dark[left2] | narrow_dark[mid2] | narrow_dark[right2]
                compat2 = torch.where(ridge2, compat2_raw.clamp_min(NARROW_RIDGE_COMPAT_FLOOR), compat2_raw)
                edge2 = 1. if clean_y is None else (
                    1. + LUMA_EDGE_BOOST * ((clean_y[right2] - clean_y[left2]).abs() / (2. * pair_scale2)).clamp(0, 1)
                )
                difference2 = (error[right2] - error[left2]) / pair_scale2
                pair_mask2 = mask[left2] * mask[mid2] * mask[right2]
                if ep_mask is not None:
                    pair_mask2 = pair_mask2 * (ep_mask[left2] | ep_mask[right2]).to(dtype)
                if pool_offset is not None:
                    pair_mask2 = pair_mask2 * _root_interior_mask(error.shape, axis, pool_offset, root, error.device, dtype, step=2)
                denom2 = None if denominators is None or len(denominators) < 4 else denominators[2 + index]
                total = total + STRIDE2_GRADIENT_WEIGHT * .5 * _mean(
                    charbonnier(difference2) * edge2 * compat2, pair_mask2, denom2)

        if error.shape[-2] >= 2 and error.shape[-1] >= 2 and DIAG_GRADIENT_WEIGHT > 0:
            narrow_any = narrow_axes[0] | narrow_axes[1]
            seam_diag = (
                _root_interior_mask(error.shape, -2, pool_offset, root, error.device, dtype, step=1)
                * _root_interior_mask(error.shape, -1, pool_offset, root, error.device, dtype, step=1)
                if pool_offset is not None else 1.
            )
            diag_pairs = (
                ((slice(None), slice(None), slice(None, -1), slice(None, -1)),
                 (slice(None), slice(None), slice(1, None), slice(1, None))),
                ((slice(None), slice(None), slice(None, -1), slice(1, None)),
                 (slice(None), slice(None), slice(1, None), slice(None, -1))),
            )
            for d_idx, (a, b) in enumerate(diag_pairs):
                pair_scale_d = ((scale[a] + scale[b]) * .5).clamp_min(1e-8)
                ca, cb = compat_ref[a], compat_ref[b]
                compat_d_raw = (2 * ca * cb / (ca.square() + cb.square()).clamp_min(1e-16)).square()
                ridge_d = narrow_any[a] | narrow_any[b]
                compat_d = torch.where(ridge_d, compat_d_raw.clamp_min(NARROW_RIDGE_COMPAT_FLOOR), compat_d_raw)
                edge_d = 1. if clean_y is None else (1. + LUMA_EDGE_BOOST * ((clean_y[b] - clean_y[a]).abs() / pair_scale_d).clamp(0, 1))
                diff_d = (error[b] - error[a]) / pair_scale_d
                pair_mask_d = mask[a] * mask[b] * seam_diag
                if ep_mask is not None:
                    pair_mask_d = pair_mask_d * (ep_mask[a] | ep_mask[b]).to(dtype)
                denom_d = None if denominators is None or len(denominators) < 6 else denominators[4 + d_idx]
                total = total + DIAG_GRADIENT_WEIGHT * .5 * _mean(
                    charbonnier(diff_d) * edge_d * compat_d, pair_mask_d, denom_d)
        return total / (1. + STRIDE2_GRADIENT_WEIGHT + DIAG_GRADIENT_WEIGHT)


def envelope_loss(prediction, target, scale, valid=None, *, pool_offset=(0, 0), root=LEVELS[-1],
                  span_slack=ENVELOPE_SPAN_SLACK, scale_slack=ENVELOPE_SCALE_SLACK,
                  denominator=None, dtype=torch.float32):
    """Strictly root-interior 3x3 local [T_min - slack, T_max + slack] overshoot/undershoot penalty.

    Computes 3x3 T_max and T_min independently inside each 16x16 root block
    aligned to pool_offset, excluding invalid sites so masked holes or borders
    never distort bounds and cross-root boundary leakage is identically zero.
    Dead-zone slack = span_slack*(T_max - T_min) + scale_slack*scale eliminates
    Bayes-optimal peak shaving at 3x3 local extrema while still penalising
    genuine deconvolution ringing overshoot/undershoot.
    """
    top, left = _pool_padding(pool_offset, root)
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        prediction = prediction.to(dtype)
        target = target.detach().to(dtype)
        scale = scale.detach().to(dtype).clamp_min(1e-8)
        mask = _mask(valid, target)
        mask_bool = mask.bool()
        prediction = torch.where(mask_bool, prediction, 0.)
        target_clean = torch.where(mask_bool, target, 0.)
        b, c, h, w = target_clean.shape
        pad_b = (-(h + top)) % root
        pad_r = (-(w + left)) % root
        pad = (left, pad_r, top, pad_b)
        m_pad = F.pad(mask_bool, pad, value=False)
        t_pad = F.pad(target_clean, pad, value=0.)
        hp, wp = t_pad.shape[-2:]
        ry, rx = hp // root, wp // root
        m_blocks = m_pad.view(b, c, ry, root, rx, root).permute(0, 1, 2, 4, 3, 5).reshape(-1, 1, root, root)
        t_blocks = t_pad.view(b, c, ry, root, rx, root).permute(0, 1, 2, 4, 3, 5).reshape(-1, 1, root, root)
        neg_inf = torch.tensor(float("-inf"), device=target.device, dtype=dtype)
        t_for_max = torch.where(m_blocks, t_blocks, neg_inf)
        t_for_min = torch.where(m_blocks, -t_blocks, neg_inf)
        max_blocks = F.max_pool2d(F.pad(t_for_max, (1, 1, 1, 1), value=float("-inf")), 3, stride=1)
        min_blocks = -F.max_pool2d(F.pad(t_for_min, (1, 1, 1, 1), value=float("-inf")), 3, stride=1)
        t_max = max_blocks.view(b, c, ry, rx, root, root).permute(0, 1, 2, 4, 3, 5).reshape(b, c, hp, wp)[..., top:top + h, left:left + w]
        t_min = min_blocks.view(b, c, ry, rx, root, root).permute(0, 1, 2, 4, 3, 5).reshape(b, c, hp, wp)[..., top:top + h, left:left + w]
        t_max = torch.where(mask_bool, t_max, 0.)
        t_min = torch.where(mask_bool, t_min, 0.)
        slack = span_slack * (t_max - t_min) + scale_slack * scale
        env_err = (prediction - (t_max + slack)).clamp_min(0.) - ((t_min - slack) - prediction).clamp_min(0.)
        return _mean(charbonnier(env_err / scale), mask, denominator)


def n7_loss(prediction, target, *, camera_to_linear, sigma=None, alpha=None, beta=None,
            valid=None, margin=0, pool_offset=(0, 0), weights=LossWeights(),
            normalizers=LossNormalizers(), frame_aux=None, dark=None, display_exposure=1.,
            support_frames: torch.Tensor | None = None, white: float | None = 1.,
            dtype=torch.float32):
    """Return (differentiable total, detached scalar parts) for [B,3,2H,2W]."""
    if prediction.ndim != 4 or prediction.shape != target.shape or prediction.shape[1] != 3 or prediction.shape[0] == 0:
        raise ValueError("prediction and target must have matching [B,3,H,W] shapes")
    if prediction.device != target.device:
        raise ValueError("prediction and target must be on the same device")
    if isinstance(weights, dict):
        weights = LossWeights(**weights)
    if isinstance(normalizers, dict):
        normalizers = LossNormalizers(**normalizers)
    elif not isinstance(normalizers, LossNormalizers):
        raise TypeError("normalizers must be LossNormalizers or a dict")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("loss dtype must be float32 or float64")
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        prediction, target = prediction.to(dtype), target.detach().to(dtype)
        mask = _mask(valid, target)
        noise_inputs = {name: None if value is None else _crop(_field(value, target, name), margin)
                        for name, value in (("sigma", sigma), ("alpha", alpha), ("beta", beta))}
        white_field = None if white is None else _crop(_field(white, target, "white").detach(), margin)
        support_field = None if support_frames is None else _crop(_support_map(support_frames, target), margin)
        gain = _exposure(display_exposure, target)
        prediction, target, mask = (_crop(value, margin) for value in (prediction, target, mask))
        if white_field is not None and not bool(torch.isfinite(white_field).all() & (white_field > 0).all()):
            raise ValueError("white must be finite and positive")
        mask_bool = mask.bool()
        prediction = torch.where(mask_bool, prediction, 0.)
        target = torch.where(mask_bool, target, 0.)
        noise = _noise(target, **noise_inputs)
        if support_field is not None:
            valid_any = mask_bool.any(1, keepdim=True)
            support_clean = torch.where(valid_any, support_field, 1.)
            if not bool(torch.isfinite(support_clean).all()):
                raise ValueError("support_frames must be finite on valid sites")
            n_eff = support_clean.clamp(1., 7.)
            sigma_eff = noise / n_eff.sqrt()
            site_weight = torch.where(n_eff <= 1.5, 2., 1.)
        else:
            sigma_eff = noise
            site_weight = None

        scale = (target.abs() + 2 * noise).clamp_min(1e-8)
        error = prediction - target
        main = multiscale_loss(error, scale, mask, level_weights=LEVEL_WEIGHTS, pool_offset=pool_offset,
                               site_weight=site_weight, dtype=dtype)

        safe_error, unsat_c = _highlight_safe_error(prediction, target, white_field)
        matrix = _matrix(camera_to_linear, target)
        linear = torch.einsum("bij,bjhw->bihw", matrix, target)
        safe_linear_error = torch.einsum("bij,bjhw->bihw", matrix, safe_error)
        chroma_error = _opponent(safe_linear_error)
        clean_chroma = _opponent(linear)
        differences = torch.stack((
            matrix[:, 0] - matrix[:, 1],
            matrix[:, 2] - matrix[:, 1],
            matrix[:, 0] - matrix[:, 2],
        ), 1)
        variance = torch.einsum("bjc,bchw->bjhw", differences.square(), noise.square())
        variance_eff = torch.einsum("bjc,bchw->bjhw", differences.square(), sigma_eff.square())
        luma_weights = linear.new_tensor(LUMA)
        luminance = (linear * luma_weights[None, :, None, None]).sum(1, keepdim=True)
        luma_error = (safe_linear_error * luma_weights[None, :, None, None]).sum(1, keepdim=True)
        luma_row = torch.einsum("j,bjc->bc", luma_weights, matrix)
        luma_sigma = torch.einsum("bc,bchw->bhw", luma_row.square(), noise.square()).unsqueeze(1).sqrt()
        luma_sigma_eff = torch.einsum("bc,bchw->bhw", luma_row.square(), sigma_eff.square()).unsqueeze(1).sqrt()
        chroma_scale = (luminance.abs() + 2 * variance.sqrt()).clamp_min(1e-8)
        luma_scale = (luminance.abs() + 2 * luma_sigma).clamp_min(1e-8)
        color_mask = mask.amin(1, keepdim=True)
        if white_field is not None:
            full_unsat = unsat_c.all(1, keepdim=True)
            any_unsat = unsat_c.any(1, keepdim=True)
            any_unsat_mask = color_mask * any_unsat.to(dtype)
            partial_weight = torch.where(full_unsat, torch.ones_like(color_mask),
                                         torch.full_like(color_mask, PARTIAL_SAT_WEIGHT))
        else:
            any_unsat_mask = color_mask
            partial_weight = None
        chroma_site_weight = (partial_weight if site_weight is None
                              else (site_weight if partial_weight is None else site_weight * partial_weight))
        chroma = multiscale_loss(chroma_error, chroma_scale, any_unsat_mask, level_weights=LEVEL_WEIGHTS,
                                 pool_offset=pool_offset, site_weight=chroma_site_weight, dtype=dtype)

        snr_scale = _snr_scale(target, sigma_eff)
        c_snr_scale = _snr_scale(luminance, variance_eff.sqrt())
        l_snr_scale = _snr_scale(luminance, luma_sigma_eff)
        with torch.set_grad_enabled(torch.is_grad_enabled() and bool(weights.pixel_snr)):
            pixel_snr = _pixel_snr_loss(error, snr_scale, chroma_error, c_snr_scale, mask, any_unsat_mask,
                                        color_weight=partial_weight)

        dark = _dark_samples(target, mask) if dark is None else torch.as_tensor(dark, device=target.device, dtype=torch.bool)
        if dark.shape != (target.shape[0],):
            raise ValueError("dark must have shape [B]")
        opp_weight = any_unsat_mask if partial_weight is None else (any_unsat_mask * partial_weight)
        display, display_0ev, display_2ev = _display_loss(
            prediction, target, matrix, gain, color_mask, opp_weight, dark,
            safe_error=None if white_field is None else safe_error)
        with torch.set_grad_enabled(torch.is_grad_enabled() and bool(weights.chroma_gradient)):
            chroma_gradient = chroma_gradient_loss(
                chroma_error, clean_chroma, c_snr_scale, any_unsat_mask,
                compat_scale=chroma_scale, ridge_valid=color_mask, site_weight=partial_weight,
                pool_offset=pool_offset, dtype=dtype)
        with torch.set_grad_enabled(torch.is_grad_enabled() and bool(weights.luma_gradient)):
            luma_gradient = luma_gradient_loss(
                luma_error, l_snr_scale, color_mask, clean_luma=luminance,
                compat_scale=luma_scale, endpoint_valid=None if white_field is None else any_unsat_mask,
                pool_offset=pool_offset, dtype=dtype)
        with torch.set_grad_enabled(torch.is_grad_enabled() and bool(weights.envelope)):
            envelope = envelope_loss(
                prediction, target, snr_scale, mask, pool_offset=pool_offset, dtype=dtype)
        frame = error.sum() * 0 if frame_aux is None else frame_aux.to(dtype)
        if frame.ndim != 0 or frame.device != prediction.device:
            raise ValueError("frame_aux must be a scalar on the prediction device")
        terms = dict(main=main, chroma=chroma, display=display, pixel_snr=pixel_snr,
                     frame=frame, chroma_gradient=chroma_gradient, luma_gradient=luma_gradient,
                     envelope=envelope)
        normalized = {name: value / getattr(normalizers, name) for name, value in terms.items()}
        weighted = {name: getattr(weights, name) * value for name, value in normalized.items()}
        total = sum(weighted.values())
        parts = dict(terms, display_0ev=display_0ev, display_2ev=display_2ev, total=total)
        parts.update({"normalized_" + name: value for name, value in normalized.items()})
        parts.update({"weighted_" + name: value for name, value in weighted.items()})
        return total, {name: value.detach() for name, value in parts.items()}


def frame_check_loss(confidence, offset, confidence_target, offset_target, *,
                     confidence_valid=None, offset_valid=None, margin_cells=0,
                     joint_confidence=False):
    """BCE of usable-sample probability plus L1 of residual native-pixel offset.

    confidence/offset: [B,F,1 or 3,h,w] / [B,F,2,h,w]. Confidence truth can be
    soft: c = sigma^2 / (sigma^2 + b^2) for sensor noise sigma and mismatch b,
    with 1 for fully usable evidence and 0 for incompatible evidence. BCE attains
    the mean label entropy at confidence=c. This floor can be positive even
    at perfect predictions and is included when calibrating the normalizer.
    When joint_confidence=True or confidence.shape[2]==1, scalar confidence
    confidence[:, :, :1] is supervised against the per-cell minimum over valid
    colour targets torch.where(known, truth, 1.0).amin(dim=2, keepdim=True) with
    valid mask known.any(dim=2, keepdim=True), preventing weaker R/B modulation
    from diluting Green rejection.
    Each label mask can be [B,F,1,h,w] or match its prediction. Unknown offsets
    must be excluded with offset_valid, independently of confidence labels.
    margin_cells counts packed cells: one cell is 2 native pixels / 4 image
    loss sites per axis. It is not the image loss's margin in 2x sites.
    The unweighted sum is supplied to n7_loss(frame_aux=...) for weight 0.2.
    """
    if confidence.ndim != 5 or offset.ndim != 5 or confidence.shape[2] not in (1, 3) or offset.shape[2] != 2:
        raise ValueError("expected confidence [B,F,1 or 3,h,w] and offset [B,F,2,h,w]")
    if confidence.shape[:2] + confidence.shape[-2:] != offset.shape[:2] + offset.shape[-2:] or confidence.device != offset.device:
        raise ValueError("frame predictions must share batch, frames, spatial shape and device")
    with torch.autocast(device_type=confidence.device.type, enabled=False):
        probability, displacement = confidence.float(), offset.float()
        collapse = bool(joint_confidence) or probability.shape[2] == 1
        truth_raw = torch.as_tensor(confidence_target, device=confidence.device, dtype=torch.float32).detach()
        valid_raw = None if confidence_valid is None else torch.as_tensor(confidence_valid, device=confidence.device).detach()
        channels = probability.shape[2]
        if truth_raw.ndim == 5 and truth_raw.shape[2] == 3:
            channels = 3
        if valid_raw is not None and valid_raw.ndim == 5 and valid_raw.shape[2] == 3:
            channels = 3
        reference = probability if channels == probability.shape[2] else probability.new_empty(
            probability.shape[:2] + (channels,) + probability.shape[3:])
        truth = truth_raw.expand_as(reference)
        motion = torch.as_tensor(offset_target, device=offset.device, dtype=torch.float32).detach().expand_as(displacement)
        known_confidence, known_offset = _mask(confidence_valid, reference), _mask(offset_valid, displacement)
        if collapse:
            probability = probability[:, :, :1]
            known_bool = known_confidence.bool()
            valid_any = known_bool.any(dim=2, keepdim=True)
            truth = torch.where(known_bool, truth, 1.).amin(dim=2, keepdim=True)
            known_confidence = valid_any.to(probability.dtype)
        probability = torch.where(known_confidence.bool(), probability, .5)
        truth = torch.where(known_confidence.bool(), truth, 0.)
        displacement = torch.where(known_offset.bool(), displacement, 0.)
        motion = torch.where(known_offset.bool(), motion, 0.)
        probability, truth, displacement, motion, known_confidence, known_offset = (
            _crop(value, margin_cells) for value in (probability, truth, displacement, motion, known_confidence, known_offset))
        cross_entropy = _mean(F.binary_cross_entropy(probability, truth, reduction="none"), known_confidence)
        absolute = _mean((displacement - motion).abs(), known_offset)
        total = cross_entropy + absolute
        return total, dict(confidence=cross_entropy.detach(), offset=absolute.detach(), total=total.detach())
