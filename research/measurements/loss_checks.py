"""Reproduce the three loss gates with fixed, disclosed synthetic inputs.

No real-scene pixels, trained model, or N7 pipeline are used. The check functions
take tensors so that a later caller can substitute its actual physical image.
The CLI prints Chinese diagnostics and exits nonzero if any gate fails.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
from scipy.optimize import OptimizeResult, minimize
from scipy.sparse.linalg import LinearOperator, cg
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from measurements.flat_noise import frozen_display, low_pass
from measurements.frozen import frozen_file
from n7.losses import (
    DARK_LIFT_EXPOSURE, DARK_MEDIAN_THRESHOLD, DIAG_GRADIENT_WEIGHT, ENVELOPE_SCALE_SLACK, ENVELOPE_SPAN_SLACK,
    LEVELS, LEVEL_WEIGHTS, LUMA, PARTIAL_SAT_WEIGHT, PIXEL_SNR_KNEE, STRIDE2_GRADIENT_WEIGHT,
    LossNormalizers, LossWeights, _dark_samples, _field, _highlight_safe_error, _matrix, _noise, _opponent,
    _pixel_snr_loss, _root_interior_mask, _snr_scale, chroma_gradient_loss, envelope_loss, luma_gradient_loss,
    multiscale_loss, n7_loss, normalization_scale,
)
from n7.scenes import CAMERAS

ALPHA, BETA = 5.552e-4, 1.113e-6
DISPLAY_SCALE = 5656 / 8064
COMPONENTS = ("main", "chroma", "display", "pixel_snr", "frame", "chroma_gradient", "luma_gradient", "envelope")
AMPLITUDES = (0., .00001, .0001, .001, .005, .01, .02, .04, .08, .2, .4, .8, 1.6, 3.36)
# In FP32, the 0.03-knee SNR scale in pixel_snr and the root-interior gradient
# terms makes a single FP32 ULP of target (5.96e-8 at 0.8) shift grad_inf by
# ~1.5-2.0e-5 on 4x128 strips. Exact stationarity is gated in FP64 at
# FP64_GRADIENT_TOLERANCE = 9e-10.
GRADIENT_TOLERANCE = 3e-5
FP64_GRADIENT_TOLERANCE = 9e-10
FP64_ENDPOINT_TOLERANCE = 1e-6
NOISE_PROFILES = {"coverage": (1 / .44, 1 / .875, 1 / .44), "geometry": (.32, .29, .32)}
BOUNDARY_LEVELS = (.8, 1.6, 3.36)
START_SEED = 7204
MAIN_WEIGHTS = LossWeights(chroma=0, display=0, pixel_snr=0, frame=0, chroma_gradient=0, luma_gradient=0, envelope=0)


def _record(prediction, target, options):
    total, parts = n7_loss(prediction, target, **options)
    values = {name: float(parts[name]) + 0. for name in COMPONENTS}
    normalized = {name: float(parts["normalized_" + name]) + 0. for name in COMPONENTS}
    contribution = {name: float(parts["weighted_" + name]) + 0. for name in COMPONENTS}
    number = float(total.detach())
    return dict(total=number, parts=values, normalized=normalized, contribution=contribution,
                shares={name: value / number if number else 0. for name, value in contribution.items()})


@torch.no_grad()
def check_denoising(prediction, target, flat_mask, **loss_options):
    """Flat counterfactual loss share / supervised flat area must be at least 1.

    Accept actual physical initialisers unchanged. The counterfactual replaces
    flat predictions by truth; pooling means this is a marginal contribution,
    not an additive spatial attribution. Area counts valid colour-sites after
    margin. The legacy Route B comparator sees exactly the same tensors and
    masks; its import is measurement-only. The former 25% gate is report-only.
    """
    flat_mask = _expanded_mask(flat_mask, target)
    known = _expanded_mask(True if loss_options.get("valid") is None else loss_options["valid"], target)
    margin = loss_options.get("margin", 0)
    crop = (slice(None), slice(None), slice(margin, -margin or None), slice(margin, -margin or None))
    before = _record(prediction, target, loss_options)
    replaced = torch.where(flat_mask, target, prediction)
    after = _record(replaced, target, loss_options)
    drop = (before["total"] - after["total"]) / before["total"] if before["total"] > 0 else 0.
    area = float((flat_mask & known)[crop].sum() / known[crop].sum().clamp_min(1))
    ratio = drop / area if area > 0 else 0.

    tools = ROOT.parent / "GlassCam-SR-Context/tools"
    if str(tools) not in sys.path:
        sys.path.insert(0, str(tools))
    from route_b.learning.losses import reconstruction_loss

    old = [float(reconstruction_loss(value, target, known, margin=margin)[0]) for value in (prediction, replaced)]
    old_drop = (old[0] - old[1]) / old[0] if old[0] > 0 else 0.
    return dict(passed=before["total"] > 0 and area > 0 and ratio >= 1., before=before, after=after, drop=drop,
                flat_fraction=area, share_per_area=ratio, old_threshold_per_area=.25 / area if area else float("inf"),
                legacy=dict(before=old[0], after=old[1], drop=old_drop, share_per_area=old_drop / area if area else 0.))


@torch.no_grad()
def check_chroma(prediction, target, white_prediction, *, baseline=None, **loss_options):
    """Compare blotch/white increases above baseline (defaults to clean truth).

    For an external physical initializer, pass it as baseline and add the two
    matched noises to that same image before passing the two predictions.
    """
    baseline = target if baseline is None else baseline
    clean = _record(baseline, target, loss_options)
    coarse = _record(prediction, target, loss_options)
    white = _record(white_prediction, target, loss_options)
    coarse_increase, white_increase = coarse["total"] - clean["total"], white["total"] - clean["total"]
    ratio = coarse_increase / white_increase if white_increase > 0 else float("nan")
    coarse_variance = (prediction.float() - baseline.float()).var((-2, -1), unbiased=False)
    white_variance = (white_prediction.float() - baseline.float()).var((-2, -1), unbiased=False)
    variance_ratio = coarse_variance / white_variance.clamp_min(1e-30)
    matched = bool(torch.allclose(coarse_variance, white_variance, rtol=.01, atol=1e-14))
    return dict(passed=matched and ratio > 1., clean=clean, coarse=coarse, white=white, ratio=ratio,
                variance_ratio=variance_ratio.cpu().tolist(), matched_variance=matched)


def _expanded_mask(value, target):
    value = torch.as_tensor(value, device=target.device, dtype=torch.bool)
    return (value[:, None] if value.ndim == 3 else value).expand_as(target)


def _root_sums(value, pool_offset=(0, 0)):
    """Acceptance statistics only: independent sums in actual 16x16 roots."""
    value = value.detach().cpu().double().numpy()
    top, left = (-pool_offset[0]) % 16, (-pool_offset[1]) % 16
    value = np.pad(value, ((0, 0), (0, 0), (top, 0), (left, 0)))
    b, c, h, w = value.shape
    value = np.pad(value, ((0, 0), (0, 0), (0, -h % 16), (0, -w % 16)))
    return value.reshape(b, c, (h + 15) // 16, 16, (w + 15) // 16, 16).sum((3, 5))


def _ratios(numerator, denominator, zero_tolerance=0.):
    result = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    result[(denominator == 0) & (numerator > zero_tolerance)] = float("inf")
    return result


def boundary_flux(prediction, target, baseline, free, *, valid=None, margin=0, copies=1, pool_offset=(0, 0)):
    """Separate source-channel compensation from colour-following darkening.

    copies=H is for the repeated-row 1D fixture: its point bound and reported
    flux are per row. Root tests always use unscaled 16x16 sums and 1e-5.
    Source channels are those with fixed positive error, detected per image.
    Each source channel keeps its own root budget (ratio <=1.05). With zero
    fixed positive flux the ratio is 0 for removed flux <=1e-5, infinity above
    that (fails the source gate). A follower has no fixed source. Within each
    root and channel, relative darkening is sum(removed) / sum(abs(truth))
    over that channel's valid bright sites. Compare follower/source relative
    darkening (ratio <=1), even for unequal populations. Zero/zero is zero;
    nonzero following without source darkening is infinite and fails the gate.
    RGB-summed ratios are report-only. Positive error must be <=2% of the
    fixed per-site amplitude. Co-location is diagnostic, not another gate.
    These checks concern amplification, not proof of hue or edge quality.
    Trained edge behaviour needs the separate synthetic-window selection gate.
    """
    known = _expanded_mask(True if valid is None else valid, target)
    free = _expanded_mask(free, target) & known
    crop = (slice(None), slice(None), slice(margin, -margin or None), slice(margin, -margin or None))
    error, fixed = (prediction - target)[crop], (baseline - target)[crop]
    free, known, truth = free[crop], known[crop], target[crop]
    source = torch.where(known & ~free, fixed.clamp_min(0), 0.)
    removed = torch.where(free, (-error).clamp_min(0), 0.)
    roots, budgets = _root_sums(removed, pool_offset), _root_sums(source, pool_offset)
    fixed_per_colour = source.cpu().double().sum((-2, -1)).numpy()
    source_channels = fixed_per_colour > 0
    point_bounds = fixed_per_colour / copies
    max_error = float(error[free].max())
    peak = float(error[free].abs().max())
    bounded_points = torch.where(free, error.abs(), 0.).flatten(2).amax(2).cpu().numpy() <= point_bounds + 1e-6
    per_colour_ratio = _ratios(roots, budgets, 1e-5)
    ratio = float(per_colour_ratio.max())
    excess = float((roots - budgets).max())
    rgb_roots, rgb_budgets = roots.sum(1), budgets.sum(1)
    rgb_ratio = _ratios(rgb_roots, rgb_budgets, 1e-5)
    active_sources = source_channels | ~source_channels.any(1, keepdims=True)
    source_ratios = np.where(active_sources[..., None, None], per_colour_ratio, 0.)
    brightness = _root_sums(torch.where(free, truth.abs(), 0.), pool_offset)
    relative = _ratios(roots, brightness)
    global_relative = _ratios(roots.sum((2, 3)), brightness.sum((2, 3)))
    follows = []
    for batch in range(target.shape[0]):
        for primary in np.flatnonzero(source_channels[batch]):
            for follower in np.flatnonzero(~source_channels[batch]):
                ratios = _ratios(relative[batch, follower], relative[batch, primary])
                following_flux = removed[batch, follower]
                aligned = following_flux * (free[batch, primary] & (error[batch, primary] < 0))
                total_following = float(following_flux.double().sum())
                follows.append(dict(batch=batch, primary=int(primary), channel=int(follower),
                                    root_ratios=ratios, max_ratio=float(ratios.max()),
                                    global_ratio=float(_ratios(global_relative[batch, follower],
                                                               global_relative[batch, primary])),
                                    colocated_fraction=float(aligned.double().sum()) / total_following if total_following else 1.))
    follow_ratio = max((row["max_ratio"] for row in follows), default=0.)
    positive = torch.where(free, error, -float("inf"))
    positive_location = np.unravel_index(int(positive.flatten().argmax()), error.shape)
    positive_channel = int(positive_location[1]) if max_error > 0 else None
    primary_passed = float(source_ratios.max()) <= 1.05
    follow_passed = follow_ratio <= 1.
    fixed_amplitude = float(source.max())
    positive_passed = max_error <= .02 * fixed_amplitude
    no_amplification = primary_passed and follow_passed and positive_passed
    worst = np.unravel_index(int(rgb_ratio.argmax()), rgb_ratio.shape)
    root_index = (worst[0], slice(None), *worst[1:])
    return dict(passed=max_error <= 1e-6 and excess <= 1e-5 and bool(bounded_points.all()),
                no_amplification=no_amplification, max_rgb_root_ratio=float(rgb_ratio.max()),
                max_source_root_ratio=float(source_ratios.max()), max_follow_ratio=follow_ratio,
                source_passed=primary_passed, follow_passed=follow_passed, positive_passed=positive_passed,
                follows=follows, source_channels=source_channels, source_root_ratios=source_ratios,
                negative_by_channel=roots.sum((0, 2, 3)).tolist(), fixed_by_channel=budgets.sum((0, 2, 3)).tolist(),
                rgb_worst_root=worst, rgb_worst_negative=roots[root_index].tolist(),
                rgb_worst_fixed=budgets[root_index].tolist(),
                positive_channel=positive_channel,
                positive_is_follow=positive_channel is not None and not bool(source_channels[positive_location[:2]]),
                max_rgb_root_excess=float((rgb_roots - rgb_budgets).max()),
                positive_fraction=float(_ratios(np.asarray(max(max_error, 0.)), np.asarray(fixed_amplitude))),
                fixed_amplitude=fixed_amplitude,
                free_min=float(error[free].min()), free_max=max_error, peak=peak,
                peak_fraction=float((error[free].abs() / truth[free].abs().clamp_min(1e-8)).max()),
                fixed_flux=float(source.cpu().double().sum() / (target.shape[0] * target.shape[1] * copies)),
                negative_flux=float(removed.cpu().double().sum() / (target.shape[0] * target.shape[1] * copies)),
                max_root_ratio=ratio, max_root_excess=excess, point_bound=float(point_bounds.min()),
                root_negative=roots, root_fixed=budgets, rgb_root_ratios=rgb_ratio, rgb_root_fixed=rgb_budgets)


def _source_free_roots(prediction, target, free, valid, margin, pool_offset):
    known = _expanded_mask(True if valid is None else valid, target)
    fixed = (known & ~free & (prediction != target)).any(1, keepdim=True)
    if margin:
        fixed = fixed[..., margin:-margin, margin:-margin]
    top, left = (-pool_offset[0]) % 16, (-pool_offset[1]) % 16
    height, width = fixed.shape[-2:]
    padded = F.pad(fixed.float(), (left, (-(width + left)) % 16, top, (-(height + top)) % 16))
    clean = F.max_pool2d(padded, 16) == 0
    clean = clean.repeat_interleave(16, -2).repeat_interleave(16, -1)[..., top:top + height, left:left + width]
    return F.pad(clean, (margin,) * 4)


def _active_root_objective(target, fitted, objective, options, scale):
    """Drop constant roots during iteration, preserving full-image term weights."""
    height, width = target.shape[-2:]
    white_opt = options.get("white", 1.)
    if (target.shape[0] != 1 or options.get("margin", 0)
            or options.get("pool_offset", (0, 0)) != (0, 0) or options.get("frame_aux") is not None
            or options.get("support_frames") is not None
            or (white_opt is not None and torch.as_tensor(white_opt).ndim > 2)
            or any(torch.as_tensor(options[key]).ndim for key in ("sigma", "alpha", "beta")
                   if options.get(key) is not None)):
        return None

    padding = (0, -width % 16, 0, -height % 16)

    def roots(image):
        if padding[1] or padding[3]:
            image = F.pad(image, padding)
        return image[0].unfold(1, 16, 16).unfold(2, 16, 16).permute(1, 2, 0, 3, 4)

    active = roots(fitted.any(1, keepdim=True)).any((2, 3, 4))
    if not bool(active.any()):
        return None

    def pack(image):
        return roots(image)[active].contiguous()

    valid = options.get("valid")
    known = _expanded_mask(True if valid is None else valid, target)
    packed_target, packed_known = pack(target), pack(known)
    camera_count = int(known.sum())
    camera_fraction = float(packed_known.sum()) / camera_count if camera_count else 0.
    if objective == "ratio_first":
        packed_scale = pack(scale)
        unit_scale = torch.ones_like(packed_target)

        def ratio_first(image):
            ratios = (pack(image) - packed_target) / packed_scale
            return camera_fraction * multiscale_loss(
                ratios, unit_scale, packed_known, level_weights=LEVEL_WEIGHTS, dtype=target.dtype)

        return ratio_first

    weights = options.get("weights", LossWeights())
    weights = LossWeights(**weights) if isinstance(weights, dict) else weights
    normalizers = options.get("normalizers", LossNormalizers())
    normalizers = LossNormalizers(**normalizers) if isinstance(normalizers, dict) else normalizers
    full_clean = torch.where(known, target, 0.)
    full_color_mask = known.all(1, keepdim=True).to(target.dtype)
    if white_opt is not None:
        w_full = _field(white_opt, full_clean, "white").detach()
        full_unsat_c = full_clean < w_full * (1. - 1e-4)
        full_full_unsat = full_unsat_c.all(1, keepdim=True)
        full_any_unsat = full_unsat_c.any(1, keepdim=True).to(target.dtype)
        full_partial_weight = torch.where(full_full_unsat, torch.ones_like(full_color_mask),
                                          torch.full_like(full_color_mask, PARTIAL_SAT_WEIGHT))
    else:
        w_full = None
        full_any_unsat = torch.ones_like(full_color_mask)
        full_partial_weight = None
    full_any_unsat_mask = full_color_mask * full_any_unsat
    packed_color_mask = packed_known.all(1, keepdim=True).to(target.dtype)
    packed_any_unsat = pack(full_any_unsat)
    packed_any_unsat_mask = packed_color_mask * packed_any_unsat
    packed_partial_weight = None if full_partial_weight is None else pack(full_partial_weight)
    packed_white = None if w_full is None else _field(white_opt, packed_target, "white").detach()

    colour_count = int(full_color_mask.sum())
    colour_fraction = float(packed_known.all(1).sum()) / colour_count if colour_count else 0.
    any_unsat_colour_count = int(full_any_unsat_mask.sum())
    any_unsat_colour_fraction = (float(packed_any_unsat_mask.sum()) / any_unsat_colour_count
                                 if any_unsat_colour_count else 0.)

    dark = options.get("dark")
    dark = _dark_samples(target, known) if dark is None else torch.as_tensor(dark, device=target.device)
    if dark.shape != (1,):
        return None
    packed_options = dict(options, valid=packed_known, dark=dark.expand(len(packed_target)),
                          weights=replace(weights, main=weights.main * camera_fraction,
                                          chroma=weights.chroma * any_unsat_colour_fraction,
                                          display=weights.display * colour_fraction,
                                          pixel_snr=0., chroma_gradient=0., luma_gradient=0., envelope=0.))
    matrix = torch.as_tensor(options["camera_to_linear"], dtype=target.dtype)
    if matrix.shape == (1, 3, 3):
        packed_options["camera_to_linear"] = matrix[0]
    exposure = torch.as_tensor(options.get("display_exposure", 1.), dtype=target.dtype)
    if exposure.shape == (1,):
        packed_options["display_exposure"] = exposure[0]
    if not (weights.pixel_snr or weights.chroma_gradient or weights.luma_gradient or weights.envelope):
        return lambda image: n7_loss(pack(image), packed_target, **packed_options)[0]

    packed_mask = packed_known.to(target.dtype)
    packed_clean = torch.where(packed_known, packed_target, 0.)
    packed_noise = _noise(packed_clean, options.get("sigma"), options.get("alpha"), options.get("beta"))
    packed_snr_scale = _snr_scale(packed_clean, packed_noise)
    packed_matrix = _matrix(packed_options["camera_to_linear"], packed_clean)
    packed_linear = torch.einsum("bij,bjhw->bihw", packed_matrix, packed_clean)
    packed_clean_chroma = _opponent(packed_linear)
    packed_differences = torch.stack((
        packed_matrix[:, 0] - packed_matrix[:, 1],
        packed_matrix[:, 2] - packed_matrix[:, 1],
        packed_matrix[:, 0] - packed_matrix[:, 2],
    ), 1)
    packed_variance = torch.einsum("bjc,bchw->bjhw", packed_differences.square(), packed_noise.square())
    luma_weights = packed_linear.new_tensor(LUMA)
    packed_luminance = (packed_linear * luma_weights[None, :, None, None]).sum(1, keepdim=True)
    packed_luma_row = torch.einsum("j,bjc->bc", luma_weights, packed_matrix)
    packed_luma_sigma = torch.einsum("bc,bchw->bhw", packed_luma_row.square(), packed_noise.square()).unsqueeze(1).sqrt()
    packed_chroma_scale = (packed_luminance.abs() + 2 * packed_variance.sqrt()).clamp_min(1e-8)
    packed_luma_scale = (packed_luminance.abs() + 2 * packed_luma_sigma).clamp_min(1e-8)
    packed_c_snr_scale = _snr_scale(packed_luminance, packed_variance.sqrt())
    packed_l_snr_scale = _snr_scale(packed_luminance, packed_luma_sigma)
    camera_denom = packed_clean.new_tensor(camera_count)
    color_denom = packed_clean.new_tensor(3 * any_unsat_colour_count)

    full_ep = None if white_opt is None else full_any_unsat_mask.bool()
    cg_e1, cg_e2, lg_e1, lg_e2 = [], [], [], []
    for axis in (-2, -1):
        if target.shape[axis] < 2:
            cg_e1.append(packed_clean.new_zeros(()))
            lg_e1.append(packed_clean.new_zeros(()))
        else:
            left = [slice(None)] * 4
            right = list(left)
            left[axis], right[axis] = slice(None, -1), slice(1, None)
            left, right = tuple(left), tuple(right)
            seam1 = _root_interior_mask(target.shape, axis, (0, 0), LEVELS[-1], target.device, target.dtype, step=1)
            cg_e1.append((full_any_unsat_mask[left] * full_any_unsat_mask[right] * seam1).sum())
            lg_p1 = full_color_mask[left] * full_color_mask[right] * seam1
            if full_ep is not None:
                lg_p1 = lg_p1 * (full_ep[left] | full_ep[right]).to(target.dtype)
            lg_e1.append(lg_p1.sum())
        if target.shape[axis] < 3 or STRIDE2_GRADIENT_WEIGHT == 0:
            cg_e2.append(packed_clean.new_zeros(()))
            lg_e2.append(packed_clean.new_zeros(()))
        else:
            l2, m2, r2 = [slice(None)] * 4, [slice(None)] * 4, [slice(None)] * 4
            l2[axis], m2[axis], r2[axis] = slice(None, -2), slice(1, -1), slice(2, None)
            l2, m2, r2 = tuple(l2), tuple(m2), tuple(r2)
            seam2 = _root_interior_mask(target.shape, axis, (0, 0), LEVELS[-1], target.device, target.dtype, step=2)
            cg_e2.append((full_any_unsat_mask[l2] * full_any_unsat_mask[m2] * full_any_unsat_mask[r2] * seam2).sum())
            lg_p2 = full_color_mask[l2] * full_color_mask[m2] * full_color_mask[r2] * seam2
            if full_ep is not None:
                lg_p2 = lg_p2 * (full_ep[l2] | full_ep[r2]).to(target.dtype)
            lg_e2.append(lg_p2.sum())
    cg_diag, lg_diag = [], []
    if target.shape[-2] >= 2 and target.shape[-1] >= 2 and DIAG_GRADIENT_WEIGHT > 0:
        seam_d = (
            _root_interior_mask(target.shape, -2, (0, 0), LEVELS[-1], target.device, target.dtype, step=1)
            * _root_interior_mask(target.shape, -1, (0, 0), LEVELS[-1], target.device, target.dtype, step=1)
        )
        for a, b in (
            ((slice(None), slice(None), slice(None, -1), slice(None, -1)),
             (slice(None), slice(None), slice(1, None), slice(1, None))),
            ((slice(None), slice(None), slice(None, -1), slice(1, None)),
             (slice(None), slice(None), slice(1, None), slice(None, -1))),
        ):
            cg_diag.append((full_any_unsat_mask[a] * full_any_unsat_mask[b] * seam_d).sum())
            lg_pd = full_color_mask[a] * full_color_mask[b] * seam_d
            if full_ep is not None:
                lg_pd = lg_pd * (full_ep[a] | full_ep[b]).to(target.dtype)
            lg_diag.append(lg_pd.sum())
    else:
        cg_diag = [packed_clean.new_zeros(()), packed_clean.new_zeros(())]
        lg_diag = [packed_clean.new_zeros(()), packed_clean.new_zeros(())]
    lg_denoms = (*lg_e1, *lg_e2, *lg_diag)
    cg_denoms = tuple(3 * count for count in (*cg_e1, *cg_e2, *cg_diag))

    pixel_snr_factor = weights.pixel_snr / normalizers.pixel_snr
    chroma_grad_factor = weights.chroma_gradient / normalizers.chroma_gradient
    luma_grad_factor = weights.luma_gradient / normalizers.luma_gradient
    envelope_factor = weights.envelope / normalizers.envelope

    def reduced_objective(image):
        packed_image = pack(image)
        loss = n7_loss(packed_image, packed_target, **packed_options)[0]
        packed_pred = torch.where(packed_known, packed_image, 0.)
        packed_error = packed_pred - packed_clean
        packed_safe_error, _ = _highlight_safe_error(packed_pred, packed_clean, packed_white)
        packed_safe_linear_error = torch.einsum("bij,bjhw->bihw", packed_matrix, packed_safe_error)
        packed_chroma_error = _opponent(packed_safe_linear_error)
        if pixel_snr_factor:
            pixel_snr = _pixel_snr_loss(
                packed_error, packed_snr_scale, packed_chroma_error, packed_c_snr_scale,
                packed_mask, packed_any_unsat_mask, color_weight=packed_partial_weight,
                camera_denominator=camera_denom, color_denominator=color_denom)
            loss = loss + pixel_snr_factor * pixel_snr
        if chroma_grad_factor:
            chroma_grad = chroma_gradient_loss(
                packed_chroma_error, packed_clean_chroma, packed_c_snr_scale, packed_any_unsat_mask,
                compat_scale=packed_chroma_scale, ridge_valid=packed_color_mask,
                site_weight=packed_partial_weight, pool_offset=(0, 0), denominators=cg_denoms, dtype=target.dtype)
            loss = loss + chroma_grad_factor * chroma_grad
        if luma_grad_factor:
            packed_luma_error = (packed_safe_linear_error * luma_weights[None, :, None, None]).sum(1, keepdim=True)
            luma_grad = luma_gradient_loss(
                packed_luma_error, packed_l_snr_scale, packed_color_mask, clean_luma=packed_luminance,
                compat_scale=packed_luma_scale, endpoint_valid=None if white_opt is None else packed_any_unsat_mask,
                pool_offset=(0, 0), denominators=lg_denoms, dtype=target.dtype)
            loss = loss + luma_grad_factor * luma_grad
        if envelope_factor:
            env = envelope_loss(
                packed_image, packed_target, packed_snr_scale, packed_mask,
                pool_offset=(0, 0), denominator=camera_denom, dtype=target.dtype)
            loss = loss + envelope_factor * env
        return loss

    return reduced_objective


@torch.enable_grad()
def minimize_boundary(prediction, target, bright_mask, *, objective="total", copies=1,
                      start="zero", initial=None, solver="L-BFGS-B", **loss_options):
    """Unconstrained, independent RGB variables at every valid bright site.

    Main/total objectives call n7_loss itself. Only the negative control divides
    first, then calls the production pooling helper with unit scales.
    Signed starts use fixed-seed uniform errors up to the fixed dark amplitude.
    An explicit initial vector is in scale-normalized free pixels. Newton-CG refines
    L-BFGS using Hessian products of the same objective. A successful
    solver status and a small physical gradient are both required. In FP64,
    L-BFGS can confirm a refined endpoint after an iteration-limit stop. BFGS runs
    unscaled and without refinement to reproduce the independent review.
    Refinement uses gradient norms because an FP32
    objective can stop changing before its gradient has converged. Every step
    must also be a descent direction and stay within two objective ULPs of the best
    objective seen; reducing gradient alone can jump to a higher stationary
    point across a display-clipping knee. Solver state and CG algebra are
    float64; loss, gradients and Hessian products use the requested dtype.
    At G=3.36, the smallest saturated k=1 main derivative in the 128x256
    fixtures is 1 / (5 * 3 * 128 * 256 * 3.4464) = 5.90e-7. The FP64
    stationarity gate is well below one hundredth of that physical derivative.
    If an undamped Newton direction overshoots the Charbonnier knee, diagonal
    damping regularises the step, never the objective or its acceptance test.
    Without cross-root gradient loss, roots with no fixed error have an exact
    minimizer at clean truth (zero for every reconstruction term). L-BFGS
    uses this analytic solution there. For aligned single-image fixtures,
    iteration evaluates the unchanged loss on the active roots with original
    valid-count denominators. The final value and gradient use the full image.
    BFGS leaves all variables free as in the review. No flux constraints.
    """
    if objective not in ("main", "total", "ratio_first"):
        raise ValueError("unknown boundary objective")
    if solver not in ("L-BFGS-B", "BFGS"):
        raise ValueError("unknown boundary solver")
    if start not in ("zero", "negative", "positive"):
        raise ValueError("unknown boundary start")
    dtype = loss_options.get("dtype", torch.float32)
    precision = np.float64 if dtype == torch.float64 else np.float32
    tolerance = FP64_GRADIENT_TOLERANCE if dtype == torch.float64 else GRADIENT_TOLERANCE
    refinement_target = 1e-15 if dtype == torch.float64 else 5e-8
    prediction, target = prediction.detach().to(dtype), target.detach().to(dtype)
    free = _expanded_mask(bright_mask, target).clone()
    valid, margin = loss_options.get("valid"), loss_options.get("margin", 0)
    free &= _expanded_mask(True if valid is None else valid, target)
    if margin:
        inside = torch.zeros_like(free)
        inside[..., margin:-margin, margin:-margin] = True
        free &= inside
    if not bool(free.any()):
        raise ValueError("boundary optimisation needs supervised bright sites")
    noise = {key: loss_options[key] for key in ("sigma", "alpha", "beta") if key in loss_options}
    scale = normalization_scale(target, dtype=dtype, **noise)
    free_scale = scale[free]
    free_scale_numpy = free_scale.cpu().numpy()
    options = dict(loss_options)
    if objective == "main":
        options["weights"] = MAIN_WEIGHTS
    fitted = free
    if solver == "L-BFGS-B":
        clean_roots = _source_free_roots(prediction, target, free, valid, margin, options.get("pool_offset", (0, 0)))
        fitted = free & ~clean_roots
    compact = _active_root_objective(target, fitted, objective, options, scale) if solver == "L-BFGS-B" else None
    multiplier = target.numel() * 31 if solver == "L-BFGS-B" else 1
    evaluations = 0

    def image(unit):
        return prediction.masked_scatter(free, target[free] + unit * free_scale)

    def objective_tensor(unit, *, full=False):
        changed = image(unit)
        if compact is not None and not full:
            return compact(changed)
        if objective != "ratio_first":
            return n7_loss(changed, target, **options)[0]
        crop = (slice(None), slice(None), slice(margin, -margin or None), slice(margin, -margin or None))
        mask = _expanded_mask(True if valid is None else valid, target)[crop]
        ratios = ((changed - target) / scale)[crop]
        return multiscale_loss(ratios, torch.ones_like(ratios), mask, level_weights=LEVEL_WEIGHTS,
                               pool_offset=options.get("pool_offset", (0, 0)), dtype=dtype)

    def tensor(values):
        return torch.tensor(values, device=target.device, dtype=dtype, requires_grad=True)

    def function(values):
        nonlocal evaluations
        unit = tensor(values)
        loss = objective_tensor(unit)
        gradient, = torch.autograd.grad(loss * multiplier, unit)
        evaluations += 1
        return float(loss.detach()) * multiplier, gradient.detach().cpu().numpy().astype(np.float64)

    start_values = np.zeros(free_scale_numpy.size)
    if initial is not None:
        start_values = np.asarray(initial, dtype=np.float64)
        if start_values.shape != (free_scale_numpy.size,) or not np.isfinite(start_values).all():
            raise ValueError("initial must contain one finite value per free pixel")
    elif start != "zero":
        known = _expanded_mask(True if valid is None else valid, target)
        amplitude = float(torch.where(known & ~free, prediction - target, 0.).max())
        sign = -1 if start == "negative" else 1
        start_values = sign * amplitude * np.random.default_rng(START_SEED).random(start_values.size) / free_scale_numpy
    solver_options = (dict(maxiter=1500, maxcor=40, maxls=40, ftol=1e-15, gtol=1e-6)
                      if solver == "L-BFGS-B" else dict(maxiter=1200, gtol=1e-6))
    if dtype == torch.float64 and solver == "L-BFGS-B":
        solver_options.update(ftol=1e-14, gtol=1e-5)
    fitted_numpy = fitted[free].cpu().numpy()

    def unpack(values):
        full = np.zeros_like(start_values)
        full[fitted_numpy] = values
        return full

    def reduced_function(values):
        value, gradient = function(unpack(values))
        return value, gradient[fitted_numpy]

    if fitted_numpy.any():
        fit = minimize(reduced_function, start_values[fitted_numpy], method=solver, jac=True, options=solver_options)
        values = unpack(fit.x)
    else:
        fit = OptimizeResult(success=True, status=0, message="Exact solution on source-free roots",
                             nit=0, fun=function(unpack(start_values[fitted_numpy]))[0])
        values = np.zeros_like(start_values)
    with torch.no_grad():
        fit_value = float(objective_tensor(tensor(values), full=True))
    best_value = float(fit.fun)
    refinements = ridge_steps = 0
    physical_norm = lambda vector: np.max(np.abs(vector) / free_scale_numpy) / multiplier
    max_newton = 48 if dtype == torch.float64 else 24
    cg_rtol = 1e-6 if dtype == torch.float64 else 1e-5
    cg_maxiter = 500 if dtype == torch.float64 else 300
    ridges = (0., 1e-2, 1., 10., 100., 1000., 10000.) if dtype == torch.float64 else (0., 100., 1000., 10000.)
    dampings = (1., .5, .25, .125, .0625, .015625) if dtype == torch.float64 else (1., .5, .25, .125, .0625)
    for _ in range(max_newton if solver == "L-BFGS-B" and np.isfinite(values).all() else 0):
        unit = tensor(values)
        gradient, = torch.autograd.grad(objective_tensor(unit) * multiplier, unit, create_graph=True)
        g = gradient.detach().cpu().numpy().astype(np.float64)
        g_norm = physical_norm(g)
        if g_norm <= refinement_target:
            break

        def product(vector):
            v = torch.as_tensor(vector, device=target.device, dtype=dtype)
            hv, = torch.autograd.grad(gradient, unit, v, retain_graph=True)
            return hv.detach().cpu().numpy().astype(np.float64)

        accepted = False
        for ridge in ridges:
            hessian = LinearOperator((len(g), len(g)), matvec=lambda v: product(v) + ridge * v, dtype=np.float64)
            step, info = cg(hessian, -g, rtol=cg_rtol, maxiter=cg_maxiter)
            if info < 0 or not np.isfinite(step).all() or np.dot(g, step) >= 0:
                continue
            for damping in dampings:
                trial = values + damping * np.where(fitted_numpy, step, 0.)
                trial_value, trial_gradient = function(trial)
                rounding = 2 * float(np.spacing(precision(best_value / multiplier))) * multiplier
                improved = physical_norm(trial_gradient) < g_norm or trial_value < best_value - rounding
                if trial_value <= best_value + rounding and improved:
                    values, accepted = trial, True
                    best_value = min(best_value, trial_value)
                    refinements += 1
                    ridge_steps += int(ridge > 0)
                    break
            if accepted:
                break
        if not accepted:
            break
    if dtype == torch.float64 and solver == "L-BFGS-B" and fit.status == 1 and refinements:
        endpoint_value, endpoint_gradient = function(values)
        if physical_norm(endpoint_gradient) <= tolerance:
            verification = minimize(reduced_function, values[fitted_numpy], method=solver, jac=True,
                                    options=dict(solver_options, maxiter=16))
            if verification.success:
                trial = unpack(verification.x)
                trial_value, trial_gradient = function(trial)
                rounding = 2 * float(np.spacing(precision(best_value / multiplier))) * multiplier
                if trial_value <= min(endpoint_value, best_value) + rounding and physical_norm(trial_gradient) <= tolerance:
                    values = trial
                    fit.success, fit.status = verification.success, verification.status
                    fit.nit += verification.nit
                    fit.message = f"{fit.message}; Newton endpoint confirmed: {verification.message}"
    unit = tensor(values)
    objective_value = objective_tensor(unit, full=True)
    gradient, = torch.autograd.grad(objective_value, unit)
    physical_gradient = gradient / free_scale
    final = image(unit).detach()
    flux = boundary_flux(final, target, prediction, free, valid=valid, margin=margin, copies=copies,
                         pool_offset=options.get("pool_offset", (0, 0)))
    gradient_inf = float(physical_gradient.abs().max())
    return dict(objective=objective, objective_value=float(objective_value.detach()), start=start,
                fit_value=fit_value, solver=solver,
                solver_success=bool(fit.success), solver_status=int(fit.status), solver_message=str(fit.message),
                record=_record(final, target, loss_options), flux=flux,
                gradient_inf=gradient_inf, gradient_l2=float(physical_gradient.norm()), unit_gradient_max=float(gradient.max()),
                gradient_tolerance=tolerance,
                converged=bool(fit.success) and gradient_inf <= tolerance, iterations=int(fit.nit),
                newton_steps=refinements, ridge_steps=ridge_steps, evaluations=evaluations, prediction=final)


def _total_gates(minimum):
    return (minimum["converged"], *(minimum["flux"][key] for key in
                                    ("source_passed", "follow_passed", "positive_passed")))


def _compare_starts(minima):
    values = [minimum["objective_value"] for minimum in minima]
    relative_span = (max(values) - min(values)) / max(max(map(abs, values)), np.finfo(float).tiny)
    different = relative_span > 1e-4 or len({_total_gates(minimum) for minimum in minima}) > 1

    def severity(minimum):
        flux = minimum["flux"]
        worst_ratio = max(flux["max_source_root_ratio"] / 1.05, flux["max_follow_ratio"],
                          flux["positive_fraction"] / .02)
        return (not minimum["converged"], not all(_total_gates(minimum)), worst_ratio, minimum["objective_value"])

    return max(minima, key=severity), relative_span, different


@torch.enable_grad()
def verify_main_minimum(prediction, target, free, *, amplitude, **loss_options):
    """Direct pixel gradient and two-sided finite differences for the convex main term."""
    options = dict(loss_options, weights=MAIN_WEIGHTS)
    dtype = options.get("dtype", torch.float32)
    precision = np.float64 if dtype == torch.float64 else np.float32
    tolerance = FP64_GRADIENT_TOLERANCE if dtype == torch.float64 else GRADIENT_TOLERANCE
    prediction = prediction.detach().requires_grad_()
    loss = n7_loss(prediction, target, **options)[0]
    gradient, = torch.autograd.grad(loss, prediction)
    norm = float(gradient[free].abs().max())
    base = float(loss.detach())
    rounding = 2 * float(np.spacing(precision(base)))
    generator = torch.Generator().manual_seed(START_SEED + 1)
    deltas = []
    with torch.no_grad():
        for _ in range(4):
            direction = torch.randn(int(free.sum()), generator=generator).to(prediction.device).clamp(-2, 2) / 2
            for step in (-.1, -.01, .01, .1):
                trial = prediction.masked_scatter(free, prediction[free] + (step * amplitude) * direction)
                deltas.append(float(n7_loss(trial, target, **options)[0]) - base)
    return dict(gradient_inf=norm, finite_differences=deltas, rounding=rounding,
                passed=norm <= tolerance and min(deltas) >= -rounding)


@torch.no_grad()
def check_boundary(prediction, target, bright_mask, *, ring_mask=None, amplitudes=AMPLITUDES,
                   probe_positions=None, copies=1, **loss_options):
    """Check scale-ratio amplification and report the negative control separately.

    Fixed errors must be nonnegative; all valid bright RGB sites are free. Main
    retains the strict per-colour theorem. Full loss checks source-channel
    budgets at <=1.05 and relative follower darkening at <=1; RGB
    sums are report-only. Positive errors must be <=2% of fixed amplitude. The tied
    ring/whole-window amplitude scan is diagnostic only, never a pass condition.
    boundary_suite gates at G=.8/1.6/3.36; G=8 is outside the supervised range
    and only reported. Across three total-loss starts the worst gate outcome
    is retained. An objective relative span >1e-4 or differing gate outcomes
    flag multiple stationary-point candidates. Failed solves remain failures.
    FP64 also requires the maximum pairwise difference on free valid pixels
    to be strictly below 1e-6.
    """
    bright_mask = _expanded_mask(bright_mask, target)
    known = _expanded_mask(True if loss_options.get("valid") is None else loss_options["valid"], target)
    margin = loss_options.get("margin", 0)
    if margin:
        interior = torch.zeros_like(known)
        interior[..., margin:-margin, margin:-margin] = True
        known = known & interior
    fixed = (prediction - target)[known & ~bright_mask]
    if not bool((fixed >= 0).all()) or not bool((fixed > 0).any()):
        raise ValueError("boundary gate requires a nonnegative, nonzero fixed dark error")
    if copies != 1:
        if copies != target.shape[-2] or not all(torch.equal(value, value[..., :1, :].expand_as(value))
                                                for value in (prediction, target, bright_mask)):
            raise ValueError("copies must describe identical 1D rows")
    if ring_mask is None:
        ring_mask = bright_mask & (F.max_pool2d((~bright_mask).float(), 5, 1, 2) > 0)
    else:
        ring_mask = _expanded_mask(ring_mask, target)
    baseline = _record(prediction, target, loss_options)
    minima = {name: minimize_boundary(prediction, target, bright_mask, objective=name, copies=copies, **loss_options)
              for name in ("main", "ratio_first")}
    starts = [minimize_boundary(prediction, target, bright_mask, copies=copies, start=start, **loss_options)
              for start in ("zero", "negative", "positive")]
    minima["total"], relative_span, multiple = _compare_starts(starts)
    free = known & bright_mask
    endpoint_delta = None
    if loss_options.get("dtype") == torch.float64:
        endpoints = torch.stack([minimum["prediction"][free] for minimum in starts])
        endpoint_delta = float((endpoints.amax(0) - endpoints.amin(0)).amax())
    main_verification = verify_main_minimum(minima["main"]["prediction"], target, free,
                                            amplitude=float(fixed.max()), **loss_options)
    scans = {}
    for label, mask in (("ring", ring_mask), ("whole", bright_mask)):
        scans[label] = []
        for amplitude in amplitudes:
            record = _record(prediction - float(amplitude) * mask, target, loss_options)
            scans[label].append(dict(amplitude=float(amplitude), delta=record["total"] - baseline["total"], **record))
    result = dict(baseline=baseline, minima=minima, scans=scans, main_verification=main_verification,
                  total_starts=starts, relative_span=relative_span, multiple_stationary_points=multiple,
                  endpoint_delta=endpoint_delta)
    if probe_positions is not None:
        noise = {key: loss_options[key] for key in ("sigma", "alpha", "beta") if key in loss_options}
        scale = normalization_scale(target, dtype=loss_options.get("dtype", torch.float32), **noise)
        (ny, nx), (oy, ox) = probe_positions
        ratios = scale[..., oy, ox] / scale[..., ny, nx]
        result["local_weight_ratio"] = float(ratios.mean())
        result["local_weight_max_error"] = float((ratios - 1).abs().max())
        responses = []
        clean = _record(target, target, loss_options)["total"]
        for y, x in probe_positions:
            probe = target.clone()
            probe[..., y, x] += .0001
            responses.append(_record(probe, target, loss_options)["total"] - clean)
        result["objective_weight_ratio"] = responses[0] / responses[1]
    result["passed"] = (result.get("local_weight_max_error", float("inf")) <= 1e-6
                        and minima["main"]["converged"] and minima["main"]["flux"]["passed"] and main_verification["passed"]
                        and (endpoint_delta is None or endpoint_delta < FP64_ENDPOINT_TOLERANCE)
                        and all(all(_total_gates(minimum)) for minimum in starts))
    result["converged"] = minima["main"]["converged"] and all(minimum["converged"] for minimum in starts)
    control = minima["ratio_first"]
    result["control_valid"] = control["converged"] and control["flux"]["max_source_root_ratio"] > 10.
    return result


def _camera_matrix():
    # One fixed, row-normalised profile from the existing simulator. This is a
    # synthetic camera, not a fit to any of the four benchmark scenes.
    profile = torch.tensor([[.55, .34, .11], [.10, .79, .11], [.05, .24, .71]], dtype=torch.float32)
    sensitivity = torch.tensor([.5, 1., .6], dtype=torch.float32)
    return torch.linalg.inv(profile * sensitivity[:, None])


def denoising_fixture(seed=7103, side=256, *, profile="coverage", variance_ratios=None, detail_loss=None):
    """Dark flat sky above textured surfaces; same noise rule everywhere.

    Flat area is 15/64 of the image, G=.002. Textured G is .0045 plus bounded
    analytic detail (range .003..006); R/G=.5, B/G=.6. Independent Gaussian
    noise is filtered with a 3x3 [1,2,1] outer-product tent, normalised by its
    L2 norm (6). Its marginal variance is unchanged, axial correlation 2/3.
    Noise variance = (alpha*clean+beta)*variance_ratios. Legacy coverage uses
    (1/.44,1/.875,1/.44); geometry uses (.32,.29,.32), rounded from the review's
    unfold+fill flat-field probe. Neither runs the pipeline. Geometry also loses
    all of the specified analytic texture: detail_loss=1, coverage defaults to
    0. This fixed stress recipe was chosen before evaluating the revised gate;
    custom ratios/detail_loss are explicit, never fitted to the loss result.
    """
    generator = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.arange(side).float(), torch.arange(side).float(), indexing="ij")
    texture = (.55 * torch.sin(.57 * xx + .19 * yy) + .30 * torch.cos(1.19 * yy - .27 * xx)
               + .15 * torch.sin(1.71 * xx + .83 * yy))
    flat = (yy < side * 15 // 64)[None, None]
    green = torch.where(flat[0, 0], .002, .0045 + .0015 * texture)
    target = green[None, None] * torch.tensor([.5, 1., .6])[None, :, None, None]
    # Four independent noise draws reduce the accidental dependence on one sky.
    target = target.expand(4, -1, -1, -1).clone()
    white = torch.randn((4, 3, side + 2, side + 2), generator=generator)
    tent = torch.tensor([1., 2., 1.])
    kernel = (tent[:, None] * tent[None, :] / 6)[None, None].expand(3, 1, -1, -1)
    correlated = F.conv2d(white, kernel, groups=3)
    if profile not in NOISE_PROFILES:
        raise ValueError("profile must be coverage or geometry")
    ratios = torch.as_tensor(NOISE_PROFILES[profile] if variance_ratios is None else variance_ratios, dtype=torch.float32)
    if ratios.shape != (3,) or not bool(torch.isfinite(ratios).all() & (ratios >= 0).all()):
        raise ValueError("variance_ratios must be three finite nonnegative numbers")
    detail_loss = float(profile == "geometry") if detail_loss is None else float(detail_loss)
    if not 0 <= detail_loss <= 1:
        raise ValueError("detail_loss must lie in [0,1]")
    residual = correlated * ((ALPHA * target + BETA) * ratios[None, :, None, None]).sqrt()
    detail = .0015 * texture[None, None] * torch.tensor([.5, 1., .6])[None, :, None, None]
    missing = detail_loss * torch.where(flat, 0., detail)
    matrix = _camera_matrix()
    options = dict(camera_to_linear=matrix, alpha=ALPHA, beta=BETA,
                   display_exposure=8.4)
    return dict(prediction=target + residual - missing, target=target, flat_mask=flat, **options)


def _display():
    return frozen_display(json.loads(frozen_file("benchmark/protocol.json").read_text(encoding="utf-8")))


def protocol_matrices():
    """Frozen evaluation metadata only, with no photographs or baseline images."""
    protocol = json.loads(frozen_file("benchmark/protocol.json").read_text(encoding="utf-8"))
    return {
        scene: np.asarray(protocol["scenes"][scene]["numerical_spec"]["camera_to_linear_srgb_float32"],
                          dtype=np.float32).reshape(3, 3)
        for scene in protocol["scene_order"]
    }


def camera_matrix_report():
    """Compare marginal ranges, not membership in the joint camera distribution.

    Inverting recovers the simulated forward model diag(sensitivity) @ profile.
    Row sums give the response to neutral linear RGB. Normalize their reciprocals
    by G for white balance, and invert the unit-row-sum profiles for row energies.
    G's reciprocal also reports the neutral amplitude, which need not share the
    simulator's exposure convention. Sensitivity endpoints are from random_scenes.
    """
    def metrics(matrix):
        forward = np.linalg.inv(matrix)
        sensitivity = forward.sum(-1)
        colour = np.linalg.inv(forward / sensitivity[..., None])
        off_diagonal = colour * (1 - np.eye(3))
        energy = (off_diagonal ** 2).sum(-1) / (colour ** 2).sum(-1)
        return dict(white_balance=sensitivity[..., 1:2] / sensitivity,
                    off_diagonal_energy=energy, neutral_gain=1 / sensitivity[..., 1:2])

    endpoints = np.array(list(product((.35, .62), (1.,), (.39, .68))))
    simulated = metrics(np.linalg.inv(np.asarray(CAMERAS)[:, None] * endpoints[..., None]))
    bounds = {key: (values.min((0, 1)), values.max((0, 1))) for key, values in simulated.items()}
    scenes = {}
    for scene, matrix in protocol_matrices().items():
        values = metrics(matrix.astype(np.float64))
        outside = {key: ((value < bounds[key][0] - 1e-12) | (value > bounds[key][1] + 1e-12))
                   for key, value in values.items()}
        scenes[scene] = dict(values=values, outside=outside)
    return bounds, scenes


def _display_linear(camera, matrix, display_exposure=1.):
    return np.einsum("ij,hwj->hwi", matrix, camera) * display_exposure


def _coarse_std(encoded):
    difference = np.stack((encoded[..., 0] - encoded[..., 1], encoded[..., 2] - encoded[..., 1]), -1)
    band = low_pass(difference, 6.) - low_pass(difference, 24.)
    return band[72:-72, 72:-72].std((0, 1))


def _camera_from_codes(encoded, matrix, display_exposure=1.):
    """Exact inverse: inverse sRGB, undo v=l/(1+Y), inverse matrix and gain."""
    signal = encoded / 255.
    if np.min(signal) <= 0 or np.max(signal) >= 1:
        raise ValueError("synthetic code perturbations would clip")
    visible = np.where(signal <= .04045, signal / 12.92, ((signal + .055) / 1.055) ** 2.4)
    luminance = visible @ np.asarray(LUMA, np.float32)
    if np.max(luminance) >= 1:
        raise ValueError("tone-map inverse is outside its finite range")
    linear = visible / (1 - luminance[..., None])
    return (np.einsum("ij,hwj->hwi", np.linalg.inv(matrix), linear) / display_exposure).astype(np.float32)


def chroma_fixture(seed=7104, side=512):
    """V13-sized 6..24 display-pixel DoG chroma, plus a shuffled control.

    Generate Gaussian DoG fields at 6/r and 24/r on the 2x grid, r=5656/8064.
    Set encoded R-G/B-G, holding encoded Rec.709 luma constant, then invert the
    actual frozen display exactly. Calibrate only to the specified measured
    band standard deviations (1.26,1.45), after linear Lanczos downsampling.
    The white control permutes complete RGB error vectors on the 2x grid:
    exactly equal marginal distributions and RGB covariance, no coarse spatial
    correlation. Sampling without replacement adds only finite-image coupling.
    """
    rng = np.random.default_rng(seed)
    matrix = _camera_matrix()
    colour_matrix, exposure = matrix.numpy(), 8.4
    target = np.broadcast_to(np.array([.002, .004, .0024], np.float32), (side, side, 3)).copy()
    render = _display()
    encoded = render(_display_linear(target, colour_matrix, exposure), 0)
    field = rng.standard_normal((side, side, 2)).astype(np.float32)
    field = low_pass(field, 6 / DISPLAY_SCALE) - low_pass(field, 24 / DISPLAY_SCALE)
    field -= field.mean((0, 1))
    field /= field.std((0, 1))
    wanted = np.array([1.26, 1.45], np.float32)
    amplitude = wanted.copy()
    display_side = round(side * DISPLAY_SCALE)
    # Amplitude calibration is against the external Q1 definition, never loss.
    for _ in range(4):
        rg, bg = field[..., 0] * amplitude[0], field[..., 1] * amplitude[1]
        g = -LUMA[0] * rg - LUMA[2] * bg
        perturbation = np.stack((g + rg, g, g + bg), -1)
        camera = _camera_from_codes(encoded + perturbation, colour_matrix, exposure)
        linear = _display_linear(camera, colour_matrix, exposure)
        reduced = cv2.resize(linear, (display_side, display_side), interpolation=cv2.INTER_LANCZOS4)
        measured = _coarse_std(render(reduced, 0))
        amplitude *= wanted / measured
    residual = camera - target
    permutation = rng.permutation(side * side)
    white = target + residual.reshape(-1, 3)[permutation].reshape(side, side, 3)
    tensor = lambda value: torch.from_numpy(value.copy()).permute(2, 0, 1)[None]
    fixture = dict(prediction=tensor(camera), target=tensor(target), white_prediction=tensor(white),
                   camera_to_linear=matrix, alpha=ALPHA, beta=BETA,
                   display_exposure=exposure)
    metadata = dict(coarse_code_std=measured.tolist(), display_scale=DISPLAY_SCALE,
                    code_range=[float((encoded + perturbation).min()), float((encoded + perturbation).max())])
    return fixture, metadata


def boundary_fixture(bright_level=.8, *, channel=None, phase=1, masked=False):
    """A .8 window in .002 shadow, with a fixed +.02 error on two dark sites.

    Edges deliberately cross pooling blocks. Both the inner two-site ring and
    the entire bright window are scanned, down through negative predictions.
    channel selects a single-camera-colour source, a .5:1:.6 camera ratio and
    the nonidentity simulator matrix. phase moves the left edge relative to
    the 16x16 roots; masked includes unknown RGB sites and unknown B labels.
    """
    bright = torch.zeros((1, 1, 128, 256), dtype=torch.bool)
    left = 128 + phase
    bright[..., 31:97, left:left + 96] = True
    proportions = torch.ones(3) if channel is None else torch.tensor([.5, 1., .6])
    target = torch.where(bright, bright_level, .002) * proportions[None, :, None, None]
    dark_rim = (F.max_pool2d(bright.float(), 5, 1, 2) > 0) & ~bright
    source = torch.ones(3) if channel is None else F.one_hot(torch.tensor(channel), 3).float()
    prediction = target + .02 * dark_rim * source[None, :, None, None]
    valid = torch.ones_like(target, dtype=torch.bool)
    if masked:
        valid[..., 48:54, left - 2:left + 10] = False
        valid[:, 2, 70:78, left - 2:left + 8] = False
    return dict(prediction=prediction, target=target, bright_mask=bright,
                probe_positions=((64, left - 8), (64, left - 72)), valid=valid,
                camera_to_linear=torch.eye(3) if channel is None else _camera_matrix(), alpha=ALPHA, beta=BETA)


def boundary_1d_fixture(bright_level=.8, rows=16, *, channel=None, phase=1, masked=False):
    """The length-128 counterexample, repeated without tying its free sites.

    Optional colour/phase/mask variants are the small --quick representatives;
    the full suite retains the original 128x256 coloured windows unchanged.
    """
    edge = 64 + phase
    bright = torch.zeros((1, 1, rows, 128), dtype=torch.bool)
    bright[..., edge:] = True
    proportions = torch.ones(3) if channel is None else torch.tensor([.5, 1., .6])
    target = torch.where(bright, bright_level, .002) * proportions[None, :, None, None]
    prediction = target.clone()
    source = torch.ones(3) if channel is None else F.one_hot(torch.tensor(channel), 3).float()
    prediction[..., edge - 2:edge] += .02 * source[None, :, None, None]
    valid = torch.ones_like(target, dtype=torch.bool)
    if masked:
        valid[..., edge + 8:edge + 10] = False
        valid[:, 2, :, edge + 2:edge + 4] = False
    return dict(prediction=prediction, target=target, bright_mask=bright, copies=rows,
                probe_positions=((rows // 2, edge - 8), (rows // 2, edge - 40)), valid=valid,
                camera_to_linear=torch.eye(3) if channel is None else _camera_matrix(), alpha=ALPHA, beta=BETA)


def boundary_suite(device="cpu", *, quick=False, verbose=False, dtype=torch.float32):
    """Disclosed fixtures; no colour partitions or constrained optimisation.

    Gate each in-range level independently; inter-level source-channel changes
    and the out-of-range G=8 results are report-only. --quick skips the large
    128x256 windows and G=8; it uses explicit 4x128 colour/phase/mask strips
    instead, so it is not a substitute for the full spatial gate. FP64 checks
    stationarity beyond the resolution of the production FP32 loss.
    """
    def run(fixture, label, amplitudes=(), compact=False, assessed=True):
        moved = {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in fixture.items()}
        result = check_boundary(**moved, amplitudes=amplitudes, dtype=dtype)
        result["assessed"] = assessed
        if verbose:
            _print_boundary(label, result, compact)
        return result

    neutral = dict(one=run(boundary_1d_fixture(), "中性一维：16×128；亮侧从 65 开始，暗点 63/64 各 +0.02；通量按每色、每行报告。"))
    if not quick:
        neutral["two"] = run(boundary_fixture(), "中性二维：128×256；亮窗外侧 2 格点 +0.02；峰值比例仅报告。", AMPLITUDES)
    coloured = []
    levels = BOUNDARY_LEVELS if quick else (*BOUNDARY_LEVELS, 8.)
    for channel, phase, masked in ((0, 1, False), (1, 5, False), (2, 9, False), (0, 15, True)):
        results, changes = [], []
        for level in levels:
            options = dict(channel=channel, phase=phase, masked=masked)
            fixture = boundary_1d_fixture(level, rows=4, **options) if quick else boundary_fixture(level, **options)
            label = (f"彩色 {'4×128 条带' if quick else '128×256 亮窗'}：仅 {'RGB'[channel]} 固定误差；相位={phase}；"
                     f"valid={'有' if masked else '无'}；G={level:g}（{'判定档' if level in BOUNDARY_LEVELS else '超出取值范围，仅报告'}）")
            results.append(run(fixture, label, compact=True, assessed=level in BOUNDARY_LEVELS))
            a = results[0]["minima"]["total"]["flux"]["source_root_ratios"]
            b = results[-1]["minima"]["total"]["flux"]["source_root_ratios"]
            changed = a != b
            finite = changed & np.isfinite(a) & np.isfinite(b)
            change = (float("inf") if np.any(changed & ~finite) else
                      float((np.abs(b[finite] - a[finite]) / np.maximum(a[finite], 1e-8)).max(initial=0.)))
            changes.append(change)
            if verbose:
                print(f"  误差通道各根块比值相对 G=0.8 变化最大={100 * change:.6f}%（只报告）", flush=True)
        coloured.append(dict(channel=channel, phase=phase, masked=masked, levels=results,
                             brightness=levels, source_ratio_changes=changes,
                             passed=all(result["passed"] for level, result in zip(levels, results) if level in BOUNDARY_LEVELS)))
    return dict(neutral=neutral, coloured=coloured, quick=quick,
                passed=all(result["passed"] for result in neutral.values()) and all(row["passed"] for row in coloured))


@torch.no_grad()
def boundary_bfgs_review():
    """Repeat the review's CPU BFGS runs, then restart from their exact endpoints."""
    rows = []
    for channel in (0, 1):
        fixture = boundary_1d_fixture(rows=4, channel=channel)
        fixture.pop("probe_positions")
        target = fixture["target"]
        free = fixture["bright_mask"].expand_as(target) & fixture["valid"]
        scale = normalization_scale(target, alpha=ALPHA, beta=BETA)[free]
        reference = minimize_boundary(**fixture)
        units = ((reference["prediction"][free] - target[free]) / scale).numpy()
        initial = units + np.random.default_rng(9000 + channel).normal(0, .05, units.size)
        bfgs = minimize_boundary(**fixture, initial=initial, solver="BFGS")
        restart = ((bfgs["prediction"][free] - target[free]) / scale).numpy()
        polished = minimize_boundary(**fixture, initial=restart)
        _, span, different = _compare_starts((reference, polished))
        same = reference["converged"] and polished["converged"] and not different
        pixel_delta = float((reference["prediction"][free] - polished["prediction"][free]).abs().max())
        rows.append(dict(channel=channel, reference=reference, bfgs=bfgs, polished=polished,
                         relative_span=span, same=same, pixel_delta=pixel_delta))
    return rows


@torch.no_grad()
def pooling_phase_report(device="cpu"):
    """Periodic interior response, using complete roots to exclude image edges.

    The 64x64 valid rectangle is aligned to each offset in a 96x96 periodic
    canvas. No finite-image partial roots enter this diagnostic. Each call
    still evaluates one actual n7_loss alignment; nothing averages inside it.
    """
    target = torch.full((1, 3, 96, 96), .1, device=device)
    pattern = torch.tensor([1., 1., -1., -1.], device=device).repeat(24)
    options = dict(camera_to_linear=torch.eye(3, device=device), sigma=0., weights=MAIN_WEIGHTS)
    fixed, averaged = [], []
    for phase in (0, 1):
        prediction = target + .01 * pattern.roll(phase)[None, None, None]
        values = []
        for offset in range(16):
            valid = torch.zeros_like(target, dtype=torch.bool)
            valid[..., 16:80, 16 + offset:80 + offset] = True
            values.append(float(n7_loss(prediction, target, valid=valid, pool_offset=(0, offset), **options)[0]))
        fixed.append(values[0])
        averaged.append(sum(values) / len(values))
    # The pattern is constant in y, so averaging all dy repeats these numbers.
    return dict(fixed=fixed, averaged=averaged, fixed_ratio=max(fixed) / min(fixed),
                averaged_ratio=max(averaged) / min(averaged))


@torch.no_grad()
def frequency_weights(side=512, device="cpu"):
    """Actual main/total responses at equal camera-error RMS, relative to DC.

    Fixed pooling origin and phase zero; the unit direction is (.8,.6), as in
    loss_edges.py. This measures orientation-specific response, not a radial
    cutoff or a phase-averaged training loss. sigma=0 and target=.1 give a
    constant scale .1; camera RMS .005 means normalised RMS .05.
    """
    target = torch.full((1, 3, side, side), .1, device=device, dtype=torch.float32)
    options = dict(camera_to_linear=torch.eye(3, device=device), sigma=0.)
    constant = _record(target + .005, target, options)
    yy, xx = torch.meshgrid(torch.arange(side, device=device).float() * .5,
                            torch.arange(side, device=device).float() * .5, indexing="ij")
    rows = []
    for frequency in (.03, .10, .20, .35, .50, .70, .90):
        wave = torch.sin(2 * torch.pi * frequency * (.8 * xx + .6 * yy))
        error = wave * (.005 / wave.square().mean().sqrt())
        prediction = target + error[None, None]
        record = _record(prediction, target, options)
        rows.append(dict(frequency=frequency, rms=float((prediction - target).square().mean().sqrt()),
                         main=record["parts"]["main"] / constant["parts"]["main"],
                         total=record["total"] / constant["total"]))
    return rows


@torch.enable_grad()
def check_saturated_highlight_chroma(device="cpu", *, dtype=torch.float64):
    """Verify V5-L2 one-sided highlight supervision:
    1) Single-G-saturated neutral sunlit wall with above-white headroom (pred_G > 1.0)
       produces identically zero fake magenta chroma/gradient penalty and zero spurious R/B grad.
    2) Single-R-clipped neon sign downward collapse (pred_R < 1.0, night/g03-04 failure mode)
       IS strictly penalised by chroma, chroma_gradient, luma_gradient, pixel_snr and display,
       with negative dL/dR pulling R back up toward sensor white.
    3) Saturated room flanking a 2-site dark security bar (night/lit-window failure mode)
       retains active luma_gradient supervision on the washed-out dark bar.
    """
    yy, xx = torch.meshgrid(torch.arange(32, device=device, dtype=dtype),
                            torch.arange(32, device=device, dtype=dtype), indexing="ij")
    wave = .6 * torch.sin(.45 * xx + .2 * yy) + .4 * torch.cos(.7 * yy - .3 * xx)
    linear_neutral = (1.15 + .06 * wave)[None, None].expand(1, 3, 32, 32)
    matrix = _camera_matrix().to(device=device, dtype=dtype)
    forward = torch.linalg.inv(matrix)
    unclipped_cam = torch.einsum("ij,bjhw->bihw", forward, linear_neutral)
    target = unclipped_cam.clamp(0., 1.).detach()
    assert bool((target[:, 1] == 1.).all() and (target[:, 0] < .75).all() and (target[:, 2] < .85).all())

    # (1) Single-G-clipped above-white headroom (pred_G > 1.0 matching true sunlit wall, R/B exact):
    #     one-sided safe_error must be identically 0 -> zero fake magenta loss & zero R/B grad!
    prediction = unclipped_cam.clone().requires_grad_()
    color_only = LossWeights(main=0., chroma=.5, display=0., pixel_snr=0., frame=0.,
                             chroma_gradient=.30, luma_gradient=.35, envelope=0.)
    masked_loss, masked_parts = n7_loss(
        prediction, target, camera_to_linear=matrix, alpha=1.05e-4, beta=2.74e-7,
        weights=color_only, white=1., dtype=dtype)
    grad_masked, = torch.autograd.grad(masked_loss, prediction)

    pred_unmasked = prediction.detach().clone().requires_grad_()
    unmasked_loss, unmasked_parts = n7_loss(
        pred_unmasked, target, camera_to_linear=matrix, alpha=1.05e-4, beta=2.74e-7,
        weights=color_only, white=None, dtype=dtype)

    pred_non_disp = prediction.detach().clone().requires_grad_()
    non_disp_weights = replace(LossWeights(), display=0.)
    non_disp_total, full_parts = n7_loss(
        pred_non_disp, target, camera_to_linear=matrix, alpha=1.05e-4, beta=2.74e-7,
        weights=non_disp_weights, white=1., dtype=dtype)
    grad_non_disp, = torch.autograd.grad(non_disp_total, pred_non_disp)
    rb_grad_max = float(torch.cat((grad_non_disp[:, :1], grad_non_disp[:, 2:]), 1).abs().max())

    # Display opponent scaling: partially-saturated site uses 0.35 opponent weight (< 1.0 unmasked).
    sat_t = torch.tensor([.4, 1., .5], device=device, dtype=dtype).view(1, 3, 1, 1)
    sat_p = torch.tensor([.41, 1., .49], device=device, dtype=dtype).view(1, 3, 1, 1)
    _, disp_masked = n7_loss(sat_p, sat_t, camera_to_linear=torch.eye(3, device=device, dtype=dtype),
                             sigma=.001, dark=[False], white=1., dtype=dtype)
    _, disp_unmasked = n7_loss(sat_p, sat_t, camera_to_linear=torch.eye(3, device=device, dtype=dtype),
                               sigma=.001, dark=[False], white=None, dtype=dtype)

    # (2) Single-R-clipped neon downward collapse (night/g03-04): R_true=2.5 (clipped at 1.0), G=0.45, B=0.25;
    #     collapsing pred_R below 1.0 (0.35 + spatial drop) MUST trigger positive chroma & gradient loss
    #     with negative dL/dR (pushing R back up toward white)!
    neon_target = torch.tensor([2.5, .45, .25], device=device, dtype=dtype).view(1, 3, 1, 1).expand(1, 3, 16, 16).clone()
    neon_pred = neon_target.clone()
    neon_pred[:, 0, 4:12, 4:12] = .35
    neon_pred.requires_grad_()
    neon_loss, neon_parts = n7_loss(
        neon_pred, neon_target, camera_to_linear=matrix, alpha=5.552e-4, beta=1.113e-6,
        weights=color_only, white=1., dtype=dtype)
    neon_grad, = torch.autograd.grad(neon_loss, neon_pred)
    neon_r_grad_mean = float(neon_grad[:, 0, 4:12, 4:12].mean())

    # (3) Saturated bright window (R=G=B=1.2) flanking a 2-site dark bar (0.04 washed to 0.30):
    #     luma_gradient MUST stay strictly active (not zeroed by unsat_color_mask)!
    bar_target = torch.full((1, 3, 16, 16), 1.2, device=device, dtype=dtype)
    bar_target[..., :, 7:9] = .04
    bar_pred = bar_target.clone()
    bar_pred[..., :, 7:9] = .30
    _, bar_parts = n7_loss(
        bar_pred, bar_target, camera_to_linear=matrix, alpha=5.552e-4, beta=1.113e-6,
        white=1., dtype=dtype)

    passed = (
        float(masked_loss.detach()) == 0.
        and float(masked_parts["chroma"]) == 0.
        and float(masked_parts["chroma_gradient"]) == 0.
        and float(masked_parts["luma_gradient"]) == 0.
        and float(grad_masked.abs().max()) == 0.
        and float(unmasked_loss.detach()) > .02
        and float(unmasked_parts["chroma_gradient"]) > .05
        and float(full_parts["main"]) > 0.
        and float(full_parts["pixel_snr"]) > 0.
        and float(disp_masked["display"]) < float(disp_unmasked["display"])
        and rb_grad_max == 0.
        and float(neon_parts["chroma"]) > .02
        and float(neon_parts["chroma_gradient"]) > .02
        and float(neon_parts["luma_gradient"]) > 0.
        and neon_r_grad_mean < 0.
        and float(bar_parts["luma_gradient"]) > 1e-4
    )
    return dict(
        passed=passed,
        masked_color_loss=float(masked_loss.detach()),
        unmasked_color_loss=float(unmasked_loss.detach()),
        masked_chroma_grad=float(masked_parts["chroma_gradient"]),
        unmasked_chroma_grad=float(unmasked_parts["chroma_gradient"]),
        color_only_grad_inf=float(grad_masked.abs().max()),
        full_rb_spurious_grad_inf=rb_grad_max,
        full_main=float(full_parts["main"]),
        full_pixel_snr=float(full_parts["pixel_snr"]),
        neon_collapse_chroma=float(neon_parts["chroma"]),
        neon_collapse_chroma_grad=float(neon_parts["chroma_gradient"]),
        neon_collapse_r_grad=neon_r_grad_mean,
        saturated_bar_luma_grad=float(bar_parts["luma_gradient"]),
    )


@torch.no_grad()
def check_step_overshoot_asymmetry(device="cpu", *, dtype=torch.float64):
    """Verify outward overshoot/undershoot on a step edge strictly exceeds equal-amplitude inward blur."""
    target = torch.full((1, 3, 32, 64), .10, device=device, dtype=dtype)
    edge = 24  # root-interior step inside [16..31]; also average across all 16 pool_offsets
    target[..., edge:] = .40
    delta = .024  # +/-8% of the 0.30 step height
    inward_blur = target.clone()
    inward_blur[..., edge - 1] += delta
    inward_blur[..., edge] -= delta
    outward_overshoot = target.clone()
    outward_overshoot[..., edge - 1] -= delta
    outward_overshoot[..., edge] += delta

    options = dict(camera_to_linear=_camera_matrix().to(device=device, dtype=dtype),
                   alpha=1.05e-4, beta=2.74e-7, display_exposure=1.9, dark=[False], dtype=dtype)
    blur_total, blur_parts = n7_loss(inward_blur, target, **options)
    over_total, over_parts = n7_loss(outward_overshoot, target, **options)
    b_val, o_val = float(blur_total), float(over_total)
    avg_blur = sum(float(n7_loss(inward_blur, target, pool_offset=(0, ox), **options)[0]) for ox in range(16)) / 16.
    avg_over = sum(float(n7_loss(outward_overshoot, target, pool_offset=(0, ox), **options)[0]) for ox in range(16)) / 16.
    passed = (
        float(blur_parts["envelope"]) == 0.
        and float(over_parts["envelope"]) > 0.
        and o_val > b_val
        and avg_over > avg_blur
    )
    return dict(
        passed=passed,
        inward_blur_total=b_val,
        overshoot_total=o_val,
        overshoot_to_blur_ratio=o_val / max(b_val, 1e-30),
        phase_avg_ratio=avg_over / max(avg_blur, 1e-30),
        inward_blur_envelope=float(blur_parts["envelope"]),
        overshoot_envelope=float(over_parts["envelope"]),
    )


def _print_parts(label, record):
    names = ("主", "色度", "显示", "逐点信噪比", "帧核对", "色差差分", "亮度差分", "包络")
    entries = [f"{name}={record['parts'][key]:.8f}({100 * record['shares'][key]:.2f}%)"
               for name, key in zip(names, COMPONENTS)]
    print(f"  {label}: 总损失={record['total']:.8f}; " + " ".join(entries))


def _print_boundary(label, result, compact=False):
    print(f"\n{label}")
    _print_parts("起始", result["baseline"])
    for name, label in (("main", "仅主项目标"), ("total", "总损失目标"), ("ratio_first", "反面：先除后池化")):
        minimum = result["minima"][name]
        flux = minimum["flux"]
        positive_channel = "无" if flux["positive_channel"] is None else "RGB"[flux["positive_channel"]]
        positive_role = "跟随" if flux["positive_is_follow"] else "误差"
        print(f"  {label}: 目标={minimum['objective_value']:.9f}（L-BFGS {minimum['fit_value']:.9f}）；迭代={minimum['iterations']}；"
              f"Newton 修正={minimum['newton_steps']}（阻尼 {minimum['ridge_steps']}）；梯度∞={minimum['gradient_inf']:.3g}；L2={minimum['gradient_l2']:.3g}")
        if name == "ratio_first":
            verdict = "对照有效" if result["control_valid"] else "对照无效"
            print(f"    {verdict}：{minimum['solver']} status={minimum['solver_status']}，{minimum['solver_message']}"
                  f"；梯度判定={'收敛' if minimum['converged'] else '未收敛'}")
        elif not minimum["converged"]:
            print(f"    未收敛：{minimum['solver']} status={minimum['solver_status']}，{minimum['solver_message']}")
        print(f"    亮侧误差=[{flux['free_min']:+.9f}, {flux['free_max']:+.9f}]；误差通道根比={flux['max_source_root_ratio']:.6f}；"
              f"跟随比={flux['max_follow_ratio']:.6f}；RGB 汇总比={flux['max_rgb_root_ratio']:.6f}（报告）；"
              f"正峰/固定幅度={100 * flux['positive_fraction']:.4f}%({positive_channel}{positive_role if positive_channel != '无' else ''})；"
              f"每色根块超额最大={flux['max_root_excess']:+.9g}；峰值/亮度={100 * flux['peak_fraction']:.4f}%")
        if not compact:
            print(f"    三色平均负/固定通量={flux['negative_flux']:.9f}/{flux['fixed_flux']:.9f}；"
                  f"单点峰值={flux['peak']:.9f}，纯主项上界={flux['point_bound']:.9f}")
        if name == "total" or (name == "main" and not compact):
            _print_parts(f"{label}最小点的实际完整损失", minimum["record"])
        if name == "total" and flux["follows"]:
            entries = [f"{'RGB'[row['channel']]}/{'RGB'[row['primary']]}={row['max_ratio']:.6f}"
                       f"(全图 {row['global_ratio']:.6f}，同址 {100 * row['colocated_fraction']:.2f}%)" for row in flux["follows"]]
            print("    相对压暗之比（逐根最大；同址指跟随负通量落在误差通道也压暗处）：" + " ".join(entries))
            print("    RGB 比最大根块=" + str(tuple(int(x) for x in flux["rgb_worst_root"]))
                  + "；负通量 R/G/B=" + "/".join(f"{x:.9f}" for x in flux["rgb_worst_negative"])
                  + "；固定正通量=" + "/".join(f"{x:.9f}" for x in flux["rgb_worst_fixed"]))
    proof = result["main_verification"]
    print(f"  主项独立复核：物理像素梯度∞={proof['gradient_inf']:.3g}，"
          f"{len(proof['finite_differences'])} 个双侧试探最小 Δ={min(proof['finite_differences']):+.3g}，"
          f"舍入容差={proof['rounding']:.3g}，{'通过' if proof['passed'] else '失败'}")
    print(f"  总损失多起点（seed={START_SEED}）：起点              目标         梯度∞      误差根比    跟随比      RGB 比      正峰%      判定")
    for minimum in result["total_starts"]:
        flux = minimum["flux"]
        verdict = "未收敛" if not minimum["converged"] else "通过" if all(_total_gates(minimum)) else "失败"
        print(f"    {minimum['start']:8} {minimum['objective_value']:16.10f} {minimum['gradient_inf']:11.3g}"
              f" {flux['max_source_root_ratio']:11.6f} {flux['max_follow_ratio']:11.6f} {flux['max_rgb_root_ratio']:11.6f}"
              f" {100 * flux['positive_fraction']:10.6f}  {verdict}")
        if not minimum["converged"]:
            print(f"      {minimum['solver']} status={minimum['solver_status']}，{minimum['solver_message']}")
    outcome = "目标或判据有分歧" if result["multiple_stationary_points"] else "目标和逐起点判据一致"
    if not all(row["converged"] for row in result["total_starts"]):
        outcome += "（含未收敛结果，驻点未确认）"
    print(f"    {outcome}，目标相对跨度={result['relative_span']:.3g}，最差起点={result['minima']['total']['start']}")
    if result["endpoint_delta"] is not None:
        delta = result["endpoint_delta"]
        verdict = "通过" if delta < FP64_ENDPOINT_TOLERANCE else "失败"
        print(f"    自由有效像素终点最大差={delta:.9g}，门槛<{FP64_ENDPOINT_TOLERANCE:g}：{verdict}")
    print(f"  暗侧距窗 4 原生像素：逐格点 1/s 权重比={result['local_weight_ratio']:.9f}；"
          f"完整损失孤立误差响应比={result['objective_weight_ratio']:.9f}")
    verdict = "未收敛" if not result["converged"] else "通过" if result["passed"] else "失败"
    print(f"  纯主项严格界={'通过' if result['minima']['main']['flux']['passed'] else '失败'}；"
          f"误差通道={'通过' if result['minima']['total']['flux']['source_passed'] else '失败'}；"
          f"跟随通道={'通过' if result['minima']['total']['flux']['follow_passed'] else '失败'}；"
          f"正峰={'通过' if result['minima']['total']['flux']['positive_passed'] else '失败'}；"
          f"{'本夹具判定' if result.get('assessed', True) else '范围外诊断（不参与判定）'}={verdict}", flush=True)


def _print_camera_matrix_report():
    bounds, scenes = camera_matrix_report()
    labels = {"white_balance": "白平衡 R/G/B", "off_diagonal_energy": "去白平衡后各行非对角能量占比",
              "neutral_gain": "中性 G 增益（含整体量级）"}
    print("\n协议矩阵位置（只报告）：评测用冻结矩阵，训练用 n7/scenes.py 四组增强相机。")
    print("  对逆矩阵按行求中性响应，取倒数并以 G 归一作白平衡。去除中性响应后比较各行能量。")
    print("  模拟边际包络取四组矩阵与灵敏度端点 R=.35/.62、G=1、B=.39/.68。")
    for key, (low, high) in bounds.items():
        intervals = " / ".join(f"[{lower:.6f},{upper:.6f}]" for lower, upper in zip(low, high))
        print(f"  {labels[key]}：模拟 {intervals}")
        for scene, row in scenes.items():
            values = " / ".join(f"{value:.6f}({'范围外' if outside else '范围内'})"
                                for value, outside in zip(row["values"][key], row["outside"][key]))
            print(f"    {scene:7} {values}")


def _print_bfgs_review(rows):
    print("\n独立评审 BFGS 复跑（CPU FP32，4×128，G=0.8，相位 1，seed=9000/9001，归一化像素扰动 σ=0.05）：")
    print("    通道 / 算法           目标             梯度∞      误差根比       跟随比      正峰%      status")
    for row in rows:
        for name, label in (("reference", "零点"), ("bfgs", "BFGS"), ("polished", "从 BFGS 终点复解")):
            minimum = row[name]
            flux = minimum["flux"]
            print(f"    {'RGB'[row['channel']]} {label:16} {minimum['objective_value']:.10f} {minimum['gradient_inf']:11.3g}"
                  f" {flux['max_source_root_ratio']:12.6f} {flux['max_follow_ratio']:12.6f}"
                  f" {100 * flux['positive_fraction']:10.6f}  {minimum['solver_status']}（{minimum['solver_message']}）")
        bfgs = row["bfgs"]
        rounding = float(np.spacing(np.float32(bfgs["objective_value"])))
        if row["same"] and not bfgs["converged"] and row["polished"]["objective_value"] < bfgs["objective_value"]:
            conclusion = "BFGS 数值停步，复解目标下降并与零起点通过相同门槛"
        elif row["same"]:
            conclusion = "复解与零起点的目标和门槛判定一致"
        else:
            conclusion = "复解未证实同一驻点"
        print(f"      {conclusion}，复解/零起点目标相对跨度={row['relative_span']:.3g}，"
              f"像素最大差={row['pixel_delta']:.3g}，BFGS 目标 FP32 ULP={rounding:.3g}，"
              f"评审归一化像素梯度 max={bfgs['unit_gradient_max']:.3g}")


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description="N7 损失的三项开训前合成检查")
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--quick", action="store_true", help="跳过 G=8 和大二维亮窗，彩色边界用 4×128 条带快速代表")
    parser.add_argument("--boundary-fp64", action="store_true", help="用 FP64 计算边界损失及导数")
    args = parser.parse_args()
    if args.boundary_fp64 and args.device == "mps":
        parser.error("--boundary-fp64 requires --device cpu or cuda")
    boundary_dtype = torch.float64 if args.boundary_fp64 else torch.float32
    boundary_precision = "FP64" if args.boundary_fp64 else "FP32"
    gradient_tolerance = FP64_GRADIENT_TOLERANCE if args.boundary_fp64 else GRADIENT_TOLERANCE
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    device = torch.device(args.device)
    move = lambda values: {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in values.items()}
    default_weights = ":".join(f"{value:g}" for value in vars(LossWeights()).values())
    print(f"N7 损失检查；模式={'quick' if args.quick else '完整'}；设备={device}；CPU 线程={torch.get_num_threads()}；"
          f"降噪/色斑 FP32，边界 {boundary_precision}；权重={default_weights}")
    if args.quick:
        print("quick 跳过 G=8 和所有 128×256 亮窗；保留 4×128 彩色/相位/掩膜条带，不替代完整空间检查。")
    print(f"主/色度：固定嵌套 1、2、4、8、16 倍池化，先池化再相除，级权重 {LEVEL_WEIGHTS}（除以和 {sum(LEVEL_WEIGHTS):g}）；色度为各向同性三色差 (R−G, B−G, R−B)。")
    print(f"逐点信噪比：严格逐点 k=1，相机与三色差各占 0.5，尺度为 2σ+{PIXEL_SNR_KNEE:g}|真值|，无空间池化与跨边界耦合。")
    print(f"色差/亮度差分：根块内正交 1/2 步长 + 对角 1 步长（权重 {DIAG_GRADIENT_WEIGHT:g}），用信噪比尺度归一并用韦伯尺度兼容权门控，零跨根泄漏。")
    print(f"显示：用真值处共同亮度压缩和有符号 sRGB 的雅可比映射线性残差；联合 RGB 和各向同性三色差（权重 1.5）的 Charbonnier；暗样本（中位 G≤{DARK_MEDIAN_THRESHOLD:g}）另加 +3 EV（{DARK_LIFT_EXPOSURE:g}×）。")
    print(f"包络：根块内 3×3 局部 [T_min−slack, T_max+slack]，slack={ENVELOPE_SPAN_SLACK:g}(T_max−T_min)+{ENVELOPE_SCALE_SLACK:g}s，消除局部极值削峰并保留过冲惩罚。")
    print("负值延拓：Y<0 用因子 1-Y；负 tone 用 12.92×0.0031308×asinh(tone/0.0031308)，零点值/斜率连续。")
    print("矩阵含白平衡/颜色转换；显示曝光独立，降噪/色斑夹具为 8.4；不含 Stage3 增益图、高光颜色处理或缩放。")
    print("normalizers 全为 1（尚未标定）；分项为原始均值，括号为加权占比；帧辅助未输入。")
    _print_camera_matrix_report()

    print("\n降噪：seed=7103；4 个 256×256 样本；平坦 G=0.002，纹理 G=0.003–0.006。")
    print("  α=5.552e-4，β=1.113e-6；3×3 tent / L2 范数保持边际方差，轴向相关理论 2/3。")
    print("  两档均为可配置代理；几何档的方差比来自评审平场探针，纹理区完整丢失已声明的解析细节，未按门槛调整。")
    denoising = {}
    for profile, label in (("coverage", "旧覆盖量代理"), ("geometry", "几何初值量级代理")):
        fixture = denoising_fixture(profile=profile)
        noise_only = denoising_fixture(profile=profile, detail_loss=0.)["prediction"]
        noise_rms = (noise_only - fixture["target"]).square().mean((0, 2, 3)).sqrt().tolist()
        detail_rms = (noise_only - fixture["prediction"]).square().mean((0, 2, 3)).sqrt().tolist()
        result = check_denoising(**move(fixture))
        denoising[profile] = result
        print(f"  {label}：噪声方差/单样本方差 R/G/B=" + "/".join(f"{x:.6f}" for x in NOISE_PROFILES[profile]))
        print(f"    平坦面积={100 * result['flat_fraction']:.4f}%；噪声 RMS=" + "/".join(f"{x:.8f}" for x in noise_rms)
              + "；丢失细节 RMS=" + "/".join(f"{x:.8f}" for x in detail_rms))
        _print_parts("替换前", result["before"])
        _print_parts("替换后", result["after"])
        print(f"    平坦损失份额={100 * result['drop']:.4f}%；份额/面积={result['share_per_area']:.6f}；≥1：{'通过' if result['passed'] else '失败'}")
        print(f"    旧 25% 门槛等价份额/面积≥{result['old_threshold_per_area']:.6f}：{'通过' if result['drop'] >= .25 else '失败'}（仅报告）")
        old = result["legacy"]
        print(f"    同输入路线 B：{old['before']:.8f} → {old['after']:.8f}；平坦份额={100 * old['drop']:.4f}%；份额/面积={old['share_per_area']:.6f}")

    fixture, metadata = chroma_fixture()
    chroma = check_chroma(**move(fixture))
    print("\n色斑：seed=7104；512×512 的 2× 格点；显示缩放=5656/8064。")
    print("  6–24 是 flat_noise.py 的高斯 σ 差频带；逆 sRGB → 逆共同色调映射 → 逆颜色矩阵/增益。")
    print("  白噪声对照为空间打乱同一批 RGB 残差，逐色分布与颜色间协方差保持不变。")
    print("  24MP 显示粗频带 R−G/B−G=" + "/".join(f"{x:.6f}" for x in metadata["coarse_code_std"]) + " 码值")
    print("  相机线性域粗/白逐色方差比=" + "/".join(f"{x:.6f}" for x in chroma["variance_ratio"][0]))
    _print_parts("粗频带", chroma["coarse"])
    _print_parts("白噪声", chroma["white"])
    print(f"  损失增量粗/白={chroma['ratio']:.6f}；门槛>1：{'通过' if chroma['passed'] else '失败'}")

    print("\n边界无放大检查：只检验补偿不被亮暗尺度比放大，不保证边界画质；训练后由合成亮窗选模门槛另测。")
    print("  亮点 RGB 逐点独立、无符号/幅度约束；直接优化生产损失。pool_offset=(0,0)，边界相位另变。")
    print("  无色差差分跨根耦合时，无固定误差根块解析取真值，其余根块从三个亮侧起点分别迭代。")
    print(f"  损失及自动微分为 {boundary_precision}；L-BFGS/CG 状态为 FP64；梯度范数对自由相机像素、原始均值损失计算。")
    print(f"  梯度∞≤{gradient_tolerance:g}；纯主项：每色正误差≤1e-6、每根块超额≤1e-5、单点≤固定总量。")
    print("  彩色真值 R:G:B=0.5:1:0.6，使用非单位矩阵；单通道固定 +0.02。")
    print("  完整损失逐根块：误差通道负/固定正通量≤1.05；跟随通道相对压暗/误差通道相对压暗≤1.0。")
    if args.boundary_fp64:
        print(f"  FP64 三起点的自由有效像素终点最大差须<{FP64_ENDPOINT_TOLERANCE:g}。")
    print("  相对压暗为 Σ((-e)+)/Σ|真值|，各通道只计有效亮点；RGB 汇总、跨亮度变化、同址比例只报告。")
    print("  正峰≤固定幅度 2%，另报通道；判定 G=0.8/1.6/3.36（白位），G=8 超出取值范围仅报告。")
    print("  零预算根块：负通量≤1e-5 时比值记 0，超过记 ∞ 并失败。跟随分母为零且分子非零也记 ∞ 并失败。")
    print("  反面对照单独报告：收敛且误差通道比值>10 才有效。")
    _print_bfgs_review(boundary_bfgs_review())
    boundaries = boundary_suite(device, quick=args.quick, verbose=True, dtype=boundary_dtype)
    if "two" in boundaries["neutral"]:
        two = boundaries["neutral"]["two"]
        print("\n整圈/整个亮侧共用幅度扫描（仅报告，不作通过条件）：")
        print("  压暗幅度(相机线性)      内沿一圈损失变化        整个亮侧损失变化")
        for ring, whole in zip(two["scans"]["ring"], two["scans"]["whole"]):
            print(f"  {ring['amplitude']:>12.5f}          {ring['delta']:>+.10f}          {whole['delta']:>+.10f}")
    phase = pooling_phase_report(device)
    print("\n池化相位：[+,+,−,−]，归一化幅度 0.1；96×96 周期画布内取 64×64 完整根块，排除图像外沿的部分块。")
    print("  平移 0/1 格固定 offset=0：" + "/".join(f"{x:.10f}" for x in phase["fixed"]) + f"；比={phase['fixed_ratio']:.6f}")
    print("  遍历 dx=0..15（图样在 y 恒定，遍历 dy 等价）：" + "/".join(f"{x:.10f}" for x in phase["averaged"]) + f"；比={phase['averaged_ratio']:.6f}")
    print("  训练由调用方每步随机 offset；验证固定 0。有限图像外沿仍可有部分根块差异。")
    print("\n频率权重：512×512，方向=(0.8,0.6)，相位=0；同 RMS=0.005，真值=0.1，σ=0，相对常数误差。")
    print("  周期/原生像素        主项相对权重        总损失相对权重")
    for row in frequency_weights(device=device):
        print(f"       {row['frequency']:.2f}              {row['main']:.6f}              {row['total']:.6f}")
    sat_highlight = check_saturated_highlight_chroma(device=device, dtype=torch.float64 if device.type != "mps" else torch.float32)
    print("\n单侧部分饱和高光与暗栅栏监督检查（32×32 单绿高光 headroom + 单红霓虹塌陷 + 饱和窗暗栅栏）：")
    print(f"  单绿超白零伪彩={sat_highlight['masked_color_loss']:.9g}（未掩码对照={sat_highlight['unmasked_color_loss']:.6f}）；"
          f"跨通道伪梯度∞={sat_highlight['full_rb_spurious_grad_inf']:.3g}；"
          f"单红塌陷色度/梯度={sat_highlight['neon_collapse_chroma']:.4f}/{sat_highlight['neon_collapse_chroma_grad']:.4f}"
          f"（dL/dR={sat_highlight['neon_collapse_r_grad']:+.4f}）；"
          f"饱和窗暗栅栏亮度梯度={sat_highlight['saturated_bar_luma_grad']:.6f}；"
          f"判定={'通过' if sat_highlight['passed'] else '失败'}")

    overshoot_asym = check_step_overshoot_asymmetry(device=device, dtype=torch.float64 if device.type != "mps" else torch.float32)
    print("\n阶跃边向内模糊 vs 向外过冲非对称检查（0.10→0.40 阶跃，等幅 ±0.024）：")
    print(f"  向内模糊总损失={overshoot_asym['inward_blur_total']:.8f}（包络={overshoot_asym['inward_blur_envelope']:.8f}）；"
          f"向外过冲总损失={overshoot_asym['overshoot_total']:.8f}（包络={overshoot_asym['overshoot_envelope']:.8f}）；"
          f"比值={overshoot_asym['overshoot_to_blur_ratio']:.4f}×；判定={'通过' if overshoot_asym['passed'] else '失败'}")

    denoising_passed = all(row["passed"] for row in denoising.values())
    passed = (denoising_passed and chroma["passed"] and boundaries["passed"]
              and sat_highlight["passed"] and overshoot_asym["passed"])
    print(f"\n五条：降噪={'通过' if denoising_passed else '失败'}；色斑={'通过' if chroma['passed'] else '失败'}；"
          f"边界无放大={'通过' if boundaries['passed'] else '失败'}；"
          f"饱和高光零伪彩={'通过' if sat_highlight['passed'] else '失败'}；"
          f"阶跃防过冲={'通过' if overshoot_asym['passed'] else '失败'}")
    print(f"\n结果：{'全部通过' if passed else '未全部通过'}；退出码={0 if passed else 1}")
    print(f"整套测量耗时={perf_counter() - started:.3f} 秒（含夹具、优化和报告，不含解释器导入）")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
