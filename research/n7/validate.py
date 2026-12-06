"""Strict fixed validation data, gates, and checkpoint selection for N7."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from contextlib import ExitStack, contextmanager
import copy
import hashlib
import json
import math
from numbers import Integral
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .evidence import KEYS, validate as validate_evidence
from .losses import LossNormalizers, LossWeights, common_display, frame_check_loss, n7_loss, normalization_scale
from .pipeline import N7Pipeline
from .registered import RegisteredError, _tensor_bytes, check_pair, load_generated_sources, pairs, sha256, verify_sources
from .scenes import sample_seeds
from .simulate import REGISTRATION_STAGE, N7Simulator, SimulatorConfig, model_registration, motion_at, roi_origin, stage_seed
from .unfold import bilinear, fill, flow_at, gather, unfold


class ValidationError(RuntimeError):
    """Raised when validation data or a checkpoint result cannot be trusted."""


DEFAULT_VALIDATION_CONFIG = {
    "mode": "formal",
    "seed": 7105,
    "size": "S",
    "native_size": 256,
    "natural_groups": ("natural_linear_day", "natural_linear_night",
                       "natural_srgb_day", "natural_srgb_night"),
    "natural_quota": {"natural_linear_day": 10, "natural_linear_night": 10,
                      "natural_srgb_day": 6, "natural_srgb_night": 6},
    "flat_levels": (0.002, 0.006, 0.02),
    "flat_per_level": 3,
    "flat_day_levels": (0.05, 0.20, 0.45),
    "flat_day_per_level": 3,
    "flat_pressure_level": 0.10,
    "flat_pressure_samples": 3,
    "deep_dark_levels": (0.0005, 0.001, 0.002, 0.004),
    "deep_dark_per_level": 2,
    "independent_chroma_samples": 8,
    "occlusion_samples": 8,
    "highlight_samples": 8,
    "boundary_samples": 8,
    "tilted_blinds_lca_samples": 6,
    "day_step_overshoot_samples": 6,
    "registered_valid": None,
    "registered_valid_generated": None,
    "registered_pairs": 16,
    "registered_native_sizes": None,
    "boundary_limit": 0.01,
    "boundary_absolute_limits": {"boundary_outer": -.05},
    "boundary_overshoot_limit": .05,
    "boundary_dark_limit": .02,
    "edge_grad_norm_ratio_limit": 1.06,
    "day_step_overshoot_limit": 0.035,
    "day_step_min_sigma": 4.0,
    "fft_prominence_limit": 6.0,
    "fft_carrier_limit": 0.35,
    "deep_dark_chroma_bias_limit": 0.03,
    "registration_ratio": 1.10,
    "registration_epsilon": 1e-6,
    "natural_single_scale_ratio": 1.,
    "batch_size": 2,
    "loss_weights": {},
    "loss_calibration": None,
    "margin": 0,
    "recipe": "default",
    "context": 16,
    "render_margin": 16,
    "registration_provider": "model",
    "offset_correction": True,
    "native_512": {
        "natural_linear_day": (0,),
        "natural_linear_night": (0,),
        "natural_srgb_day": (0,),
        "natural_srgb_night": (0,),
        "flat_noise": (0, 1),
        "flat_noise_day": (0, 1),
        "boundary": (0, 1),
    },
}

_NATURAL_GROUPS = (
    "natural_linear_day", "natural_linear_night",
    "natural_srgb_day", "natural_srgb_night",
)
_BANDS = ("fine", "mid", "coarse")
_COMPONENTS = ("luma", "red_minus_green", "blue_minus_green")
_CALIBRATION_ROOT = Path(__file__).with_name("calibration")
_CALIBRATION_FILES = ("camera.json", "noise.json", "motion.json", "registration.json", "loss.json")
VALIDATION_ADDRESS_BIT = 1 << 62


def _device(device):
    return device if isinstance(device, torch.device) else torch.device(device)


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return value


def weights_sha256(state: Mapping[str, torch.Tensor]) -> str:
    """Hash sorted state keys with framed dtype/shape descriptors and raw CPU bytes."""
    digest = hashlib.sha256()
    for key in sorted(state):
        value = state[key]
        header = json.dumps([key, str(value.dtype), list(value.shape)], separators=(",", ":")).encode()
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        digest.update(_tensor_bytes(value))
    return digest.hexdigest()


def is_validation_address(value) -> bool:
    """Return whether the integer or decimal sample ID uses the validation domain."""
    if isinstance(value, str) and value.isdecimal():
        value = int(value)
    return isinstance(value, Integral) and VALIDATION_ADDRESS_BIT <= value < 2**63


def _sample_id(category, index):
    """Reserve bit 62 for validation; training must use the lower half."""
    payload = f"n7-validation/v1/{category}/{int(index)}".encode()
    low_bits = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (VALIDATION_ADDRESS_BIT - 1)
    return str(VALIDATION_ADDRESS_BIT | low_bits)


def _require_finite(value, name, sample_id, gate=None):
    if not isinstance(value, torch.Tensor) or not bool(torch.isfinite(value).all()):
        suffix = f" gate={gate}" if gate else ""
        raise ValidationError(f"nonfinite validation quantity sample={sample_id} field={name}{suffix}")


def _mask(value, target, name, sample_id, gate=None):
    if value is None:
        raise ValidationError(f"missing validation mask sample={sample_id} field={name} gate={gate}")
    raw_value = torch.as_tensor(value, device=target.device)
    if raw_value.dtype != torch.bool:
        if not bool(((raw_value == 0) | (raw_value == 1)).all()):
            raise ValidationError(f"nonbinary validation mask sample={sample_id} field={name} gate={gate}")
    value = raw_value.bool()
    try:
        if value.ndim == target.ndim - 1:
            value = value.unsqueeze(1)
        value = value.expand_as(target)
    except RuntimeError as error:
        raise ValidationError(f"mask shape mismatch sample={sample_id} field={name} gate={gate}") from error
    return value, value.sum()


def _field(value, target, name, sample_id):
    if value is None:
        raise ValidationError(f"missing validation field sample={sample_id} field={name}")
    value = torch.as_tensor(value, device=target.device, dtype=torch.float32)
    if value.ndim == 1:
        value = value[None, :, None, None]
    elif value.ndim == 2:
        value = value[:, :, None, None]
    try:
        value = value.expand_as(target)
    except RuntimeError as error:
        raise ValidationError(f"field shape mismatch sample={sample_id} field={name}") from error
    return value


def _noise_scale(sample, target):
    alpha = _field(sample.get("sigma_alpha"), target, "sigma_alpha", sample["sample_id"])
    beta = _field(sample.get("sigma_beta"), target, "sigma_beta", sample["sample_id"])
    return (target.abs() + 2 * (alpha * target.clamp_min(0) + beta).sqrt()).clamp_min(1e-8)


def _normalised_mse(prediction, sample, mask, gate):
    target = sample["target"]
    mask, count = _mask(mask, target, gate, sample["sample_id"], gate)
    squared = ((prediction - target) / _noise_scale(sample, target)).square()
    return torch.where(mask, squared, 0.).sum() / count, count


def _camera_chroma(prediction, sample, mask, gate, *, sensor_space=False):
    """Normalize opponent errors by |clean display luminance| + 2 propagated sigma.

    Sensor-space opponents use just R/G or B/G at mutually observed sites.
    Clean luminance is independent of the prediction and its missing colours.
    """
    target = sample["target"]
    matrix = torch.as_tensor(sample["camera_to_linear"], device=target.device, dtype=torch.float32)
    if matrix.shape != (1, 3, 3):
        raise ValidationError(f"camera matrix shape mismatch sample={sample['sample_id']} gate={gate}")
    truth = torch.einsum("bij,bjhw->bihw", matrix, target)
    predicted = prediction if sensor_space else torch.einsum("bij,bjhw->bihw", matrix, prediction)
    opponent_target = target if sensor_space else truth
    error = torch.stack((predicted[:, 0] - predicted[:, 1],
                         predicted[:, 2] - predicted[:, 1]), 1)
    clean = opponent_target[:, (0, 2)] - opponent_target[:, 1:2]
    alpha = _field(sample["sigma_alpha"], target, "sigma_alpha", sample["sample_id"])
    beta = _field(sample["sigma_beta"], target, "sigma_beta", sample["sample_id"])
    noise = alpha * target.clamp_min(0) + beta
    differences = matrix[:, (0, 2)] - matrix[:, 1:2]
    variance = (noise[:, (0, 2)] + noise[:, 1:2] if sensor_space
                else torch.einsum("bic,bchw->bihw", differences.square(), noise))
    luma = (truth * truth.new_tensor((.2126, .7152, .0722))[None, :, None, None]).sum(1, keepdim=True)
    scale = (luma.abs() + 2 * variance.sqrt()).clamp_min(1e-8)
    if mask.shape[1] == 3:
        mask = mask.all(1, keepdim=True)
    pair_mask, count = _mask(mask, error, gate, sample["sample_id"], gate)
    value = torch.where(pair_mask, ((error - clean) / scale).square(), 0.).sum() / count
    return value, count


def _projection_gain(prediction, sample, mask, gate):
    target = sample["target"]
    valid, _ = _mask(mask, target, gate, sample["sample_id"], gate)
    matrix = torch.as_tensor(sample["camera_to_linear"], device=target.device, dtype=torch.float32)
    predicted = torch.einsum("bij,bjhw->bihw", matrix, prediction)
    truth = torch.einsum("bij,bjhw->bihw", matrix, target)
    pred = torch.stack((predicted[:, 0] - predicted[:, 1], predicted[:, 2] - predicted[:, 1]), 1)
    clean = torch.stack((truth[:, 0] - truth[:, 1], truth[:, 2] - truth[:, 1]), 1)
    pair_mask = valid.amin(1, keepdim=True).expand_as(clean)
    count = pair_mask.sum((2, 3), keepdim=True)
    pred = pred - torch.where(pair_mask, pred, 0.).sum((2, 3), keepdim=True) / count
    clean = clean - torch.where(pair_mask, clean, 0.).sum((2, 3), keepdim=True) / count
    denominator = torch.where(pair_mask, clean.square(), 0.).sum()
    gain = torch.where(pair_mask, pred * clean, 0.).sum() / denominator
    return gain, pair_mask.sum(), (gain > 1.1).float()


def _gaussian_kernel(sigma, device, dtype):
    """OpenCV's automatic float-image support and normalized discrete weights."""
    if sigma == 0:
        return None
    axis = np.arange(-(round(8 * sigma + 1) // 2), round(8 * sigma + 1) // 2 + 1)
    kernel = np.exp(-axis**2 / (2 * sigma**2))
    return torch.as_tensor(kernel / kernel.sum(), device=device, dtype=dtype)


def _low_pass(value, sigma):
    kernel = _gaussian_kernel(sigma, value.device, value.dtype)
    if kernel is None:
        return value
    channels = value.shape[1]
    vertical = kernel.view(1, 1, -1, 1).expand(channels, 1, -1, 1)
    horizontal = kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
    return F.conv2d(F.conv2d(value, vertical, groups=channels), horizontal, groups=channels)


def _high_pass_5x5(value):
    """Zero-DC high-pass using exact separable [1, 4, 6, 4, 1]/16 Gaussian (radius 2)."""
    kernel = value.new_tensor((1., 4., 6., 4., 1.)) / 16.
    channels = value.shape[1]
    vertical = kernel.view(1, 1, 5, 1).expand(channels, 1, 5, 1)
    horizontal = kernel.view(1, 1, 1, 5).expand(channels, 1, 1, 5)
    smooth = F.conv2d(F.conv2d(value, vertical, groups=channels), horizontal, groups=channels)
    return value[..., 2:-2, 2:-2] - smooth


def _sobel_gradients(luma):
    """Separable 3x3 Sobel gradients on [B, 1, H, W] luminance (radius 1)."""
    smooth = luma.new_tensor((1., 2., 1.)) / 4.
    diff = luma.new_tensor((-1., 0., 1.)) / 2.
    gx = F.conv2d(F.conv2d(luma, smooth.view(1, 1, 3, 1)), diff.view(1, 1, 1, 3))
    gy = F.conv2d(F.conv2d(luma, diff.view(1, 1, 3, 1)), smooth.view(1, 1, 1, 3))
    return gx, gy


def _pearson_corr(x, y, mask, count):
    """Masked FP32 Pearson correlation, returning (corr, std_x, std_y) without NaN."""
    denom_count = count.clamp_min(1)
    mx = torch.where(mask, x, 0.).sum() / denom_count
    my = torch.where(mask, y, 0.).sum() / denom_count
    dx = torch.where(mask, x - mx, 0.)
    dy = torch.where(mask, y - my, 0.)
    vx = (dx * dx).sum() / denom_count
    vy = (dy * dy).sum() / denom_count
    cov = (dx * dy).sum() / denom_count
    sx, sy = vx.clamp_min(0.).sqrt(), vy.clamp_min(0.).sqrt()
    denom = sx * sy
    corr = torch.where(denom > 1e-12, cov / denom.clamp_min(1e-12), 0.).clamp(-1., 1.)
    return corr, sx, sy


def _natural_hf_metrics(prediction, sample, margin):
    """High-pass chroma error, high-pass RGB correlation, and sharp-edge gradient energy.

    Deterministic, FP32, zero-NaN on flat/dark crops, and free of boolean-index nonzero.
    """
    crop = (..., slice(margin, -margin or None), slice(margin, -margin or None))
    target = sample["target"][crop]
    pred = prediction[crop]
    valid = sample["target_valid"][crop]
    color_mask = valid.all(1, keepdim=True)
    if min(target.shape[-2:]) < 5:
        raise ValidationError(f"empty natural HF support sample={sample['sample_id']} gate={sample['category']}")
    matrix = torch.as_tensor(sample["camera_to_linear"], device=target.device, dtype=torch.float32)
    if matrix.shape != (1, 3, 3):
        raise ValidationError(f"camera matrix shape mismatch sample={sample['sample_id']} gate={sample['category']}")
    truth = torch.einsum("bij,bjhw->bihw", matrix, target)
    predicted = torch.einsum("bij,bjhw->bihw", matrix, pred)
    luma_weights = truth.new_tensor((.2126, .7152, .0722))
    luma_t = (truth * luma_weights[None, :, None, None]).sum(1, keepdim=True)
    luma_p = (predicted * luma_weights[None, :, None, None]).sum(1, keepdim=True)

    alpha = _field(sample["sigma_alpha"], sample["target"], "sigma_alpha", sample["sample_id"])[crop]
    beta = _field(sample["sigma_beta"], sample["target"], "sigma_beta", sample["sample_id"])[crop]
    noise = alpha * target.clamp_min(0) + beta
    differences = torch.stack((matrix[:, 0] - matrix[:, 1],
                               matrix[:, 2] - matrix[:, 1],
                               matrix[:, 0] - matrix[:, 2]), 1)
    chroma_var = torch.einsum("bic,bchw->bihw", differences.square(), noise)
    chroma_scale = (luma_t.abs() + 2 * chroma_var.clamp_min(0).sqrt()).clamp_min(1e-8)
    luma_matrix = torch.einsum("i,bij->bj", luma_weights, matrix)
    luma_var = (luma_matrix.square()[:, :, None, None] * noise).sum(1, keepdim=True)
    luma_scale = (luma_t.abs() + 2 * luma_var.clamp_min(0).sqrt()).clamp_min(1e-8)

    invalid = (~color_mask).float()
    hp_mask = F.max_pool2d(F.max_pool2d(invalid, (5, 1), 1), (1, 5), 1) == 0
    hp_count = hp_mask.sum()

    error_rgb = predicted - truth
    chroma_err = torch.stack((error_rgb[:, 0] - error_rgb[:, 1],
                              error_rgb[:, 2] - error_rgb[:, 1],
                              error_rgb[:, 0] - error_rgb[:, 2]), 1)
    hp_chroma_err = _high_pass_5x5(chroma_err)
    hp_chroma_scale = chroma_scale[..., 2:-2, 2:-2]
    pair_mask = hp_mask.expand_as(hp_chroma_err)
    hf_chroma_error = (torch.where(pair_mask, (hp_chroma_err / hp_chroma_scale).square(), 0.).sum()
                       / (3 * hp_count.clamp_min(1))).sqrt()

    hp_scale = luma_scale[..., 2:-2, 2:-2]
    hp_truth = _high_pass_5x5(truth) / hp_scale
    hp_pred = _high_pass_5x5(predicted) / hp_scale
    corr_rg_t, sx_r_t, sx_g_t = _pearson_corr(hp_truth[:, 0:1], hp_truth[:, 1:2], hp_mask, hp_count)
    corr_bg_t, sx_b_t, _ = _pearson_corr(hp_truth[:, 2:3], hp_truth[:, 1:2], hp_mask, hp_count)
    corr_rb_t, _, _ = _pearson_corr(hp_truth[:, 0:1], hp_truth[:, 2:3], hp_mask, hp_count)
    corr_rg_p, _, _ = _pearson_corr(hp_pred[:, 0:1], hp_pred[:, 1:2], hp_mask, hp_count)
    corr_bg_p, _, _ = _pearson_corr(hp_pred[:, 2:3], hp_pred[:, 1:2], hp_mask, hp_count)
    corr_rb_p, _, _ = _pearson_corr(hp_pred[:, 0:1], hp_pred[:, 2:3], hp_mask, hp_count)
    rg_active = (hp_count > 0) & (sx_r_t >= 1e-3) & (sx_g_t >= 1e-3) & (corr_rg_t >= .5)
    bg_active = (hp_count > 0) & (sx_b_t >= 1e-3) & (sx_g_t >= 1e-3) & (corr_bg_t >= .5)
    rb_active = (hp_count > 0) & (sx_r_t >= 1e-3) & (sx_b_t >= 1e-3) & (corr_rb_t >= .5)
    active_pairs = rg_active.float() + bg_active.float() + rb_active.float()
    hf_rgb_corr_correlated = active_pairs > 0
    hf_rgb_corr = torch.where(
        hf_rgb_corr_correlated,
        (torch.where(rg_active, corr_rg_p, 0.) + torch.where(bg_active, corr_bg_p, 0.)
         + torch.where(rb_active, corr_rb_p, 0.)) / active_pairs.clamp_min(1.),
        (corr_rg_p + corr_bg_p + corr_rb_p) / 3.,
    )

    grad_mask = F.max_pool2d(F.max_pool2d(invalid, (3, 1), 1), (1, 3), 1) == 0
    grad_count = grad_mask.sum()
    grad_scale = luma_scale[..., 1:-1, 1:-1]
    gx_t, gy_t = _sobel_gradients(luma_t)
    gx_p, gy_p = _sobel_gradients(luma_p)
    wg_tx, wg_ty = gx_t / grad_scale, gy_t / grad_scale
    wg_px, wg_py = gx_p / grad_scale, gy_p / grad_scale
    energy_t = wg_tx.square() + wg_ty.square()
    mag_t = energy_t.clamp_min(0.).sqrt()
    sorted_mags = torch.where(grad_mask, mag_t, float("inf")).flatten().sort().values
    q90_index = ((grad_count - 1).clamp_min(0).float() * .90).long()
    q90 = torch.where(grad_count > 0, sorted_mags.gather(0, q90_index.reshape(1))[0], 0.)
    edge_mask = grad_mask & (mag_t >= q90.clamp_min(.01))
    edge_sites = edge_mask.sum()
    edge_denom = torch.where(edge_mask, energy_t, 0.).sum()
    edge_applicable = (grad_count > 0) & (edge_sites > 0) & (edge_denom > 1e-12)
    edge_proj = torch.where(edge_mask, wg_px * wg_tx + wg_py * wg_ty, 0.).sum()
    edge_sharpness = torch.where(edge_applicable, edge_proj / edge_denom.clamp_min(1e-12), 0.)
    energy_p = wg_px.square() + wg_py.square()
    edge_pred_energy = torch.where(edge_mask, energy_p, 0.).sum()
    edge_grad_norm_ratio = torch.where(
        edge_applicable,
        (edge_pred_energy / edge_denom.clamp_min(1e-12)).clamp_min(0.).sqrt(),
        0.,
    )

    return dict(
        hf_chroma_error=hf_chroma_error,
        hf_rgb_corr=hf_rgb_corr,
        hf_rgb_corr_correlated=hf_rgb_corr_correlated,
        hf_count=hp_count,
        edge_sharpness=edge_sharpness,
        edge_grad_norm_ratio=edge_grad_norm_ratio,
        edge_sharpness_applicable=edge_applicable,
        edge_sites=edge_sites,
        edge_grad_count=grad_count,
    )


_TILTED_BLINDS_SPECS = (
    (3.5, 3.0),
    (-5.5, 4.0),
    (7.2, 5.8),
    (86.5, 3.5),
    (-83.0, 5.0),
    (4.5, 2.5),
)


def _tilted_blinds_source(side, index):
    """Deterministic linear neutral high-contrast tilted grating for LCA/jaggy gating."""
    angle_deg, native_pitch = _TILTED_BLINDS_SPECS[index % len(_TILTED_BLINDS_SPECS)]
    theta = math.radians(angle_deg)
    axis = torch.arange(side, dtype=torch.float32)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    coord = (-math.sin(theta) * xx + math.cos(theta) * yy) / (2.0 * native_pitch)
    level = .26 + .16 * torch.tanh(2.5 * torch.sin(2.0 * math.pi * coord))
    rgb = level[None].expand(3, -1, -1).contiguous()
    return dict(
        rgb=rgb,
        source_linear=True,
        source_id=f"tilted_blinds_lca:{index}",
        source_family="procedural",
        source_hash="tilted_blinds_lca",
        blinds_angle_deg=float(angle_deg),
        blinds_pitch_native=float(native_pitch),
    )


def _tilted_blinds_metrics(prediction, sample, margin):
    """Deterministic FP32 zero-NaN metrics for tilted blinds LCA, LoCA, sharpness & jaggies."""
    crop = (..., slice(margin, -margin or None), slice(margin, -margin or None))
    target = sample["target"][crop]
    pred = prediction[crop]
    valid = sample["target_valid"][crop]
    color_mask = valid.all(1, keepdim=True)
    if min(target.shape[-2:]) < 5:
        raise ValidationError(f"empty tilted blinds support sample={sample['sample_id']} gate={sample['category']}")
    matrix = torch.as_tensor(sample["camera_to_linear"], device=target.device, dtype=torch.float32)
    if matrix.shape != (1, 3, 3):
        raise ValidationError(f"camera matrix shape mismatch sample={sample['sample_id']} gate={sample['category']}")
    truth = torch.einsum("bij,bjhw->bihw", matrix, target)
    predicted = torch.einsum("bij,bjhw->bihw", matrix, pred)
    luma_weights = truth.new_tensor((.2126, .7152, .0722))
    luma_t = (truth * luma_weights[None, :, None, None]).sum(1, keepdim=True)
    luma_p = (predicted * luma_weights[None, :, None, None]).sum(1, keepdim=True)

    alpha = _field(sample["sigma_alpha"], sample["target"], "sigma_alpha", sample["sample_id"])[crop]
    beta = _field(sample["sigma_beta"], sample["target"], "sigma_beta", sample["sample_id"])[crop]
    noise = alpha * target.clamp_min(0) + beta
    differences = torch.stack((matrix[:, 0] - matrix[:, 1],
                               matrix[:, 2] - matrix[:, 1],
                               matrix[:, 0] - matrix[:, 2]), 1)
    chroma_var = torch.einsum("bic,bchw->bihw", differences.square(), noise)
    chroma_scale = (luma_t.abs() + 2 * chroma_var.clamp_min(0).sqrt()).clamp_min(1e-8)
    luma_matrix = torch.einsum("i,bij->bj", luma_weights, matrix)
    luma_var = (luma_matrix.square()[:, :, None, None] * noise).sum(1, keepdim=True)
    luma_scale = (luma_t.abs() + 2 * luma_var.clamp_min(0).sqrt()).clamp_min(1e-8)

    invalid = (~color_mask).float()
    hp_mask = F.max_pool2d(F.max_pool2d(invalid, (5, 1), 1), (1, 5), 1) == 0
    hp_count = hp_mask.sum()
    error_rgb = predicted - truth
    chroma_err = torch.stack((error_rgb[:, 0] - error_rgb[:, 1],
                              error_rgb[:, 2] - error_rgb[:, 1],
                              error_rgb[:, 0] - error_rgb[:, 2]), 1)
    hp_chroma_err = _high_pass_5x5(chroma_err)
    hp_chroma_scale = chroma_scale[..., 2:-2, 2:-2]
    pair_mask = hp_mask.expand_as(hp_chroma_err)
    blinds_chroma_error = (torch.where(pair_mask, (hp_chroma_err / hp_chroma_scale).square(), 0.).sum()
                           / (3 * hp_count.clamp_min(1))).sqrt()

    hp_scale = luma_scale[..., 2:-2, 2:-2]
    hp_truth = _high_pass_5x5(truth) / hp_scale
    hp_pred = _high_pass_5x5(predicted) / hp_scale
    denom_hp = hp_count.clamp_min(1)
    rms_g_t = (torch.where(hp_mask, hp_truth[:, 1:2].square(), 0.).sum() / denom_hp).clamp_min(0.).sqrt()
    rms_b_t = (torch.where(hp_mask, hp_truth[:, 2:3].square(), 0.).sum() / denom_hp).clamp_min(0.).sqrt()
    rms_g_p = (torch.where(hp_mask, hp_pred[:, 1:2].square(), 0.).sum() / denom_hp).clamp_min(0.).sqrt()
    rms_b_p = (torch.where(hp_mask, hp_pred[:, 2:3].square(), 0.).sum() / denom_hp).clamp_min(0.).sqrt()
    bg_applicable = (hp_count > 0) & (rms_g_t > 1e-3) & (rms_g_p > 1e-6)
    target_bg = rms_b_t / rms_g_t.clamp_min(1e-6)
    pred_bg = rms_b_p / rms_g_p.clamp_min(1e-6)
    blinds_bg_ratio_error = torch.where(bg_applicable, (pred_bg - target_bg).abs(), 0.)

    grad_mask = F.max_pool2d(F.max_pool2d(invalid, (3, 1), 1), (1, 3), 1) == 0
    grad_count = grad_mask.sum()
    grad_scale = luma_scale[..., 1:-1, 1:-1]
    gx_t, gy_t = _sobel_gradients(luma_t)
    gx_p, gy_p = _sobel_gradients(luma_p)
    theta = math.radians(float(sample.get("blinds_angle_deg", 0.0)))
    tx, ty = math.cos(theta), math.sin(theta)
    nx, ny = -math.sin(theta), math.cos(theta)
    # 1-pixel forward differences catch both 2px (Nyquist) and 4px staircase jaggies
    # that centered Sobel (-1, 0, 1) aliases to zero at f=0.5.
    luma_err = luma_p - luma_t
    fdx = luma_err[..., :-1, 1:] - luma_err[..., :-1, :-1]
    fdy = luma_err[..., 1:, :-1] - luma_err[..., :-1, :-1]
    fwd_mask = color_mask[..., :-1, :-1] & color_mask[..., :-1, 1:] & color_mask[..., 1:, :-1]
    fwd_count = fwd_mask.sum()
    fwd_scale = luma_scale[..., :-1, :-1]
    tang_err = (fdx * tx + fdy * ty) / fwd_scale
    blinds_jaggy_error = (torch.where(fwd_mask, tang_err.square(), 0.).sum()
                          / fwd_count.clamp_min(1)).clamp_min(0.).sqrt()
    gn_t = (gx_t * nx + gy_t * ny) / grad_scale
    gn_p = (gx_p * nx + gy_p * ny) / grad_scale
    gn_denom = torch.where(grad_mask, gn_t.square(), 0.).sum()
    sharp_applicable = (grad_count > 0) & (gn_denom > 1e-12)
    blinds_sharpness = torch.where(
        sharp_applicable,
        torch.where(grad_mask, gn_p * gn_t, 0.).sum() / gn_denom.clamp_min(1e-12),
        0.,
    )
    wg_tx, wg_ty = gx_t / grad_scale, gy_t / grad_scale
    wg_px, wg_py = gx_p / grad_scale, gy_p / grad_scale
    grad_t_energy = torch.where(grad_mask, wg_tx.square() + wg_ty.square(), 0.).sum()
    grad_p_energy = torch.where(grad_mask, wg_px.square() + wg_py.square(), 0.).sum()
    blinds_grad_norm_ratio = torch.where(
        sharp_applicable & (grad_t_energy > 1e-12),
        (grad_p_energy / grad_t_energy.clamp_min(1e-12)).clamp_min(0.).sqrt(),
        0.,
    )
    pred_disp = common_display(predicted, 1.)
    truth_disp = common_display(truth, 1.)
    res_disp = pred_disp - truth_disp
    y_disp = (res_disp * luma_weights[None, :, None, None]).sum(1)
    fft_planes = torch.stack((y_disp, res_disp[:, 0] - res_disp[:, 1],
                              res_disp[:, 2] - res_disp[:, 1],
                              res_disp[:, 0] - res_disp[:, 2]), 1) * 255.
    fft_stats = _fft_narrowband_metrics(fft_planes, color_mask, sample["sample_id"], sample["category"])
    return dict(
        blinds_chroma_error=blinds_chroma_error,
        blinds_bg_ratio_error=blinds_bg_ratio_error,
        blinds_bg_applicable=bg_applicable,
        blinds_hp_count=hp_count,
        blinds_jaggy_error=blinds_jaggy_error,
        blinds_jaggy_count=fwd_count,
        blinds_sharpness=blinds_sharpness,
        blinds_grad_norm_ratio=blinds_grad_norm_ratio,
        blinds_sharpness_applicable=sharp_applicable,
        blinds_grad_count=grad_count,
        **fft_stats,
    )


_FFT_TARGET_FREQS = (
    (0.25, 0.0),
    (0.0, 0.25),
    (0.25, 0.25),
    (0.25, -0.25),
    (0.50, 0.0),
    (0.0, 0.50),
    (0.50, 0.50),
    (0.50, 0.25),
    (0.25, 0.50),
)
_FFT_PROMINENCE_AMP_FLOOR_U8 = 0.20


def _fft_narrowband_metrics(planes, color_mask, sample_id, gate):
    """2D FFT narrowband peak prominence (11x11 excl. center) and coherent carrier at f_2x = 0.25 / 0.50."""
    mask_2d = color_mask[0, 0].bool()
    rows = mask_2d.any(dim=1)
    cols = mask_2d.any(dim=0)
    if not bool(rows.any()) or not bool(cols.any()):
        raise ValidationError(f"empty FFT support sample={sample_id} gate={gate}")
    height, width = mask_2d.shape
    y0 = int(rows.to(torch.int32).argmax().item())
    y1 = height - int(rows.flip(0).to(torch.int32).argmax().item())
    x0 = int(cols.to(torch.int32).argmax().item())
    x1 = width - int(cols.flip(0).to(torch.int32).argmax().item())
    h4 = ((y1 - y0) // 4) * 4
    w4 = ((x1 - x0) // 4) * 4
    if h4 < 16 or w4 < 16:
        raise ValidationError(f"insufficient FFT support ({h4}x{w4}) sample={sample_id} gate={gate}")
    crop = planes[0, :, y0:y0 + h4, x0:x0 + w4].float()
    crop_mask = mask_2d[y0:y0 + h4, x0:x0 + w4]
    count = crop_mask.sum()
    denom = count.clamp_min(1).float()
    mean = torch.where(crop_mask[None], crop, 0.).sum(dim=(-2, -1), keepdim=True) / denom
    centered = torch.where(crop_mask[None], crop - mean, 0.)

    # Exact coherent carrier amplitude (u8 equivalent) on the 4m x 4n crop.
    spec_full = torch.fft.fft2(centered)
    max_carrier = centered.new_zeros(())
    for fy, fx in _FFT_TARGET_FREQS:
        ky = round(fy * h4) % h4
        kx = round(fx * w4) % w4
        self_conj = (fy in (0.0, 0.50)) and (fx in (0.0, 0.50))
        scale = 1.0 if self_conj else 2.0
        amp = scale * spec_full[:, ky, kx].abs() / denom
        max_carrier = torch.maximum(max_carrier, amp.max())

    # Welch/Bartlett 2D Hann-windowed PSD for low-variance narrowband prominence (peak / 11x11 median excl. center).
    blk = (min(64, h4, w4) // 4) * 4
    stride = max(4, blk // 2)
    wy = torch.hann_window(blk, periodic=True, device=centered.device, dtype=torch.float32)
    wx = torch.hann_window(blk, periodic=True, device=centered.device, dtype=torch.float32)
    win = wy[:, None] * wx[None, :]
    win_sum_sq = win.sum().square().clamp_min(1e-12)
    patches = centered.unfold(1, blk, stride).unfold(2, blk, stride)
    patches = patches.reshape(centered.shape[0], -1, blk, blk)
    patches = patches - patches.mean(dim=(-2, -1), keepdim=True)
    spec = torch.fft.fft2(patches * win)
    psd = (spec.real.square() + spec.imag.square()).mean(dim=1) / win_sum_sq

    offs = torch.arange(-5, 6, device=centered.device)
    oy, ox = torch.meshgrid(offs, offs, indexing="ij")
    keep = ~((oy == 0) & (ox == 0))
    oy, ox = oy[keep], ox[keep]
    max_prom = centered.new_zeros(())
    for fy, fx in _FFT_TARGET_FREQS:
        ky = round(fy * blk) % blk
        kx = round(fx * blk) % blk
        self_conj = (fy in (0.0, 0.50)) and (fx in (0.0, 0.50))
        scale = 1.0 if self_conj else 2.0
        peak = psd[:, ky, kx]
        local_amp = scale * peak.clamp_min(0.).sqrt()
        neigh = psd[:, (ky + oy) % blk, (kx + ox) % blk]
        sorted_neigh = neigh.sort(dim=-1).values
        med = 0.5 * (sorted_neigh[:, 59] + sorted_neigh[:, 60])
        raw_prom = peak / med.clamp_min(1e-12)
        eff_prom = torch.where(local_amp >= _FFT_PROMINENCE_AMP_FLOOR_U8, raw_prom, torch.zeros_like(raw_prom))
        max_prom = torch.maximum(max_prom, eff_prom.max())

    return dict(fft_prominence=max_prom, fft_carrier=max_carrier, fft_count=count)


_DAY_STEP_SPECS = (
    (5.0, 0.02, 0.45),
    (-7.0, 0.08, 0.50),
    (19.0, 0.01, 0.40),
    (83.0, 0.10, 0.55),
    (-81.5, 0.04, 0.48),
    (31.0, 0.06, 0.60),
)


def _day_step_source(side, index):
    """Deterministic unclipped daytime slanted step edge for overshoot / LoCA gating."""
    angle_deg, low_level, high_level = _DAY_STEP_SPECS[index % len(_DAY_STEP_SPECS)]
    theta = math.radians(angle_deg)
    axis = torch.arange(side, dtype=torch.float32) - (side - 1) / 2.0
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    signed = -math.sin(theta) * xx + math.cos(theta) * yy
    level = torch.where(signed >= 0.0, high_level, low_level)
    rgb = level[None].expand(3, -1, -1).contiguous()
    return dict(
        rgb=rgb,
        source_linear=True,
        source_id=f"day_step_overshoot:{index}",
        source_family="procedural",
        source_hash="day_step_overshoot",
        step_angle_deg=float(angle_deg),
        step_low_level=float(low_level),
        step_high_level=float(high_level),
    )


def _step_shells(region, count=12):
    """Yield concentric 1-site shells moving inward from the step boundary (not image borders)."""
    remaining = region.bool()
    for _ in range(count):
        padded = F.pad((~remaining).float(), (1, 1, 1, 1), mode="replicate")
        inner = ~(F.max_pool2d(padded, 3, stride=1, padding=0).bool())
        yield remaining & ~inner
        remaining = inner
    if bool(remaining.any()):
        yield remaining


def _day_step_metrics(prediction, sample, margin):
    """Unclipped daytime step bright overshoot, dark undershoot, and camera min / sigma."""
    crop = (..., slice(margin, -margin or None), slice(margin, -margin or None))
    target = sample["target"][crop]
    pred = prediction[crop]
    valid = sample["target_valid"][crop]
    total_valid = valid.sum()
    if int(total_valid) == 0:
        raise ValidationError(f"empty day_step_overshoot support sample={sample['sample_id']}")
    low = torch.where(valid, target, float("inf")).amin(dim=(-2, -1), keepdim=True)
    high = torch.where(valid, target, float("-inf")).amax(dim=(-2, -1), keepdim=True)
    step = high - low
    has_step = step > 1e-6
    bright_region = target >= 0.5 * (low + high)
    dark_region = ~bright_region

    max_bright = pred.new_zeros(())
    for shell in _step_shells(bright_region, count=12):
        mask = shell & valid
        counts = mask.sum(dim=(-2, -1), keepdim=True)
        mean_over = torch.where(mask, pred - target, 0.).sum(dim=(-2, -1), keepdim=True) / counts.clamp_min(1)
        rel_over = torch.where((counts > 0) & has_step, mean_over / step.clamp_min(1e-8), 0.).clamp_min(0.)
        max_bright = torch.maximum(max_bright, rel_over.max())

    max_dark = pred.new_zeros(())
    for shell in _step_shells(dark_region, count=12):
        mask = shell & valid
        counts = mask.sum(dim=(-2, -1), keepdim=True)
        mean_under = torch.where(mask, target - pred, 0.).sum(dim=(-2, -1), keepdim=True) / counts.clamp_min(1)
        rel_under = torch.where((counts > 0) & has_step, mean_under / step.clamp_min(1e-8), 0.).clamp_min(0.)
        max_dark = torch.maximum(max_dark, rel_under.max())

    alpha = _field(sample["sigma_alpha"], sample["target"], "sigma_alpha", sample["sample_id"])[crop]
    beta = _field(sample["sigma_beta"], sample["target"], "sigma_beta", sample["sample_id"])[crop]
    sigma = (alpha * target.clamp_min(0.) + beta).clamp_min(0.).sqrt()
    sigma_ratio = torch.where(
        sigma > 1e-12,
        pred / sigma.clamp_min(1e-12),
        torch.where(pred >= 0., torch.zeros_like(pred), pred / 1e-6),
    )
    camera_min_sigma = torch.where(valid, sigma_ratio, float("inf")).amin()
    return dict(
        day_step_bright_overshoot=max_bright,
        day_step_dark_undershoot=max_dark,
        day_step_camera_min_sigma=camera_min_sigma,
        day_step_count=total_valid,
    )


def _deep_dark_bias(prediction, sample):
    """Linear-sRGB signed opponent mean bias |E[R-G]-E[Rt-Gt]|/E[Gt] and |E[B-G]-E[Bt-Gt]|/E[Gt]."""
    target = sample["target"]
    valid, _ = _mask(sample["target_valid"], target, "deep_dark", sample["sample_id"], "deep_dark")
    color_mask = valid.all(1, keepdim=True)
    count = color_mask.sum()
    matrix = torch.as_tensor(sample["camera_to_linear"], device=target.device, dtype=torch.float32)
    if matrix.shape != (1, 3, 3):
        raise ValidationError(f"camera matrix shape mismatch sample={sample['sample_id']} gate=deep_dark")
    truth = torch.einsum("bij,bjhw->bihw", matrix, target)
    predicted = torch.einsum("bij,bjhw->bihw", matrix, prediction)
    denom_count = count.clamp_min(1)
    mean_gt = torch.where(color_mask, truth[:, 1:2], 0.).sum() / denom_count
    rg_diff = (predicted[:, 0:1] - predicted[:, 1:2]) - (truth[:, 0:1] - truth[:, 1:2])
    bg_diff = (predicted[:, 2:3] - predicted[:, 1:2]) - (truth[:, 2:3] - truth[:, 1:2])
    mean_rg_err = torch.where(color_mask, rg_diff, 0.).sum() / denom_count
    mean_bg_err = torch.where(color_mask, bg_diff, 0.).sum() / denom_count
    scale = mean_gt.abs().clamp_min(1e-8)
    return dict(
        deep_rg_bias=mean_rg_err / scale,
        deep_bg_bias=mean_bg_err / scale,
        deep_bias_count=count,
    )


def _flat_bands(prediction, sample, gate):
    target = sample["target"]
    valid, _ = _mask(sample["target_valid"], target, gate, sample["sample_id"], gate)
    matrix = torch.as_tensor(sample["camera_to_linear"], device=target.device, dtype=torch.float32)
    exposure = 4. if sample["light"] == "night" else 1.
    predicted = common_display(torch.einsum("bij,bjhw->bihw", matrix, prediction), exposure)
    truth = common_display(torch.einsum("bij,bjhw->bihw", matrix, target), exposure)
    residual = predicted - truth
    luma = (residual * residual.new_tensor((.2126, .7152, .0722))[None, :, None, None]).sum(1)
    planes = torch.stack((luma, residual[:, 0] - residual[:, 1],
                          residual[:, 2] - residual[:, 1]), 1) * 255.
    fft_planes = torch.cat((planes, ((residual[:, 0] - residual[:, 2]) * 255.)[:, None]), 1)
    fft_stats = _fft_narrowband_metrics(fft_planes, valid.all(1, keepdim=True), sample["sample_id"], gate)
    result, counts = {}, {}
    levels = {sigma: _low_pass(planes, sigma) for sigma in (0., 1.5, 6., 24.)
              if min(planes.shape[-2:]) > 2 * (round(8 * sigma + 1) // 2)}
    for band, low, high in (("fine", 0., 1.5), ("mid", 1.5, 6.), ("coarse", 6., 24.)):
        if high not in levels:
            raise ValidationError(f"empty flat frequency support sample={sample['sample_id']} gate={gate}/{band}")
        radius = round(8 * high + 1) // 2
        trim = radius - round(8 * low + 1) // 2
        filtered = levels[low][..., trim:-trim, trim:-trim] - levels[high]
        invalid = (~valid.all(1, keepdim=True)).float()
        width = 2 * radius + 1
        support = F.max_pool2d(F.max_pool2d(invalid, (width, 1), 1), (1, width), 1) == 0
        count = support.sum()
        mean = torch.where(support, filtered, 0.).sum((0, 2, 3)) / count
        std = (torch.where(support, (filtered - mean[None, :, None, None]).square(), 0.)
               .sum((0, 2, 3)) / count).sqrt()
        result[band] = dict(zip(_COMPONENTS, std.unbind()))
        counts[band] = count
    return result, counts, fft_stats


def _reference_occlusion(batch):
    """Pull sensor alpha back through the true displacement before union."""
    _, frames, height, width = batch["raw"].shape
    alpha = batch["occlusion_alpha"]
    _require_finite(alpha, "occlusion_alpha", batch["sample_id"], "occlusion")
    qx, qy = _reference_grid(batch)
    target = torch.zeros_like(batch["target"][:, :1], dtype=torch.bool)
    motion = motion_at(batch["motion"], qx, qy) if "motion" in batch else None
    for frame in range(1, frames):
        sx, sy = _source_query(batch, frame, qx, qy, motion)
        inside = (sx >= 0) & (sx <= width - 1) & (sy >= 0) & (sy <= height - 1)
        target |= inside[:, None] & (bilinear(alpha[:, frame:frame + 1], sx, sy) > 0)
    meta = batch.get("metadata", {})
    sigma = float(torch.as_tensor(meta.get("psf_sigma", .58)).max())
    smear = torch.as_tensor(0. if meta.get("smear") is None else meta["smear"]).abs().max().item()
    radius = math.ceil(2 * (.5 + 3 * sigma + .25 * smear))
    width = 2 * radius + 1
    expanded = F.max_pool2d(target.float(), width, stride=1, padding=radius)
    eroded = 1 - F.max_pool2d((~target).float(), width, stride=1, padding=radius)
    edge = (expanded > 0) & (eroded < 1)
    return target & ~edge, (~target) & ~edge, edge


def _reference_grid(batch):
    target = batch["target"]
    out_height, out_width = target.shape[-2:]
    oy, ox = batch.get("source_origin", (0, 0))
    yy, xx = torch.meshgrid(torch.arange(out_height, device=target.device, dtype=torch.float32) / 2 - .25,
                            torch.arange(out_width, device=target.device, dtype=torch.float32) / 2 - .25,
                            indexing="ij")
    return xx + ox, yy + oy


def _source_query(batch, frame, qx, qy, motion=None):
    oy, ox = batch.get("source_origin", (0, 0))
    shift = motion[:, frame] if motion is not None else flow_at(
        batch["flow_true"][:, frame], qx, qy, origin=(oy, ox))
    return qx + shift[..., 0] - ox, qy + shift[..., 1] - oy


def _observable_highlight(batch):
    """Uncensored CFA taps on the same reference queries as unfolding."""
    _, frames, height, width = batch["raw"].shape
    qx, qy = _reference_grid(batch)
    result = torch.zeros_like(batch["target"], dtype=torch.bool)
    motion = motion_at(batch["motion"], qx, qy) if "motion" in batch else None
    for frame in range(frames):
        sx, sy = _source_query(batch, frame, qx, qy, motion)
        px, py = sx.round(), sy.round()
        inside = (px >= 0) & (px < width) & (py >= 0) & (py < height)
        weight = ((px - sx).abs() < .5) & ((py - sy).abs() < .5)
        phase = (py.long() % 2) * 2 + (px.long() % 2)
        colour = batch["cfa"].long().gather(1, phase.flatten(1)).reshape_as(phase)
        valid = gather(batch["kinds"][:, frame:frame + 1], px, py)[:, 0] == 0
        for channel in range(3):
            result[:, channel] |= inside & weight & valid & (colour == channel)
    return result


def _boundary_masks(sample):
    bright = sample["highlight_mask"].bool()
    if bright.ndim == 3:
        bright = bright[:, None]
    bright = bright.expand_as(sample["target"][:, :1])
    erode8 = 1 - F.max_pool2d((~bright).float(), 17, stride=1, padding=8)
    erode2 = 1 - F.max_pool2d((~bright).float(), 5, stride=1, padding=2)
    band8 = bright & (erode8 < 1)
    band2 = bright & (erode2 < 1)
    dark8 = (F.max_pool2d(bright.float(), 17, stride=1, padding=8) > 0) & ~bright
    return band8, band2, dark8


def _boundary_rings(bright):
    """Eight concentric inner strips, using the existing square erosion distance."""
    remaining = bright
    for _ in range(8):
        inner = ~(F.max_pool2d((~remaining).float(), 3, stride=1, padding=1).bool())
        yield remaining & ~inner
        remaining = inner


def _boundary_value(prediction, sample, mask, gate, denominator=None):
    target = sample["target"]
    valid, _ = _mask(sample["target_valid"], target, gate, sample["sample_id"], gate)
    mask = mask.expand_as(target) & valid
    green = mask[:, 1]
    count = green.sum()
    if denominator is None:
        denominator = mask
    denominator = denominator.expand_as(target)[:, 1] & valid[:, 1]
    level = (torch.where(denominator, target[:, 1], 0.).sum() / denominator.sum()).clamp_min(1e-8)
    value = torch.where(green, prediction[:, 1] - target[:, 1], 0.).sum() / count / level
    return value, count


def _boundary_statistics(prediction, sample):
    """Use the per-color clean step between the two 8-site bands for every metric."""
    target, valid = sample["target"], sample["target_valid"]
    bright8, inner, dark8 = (sample[key] for key in ("boundary8", "boundary2", "boundary_dark8"))
    bright = sample["highlight_mask"]
    axes = (0, 2, 3)

    def mean(value, mask):
        sites = mask & valid
        counts = sites.sum(axes)
        return torch.where(sites, value, 0.).sum(axes) / counts, counts

    step = mean(target, bright8)[0] - mean(target, dark8)[0]
    step = torch.where(step > 0, step, torch.nan)
    error = prediction - target
    normalized = error / step[None, :, None, None]
    return {
        "boundary8": mean(normalized, bright8),
        "boundary2": mean(normalized, inner),
        "boundary_outer": mean(normalized, bright8 & ~inner),
        "dark_boundary8": mean(normalized, dark8),
        "bright_boundary_mse": mean(normalized.square(), bright),
        "dark_boundary_mse": mean(normalized.square(), ~bright),
        "dark_boundary8_camera_units": mean(error, dark8),
    }


def _check_boundary_extent(sample):
    """Require valid sites at distance 16 or more on both sides, in each color."""
    bright = sample["highlight_mask"]
    valid, _ = _mask(sample["target_valid"], sample["target"], "target_valid", sample["sample_id"], "boundary")
    for side, region in (("bright", bright), ("dark", ~bright)):
        opposite = (~region).float()
        nearby = F.max_pool2d(F.max_pool2d(opposite, (31, 1), 1, (15, 0)), (1, 31), 1, (0, 15))
        support = region & ~nearby.bool() & valid
        if not bool(support.flatten(2).any(2).all()):
            raise ValidationError(f"boundary {side} lacks 16-site extent sample={sample['sample_id']}")


def _frequency_band(sample):
    matrix = torch.as_tensor(sample["camera_to_linear"], device=sample["target"].device, dtype=torch.float32)
    rgb = torch.einsum("bij,bjhw->bihw", matrix, sample["target"])
    chroma = rgb[:, 0] - rgb[:, 1]
    spectrum = torch.fft.rfft2(chroma - chroma.mean((-2, -1), keepdim=True)).abs()
    spectrum[..., 0, 0] = 0
    peak = int(torch.argmax(spectrum.flatten()).item())
    y, x = divmod(peak, spectrum.shape[-1])
    y = min(y, spectrum.shape[-2] - y)
    frequency = 2 * math.hypot(y / spectrum.shape[-2], x / chroma.shape[-1])
    return _frequency_name(frequency)


def _frequency_name(frequency):
    return "low" if frequency < .15 else "mid" if frequency < .35 else "high"


def _copy_batch(batch, index, device):
    return {key: (_copy_batch(value, index, device) if isinstance(value, dict)
                  else value[index:index + 1].to(device, copy=True).contiguous()
                  if isinstance(value, torch.Tensor) and value.ndim else value)
            for key, value in batch.items()}


def _sample_from_batch(batch, index, *, category, light, source, sample_id, device):
    sample = _copy_batch(batch, index, device)
    sample.update(sample_id=sample_id, category=category, light=light,
                 source_id=str(source.get("source_id", sample_id)),
                 source_family=str(source.get("source_family", "fixture")),
                 source_hash=str(source.get("source_hash", "fixture")))
    sample.update({key: source[key] for key in ("source_file", "source_file_sha256", "source_row",
                                                "blinds_angle_deg", "blinds_pitch_native",
                                                "step_angle_deg", "step_low_level", "step_high_level")
                   if key in source})
    if "night" in sample.get("labels", {}):
        actual = "night" if bool(sample["labels"]["night"].item()) else "day"
        if light != actual:
            raise ValidationError(f"unexpected {actual} label sample={sample_id} gate={category}")
    if category in ("highlight", "occlusion") and "flow_true" in sample:
        _require_finite(sample["flow_true"], "flow_true", sample_id, category)
    if category == "highlight" and "observable_highlight" not in sample:
        if "highlight_mask" not in sample:
            raise ValidationError(f"missing highlight mask sample={sample_id} gate=highlight")
        sample["observable_highlight"] = _observable_highlight(sample)
    if category == "occlusion" and not {"occlusion_mask", "static_mask"}.issubset(sample):
        sample["occlusion_mask"], sample["static_mask"], sample["occlusion_edge"] = _reference_occlusion(sample)
    if category == "boundary":
        sample["boundary8"], sample["boundary2"], sample["boundary_dark8"] = _boundary_masks(sample)
    if category == "independent_chroma":
        if "frequency" in source:
            sample["frequency_band"] = _frequency_name(source["frequency"])
        elif "frequency_band" not in sample:
            sample["frequency_band"] = _frequency_band(sample)
    sample["metadata"] = dict(sample.get("metadata", {}), sample_id=sample_id,
                              category=category, light=light, source_id=sample["source_id"])
    return sample


def _fixture_sample(item, index, device):
    batch = dict(item.get("batch", item))
    if "evidence" in item:
        batch.update(item["evidence"])
    required = ("raw", "kinds", "flow", "reliability", "noise_alpha", "noise_beta", "cfa",
                "target", "target_valid", "camera_to_linear", "sigma_alpha", "sigma_beta", "white")
    missing = [key for key in required if key not in batch]
    if missing:
        raise ValidationError(f"fixture sample {item.get('sample_id', index)} missing fields: {', '.join(missing)}")
    category = str(item.get("category", "natural_srgb_day"))
    night = batch.get("labels", {}).get("night", item.get("night", category.endswith("_night")))
    light = str(item.get("light", "night" if bool(night) else "day"))
    sample = _sample_from_batch(batch, 0, category=category, light=light, source=item,
                                sample_id=str(item.get("sample_id", _sample_id(category, index))),
                                device=device)
    baseline = item.get("baseline_output", item.get("physical"))
    if baseline is not None:
        sample["fixture_baseline_output"] = torch.as_tensor(baseline, device=device).float()
    if "registration_info" in item:
        sample["registration_info"] = copy.deepcopy(item["registration_info"])
    return sample


def _context_tools():
    source = Path(__file__).resolve().parents[1]
    for root in (source / "tools", source.parent / "GlassCam-SR-Context" / "tools"):
        if (root / "route_b" / "data").is_dir():
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            return root
    raise ValidationError(f"route_b data tools are missing for {source}")


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValidationError(f"cannot read validation file {path}: {error}") from error


def _inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValidationError(f"validation path escapes data root: {path}")
    return path


class _NaturalSources:
    """Bind reader inputs to valid-partition file receipts."""

    def __init__(self, config, data_root, mixed_manifest):
        _context_tools()
        from route_b.data.mixed import FLICKR_SCHEMA, NATIVE_SCHEMA, SCHEDULES, canonical_sha256
        from route_b.data.pixelshift import NATIVE_SCHEMA as NATIVE_PIXELSHIFT_SCHEMA

        if data_root is None:
            raise ValidationError("configured natural groups require data_root")
        self.root = Path(data_root).resolve()
        self.seed = config["seed"]
        self.datasets, self.verified, self.specs = {}, {}, {}
        path = mixed_manifest
        if path is None:
            path = config.get("div2k_manifest")
            if path is None or any(group.startswith("natural_linear") for group in config["natural_groups"]):
                raise ValidationError("mixed_manifest is required for the configured natural groups")
            self.specs["div2k"] = (self.root, _read_json(path), None)
        else:
            manifest = _read_json(path)
            if manifest.get("schema") not in (NATIVE_SCHEMA, FLICKR_SCHEMA) or manifest.get("schedules") != SCHEDULES:
                raise ValidationError(f"invalid native mixed manifest: {path}")
            for family, prefix in (("div2k", "natural_srgb"), ("pixelshift200", "natural_linear")):
                if not config.get("registered_valid") and not any(
                        group.startswith(prefix) for group in config["natural_groups"]):
                    continue
                spec = manifest["sources"][family]
                root = _inside(self.root, spec["root"])
                if family == "div2k":
                    descriptor, selection = spec["manifest"], None
                    if spec["source_encoding"] != "srgb" or spec["caches"] or spec["small_source_policy"] != "skip":
                        raise ValidationError(f"invalid DIV2K source binding: {path}")
                else:
                    descriptor = _read_json(_inside(self.root, spec["manifest_path"]))
                    selection = None
                    if "quality_selection" in spec:
                        receipt = spec["quality_selection"]
                        selection = _read_json(_inside(self.root, receipt["path"]))
                        if canonical_sha256(selection) != receipt["sha256"]:
                            raise ValidationError(f"PixelShift quality selection hash differs: {receipt['path']}")
                    if (spec["source_encoding"] != "sony-camera-linear-proxy"
                            or descriptor["schema"] != NATIVE_PIXELSHIFT_SCHEMA
                            or descriptor["source_side"] != manifest["source_side"]):
                        raise ValidationError(f"invalid PixelShift source binding: {path}")
                if canonical_sha256(descriptor) != spec["manifest_sha256"]:
                    raise ValidationError(f"{family} manifest hash differs: {path}")
                self.specs[family] = (root, descriptor, selection)
            if "flickr2k" in manifest["sources"] and config.get("registered_valid"):
                from route_b.data.flickr2k import load_receipt
                binding = manifest["sources"]["flickr2k"]
                receipt_path = _inside(self.root, binding["receipt_path"])
                receipt, digest = load_receipt(receipt_path, verify_images=False)
                if digest != binding["receipt_sha256"]:
                    raise ValidationError(f"Flickr2K receipt hash differs: {receipt_path}")
                self.specs["flickr2k"] = (receipt_path.parent, receipt, None)
        self.manifest_hash = sha256(path)

    def trusted(self):
        from route_b.data.flickr2k import partition_for as flickr_partition
        from route_b.data.pixelshift import source_partitions
        from route_b.data.sources import DIV2KPatchDataset

        trusted = {}

        def record(family, identity, row, scene):
            digest = row.get("sha256")
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(char not in "0123456789abcdef" for char in digest)):
                raise ValidationError(f"missing or invalid source SHA-256: {family} {identity}")
            if (family, identity) in trusted:
                raise ValidationError(f"duplicate {family} source {identity}")
            trusted[family, identity] = dict(partition=row["partition"], scene=scene, sha256=digest)

        for family, (_, manifest, _) in self.specs.items():
            if family == "pixelshift200":
                rows = manifest["sources"]
                split = {row["member"]: row for row in source_partitions(
                    [row["member"] for row in rows], seed=manifest["split_seed"], require_official=False)}
                for row in rows:
                    member = row["member"]
                    if any(row[key] != split[member][key] for key in ("partition", "scene")):
                        raise ValidationError(f"invalid PixelShift source partition/scene: {member}")
                    record("pixelshift", member, row, str(row["scene"]))
            else:
                partition_for = flickr_partition if family == "flickr2k" else DIV2KPatchDataset.partition_for
                for row in manifest["entries"]:
                    identity = str(row["id"])
                    if partition_for(int(identity)) != row["partition"]:
                        raise ValidationError(f"invalid {family} partition for source {identity}")
                    record(family, identity, row, identity)
        return trusted

    def _verify(self, path, expected):
        if path not in self.verified:
            try:
                self.verified[path] = sha256(path)
            except OSError as error:
                raise ValidationError(f"missing or unreadable validation source: {path}") from error
        if self.verified[path] != expected:
            raise ValidationError(f"validation source hash mismatch: {path}")

    def get(self, group, side, index, *, excluded=()):
        from route_b.data.pixelshift import PixelShiftPatchDataset
        from route_b.data.sources import DIV2KPatchDataset

        linear = group.startswith("natural_linear")
        family = "pixelshift200" if linear else "div2k"
        root, descriptor, selection = self.specs[family]
        key = group, side
        if key not in self.datasets:
            seed = self.seed + int(group.endswith("night"))
            if linear:
                metadata = descriptor["partitions"]["valid"]
                self._verify(_inside(root, metadata["pixel_file"]), metadata["pixel_sha256"])
                self.datasets[key] = PixelShiftPatchDataset(
                    root, descriptor, "valid", source_side=side, seed=seed,
                    quality_selection=selection, sample_count=2**31)
            else:
                entries = descriptor["entries"]
                ids, hashes = set(), {}
                for entry in entries:
                    row_id, digest = entry["id"], entry["sha256"]
                    if (row_id in ids or DIV2KPatchDataset.partition_for(row_id) != entry["partition"]
                            or digest in hashes and hashes[digest] != entry["partition"]):
                        raise ValidationError(f"invalid DIV2K partition or duplicate source: {entry['path']}")
                    ids.add(row_id)
                    hashes[digest] = entry["partition"]
                self.datasets[key] = [entry for entry in entries
                                      if entry["partition"] == "valid" and min(entry["size"]) >= side]
        dataset = self.datasets[key]
        if linear:
            if excluded:
                index = next((row for row, records in enumerate(dataset._groups)
                              if dataset.records[records[0]]["source_id"] not in excluded), len(dataset._groups))
            if index >= len(dataset._groups):
                raise ValidationError(f"insufficient valid {group} scenes for sample row {index}")
            receipt = dataset.records[dataset._groups[index][0]]
            item = dataset[index]
            return dict(item, source_hash=receipt["source_sha256"], source_file=str(dataset.path),
                        source_file_sha256=self.verified[dataset.path], source_row=receipt["index"])
        if excluded:
            index = next((row for row, entry in enumerate(dataset)
                          if f"div2k:{entry['id']:04d}" not in excluded), len(dataset))
        if index >= len(dataset):
            raise ValidationError(f"insufficient valid {group} scenes for sample row {index}")
        receipt = dataset[index]
        path = _inside(root, receipt["path"])
        self._verify(path, receipt["sha256"])
        dataset = DIV2KPatchDataset(root, dict(descriptor, entries=[receipt]), "valid",
                                  source_side=side, seed=self.seed + int(group.endswith("night")),
                                  sample_count=index + 1)
        item = dataset[index]
        return dict(rgb=item["rgb"], source_family=family, source_linear=False,
                    source_id=f"div2k:{item['source_id']:04d}", source_file=str(path),
                    source_hash=receipt["sha256"], source_row=index)


def _procedural_source(side, index):
    value = torch.full((3, side, side), .18)
    return dict(rgb=value, source_linear=True, source_id=f"procedural:{index}",
                source_family="procedural", source_hash="procedural")


def _simulator(config, native_size, *, scene_family, light, address=None, **updates):
    values = dict(native_size=native_size, context=int(config["context"]),
                  render_margin=int(config["render_margin"]),
                  registration_provider=config["registration_provider"],
                  recipe=config["recipe"], offset_correction=config["offset_correction"],
                  scene_family=scene_family,
                  night_probability=float(light == "night"),
                  analytic_probability=.25, flat_probability=.05, bright_probability=.03,
                  hdr_probability=0., deep_dark_probability=0.,
                  occlusion_probability=0., reference_event_probability=0.,
                  nonrigid_probability=0., partial_clip_probability=0.)
    values.update(updates)
    options = SimulatorConfig(**values)
    if address is not None:
        options = replace(options, source_origin=roi_origin(int(address), options))
    return N7Simulator(options)


def _simulate_group(simulator, sources, category, light, device, indexes, *, seeds=None):
    source = torch.stack([torch.as_tensor(item["rgb"]) for item in sources]).to(device)
    source_linear = {bool(item.get("source_linear", False)) for item in sources}
    if len(source_linear) != 1:
        raise ValidationError(f"mixed source encoding in validation group {category}")
    linear = source_linear.pop()
    ids = [_sample_id(category, index) for index in indexes]
    try:
        batch = simulator.sample(source, seed=seeds if seeds is not None else [int(value) for value in ids],
                                 source_linear=linear)
    except (RuntimeError, ValueError) as error:
        raise ValidationError(f"simulation failed samples={ids} gate={category}: {error}") from error
    return [_sample_from_batch(batch, index, category=category, light=light, source=item,
                               sample_id=ids[index], device=device)
            for index, item in enumerate(sources)]


def _calibration_hashes(loss_path=None):
    result = {}
    for name in _CALIBRATION_FILES:
        path = Path(loss_path) if (name == "loss.json" and loss_path is not None) else (_CALIBRATION_ROOT / name)
        if not path.is_file():
            raise ValidationError(f"calibration file is missing: {path}")
        result[name] = sha256(path)
    optics = _CALIBRATION_ROOT / "optics.json"
    if optics.is_file():
        result[optics.name] = sha256(optics)
    return result


def _validate_sample_contract(sample):
    target = sample.get("target")
    if (not isinstance(target, torch.Tensor) or target.dtype != torch.float32
            or target.ndim != 4 or target.shape[:2] != (1, 3)):
        raise ValidationError(f"invalid target shape sample={sample['sample_id']}")
    sample_id, gate = sample["sample_id"], sample["category"]
    _require_finite(target, "target", sample_id, gate)
    valid, count = _mask(sample.get("target_valid"), target, "target_valid", sample_id, gate)
    if not int(count):
        raise ValidationError(f"empty target_valid sample={sample_id} gate={gate}")
    sample["target_valid"] = valid
    for key in ("camera_to_linear", "sigma_alpha", "sigma_beta", "white"):
        value = sample.get(key)
        if value is None:
            raise ValidationError(f"missing field sample={sample['sample_id']} field={key}")
        _require_finite(torch.as_tensor(value), key, sample_id, gate)
        if key in ("sigma_alpha", "sigma_beta", "white") and (
                value.shape != (1, 3) or bool((value < 0).any())
                or (key == "white" and bool((value == 0).any()))):
            raise ValidationError(f"invalid {key} sample={sample_id} gate={gate}")
    try:
        validate_evidence(sample)
    except (AttributeError, KeyError, ValueError) as error:
        raise ValidationError(f"invalid evidence sample={sample_id} gate={gate}: {error}") from error
    if target.shape[-2:] != tuple(2 * side for side in sample["raw"].shape[-2:]):
        raise ValidationError(f"target/evidence dimensions differ sample={sample_id} gate={gate}")
    for key in KEYS:
        value = sample[key]
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            if value.dtype != torch.float32:
                raise ValidationError(f"evidence must be FP32 sample={sample_id} field={key} gate={gate}")
            _require_finite(value, key, sample_id, gate)
    if bool(((sample["reliability"] < 0) | (sample["reliability"] > 1)).any()):
        raise ValidationError(f"invalid reliability sample={sample_id} gate={gate}")
    spatial_masks = ("observable_highlight", "highlight_mask") if gate == "highlight" else ()
    if gate == "occlusion":
        spatial_masks = ("occlusion_mask", "static_mask")
    if gate == "boundary":
        spatial_masks = ("highlight_mask", "boundary8", "boundary2", "boundary_dark8")
    for key in spatial_masks:
        value = sample.get(key)
        if (not isinstance(value, torch.Tensor) or value.dtype != torch.bool
                or value.shape != (1, 3 if key == "observable_highlight" else 1, *target.shape[-2:])):
            raise ValidationError(f"missing or malformed mask sample={sample_id} gate={gate}/{key}")
    if sample["category"] == "occlusion" and (
            sample.get("occlusion_mask") is None or int(sample["occlusion_mask"].sum()) == 0 or
            sample.get("static_mask") is None or int(sample["static_mask"].sum()) == 0):
        raise ValidationError(f"empty supervision sample={sample['sample_id']} gate=occlusion")
    if sample["category"] == "highlight" and (
            sample.get("observable_highlight") is None or int(sample["observable_highlight"].sum()) == 0):
        raise ValidationError(f"empty supervision sample={sample['sample_id']} gate=highlight")
    if sample["category"] == "boundary" and (
            sample.get("boundary8") is None or int(sample["boundary8"].sum()) == 0 or
            sample.get("boundary2") is None or int(sample["boundary2"].sum()) == 0):
        raise ValidationError(f"empty supervision sample={sample['sample_id']} gate=boundary")


def _prepare_fixture(config, device):
    fixture = config.get("fixture")
    if not isinstance(fixture, dict):
        raise ValidationError("mode='fixture' requires config['fixture']")
    items = fixture.get("samples", [])
    if not isinstance(items, list):
        raise ValidationError("fixture requires a samples list")
    counters = {}
    samples = []
    for index, item in enumerate(items):
        category = str(item.get("category", "natural_srgb_day"))
        ordinal = counters.get(category, 0)
        counters[category] = ordinal + 1
        item = dict(item)
        item.setdefault("sample_id", _sample_id(category, ordinal))
        samples.append(_fixture_sample(item, index, device))
    for item in fixture.get("sources", ()):
        category, light = item["category"], item["light"]
        ordinal = counters.get(category, 0)
        counters[category] = ordinal + 1
        template = item["simulator"]
        address = int(_sample_id(category, ordinal))
        options = replace(template.config, source_origin=roi_origin(address, template.config))
        simulator = N7Simulator(options, registration_calibration=template.registration_calibration,
                                registration_calibration_sha256=template.registration_calibration_sha256)
        sample, = _simulate_group(simulator, [item], category, light, device, [ordinal])
        sample["simulator"] = asdict(options)
        sample["context"] = options.context
        samples.append(sample)
    for category, quota in fixture.get("quotas", {}).items():
        if counters.get(category, 0) < quota:
            raise ValidationError(f"fixture category {category} has {counters.get(category, 0)}, requires {quota}")
    for pair_index, pair in enumerate(fixture.get("registered_pairs", ())):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValidationError(f"fixture registered pair {pair_index} is malformed")
        prepared = []
        for side, item in zip(("frontend", "model"), pair):
            copied = dict(item)
            copied["category"] = "registration_real"
            copied["registration_info"] = dict(copied.get("registration_info", {}),
                                                pair=f"fixture-{pair_index}", registration=side)
            copied.setdefault("sample_id", _sample_id(f"registration_real_{side}", pair_index))
            prepared.append(_fixture_sample(copied, len(samples), device))
        compare = lambda sample: {key: value for key, value in sample.items() if key in (
            *KEYS, "target", "target_valid", "camera_to_linear", "sigma_alpha", "sigma_beta",
            "white", "source_origin", "full_size", "labels", "confidence_target", "confidence_valid",
            "offset_target", "offset_target_limited", "offset_valid")}
        try:
            check_pair(*(compare(sample) for sample in prepared), pair_index)
        except RegisteredError as error:
            raise ValidationError(f"fixture pair={pair_index} gate=registration_real: {error}") from error
        samples.extend(prepared)
    return samples


def _prepare_formal(config, sources, device):
    """Build natural, analytic, window, noise flat and deep-dark flat groups."""
    samples = []
    natural_groups = tuple(config["natural_groups"])

    def native_size(category, index):
        return 512 if index in config["native_512"].get(category, ()) else config["native_size"]

    def make(category, index, family, light, source=None, **updates):
        size = native_size(category, index)
        simulator = _simulator(config, size, scene_family=family, light=light,
                               address=_sample_id(category, index), **updates)
        source = source if source is not None else _procedural_source(simulator.config.source_side, index)
        seeds = None
        if category == "independent_chroma":
            seeds, frequency = _chroma_address(simulator, index, device)
            source["frequency"] = frequency
        sample, = _simulate_group(simulator, [source], category, light, device, [index], seeds=seeds)
        if category == "boundary":
            _check_boundary_extent(sample)
        sample["simulator"] = asdict(simulator.config)
        sample["scene_family"] = family
        sample["identity_metadata"] = _jsonable(sample["metadata"])
        _compact(sample)
        samples.append(sample)

    for group in natural_groups:
        light = "night" if group.endswith("night") else "day"
        seen = set()
        for index in range(config["natural_quota"][group]):
            side = SimulatorConfig(native_size=native_size(group, index), context=config["context"],
                                   render_margin=config["render_margin"]).source_side
            source = sources.get(group, side, 0, excluded=seen)
            seen.add(source["source_id"])
            make(group, index, "natural", light, source=source)

    for category, light, levels, quota in (
        ("flat_noise", "night", config["flat_levels"], config["flat_per_level"]),
        ("flat_noise_day", "day", config["flat_day_levels"], config["flat_day_per_level"]),
        ("flat_pressure", "night", (config["flat_pressure_level"],), config["flat_pressure_samples"]),
        ("deep_dark", "night", config["deep_dark_levels"], config["deep_dark_per_level"]),
    ):
        for index, level in enumerate(level for level in levels for _ in range(quota)):
            make(category, index, "flat", light, flat_level=float(level))
            samples[-1]["flat_level"] = float(level)

    for index in range(config["independent_chroma_samples"]):
        make("independent_chroma", index, "analytic", "day", chroma_probability=1.)
    for index in range(config["occlusion_samples"]):
        make("occlusion", index, "analytic", "day" if index % 2 == 0 else "night",
             chroma_probability=0., occlusion_probability=1., hard_occlusion_probability=1.)
    for index in range(config["highlight_samples"]):
        make("highlight", index, "bright_window", "day" if index % 2 == 0 else "night",
             highlight_mode="partial" if index < 6 else "all")
    for index in range(config["boundary_samples"]):
        make("boundary", index, "bright_window", "night", **_boundary_settings(index))
    for index in range(config["tilted_blinds_lca_samples"]):
        size = native_size("tilted_blinds_lca", index)
        source = _tilted_blinds_source(
            SimulatorConfig(native_size=size, context=config["context"],
                            render_margin=config["render_margin"]).source_side, index)
        make("tilted_blinds_lca", index, "natural", "day", source=source,
             motion_mode="tiny" if index % 2 == 0 else "empirical")
        samples[-1]["blinds_angle_deg"] = source["blinds_angle_deg"]
        samples[-1]["blinds_pitch_native"] = source["blinds_pitch_native"]
    for index in range(config["day_step_overshoot_samples"]):
        size = native_size("day_step_overshoot", index)
        source = _day_step_source(
            SimulatorConfig(native_size=size, context=config["context"],
                            render_margin=config["render_margin"]).source_side, index)
        make("day_step_overshoot", index, "natural", "day", source=source,
             exposure_ev=0., motion_mode="tiny" if index % 2 == 0 else "empirical")
        samples[-1]["step_angle_deg"] = source["step_angle_deg"]
        samples[-1]["step_low_level"] = source["step_low_level"]
        samples[-1]["step_high_level"] = source["step_high_level"]
    return samples


def _boundary_settings(index):
    return dict(highlight_mode="all", white_level=(2.,) * 3,
                all_window_level=(.8, 1.6, 2.)[index % 3] / 2,
                render_phase=((index % 4) / 4., (index // 2 % 4) / 4.))


def _chroma_address(simulator, index, device):
    """Stratify the simulator's unchanged frequency draws by sample address."""
    frequency_bin = ("low", "mid", "high")[index % 3]
    ids = [int(_sample_id(f"independent_chroma/{index}", attempt)) for attempt in range(64)]
    freq = simulator.parameters(len(ids), seed=ids, device=device)["frequency"].tolist()
    for address, value in zip(ids, freq):
        if _frequency_name(value) == frequency_bin:
            return [address], value
    raise ValidationError(f"no {frequency_bin} chroma frequency sample={_sample_id('independent_chroma', index)}")


def _base_model(config, device):
    return N7Pipeline(config["size"], frame_check=False, offset=False).to(device)


def _geometry(capture, flow):
    """The geometry-only unfold and fill used by N7Pipeline with FrameCheck off."""
    origin = capture["source_origin"]
    stats = unfold(capture["raw"], capture["kinds"], flow, capture["cfa"],
                   origin=origin, source_origin=origin, compute_c=False)
    physical = fill(stats["S"], stats["W"], origin=tuple(2 * value for value in origin),
                    full_size=tuple(2 * value for value in capture["full_size"]))
    return physical, stats


def boundary_profile(config: dict, *, device) -> list[dict]:
    """Measure the default boundary captures with geometry only, by inner ring."""
    values = dict(DEFAULT_VALIDATION_CONFIG, **config)
    device = _device(device)
    rows = []
    with _numeric_scope(device):
        for index in range(values["boundary_samples"]):
            address = _sample_id("boundary", index)
            size = 512 if index in values["native_512"].get("boundary", ()) else values["native_size"]
            simulator = _simulator(values, size, scene_family="bright_window", light="night",
                                   address=address, **_boundary_settings(index))
            source = torch.full((1, 3, simulator.config.source_side, simulator.config.source_side), .18,
                                device=device)
            capture = simulator.capture(source, seed=[int(address)], source_linear=True)
            flow = capture["flow_true"]
            if values["registration_provider"] == "model":
                stage = stage_seed(int(address), REGISTRATION_STAGE)
                flow = model_registration(
                    capture, seed=sample_seeds([stage], 1, device),
                    parameters=simulator.registration_calibration, full_size=capture["full_size"],
                    source_origin=capture["source_origin"], motion=capture["motion"],
                    conditions=capture["registration_conditions"])["flow"]
            elif values["registration_provider"] == "subpixel_clean":
                flow = simulator.assemble(capture, provider="subpixel_clean")["flow"]
            physical, _ = _geometry(capture, flow)
            capture["sample_id"] = address
            _check_boundary_extent(capture)
            rings = [_boundary_value(physical, capture, ring, "boundary")
                     for ring in _boundary_rings(capture["highlight_mask"])]
            capture["boundary8"], capture["boundary2"], capture["boundary_dark8"] = _boundary_masks(capture)
            statistics = _boundary_statistics(physical, capture)
            by_color = {key: dict(zip("RGB", value.tolist())) for key, (value, _) in statistics.items()}
            rows.append(dict(sample_id=address, native_size=size, origin=capture["source_origin"],
                             green_level=2 * _boundary_settings(index)["all_window_level"],
                             relative_error=[float(error) for error, _ in rings],
                             counts=[int(count) for _, count in rings], inner_error=by_color["boundary2"]["G"],
                             outer_error=by_color["boundary_outer"]["G"], dark_error=by_color["dark_boundary8"],
                             bright_mse=by_color["bright_boundary_mse"], dark_mse=by_color["dark_boundary_mse"],
                             bright_error={key: by_color[key] for key in ("boundary8", "boundary2", "boundary_outer")}))
    return rows


def chroma_health(config: dict, *, device) -> dict:
    """Measure geometry-only projection gain on the same noiseless ideal scenes."""
    values = dict(DEFAULT_VALIDATION_CONFIG, **config)
    device = _device(device)
    groups = {}
    with _numeric_scope(device):
        for index in range(values["independent_chroma_samples"]):
            size = 512 if index in values["native_512"].get("independent_chroma", ()) else values["native_size"]
            simulator = _simulator(dict(values, registration_provider="ideal"), size,
                                   scene_family="analytic", light="day", chroma_probability=1.,
                                   address=_sample_id("independent_chroma", index),
                                   noise=False, quantize=False, prnu_std=0.)
            seeds, frequency = _chroma_address(simulator, index, device)
            source = _procedural_source(simulator.config.source_side, index)
            source["frequency"] = frequency
            capture = simulator.capture(source["rgb"][None].to(device), seed=seeds, source_linear=True)
            flow = capture["flow_true"]
            sample = dict(capture, sample_id=_sample_id("independent_chroma", index),
                          frequency_band=_frequency_name(frequency))
            physical, stats = _geometry(capture, flow)
            gain, count, _ = _projection_gain(physical, sample,
                                              sample["target_valid"], "independent_chroma")
            if not bool(torch.isfinite(gain)) or not int(count):
                raise ValidationError(f"nonfinite ideal gain sample={sample['sample_id']} gate=independent_chroma")
            valid = sample["target_valid"]
            interior = valid.clone()
            for edge in (interior[..., :64, :], interior[..., -64:, :],
                         interior[..., :, :64], interior[..., :, -64:]):
                edge.fill_(False)
            no_optics = dict(capture, raw=_point_observations(capture, flow))
            point, _ = _geometry(no_optics, flow)
            direct = valid & (stats["W"] > 1e-6).all(1, keepdim=True)
            diagnostic = dict(
                point_sample_gain=float(_projection_gain(point, sample, valid, "independent_chroma")[0]),
                optical_reference_gain=float(_projection_gain(
                    capture["reference_optical"], sample, valid, "independent_chroma")[0]))
            if bool(interior.any()):
                diagnostic["interior_gain"] = float(_projection_gain(
                    physical, sample, interior, "independent_chroma")[0])
            if bool(direct.any()):
                outer = stats["S"] / stats["W"].clamp_min(1e-6)
                diagnostic["direct_gain"] = float(_projection_gain(outer, sample, direct, "independent_chroma")[0])
                diagnostic["filled_on_direct_gain"] = float(_projection_gain(
                    physical, sample, direct, "independent_chroma")[0])
            groups.setdefault(sample["frequency_band"], []).append(dict(
                sample_id=sample["sample_id"], gain=float(gain), frequency_cycles_native=frequency,
                direct_coverage=float(direct.sum() / valid.sum()), **diagnostic))
    return {key: dict(gain=float(np.mean([row["gain"] for row in rows])), by_sample=rows)
            for key, rows in groups.items()}


def _point_observations(capture, flow):
    """Sample clean truth on ideal sensor centers for the chroma attribution probe."""
    raw, target = capture["raw"], capture["target"]
    _, frames, height, width = raw.shape
    oy, ox = capture["source_origin"]
    yy, xx = torch.meshgrid(torch.arange(height, device=raw.device, dtype=torch.float32),
                            torch.arange(width, device=raw.device, dtype=torch.float32), indexing="ij")
    phase = (yy.long() % 2) * 2 + xx.long() % 2
    colour = capture["cfa"][:, phase][:, None]
    taps = []
    for frame in range(frames):
        estimate = flow_at(flow[:, frame], xx + ox, yy + oy, origin=(oy, ox))
        for _ in range(3):
            estimate = flow_at(flow[:, frame], xx + ox - estimate[..., 0], yy + oy - estimate[..., 1],
                               origin=(oy, ox))
        sampled = bilinear(target, 2 * (xx - estimate[..., 0]) + .5, 2 * (yy - estimate[..., 1]) + .5)
        taps.append(sampled.gather(1, colour)[:, 0])
    return torch.stack(taps, 1)


def _metric_record(prediction, sample, *, normalizers, weights, output=None, margin=0):
    category = sample["category"]
    if not isinstance(prediction, torch.Tensor) or prediction.shape != sample["target"].shape:
        raise ValidationError(f"output shape mismatch sample={sample['sample_id']} gate={category}")
    if prediction.dtype != torch.float32:
        raise ValidationError(f"output must be FP32 sample={sample['sample_id']} gate={category}")
    record = {"finite_output": torch.isfinite(prediction).all()}
    record["mse"], record["mse_count"] = _normalised_mse(
        prediction, sample, sample["target_valid"], "mse")
    frame_aux = None
    if output is not None and "confidence_target" in sample:
        for key in ("confidence", "offset"):
            _require_finite(output.get(key), key, sample["sample_id"], category)
            if output[key].dtype != torch.float32:
                raise ValidationError(f"{key} must be FP32 sample={sample['sample_id']} gate={category}")
        frame_aux, _ = frame_check_loss(
            output["confidence"], output["offset"], sample["confidence_target"],
            sample["offset_target_limited"], confidence_valid=sample["confidence_valid"],
            offset_valid=sample["offset_valid"], margin_cells=sample["context"] // 2,
            joint_confidence=True)
    try:
        _, parts = n7_loss(
            prediction, sample["target"], camera_to_linear=sample["camera_to_linear"],
            alpha=sample["sigma_alpha"], beta=sample["sigma_beta"], valid=sample["target_valid"],
            normalizers=normalizers, weights=weights, frame_aux=frame_aux, margin=margin,
            dark=torch.tensor([sample["light"] == "night"], device=prediction.device), pool_offset=(0, 0),
            support_frames=sample.get("support_frames"), white=sample.get("white", 1.))
    except ValueError as error:
        raise ValidationError(f"invalid loss sample={sample['sample_id']} gate={category}: {error}") from error
    record["loss"] = parts
    record["score"] = sum(parts[f"weighted_{term}"] for term in vars(weights) if term != "frame")
    if category in _NATURAL_GROUPS:
        crop = (..., slice(margin, -margin or None), slice(margin, -margin or None))
        scale = normalization_scale(sample["target"], alpha=sample["sigma_alpha"], beta=sample["sigma_beta"])
        error = ((prediction[crop] - sample["target"][crop]) / scale[crop]).square()
        valid = sample["target_valid"][crop]
        count = valid.sum()
        record["single_scale"], record["single_scale_count"] = torch.where(valid, error, 0.).sum() / count, count
        record.update(_natural_hf_metrics(prediction, sample, margin))
    if category == "tilted_blinds_lca":
        record.update(_tilted_blinds_metrics(prediction, sample, margin))
    if category == "day_step_overshoot":
        record.update(_day_step_metrics(prediction, sample, margin))
    if category in ("flat_noise", "flat_noise_day", "flat_pressure"):
        record["flat_bands"], record["flat_counts"], fft_stats = _flat_bands(prediction, sample, category)
        record.update(fft_stats)
        record["flat_mse"], record["flat_mse_count"] = record["mse"], record["mse_count"]
    if category == "deep_dark":
        record["deep_mse"], record["deep_count"] = record["mse"], record["mse_count"]
        record.update(_deep_dark_bias(prediction, sample))
    if category == "independent_chroma":
        record["chroma"], record["chroma_count"] = _camera_chroma(
            prediction, sample, sample["target_valid"], "independent_chroma")
        record["gain"], record["gain_count"], record["overshoot"] = _projection_gain(
            prediction, sample, sample["target_valid"], "independent_chroma")
    if category == "occlusion":
        record["occlusion"], record["occlusion_count"] = _normalised_mse(
            prediction, sample, sample["occlusion_mask"] & sample["target_valid"], "occlusion")
        record["static"], record["static_count"] = _normalised_mse(
            prediction, sample, sample["static_mask"] & sample["target_valid"], "static")
    if category == "highlight":
        highlight = sample["highlight_mask"] & sample["target_valid"]
        observed = sample["observable_highlight"] & highlight
        observable = observed[:, (0, 2)] & observed[:, 1:2]
        record["highlight_chroma"], record["highlight_chroma_count"] = _camera_chroma(
            prediction, sample, observable, "highlight", sensor_space=True)
        white = _field(sample["white"], sample["target"], "white", sample["sample_id"])[:, 1]
        white_mask = sample["target_valid"][:, 1] & (sample["target"][:, 1] >= white)
        count = white_mask.sum()
        record["white_ratio"] = ((prediction[:, 1] >= .98 * white) & white_mask).sum() / count
        record["white_count"] = count
        possible = highlight[:, (0, 2)] & highlight[:, 1:2]
        record["observable_coverage"] = dict(zip(
            ("R-G", "B-G"), (observable.sum((0, 2, 3)) / possible.sum((0, 2, 3)).clamp_min(1)).unbind()))
    if category == "boundary":
        for name, (values, counts) in _boundary_statistics(prediction, sample).items():
            for color, value, count in zip("RGB", values.unbind(), counts.unbind()):
                key = f"{name}_{color}"
                record[key], record[key + "_count"] = value, count
    return record


def _read_records(entries):
    """Copy only scalar values, together, for one category."""
    pending = []

    def unpack(value, path, sample_id):
        if isinstance(value, torch.Tensor):
            leaf = next(pending_values)
            if path == "finite_output" and not leaf:
                raise ValidationError(f"nonfinite {role}_output sample={sample_id} gate={category}")
            if not math.isfinite(leaf):
                raise ValidationError(f"nonfinite metric or empty support sample={sample_id} gate={category}/{path} ({role})")
            return bool(leaf) if value.dtype == torch.bool else float(leaf) if value.is_floating_point() else int(leaf)
        if isinstance(value, dict):
            return {key: unpack(item, f"{path}/{key}" if path else key, sample_id)
                    for key, item in value.items()}
        if isinstance(value, list):
            return [unpack(item, path, sample_id) for item in value]
        return value

    def collect(value):
        if isinstance(value, torch.Tensor):
            pending.append(value.detach().float().reshape(()))
        elif isinstance(value, dict):
            for item in value.values():
                collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)

    for _, _, record in entries:
        collect(record)
    pending_values = iter(torch.stack(pending).tolist())
    result = []
    for sample, role, record in entries:
        category, sample_id = sample["category"], sample["sample_id"]
        converted = unpack(record, "", sample_id)
        for name, count in _counts(converted).items():
            if count <= 0:
                raise ValidationError(f"empty support sample={sample_id} gate={category}/{name} ({role})")
            if name in sample.get("baseline_counts", {}) and count != sample["baseline_counts"][name]:
                raise ValidationError(f"changed effective grid points sample={sample_id} gate={category}/{name} ({role})")
        result.append(converted)
    return result


def _pair_summary(candidate, baseline):
    candidate = np.asarray(candidate, dtype=np.float64)
    baseline = np.asarray(baseline, dtype=np.float64)
    if candidate.shape != baseline.shape or candidate.size == 0:
        raise ValidationError("paired gate arrays have different shapes")
    if not np.isfinite(candidate).all() or not np.isfinite(baseline).all():
        raise ValidationError("paired gate arrays contain nonfinite values")
    difference = candidate - baseline
    return dict(candidate=float(candidate.mean()), baseline=float(baseline.mean()),
                samples=int(candidate.size),
                paired_difference_stderr=(float(difference.std(ddof=1) / math.sqrt(candidate.size))
                                          if candidate.size > 1 else None))


def _counts(record):
    return dict({key: value for key, value in record.items() if key.endswith("_count")},
                **{f"band_{key}": value for key, value in record.get("flat_counts", {}).items()})


def _evidence(sample):
    return {key: sample[key] for key in (*KEYS, "source_origin", "full_size") if key in sample}


def _on_device(sample, device):
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in sample.items()}


def _compact(sample):
    keep = {*KEYS, "target", "target_valid", "camera_to_linear", "sigma_alpha", "sigma_beta", "white",
            "support_frames", "confidence_target", "confidence_valid", "offset_target_limited", "offset_valid",
            "highlight_mask", "observable_highlight", "occlusion_mask", "static_mask",
            "boundary8", "boundary2", "boundary_dark8"}
    for key in list(sample):
        if key in keep:
            sample[key] = sample[key].cpu()
        elif isinstance(sample[key], torch.Tensor) or key in ("motion", "registration_conditions", "structure", "metadata"):
            del sample[key]


def _stratified_pairs(real_pairs, quota):
    if quota == len(real_pairs):
        return list(enumerate(real_pairs))
    strata = {}
    for index, pair in enumerate(real_pairs):
        info = pair[0]["registration_info"]
        key = tuple(info[name] for name in ("light", "scene_family", "motion", "native_size"))
        strata.setdefault(key, []).append((index, pair))
    selected = []
    for depth in range(max(map(len, strata.values()))):
        for stratum in strata.values():
            if depth < len(stratum):
                selected.append(stratum[depth])
                if len(selected) == quota:
                    return sorted(selected, key=lambda item: item[0])


def _identity(validation):
    samples = []
    for sample in validation.samples:
        samples.append(dict(
            sample_id=sample["sample_id"], category=sample["category"],
            source_id=sample["source_id"], source_hash=sample["source_hash"],
            source_family=sample["source_family"], scene_family=sample.get("scene_family"),
            light=sample["light"], tensors=sample["tensor_hashes"],
            native_size=sample["native_size"], context=sample["context"],
            labels=_jsonable(sample.get("labels", {})),
            source_file=sample.get("source_file"), source_row=sample.get("source_row"),
            source_file_sha256=sample.get("source_file_sha256"),
            source_origin=sample.get("source_origin"), full_size=sample.get("full_size"),
            capture_address=sample.get("capture_address"),
            flat_level=sample.get("flat_level"), frequency_band=sample.get("frequency_band"),
            metadata=sample.get("identity_metadata"),
            simulator=sample.get("simulator"),
            registration_info=_jsonable(sample.get("registration_info")),
            baseline_metrics=sample["baseline_metrics"], baseline_counts=sample["baseline_counts"],
            fixture_evidence_geometry={key: sample.get("evidence", {}).get(key)
                                       for key in ("source_origin", "full_size")}))
    return dict(schema="n7-validation-identity-v1", config=_jsonable(validation.config),
                calibration_hashes=validation.calibration_hashes, samples=samples,
                frontend_build=validation.frontend_build,
                selectable=validation.selectable, device=str(validation.device),
                unconfigured_groups=list(validation.unconfigured_groups),
                loss_weights=asdict(validation.weights), loss_normalizers=validation.normalizers.to_dict())


@dataclass
class ValidationSet:
    samples: list[dict[str, Any]]
    config: dict[str, Any]
    device: torch.device
    selectable: bool
    calibration_hashes: dict[str, str]
    normalizers: LossNormalizers
    weights: LossWeights
    unconfigured_groups: tuple[str, ...] = ()
    frontend_build: str | None = None
    _manifest: dict = field(init=False, repr=False)

    def __post_init__(self):
        self._manifest = copy.deepcopy(_identity(self))

    def identity(self):
        return copy.deepcopy(self._manifest)

    @property
    def categories(self):
        return tuple(sorted({sample["category"] for sample in self.samples}))

    def __len__(self):
        return len(self.samples)

    def verify_integrity(self):
        if _identity(self) != self._manifest:
            raise ValidationError("validation identity changed after construction")
        for sample, receipt in zip(self.samples, self._manifest["samples"]):
            actual, expected = _tensor_receipts(sample), receipt["tensors"]
            fields = sorted(key for key in actual.keys() | expected.keys() if actual.get(key) != expected.get(key))
            if fields:
                raise ValidationError(f"validation tensor digest changed sample={sample['sample_id']} "
                                      f"gate={sample['category']} fields={', '.join(fields)}")


def _tensor_receipts(sample):
    result = {}
    for key, value in sample.items():
        if isinstance(value, torch.Tensor):
            result[key] = dict(sha256=hashlib.sha256(_tensor_bytes(value)).hexdigest(),
                               dtype=str(value.dtype), shape=list(value.shape))
        elif key == "evidence" and isinstance(value, dict):
            result[key] = _tensor_receipts(value)
    return result


def _check_config(values):
    def finite(value, name, low, high):
        if (type(value) not in (float, int) or not math.isfinite(value)
                or not low <= value <= high):
            raise ValidationError(f"invalid validation {name}: {value!r}")

    finite(values["registration_ratio"], "registration_ratio", 1, 2)
    finite(values["registration_epsilon"], "registration_epsilon", 0, 1e-6)
    finite(values["natural_single_scale_ratio"], "natural_single_scale_ratio", 0, 1)
    if values["natural_single_scale_ratio"] == 0:
        raise ValidationError("invalid validation natural_single_scale_ratio: must be positive")
    finite(values["boundary_limit"], "boundary_limit", 0, 1)
    finite(values["boundary_overshoot_limit"], "boundary_overshoot_limit", 0, 1)
    finite(values["boundary_dark_limit"], "boundary_dark_limit", 0, 1)
    finite(values["edge_grad_norm_ratio_limit"], "edge_grad_norm_ratio_limit", 1, 2)
    finite(values["day_step_overshoot_limit"], "day_step_overshoot_limit", 1e-6, 1)
    finite(values["day_step_min_sigma"], "day_step_min_sigma", 0, 20)
    finite(values["fft_prominence_limit"], "fft_prominence_limit", 1, 1000)
    finite(values["fft_carrier_limit"], "fft_carrier_limit", 1e-6, 255)
    finite(values["deep_dark_chroma_bias_limit"], "deep_dark_chroma_bias_limit", 1e-6, 1)
    generated = values["registered_valid_generated"]
    if generated is not None and (not values["registered_valid"] or not isinstance(generated, dict)
                                  or generated.keys() != {"path", "sha256"}
                                  or not isinstance(generated["path"], (str, Path)) or not generated["path"]):
        raise ValidationError("invalid validation registered_valid_generated: requires registered_valid, path and sha256")
    limits = values["boundary_absolute_limits"]
    if not isinstance(limits, dict) or set(limits) - {"boundary8", "boundary2", "boundary_outer"}:
        raise ValidationError("invalid boundary_absolute_limits bands")
    for name, value in limits.items():
        finite(value, name, -1, 0)
    quotas = [key for key in values if key.endswith("_samples") or key.endswith("_per_level")]
    quotas += ["batch_size"]
    if values["registered_pairs"] != "all":
        quotas += ["registered_pairs"]
    if not isinstance(values["natural_quota"], dict) or set(values["natural_quota"]) - set(_NATURAL_GROUPS):
        raise ValidationError("invalid validation natural_quota")
    for name, quota in [(name, values[name]) for name in quotas] + list(values["natural_quota"].items()):
        if type(quota) is not int or quota <= 0:
            raise ValidationError(f"invalid validation quota {name}: {quota!r}")
    for key, minimum, stride in (("native_size", 16, 16), ("context", 0, 8),
                                ("render_margin", 2, 1), ("margin", 0, 1), ("seed", 0, 1)):
        value = values[key]
        if type(value) is not int or value < minimum or value % stride:
            raise ValidationError(f"invalid validation {key}: {value!r}")
    for key in ("flat_levels", "flat_day_levels", "deep_dark_levels", "flat_pressure_level"):
        levels = (values[key],) if key == "flat_pressure_level" else values[key]
        if not isinstance(levels, (tuple, list)) or not levels:
            raise ValidationError(f"invalid validation {key}")
        for value in levels:
            finite(value, key, 1e-8, 1)
    large = values["native_512"]
    if (not isinstance(large, dict) or any(
            not isinstance(indices, (tuple, list))
            or any(type(index) is not int or index < 0 for index in indices)
            or len(indices) != len(set(indices)) for indices in large.values())):
        raise ValidationError("invalid validation native_512 indices")
    sizes = values["registered_native_sizes"]
    if sizes is not None and (not isinstance(sizes, (tuple, list)) or not sizes
                              or any(type(size) is not int or size < 16 or size % 16 for size in sizes)):
        raise ValidationError("invalid validation registered_native_sizes")
    weights = values["loss_weights"]
    names = LossWeights.__dataclass_fields__
    if not isinstance(weights, dict) or set(weights) - names.keys():
        raise ValidationError("invalid validation loss_weights")
    for name, value in weights.items():
        finite(value, f"loss_weights.{name}", 0, math.inf)
    loss_cal = values["loss_calibration"]
    if loss_cal is not None and (not isinstance(loss_cal, (str, Path)) or not str(loss_cal).strip()):
        raise ValidationError(f"invalid validation loss_calibration: {loss_cal!r}")
    if values["recipe"] not in ("default", "stress") or values["size"] not in ("S", "M", "L"):
        raise ValidationError("invalid validation simulator recipe or model size")
    if type(values["offset_correction"]) is not bool:
        raise ValidationError("invalid validation offset_correction")
    if "boundary_subband_limit" in values:
        raise ValidationError("boundary_subband_limit was replaced by boundary_absolute_limits")


def _capture_address(sample):
    seed = sample["metadata"].get("seed")
    if isinstance(seed, torch.Tensor):
        return int(seed.item()) if seed.numel() == 1 and seed.dtype == torch.int64 else None
    return seed


def _verify_registration(directory, sources, calibration, generated):
    try:
        result = pairs(directory, partition="valid")
        trusted = sources.trusted()
        if generated is not None:
            trusted.update(load_generated_sources(generated["path"], sha256=generated["sha256"]))
        elif any(sample["registration_info"]["source"]["family"] == "generated"
                 for pair in result for sample in pair):
            raise RegisteredError("generated sources require registered_valid_generated with path and SHA-256")
        verify_sources(directory, trusted)
    except (RegisteredError, OSError, KeyError, ValueError) as error:
        raise ValidationError(f"invalid registered_valid: {error}") from error
    capture_calibration = {key: value for key, value in calibration.items() if key != "loss.json"}
    failures = []
    builds = {}
    for pair in result:
        for sample in pair:
            entry = sample["registration_info"]
            declared = dict(entry["calibration_hashes"])
            builds.setdefault(declared.pop("frontend_build"), []).append(entry["sample_id"])
            differing = sorted(key for key in capture_calibration.keys() | declared.keys()
                               if capture_calibration.get(key) != declared.get(key))
            if differing:
                failures.append(f"{entry['sample_id']}: {', '.join(differing)}")
    if failures:
        raise ValidationError("registered calibration hash mismatch: " + "; ".join(failures))
    if len(builds) != 1:
        raise ValidationError(f"registered_valid requires a unique frontend_build: {builds}")
    return result, next(iter(builds))


def build_validation(config: dict, *, data_root, mixed_manifest, device) -> ValidationSet:
    """Freeze valid data, or explicit fixture samples, and cache geometry metrics.

    Fixture calibration lives in the batch's camera/noise fields and optional
    fixture.normalizers. fixture.sources can supply a small simulator and RGB.
    fixture.registered_pairs contains (frontend, model) assemble dictionaries.
    See evaluate for the process state restored on exit.
    """
    device = _device(device)
    with _numeric_scope(device):
        return _build_validation(config, data_root=data_root, mixed_manifest=mixed_manifest, device=device)


def _build_validation(config, *, data_root, mixed_manifest, device):
    if not isinstance(config, dict):
        raise ValidationError("validation config must be a dictionary")
    values = copy.deepcopy(DEFAULT_VALIDATION_CONFIG)
    if "registered_set" in config:
        raise ValidationError("registered_set was replaced by registered_valid")
    values.update(config)
    _check_config(values)
    device = _device(device)
    values["device"] = device.type
    if values.get("registered_valid") == "skip":
        raise ValidationError("registered_valid='skip' is no longer supported")
    if values["mode"] == "fixture":
        samples = _prepare_fixture(values, device)
        selectable = False
        fixture = values.pop("fixture")
        calibration_hashes = dict(fixture.get("calibration_hashes", {}))
        normalizers = LossNormalizers(**fixture.get("normalizers", {}))
        unconfigured = tuple(group for group in _NATURAL_GROUPS
                             if group not in {sample["category"] for sample in samples})
    elif values["mode"] == "formal":
        if "fixture" in values:
            raise ValidationError("formal validation cannot use fixture samples")
        groups = values["natural_groups"]
        if (not isinstance(groups, (tuple, list)) or not groups or any(group not in _NATURAL_GROUPS for group in groups)
                or len(set(groups)) != len(groups)):
            raise ValidationError("natural_groups must contain distinct named validation groups")
        if values["registration_provider"] not in ("ideal", "model", "subpixel_clean"):
            raise ValidationError("synthetic validation requires ideal, model, or subpixel_clean registration; supply frontend pairs via registered_valid")
        for group in groups:
            if group not in values["natural_quota"]:
                raise ValidationError(f"invalid validation quota {group}: missing")
        loss_cal = values.get("loss_calibration")
        loss_path = Path(loss_cal) if loss_cal is not None else (_CALIBRATION_ROOT / "loss.json")
        calibration_hashes = _calibration_hashes(loss_path=loss_path) if loss_cal is not None else _calibration_hashes()
        normalizers = LossNormalizers.from_json(loss_path)
        try:
            sources = _NaturalSources(values, data_root, mixed_manifest)
        except (OSError, ValueError, KeyError) as error:
            raise ValidationError(f"invalid formal validation data: {error}") from error
        values["source_manifest_sha256"] = sources.manifest_hash
        samples = []
        unconfigured = tuple(group for group in _NATURAL_GROUPS if group not in values["natural_groups"])
        selectable = not unconfigured
    else:
        raise ValidationError(f"unknown validation mode {values['mode']}")
    frontend_build = None
    if values.get("registered_valid") is not None:
        if values["mode"] == "fixture":
            raise ValidationError("fixture registration pairs must be supplied in memory")
        real_pairs, frontend_build = _verify_registration(
            values["registered_valid"], sources, calibration_hashes, values["registered_valid_generated"])
        values["registered_index_sha256"] = sha256(Path(values["registered_valid"]) / "index.json")
        wanted = len(real_pairs) if values.get("registered_pairs") == "all" else values["registered_pairs"]
        if type(wanted) is not int or wanted <= 0:
            raise ValidationError(f"invalid registered_pairs quota: {wanted}")
        if len(real_pairs) < wanted:
            raise ValidationError(f"registered_valid has {len(real_pairs)} pairs, requires {wanted}")
        allowed_sizes = set(values["registered_native_sizes"] or [values["native_size"]])
        for pair_index, (frontend, model) in _stratified_pairs(real_pairs, wanted):
            for side, item in (("frontend", frontend), ("model", model)):
                info, meta = item["registration_info"], item["metadata"]
                size = info["native_size"]
                observed = size + 2 * values["context"]
                if (size not in allowed_sizes or item["raw"].shape[-2:] != (observed, observed)
                        or tuple(meta.get("core_origin", ())) != (values["context"],) * 2):
                    raise ValidationError(f"registered dimensions differ sample={info['sample_id']} gate=registration_real")
                item["category"] = "registration_real"
                seed = _capture_address(item)
                geometry = SimulatorConfig(native_size=size, context=values["context"], full_size=item["full_size"])
                if not is_validation_address(seed) or tuple(item["source_origin"]) != roi_origin(int(seed), geometry):
                    raise ValidationError(f"registered validation ROI differs sample={info['sample_id']} gate=registration_real")
                item["sample_id"] = _sample_id(f"registration_real_{side}", pair_index)
                item["capture_address"] = str(seed)
                item.update(source_id=info["source"]["id"], source_family=info["source"]["family"],
                            source_hash=info["source"]["sha256"], light=info["light"])
                item["identity_metadata"] = _jsonable(item["metadata"])
                _compact(item)
                samples.append(item)
    else:
        selectable = False
    if values["mode"] == "formal":
        try:
            samples = _prepare_formal(values, sources, device) + samples
        except (OSError, ValueError, KeyError) as error:
            raise ValidationError(f"invalid formal validation data: {error}") from error
    if not samples:
        raise ValidationError("validation set is empty")
    ids = [sample["sample_id"] for sample in samples]
    if not all(map(is_validation_address, ids)):
        raise ValidationError(f"non-validation sample addresses: {[value for value in ids if not is_validation_address(value)]}")
    if len(ids) != len(set(ids)):
        raise ValidationError("duplicate validation sample IDs")
    weights = LossWeights(**values["loss_weights"])
    values["loss_normalizers"] = normalizers.to_dict()
    base = None
    with ExitStack() as cleanup:
        for stored in samples:
            sample = _on_device(stored, device)
            sample["context"] = values["context"] if values["mode"] == "formal" else sample.get("context", 0)
            sample.setdefault("native_size", sample["raw"].shape[-1] - 2 * sample["context"])
            _validate_sample_contract(sample)
            model_output = None
            if "fixture_baseline_output" in sample:
                baseline = sample.pop("fixture_baseline_output")
            else:
                if base is None:
                    base = _base_model(values, device)
                    cleanup.callback(_restore_model, _snapshot_model(base))
                    base.eval()
                model_output = _forward_fp32(base, _evidence(sample), device)
                baseline = model_output["physical"]
            reference = _metric_record(baseline, sample, normalizers=normalizers, weights=weights,
                                       output=model_output, margin=values["margin"])
            sample["baseline_metrics"], = _read_records([(sample, "baseline", reference)])
            sample["baseline_counts"] = _counts(sample["baseline_metrics"])
            sample.setdefault("identity_metadata", _jsonable(sample.get("metadata", {})))
            if values["mode"] == "formal":
                _compact(sample)
            stored.update(sample)
            stored.pop("fixture_baseline_output", None)
            stored["tensor_hashes"] = _tensor_receipts(stored)
    return ValidationSet(samples=samples, config=values, device=device, selectable=selectable,
                         calibration_hashes=calibration_hashes, normalizers=normalizers,
                         weights=weights, unconfigured_groups=unconfigured, frontend_build=frontend_build)


def _snapshot_model(model):
    registrations = [
        (module, module.training, dict(module._parameters), dict(module._buffers),
         dict(module._modules), set(module._non_persistent_buffers_set))
        for module in model.modules()
    ]
    tensors = [(value, value.detach().clone(), value.requires_grad)
               for value in (*model.parameters(), *model.buffers())]
    return registrations, tensors


def _restore_model(snapshot):
    registrations, tensors = snapshot
    for module, training, parameters, buffers, children, nonpersistent in registrations:
        for table, original in ((module._parameters, parameters), (module._buffers, buffers),
                                (module._modules, children), (module._non_persistent_buffers_set, nonpersistent)):
            table.clear()
            table.update(original)
        module.training = training
    with torch.no_grad():
        for value, original, requires_grad in tensors:
            if (value.shape, value.dtype, value.device) != (original.shape, original.dtype, original.device):
                value.data = original
            elif _tensor_bytes(value) != _tensor_bytes(original):
                value.copy_(original)
            if value.requires_grad != requires_grad:
                value.requires_grad_(requires_grad)


def _snapshot_rng(device):
    state = dict(torch=torch.get_rng_state(), python=random.getstate(), numpy=np.random.get_state())
    if device.type == "cuda":
        index = torch.cuda.current_device() if device.index is None else device.index
        state["cuda"] = index, torch.cuda.get_rng_state(index)
    if device.type == "mps":
        state["mps"] = torch.mps.get_rng_state()
    return state


def _restore_rng(state):
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    if "cuda" in state:
        index, rng = state["cuda"]
        torch.cuda.set_rng_state(rng, index)
    if "mps" in state:
        torch.mps.set_rng_state(state["mps"])


@contextmanager
def _preserve_rng(device):
    state = _snapshot_rng(device)
    try:
        yield
    finally:
        _restore_rng(state)


@contextmanager
def _numeric_scope(device):
    dtype = torch.get_default_dtype()
    cudnn = torch.backends.cudnn
    mkldnn = torch.backends.mkldnn
    flags = cudnn.enabled, cudnn.benchmark, cudnn.deterministic, mkldnn.enabled
    with _preserve_rng(device), torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
        torch.set_default_dtype(torch.float32)
        try:
            yield
        finally:
            torch.set_default_dtype(dtype)
            cudnn.enabled, cudnn.benchmark, cudnn.deterministic, mkldnn.enabled = flags


def _record_summary(records, samples):
    """Summarize the same scalar metrics for candidate and ablation."""
    reference = [sample["baseline_metrics"] for sample in samples]
    item = {}
    for key, value in records[0].items():
        if isinstance(value, float) and key in reference[0]:
            item[key] = _pair_summary([row[key] for row in records], [row[key] for row in reference])
    item["loss"] = {key: _pair_summary([row["loss"][key] for row in records],
                                      [row["loss"][key] for row in reference])
                    for key in reference[0]["loss"]}
    if "flat_bands" in records[0]:
        item["bands"] = {
            band: {component: _pair_summary(
                [row["flat_bands"][band][component] for row in records],
                [row["flat_bands"][band][component] for row in reference])
                for component in _COMPONENTS}
            for band in _BANDS}
    if "observable_coverage" in records[0]:
        item["observable_coverage"] = {
            key: float(np.mean([row["observable_coverage"][key] for row in records]))
            for key in records[0]["observable_coverage"]}
    if "overshoot" in item:
        item["overshoot_fraction"] = item.pop("overshoot")
    item["samples"] = len(records)
    return item


def _group_records(records, samples):
    groups = {}
    for record, sample in zip(records, samples):
        groups.setdefault(sample["category"], []).append((record, sample))
    result = {}
    for category, group in groups.items():
        measurements, rows = zip(*group)
        item = _record_summary(measurements, rows)
        item["by_sample"] = {record["sample_id"]: record for record in measurements}
        for dimension, key in (("light", "light"), ("source", "source_id"), ("frequency", "frequency_band"),
                               ("level", "flat_level"), ("registration", "registration"),
                               ("family", "scene_family")):
            strata = {}
            for record, sample in group:
                value = sample.get(key)
                if key in ("registration", "scene_family") and value is None:
                    value = sample.get("registration_info", {}).get(key)
                if value is not None:
                    strata.setdefault(str(value), []).append((record, sample))
            if strata:
                item[f"by_{dimension}"] = {key: _record_summary(*zip(*subset))
                                           for key, subset in strata.items()}
        result[category] = item
    return result


def _pair_gate(name, records, references, key, criterion, *, count=None, factor=1., offset=0.,
               limit=None, per_sample=False, adaptive_limit=None, aggregate_limit=None):
    candidate = [record[key] for record in records]
    baseline = [reference[key] for reference in references]
    summary = _pair_summary(candidate, baseline)
    if adaptive_limit is not None:
        limits = [adaptive_limit(value) for value in baseline]
    elif limit is not None:
        limits = [limit] * len(baseline)
    else:
        limits = [factor * value + offset for value in baseline]
    compare = {"<": np.less, "<=": np.less_equal, ">=": np.greater_equal}[criterion]
    mean_limit = float(np.mean(limits)) if aggregate_limit is None else aggregate_limit(summary["baseline"])
    if per_sample:
        passed = compare(candidate, limits).all()
    else:
        passed = compare(summary["candidate"], mean_limit)
    summary["passed"] = bool(passed)
    count = count or key + "_count"
    summary.update(name=name, criterion=criterion, value=summary["candidate"],
                   reference=summary["baseline"], limit=mean_limit,
                   valid_grid_points=sum(record[count] for record in records),
                   scope="each_sample" if per_sample else "sample_mean",
                   by_sample=[dict(sample_id=record.get("sample_id"), value=value, reference=reference,
                                   limit=threshold, valid_grid_points=record[count])
                              for record, value, reference, threshold in zip(records, candidate, baseline, limits)])
    return summary


def _forward_fp32(pipeline, inputs, device):
    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
        return pipeline(inputs)


def _forward_batches(pipeline, validation):
    if validation.config["mode"] == "fixture":
        for sample in validation.samples:
            yield sample, _forward_fp32(pipeline, sample.get("evidence", sample), validation.device)
        return
    grouped = {}
    for sample in validation.samples:
        evidence = _evidence(sample)
        shape = (tuple(sample["raw"].shape), sample.get("source_origin"), sample.get("full_size"))
        grouped.setdefault((sample["category"], shape), []).append((sample, evidence))
    size = validation.config["batch_size"]
    for group in grouped.values():
        for start in range(0, len(group), size):
            section = group[start:start + size]
            evidence = {key: torch.cat([row[key] for _, row in section]).to(validation.device)
                        if key in KEYS else value for key, value in section[0][1].items()}
            result = _forward_fp32(pipeline, evidence, validation.device)
            if not isinstance(result, dict):
                raise ValidationError(f"invalid pipeline output sample={section[0][0]['sample_id']}")
            for index, (sample, _) in enumerate(section):
                yield _on_device(sample, validation.device), {
                    key: value[index:index + 1] for key, value in result.items()
                    if isinstance(value, torch.Tensor)}


def evaluate(pipeline, validation: ValidationSet, *, weights_identity, context=None, render_margin=None) -> dict:
    """Evaluate FP32 weights without gradients or autocast.

    Training may only use ``eligible`` to write best.pt. ``passed`` and
    ``selectable`` are diagnostic. Registration gates compare paired sample
    means. ``literal_ratio`` is their quotient (None for zero model error).
    The ratio tolerance is capped at 1% of the model-side error, using the
    model mean for the gate and each model sample for ``pairs_over_ratio``.

    Restores module modes, parameters and buffers, Python/NumPy/CPU Torch RNGs,
    the evaluation device RNG, grad mode, default dtype, cuDNN enabled,
    benchmark and deterministic flags, and MKLDNN enabled. Independent
    generators, concurrent threads and DataLoader workers are out of scope.
    """
    if not _has_weight_branch(weights_identity):
        raise ValidationError("weights_identity must be a dictionary with branch='ema' or 'raw'")
    with _numeric_scope(validation.device):
        return _evaluate(pipeline, validation, weights_identity, context, render_margin)


def _eligibility(selectable, passed, score, identity, digest):
    reasons = []
    if not selectable:
        reasons.append("validation_not_selectable")
    if not passed:
        reasons.append("gates_failed")
    if score is None or not math.isfinite(score):
        reasons.append("score_not_finite")
    if not _has_weight_branch(identity) or not digest:
        reasons.append("weights_identity_incomplete")
    return reasons


def _has_weight_branch(identity):
    branch = identity.get("branch") if isinstance(identity, dict) else None
    return isinstance(branch, str) and branch in ("ema", "raw")


def _evaluate(pipeline, validation, weights_identity, context, render_margin):
    started = time.perf_counter()
    validation.verify_integrity()
    integrity_seconds = time.perf_counter() - started
    for key, supplied in (("context", context), ("render_margin", render_margin)):
        actual = getattr(pipeline, key, getattr(getattr(pipeline, "config", None), key, None))
        if actual is not None and supplied is not None and actual != supplied:
            raise ValidationError(f"pipeline {key} {actual} differs from supplied {supplied}")
        value = actual if supplied is None else supplied
        if value is None and validation.config["mode"] == "formal":
            raise ValidationError(f"formal evaluation requires pipeline {key}")
        if value is not None and value != validation.config[key]:
            raise ValidationError(f"pipeline {key} {value} differs from validation {validation.config[key]}")
    state = pipeline.state_dict()
    if any(value.is_floating_point() and value.dtype != torch.float32 for value in state.values()):
        raise ValidationError("validation requires FP32 floating model parameters and buffers")
    evaluated_hash = weights_sha256(state)
    model_snapshot = _snapshot_model(pipeline)
    pending = {}
    try:
        pipeline.eval()
        for sample, result in _forward_batches(pipeline, validation):
            if not isinstance(result, dict) or "output" not in result or "physical" not in result:
                raise ValidationError(f"pipeline output contract failed sample={sample['sample_id']}")
            candidate, physical = result["output"], result["physical"]
            options = dict(normalizers=validation.normalizers, weights=validation.weights,
                           output=result, margin=validation.config["margin"])
            record = _metric_record(candidate, sample, **options)
            record.update(sample_id=sample["sample_id"], category=sample["category"], light=sample["light"],
                          source_id=sample["source_id"], source_family=sample["source_family"])
            physical_record = _metric_record(physical, sample, **options)
            physical_record.update(sample_id=sample["sample_id"], category=sample["category"],
                                   light=sample["light"], source_id=sample["source_id"],
                                   source_family=sample["source_family"])
            entries = pending.setdefault(sample["category"], [])
            identity = {key: sample[key] for key in ("category", "sample_id", "baseline_counts")}
            entries.extend(((identity, "candidate", record), (identity, "checkpoint_physical", physical_record)))
        if weights_sha256(pipeline.state_dict()) != evaluated_hash:
            raise ValidationError("evaluation changed model weights or persistent buffers")
    finally:
        _restore_model(model_snapshot)
    records, physical_records = {}, {}
    for entries in pending.values():
        for (_, role, _), record in zip(entries, _read_records(entries)):
            target = records if role == "candidate" else physical_records
            target[record["sample_id"]] = record
    records = [records[sample["sample_id"]] for sample in validation.samples]
    physical_records = [physical_records[sample["sample_id"]] for sample in validation.samples]

    metrics = _group_records(records, validation.samples)

    gates = {}
    prominence_limit = validation.config["fft_prominence_limit"]
    carrier_limit = validation.config["fft_carrier_limit"]
    for category in ("flat_noise", "flat_noise_day"):
        flat_records = [record for record in records if record["category"] == category]
        flat_refs = [sample["baseline_metrics"] for sample in validation.samples
                     if sample["category"] == category]
        gates[category] = _flat_noise_gate(
            flat_records, flat_refs, prominence_limit=prominence_limit, carrier_limit=carrier_limit)

    deep_records = [record for record in records if record["category"] == "deep_dark"]
    deep_refs = [sample["baseline_metrics"] for sample in validation.samples
                 if sample["category"] == "deep_dark"]
    if deep_records:
        bias_limit = validation.config["deep_dark_chroma_bias_limit"]
        mse_gate = _pair_gate("deep_dark", deep_records, deep_refs, "deep_mse", "<", count="deep_count")
        rg_bias = _signed_bias_gate("deep_rg_bias", deep_records, deep_refs, "deep_rg_bias",
                                    limit=bias_limit, count="deep_bias_count")
        bg_bias = _signed_bias_gate("deep_bg_bias", deep_records, deep_refs, "deep_bg_bias",
                                    limit=bias_limit, count="deep_bias_count")
        gates["deep_dark"] = dict(
            mse_gate,
            mse_passed=mse_gate["passed"],
            rg_bias=rg_bias,
            bg_bias=bg_bias,
            passed=mse_gate["passed"] and rg_bias["passed"] and bg_bias["passed"],
        )
    else:
        gates["deep_dark"] = dict(passed=False, reason="unconfigured")

    independent_records = [record for record in records if record["category"] == "independent_chroma"]
    independent_refs = [sample["baseline_metrics"] for sample in validation.samples
                        if sample["category"] == "independent_chroma"]
    if independent_records:
        gates["independent_chroma"] = dict(
            chroma=_pair_gate("chroma", independent_records, independent_refs, "chroma", "<="),
            gain=_pair_gate("gain", independent_records, independent_refs, "gain", ">="))
        gates["independent_chroma"]["passed"] = all(item["passed"] for item in gates["independent_chroma"].values())
    else:
        gates["independent_chroma"] = dict(passed=False, reason="unconfigured")

    occ_records = [record for record in records if record["category"] == "occlusion"]
    occ_refs = [sample["baseline_metrics"] for sample in validation.samples
                if sample["category"] == "occlusion"]
    if occ_records:
        gates["occlusion"] = dict(
            occlusion=_pair_gate("occlusion", occ_records, occ_refs, "occlusion", "<="),
            static=_pair_gate("static", occ_records, occ_refs, "static", "<="))
        gates["occlusion"]["passed"] = all(item["passed"] for item in gates["occlusion"].values())
    else:
        gates["occlusion"] = dict(passed=False, reason="unconfigured")

    highlight_records = [record for record in records if record["category"] == "highlight"]
    highlight_refs = [sample["baseline_metrics"] for sample in validation.samples
                      if sample["category"] == "highlight"]
    if highlight_records:
        gates["highlight"] = dict(
            highlight_chroma=_pair_gate("highlight_chroma", highlight_records, highlight_refs,
                                        "highlight_chroma", "<="),
            white_ratio=_pair_gate("white_ratio", highlight_records, highlight_refs,
                                   "white_ratio", ">=", count="white_count"))
        gates["highlight"]["passed"] = all(item["passed"] for item in gates["highlight"].values())
    else:
        gates["highlight"] = dict(passed=False, reason="unconfigured")

    boundary_records = [record for record in records if record["category"] == "boundary"]
    boundary_refs = [sample["baseline_metrics"] for sample in validation.samples
                     if sample["category"] == "boundary"]
    if boundary_records:
        gates["boundary"] = {}
        offset = validation.config["boundary_limit"]
        overshoot = validation.config["boundary_overshoot_limit"]
        dark_limit = validation.config["boundary_dark_limit"]
        for color in "RGB":
            for band in ("boundary8", "boundary2"):
                key = f"{band}_{color}"
                gates["boundary"][key] = _pair_gate(
                    key, boundary_records, boundary_refs, key, ">=", offset=-offset, per_sample=True)
            for band, limit in validation.config["boundary_absolute_limits"].items():
                key = f"{band}_{color}"
                name = f"{key}_absolute"
                gates["boundary"][name] = _pair_gate(
                    name, boundary_records, boundary_refs, key, ">=", limit=limit, per_sample=True)
            for band in ("boundary2", "boundary_outer"):
                key = f"{band}_{color}"
                name = f"{key}_overshoot"
                gates["boundary"][name] = _pair_gate(
                    name, boundary_records, boundary_refs, key, "<=", per_sample=True,
                    adaptive_limit=lambda baseline: max(overshoot, baseline + offset))
            for side in ("bright", "dark"):
                key = f"{side}_boundary_mse_{color}"
                gates["boundary"][key] = _pair_gate(
                    key, boundary_records, boundary_refs, key, "<=", per_sample=True)
            band = f"dark_boundary8_{color}"
            for suffix, criterion, threshold in (
                ("upper", "<=", lambda baseline: max(dark_limit, baseline + offset)),
                ("lower", ">=", lambda baseline: min(-dark_limit, baseline - offset)),
            ):
                name = f"{band}_{suffix}"
                gates["boundary"][name] = _pair_gate(
                    name, boundary_records, boundary_refs, band, criterion, per_sample=True,
                    adaptive_limit=threshold)
        gates["boundary"]["passed"] = all(value["passed"] for value in gates["boundary"].values())
    else:
        gates["boundary"] = dict(passed=False, reason="unconfigured")

    real_pairs = {}
    for record, sample in zip(records, validation.samples):
        if sample["category"] == "registration_real":
            info = sample.get("registration_info")
            if not info:
                raise ValidationError(f"missing registration pair sample={sample['sample_id']} gate=registration_real")
            real_pairs.setdefault(info["pair"], {})[info["registration"]] = (record, sample)
    if real_pairs:
        frontend, model, real_reference, model_reference = [], [], [], []
        for pair, sides in real_pairs.items():
            if set(sides) != {"frontend", "model"}:
                raise ValidationError(f"missing registered side pair={pair} gate=registration_real")
            frontend_record, frontend_sample = sides["frontend"]
            model_record, model_sample = sides["model"]
            frontend.append(frontend_record)
            model.append(model_record)
            real_reference.append(frontend_sample["baseline_metrics"])
            model_reference.append(model_sample["baseline_metrics"])
        real_gate = _pair_gate("real_vs_geometry", frontend, real_reference, "mse", "<")
        ratio = validation.config["registration_ratio"]
        epsilon = validation.config["registration_epsilon"]

        def ratio_limit(model_error):
            return ratio * model_error + min(epsilon, .01 * model_error)

        model_gate = _pair_gate("real_vs_model", frontend, model, "mse", "<=",
                                adaptive_limit=ratio_limit, aggregate_limit=ratio_limit)
        gates["registration_real"] = dict(
            passed=real_gate["passed"] and model_gate["passed"], real=real_gate, real_vs_model=model_gate,
            literal_ratio=(model_gate["value"] / model_gate["reference"] if model_gate["reference"] else None),
            pairs_over_ratio=sum(row["value"] > row["limit"] for row in model_gate["by_sample"]),
            model=_pair_summary([record["mse"] for record in model],
                                [record["mse"] for record in model_reference]))
    else:
        gates["registration_real"] = dict(passed=False, reason="unconfigured")

    grad_norm_limit = validation.config["edge_grad_norm_ratio_limit"]
    blinds_records = [record for record in records if record["category"] == "tilted_blinds_lca"]
    blinds_refs = [sample["baseline_metrics"] for sample in validation.samples
                   if sample["category"] == "tilted_blinds_lca"]
    gates["tilted_blinds_lca"] = _tilted_blinds_gate(
        blinds_records, blinds_refs, grad_norm_limit=grad_norm_limit,
        prominence_limit=prominence_limit, carrier_limit=carrier_limit)

    step_records = [record for record in records if record["category"] == "day_step_overshoot"]
    step_refs = [sample["baseline_metrics"] for sample in validation.samples
                 if sample["category"] == "day_step_overshoot"]
    gates["day_step_overshoot"] = _day_step_overshoot_gate(
        step_records, step_refs,
        overshoot_limit=validation.config["day_step_overshoot_limit"],
        min_sigma=validation.config["day_step_min_sigma"])

    natural_weights = {"natural_linear_day": 1 / 3, "natural_linear_night": 1 / 3,
                       "natural_srgb_day": 1 / 6, "natural_srgb_night": 1 / 6}
    single_scale_ratio = validation.config["natural_single_scale_ratio"]
    groups, natural_gates, large = {}, {}, []
    for group, weight in natural_weights.items():
        rows = [(record, sample) for record, sample in zip(records, validation.samples) if record["category"] == group]
        values = {record["sample_id"]: record["score"] for record, _ in rows}
        if values:
            groups[group] = dict(score=float(np.mean(list(values.values()))), samples=len(values), weight=weight,
                                 by_sample=values)
        natural_gates[group] = _natural_gate(group, rows, single_scale_ratio, grad_norm_limit=grad_norm_limit)
        large.extend((record, sample) for record, sample in rows if sample["native_size"] == 512)
    score = (sum(item["score"] * item["weight"] for item in groups.values())
             if len(groups) == 4 else None)
    natural_gates["native_512"] = _natural_gate("native_512", large, single_scale_ratio, grad_norm_limit=grad_norm_limit)
    gates["natural_validation"] = dict(
        passed=all(row["passed"] for row in natural_gates.values()), groups=natural_gates)
    quality_gates = ("flat_noise", "flat_noise_day", "deep_dark", "independent_chroma", "occlusion",
                     "highlight", "boundary", "tilted_blinds_lca", "day_step_overshoot",
                     "registration_real", "natural_validation")
    passed = all(gates[name]["passed"] for name in quality_gates)
    reasons = _eligibility(validation.selectable, passed, score, weights_identity, evaluated_hash)
    return dict(metrics=metrics, gates=gates, score=score, score_groups=groups, passed=passed,
                selectable=validation.selectable, registered_available=bool(real_pairs),
                unconfigured_groups=list(validation.unconfigured_groups),
                eligible=not reasons, ineligible_reasons=reasons, evaluated_weights_sha256=evaluated_hash,
                weights_identity=weights_identity, validation_identity=validation.identity(),
                checkpoint_physical=dict(metrics=_group_records(physical_records, validation.samples),
                                         participates_in_selection=False),
                integrity_seconds=integrity_seconds, timing_seconds=time.perf_counter() - started)


def _flat_noise_gate(flat_records, flat_refs, *, prominence_limit=6.0, carrier_limit=0.35):
    if not flat_records:
        return dict(passed=False, reason="unconfigured")
    flat_gate = {}
    for band in _BANDS:
        for component in _COMPONENTS:
            key = f"{band}_{component}"
            factor = .5 if band == "fine" or (band == "coarse" and component != "luma") else 1.
            flat_gate[key] = _pair_gate(
                key, [{"value": record["flat_bands"][band][component],
                       "value_count": record["flat_counts"][band],
                       "sample_id": record["sample_id"]} for record in flat_records],
                [{"value": reference["flat_bands"][band][component],
                  "value_count": reference["flat_counts"][band],
                  "sample_id": ""} for reference in flat_refs], "value", "<", factor=factor)
    flat_gate["mse"] = _pair_gate("flat_mse", flat_records, flat_refs, "flat_mse", "<",
                                  per_sample=True)
    flat_gate["fft_prominence"] = _pair_gate(
        "fft_prominence", flat_records, flat_refs, "fft_prominence", "<=",
        limit=prominence_limit, count="fft_count", per_sample=True)
    flat_gate["fft_carrier"] = _pair_gate(
        "fft_carrier", flat_records, flat_refs, "fft_carrier", "<",
        limit=carrier_limit, count="fft_count", per_sample=True)
    flat_gate["passed"] = all(value["passed"] for value in flat_gate.values())
    return flat_gate


def _natural_gate(group, rows, ratio, *, grad_norm_limit=1.06):
    if not rows:
        return dict(passed=False, reason="unconfigured")
    records, samples = zip(*rows)
    references = [sample["baseline_metrics"] for sample in samples]
    main = _pair_gate(group, records, references, "score", "<", count="single_scale_count")
    single = _pair_gate(f"{group}_single_scale", records, references, "single_scale", "<=", factor=ratio)
    mean_base_hf_chroma = float(np.mean([reference["hf_chroma_error"] for reference in references]))
    if mean_base_hf_chroma > 1e-6:
        hf_chroma = _pair_gate(f"{group}_hf_chroma_error", records, references, "hf_chroma_error", "<",
                               count="hf_count")
    else:
        hf_chroma = _pair_gate(f"{group}_hf_chroma_error", records, references, "hf_chroma_error", "<=",
                               limit=1e-6, count="hf_count")
    corr_rows = [(record, reference) for record, reference in zip(records, references)
                 if record["hf_rgb_corr_correlated"]]
    if corr_rows:
        corr_records, corr_refs = zip(*corr_rows)
        corr_limit = lambda baseline: min(baseline, .90)
        hf_corr = _pair_gate(f"{group}_hf_rgb_corr", corr_records, corr_refs, "hf_rgb_corr", ">=",
                             count="hf_count", adaptive_limit=corr_limit, aggregate_limit=corr_limit)
        hf_corr["applicable"] = True
    else:
        hf_corr = dict(name=f"{group}_hf_rgb_corr", applicable=False, passed=True, samples=0)
    edge_rows = [(record, reference) for record, reference in zip(records, references)
                 if record["edge_sharpness_applicable"]]
    if edge_rows:
        edge_records, edge_refs = zip(*edge_rows)
        edge_limit = lambda baseline: min(baseline, 1.) - 1e-5
        edge_sharp = _pair_gate(f"{group}_edge_sharpness", edge_records, edge_refs, "edge_sharpness", ">=",
                                count="edge_sites", adaptive_limit=edge_limit, aggregate_limit=edge_limit)
        edge_sharp["applicable"] = True
        edge_grad_norm = _pair_gate(
            f"{group}_edge_grad_norm_ratio", edge_records, edge_refs, "edge_grad_norm_ratio", "<=",
            limit=grad_norm_limit, count="edge_sites")
        edge_grad_norm["applicable"] = True
        edge_sharp["grad_norm_ratio"] = edge_grad_norm
        edge_sharp["passed"] = edge_sharp["passed"] and edge_grad_norm["passed"]
    else:
        edge_grad_norm = dict(name=f"{group}_edge_grad_norm_ratio", applicable=False, passed=True, samples=0)
        edge_sharp = dict(name=f"{group}_edge_sharpness", applicable=False, passed=True, samples=0,
                          grad_norm_ratio=edge_grad_norm)
    passed = (main["passed"] and single["passed"] and hf_chroma["passed"]
              and hf_corr["passed"] and edge_sharp["passed"] and edge_grad_norm["passed"])
    return dict(main, passed=passed, main_passed=main["passed"], single_scale=single,
                hf_chroma_error=hf_chroma, hf_rgb_corr=hf_corr, edge_sharpness=edge_sharp,
                edge_grad_norm_ratio=edge_grad_norm)


def _tilted_blinds_gate(blinds_records, blinds_refs, *, grad_norm_limit=1.06,
                        prominence_limit=6.0, carrier_limit=0.35):
    if not blinds_records:
        return dict(passed=False, reason="unconfigured")
    mean_base_chroma = float(np.mean([ref["blinds_chroma_error"] for ref in blinds_refs]))
    chroma = (_pair_gate("blinds_chroma_error", blinds_records, blinds_refs, "blinds_chroma_error", "<",
                         count="blinds_hp_count")
              if mean_base_chroma > 1e-6 else
              _pair_gate("blinds_chroma_error", blinds_records, blinds_refs, "blinds_chroma_error", "<=",
                         limit=1e-6, count="blinds_hp_count"))
    mean_base_jaggy = float(np.mean([ref["blinds_jaggy_error"] for ref in blinds_refs]))
    jaggy = (_pair_gate("blinds_jaggy_error", blinds_records, blinds_refs, "blinds_jaggy_error", "<",
                        count="blinds_jaggy_count")
             if mean_base_jaggy > 1e-6 else
             _pair_gate("blinds_jaggy_error", blinds_records, blinds_refs, "blinds_jaggy_error", "<=",
                        limit=1e-6, count="blinds_jaggy_count"))
    sharp_rows = [(rec, ref) for rec, ref in zip(blinds_records, blinds_refs) if rec["blinds_sharpness_applicable"]]
    if sharp_rows:
        s_recs, s_refs = zip(*sharp_rows)
        sharp_limit = lambda baseline: min(baseline, 1.) - 1e-5
        sharp = _pair_gate("blinds_sharpness", s_recs, s_refs, "blinds_sharpness", ">=",
                           count="blinds_grad_count", adaptive_limit=sharp_limit, aggregate_limit=sharp_limit)
        sharp["applicable"] = True
        grad_norm = _pair_gate("blinds_grad_norm_ratio", s_recs, s_refs, "blinds_grad_norm_ratio", "<=",
                               limit=grad_norm_limit, count="blinds_grad_count", per_sample=True)
        grad_norm["applicable"] = True
        sharp["grad_norm_ratio"] = grad_norm
        sharp["passed"] = sharp["passed"] and grad_norm["passed"]
    else:
        grad_norm = dict(name="blinds_grad_norm_ratio", applicable=False, passed=True, samples=0)
        sharp = dict(name="blinds_sharpness", applicable=False, passed=True, samples=0,
                     grad_norm_ratio=grad_norm)
    bg_rows = [(rec, ref) for rec, ref in zip(blinds_records, blinds_refs) if rec["blinds_bg_applicable"]]
    if bg_rows:
        bg_recs, bg_refs = zip(*bg_rows)
        mean_base_bg = float(np.mean([ref["blinds_bg_ratio_error"] for ref in bg_refs]))
        if mean_base_bg > 1e-4:
            bg_ratio = _pair_gate("blinds_bg_ratio_error", bg_recs, bg_refs, "blinds_bg_ratio_error", "<",
                                  count="blinds_hp_count")
        else:
            bg_ratio = _pair_gate("blinds_bg_ratio_error", bg_recs, bg_refs, "blinds_bg_ratio_error", "<=",
                                  limit=1e-4, count="blinds_hp_count")
        bg_ratio["applicable"] = True
    else:
        bg_ratio = dict(name="blinds_bg_ratio_error", applicable=False, passed=True, samples=0)
    fft_prom = _pair_gate("fft_prominence", blinds_records, blinds_refs, "fft_prominence", "<=",
                          limit=prominence_limit, count="fft_count", per_sample=True)
    fft_car = _pair_gate("fft_carrier", blinds_records, blinds_refs, "fft_carrier", "<",
                         limit=carrier_limit, count="fft_count", per_sample=True)
    passed = (chroma["passed"] and jaggy["passed"] and sharp["passed"] and grad_norm["passed"]
              and bg_ratio["passed"] and fft_prom["passed"] and fft_car["passed"])
    return dict(passed=passed, chroma_error=chroma, jaggy_error=jaggy, sharpness=sharp,
                grad_norm_ratio=grad_norm, bg_ratio_error=bg_ratio,
                fft_prominence=fft_prom, fft_carrier=fft_car)


def _day_step_overshoot_gate(step_records, step_refs, *, overshoot_limit=0.035, min_sigma=4.0):
    if not step_records:
        return dict(passed=False, reason="unconfigured")
    bright = _pair_gate("day_step_bright_overshoot", step_records, step_refs, "day_step_bright_overshoot", "<=",
                        limit=overshoot_limit, count="day_step_count", per_sample=True)
    dark = _pair_gate("day_step_dark_undershoot", step_records, step_refs, "day_step_dark_undershoot", "<=",
                      limit=overshoot_limit, count="day_step_count", per_sample=True)
    cam_min = _pair_gate("day_step_camera_min_sigma", step_records, step_refs, "day_step_camera_min_sigma", ">=",
                         limit=-min_sigma, count="day_step_count", per_sample=True)
    passed = bright["passed"] and dark["passed"] and cam_min["passed"]
    return dict(passed=passed, bright_overshoot=bright, dark_undershoot=dark, camera_min_sigma=cam_min)


def _signed_bias_gate(name, records, references, key, *, limit, count):
    candidate = [record[key] for record in records]
    baseline = [reference[key] for reference in references]
    summary = _pair_summary(candidate, baseline)
    abs_mean = abs(summary["candidate"])
    summary["passed"] = bool(abs_mean <= limit)
    summary.update(
        name=name, criterion="|mean| <=", value=summary["candidate"], abs_value=abs_mean,
        reference=summary["baseline"], limit=limit,
        valid_grid_points=sum(record[count] for record in records),
        scope="sample_mean",
        by_sample=[dict(sample_id=record.get("sample_id"), value=value, reference=reference,
                        limit=limit, valid_grid_points=record[count])
                   for record, value, reference in zip(records, candidate, baseline)],
    )
    return summary
