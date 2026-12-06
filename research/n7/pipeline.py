"""Trainable evidence -> frame check -> unfold -> physical -> prior -> 2x RGB.

Network definitions have a single owner: reference.network. FrameCheck starts
with constant support confidence 0.99 and zero displacement corrections;
the reference frame remains exactly one/zero. A zero prior head leaves the weighted
physical image bitwise unchanged. frame_check=False gives purely geometric
reference unfolding, irrespective of front-end reliability.

The frame_gap blind spot is defined on the RESAMPLED reference grid. With
nonuniform flow, distinct cells can reuse a source sample; radiometric
lowpasses also share source samples. This is not a
guarantee of source-sample or correlated-noise independence. The measured
flat-field fusion variance is the actual gate.
"""
from __future__ import annotations

from dataclasses import asdict
from collections import OrderedDict
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from reference.network import FrameCheck, N7Config, Prior, SIZES

from .evidence import validate
from .normalize import (FRAME_LOWPASS_RADIUS, apply_residual, canonical_cfa_order, lowpass,
                        network_input, normalize, radiometric_scale, replicate_pad_2d)
from .unfold import fill, flow_at, gather, unfold

CONTRACT = "n7-camera-linear-2x-v5"
ROBUST_FLOW_CAUCHY_DELTA = 0.5
ROBUST_FLOW_ITERS = 5
TAYLOR_POS_SIGMA = 0.5


def _solve_weighted_affine(x, y, uv, weights):
    """Exact 3x3 symmetric cofactor solve for weighted 6-DOF affine flow (pure tensor ops)."""
    wn = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    a00 = wn.sum(dim=-1)
    a01 = (wn * x).sum(dim=-1)
    a02 = (wn * y).sum(dim=-1)
    a11 = (wn * x * x).sum(dim=-1) + 1e-8
    a12 = (wn * x * y).sum(dim=-1)
    a22 = (wn * y * y).sum(dim=-1) + 1e-8
    r0 = (wn[..., None] * uv).sum(dim=-2)
    r1 = ((wn * x)[..., None] * uv).sum(dim=-2)
    r2 = ((wn * y)[..., None] * uv).sum(dim=-2)
    c00 = a11 * a22 - a12 * a12
    c01 = a02 * a12 - a01 * a22
    c02 = a01 * a12 - a02 * a11
    c11 = a00 * a22 - a02 * a02
    c12 = a01 * a02 - a00 * a12
    c22 = a00 * a11 - a01 * a01
    inv_det = 1.0 / (a00 * c00 + a01 * c01 + a02 * c02).clamp_min(1e-24)
    k0 = (c00[..., None] * r0 + c01[..., None] * r1 + c02[..., None] * r2) * inv_det[..., None]
    k1 = (c01[..., None] * r0 + c11[..., None] * r1 + c12[..., None] * r2) * inv_det[..., None]
    k2 = (c02[..., None] * r0 + c12[..., None] * r1 + c22[..., None] * r2) * inv_det[..., None]
    return k0, k1, k2


def fit_robust_flow_model(flow, full_size, *, source_origin=(0, 0)):
    """Fit per-frame 6-DOF global 2D affine flow via redescending Cauchy-IRLS on the 16-px grid.

    Starts from the lower-Cauchy-cost candidate between OLS affine (exact on pure global
    pan/zoom/rotation) and zero-slope componentwise median (immune to high-leverage border
    moving objects), then refines with redescending Cauchy weights 1/(1+(r/delta)^2).
    Coordinates are normalized around the full-frame centre so tiles sharing a pre-fitted
    model evaluate the exact same global H_robust(x, y). Returns [B, F, 3, 2].
    """
    flow_f = flow.float()
    b, count, gh, gw, _ = flow_f.shape
    h_full, w_full = float(full_size[0]), float(full_size[1])
    scale = max(h_full, w_full, 1.0)
    cy, cx = 0.5 * h_full, 0.5 * w_full
    gy = torch.arange(gh, device=flow_f.device, dtype=flow_f.dtype)
    gx = torch.arange(gw, device=flow_f.device, dtype=flow_f.dtype)
    yn = (source_origin[0] + 16.0 * gy + 7.5 - cy) / scale
    xn = (source_origin[1] + 16.0 * gx + 7.5 - cx) / scale
    yy_n, xx_n = torch.meshgrid(yn, xn, indexing="ij")
    x = xx_n.reshape(1, 1, gh * gw)
    y = yy_n.reshape(1, 1, gh * gw)
    uv = flow_f.reshape(b, count, gh * gw, 2)
    inv_d2 = 1.0 / (ROBUST_FLOW_CAUCHY_DELTA ** 2)

    # Candidate A: OLS affine (exact 0 cost on arbitrary pure affine motion)
    k0_ols, k1_ols, k2_ols = _solve_weighted_affine(x, y, uv, flow_f.new_ones((b, count, gh * gw)))
    pred_ols = k0_ols[..., None, :] + k1_ols[..., None, :] * x[..., None] + k2_ols[..., None, :] * y[..., None]
    r2_ols = (uv - pred_ols).square().sum(dim=-1)
    cost_ols = torch.log1p(r2_ols * inv_d2).sum(dim=-1)

    # Candidate B: zero-slope componentwise median via sort (deterministic on CUDA/ROCm)
    k0_med = uv.sort(dim=-2).values[..., (gh * gw - 1) // 2, :]
    r2_med = (uv - k0_med[..., None, :]).square().sum(dim=-1)
    cost_med = torch.log1p(r2_med * inv_d2).sum(dim=-1)

    use_med = cost_med < cost_ols
    r2 = torch.where(use_med[..., None], r2_med, r2_ols)
    k0 = torch.where(use_med[..., None], k0_med, k0_ols)
    k1 = torch.where(use_med[..., None], torch.zeros_like(k1_ols), k1_ols)
    k2 = torch.where(use_med[..., None], torch.zeros_like(k2_ols), k2_ols)
    for _ in range(ROBUST_FLOW_ITERS):
        weights = 1.0 / (1.0 + r2 * inv_d2)
        k0, k1, k2 = _solve_weighted_affine(x, y, uv, weights)
        pred = k0[..., None, :] + k1[..., None, :] * x[..., None] + k2[..., None, :] * y[..., None]
        r2 = (uv - pred).square().sum(dim=-1)
    return torch.stack((k0, k1, k2), dim=-2)


def frame_inputs(evidence, *, origin=None, size=None, input_dtype=torch.float32):
    """Build [B,F,17,H/2,W/2] and phase observations using bilinear gathers.

    The three groups of four are ordered R, G on R's row, G on B's row, B,
    independently for each batch CFA. Other returned observations stay in
    physical phase order for the prior's auxiliary channels.

    0:4/4:8 are (warped support/reference - reference lowpass)/A. The lowpass
    is a valid-tap 9x9 box on each packed phase (radius 8 native pixels), with
    replicated true boundaries. Bbar is its four-phase mean; A=Bbar+2*sigma
    uses reference-frame phase-averaged noise. Radiance/noise rescaling
    (RAW,alpha,beta)->(k*RAW,k*alpha,k**2*beta) preserves all 17 features,
    apart from floating rounding and the degenerate 1e-16 variance floor.

    8:12 are differences divided by sqrt(v_ref + sum a_i**2*v_i). Each source
    v_i is evaluated at that tap's own source-frame lowpass, not a noisy centre
    reference value. We ignore noise covariance between taps: the propagation
    is an independent-noise approximation, not a correlated-noise model.

    Censored taps retain their bounds AND their differences: a clipped white
    versus a dark value is disagreement; equal bounds give zero difference.
    Invalid/outside taps are removed and interpolation weights renormalized.
    A phase without a valid reference/support pair is zero in all three groups.
    Channel 12 is reliability * mean(available_support_phase * valid_ref_phase),
    the paired intersection, including fractional interpolation availability.
    It is not a standalone validity or censor flag.
    Channels 13:15 are local flow-coherence cues evaluated at each cell centre:
    log1p(|nabla flow|) over +/-8 native pixels and log1p(|Delta flow|) over
    +/-16 native pixels, zeroed where no phase is paired.
    Channel 15 is the global rigid-motion outlier cue log1p(|flow - H_robust(x,y)|)
    using a pre-fitted full-frame 6-DOF Huber-IRLS affine model when supplied via
    evidence["flow_model"] (or fitted on the full window otherwise).
    Channel 16 is the Taylor gradient-uncertainty disagreement z_taylor,
    log1p(rms_paired(|diff| / sqrt(v_s + v_r + (0.5*|nabla I_ref|)^2))).

    origin/size optionally restrict the reference queries inside a larger
    source window. Noise lowpasses and flow stencils still read source context.
    """
    raw, kinds = evidence["raw"].float(), evidence["kinds"]
    b, count, h, w = raw.shape
    sh, sw = h // 2, w // 2
    source_origin = evidence.get("source_origin", (0, 0))
    origin = source_origin if origin is None else tuple(origin)
    size = (h, w) if size is None else tuple(size)
    cy, cx = ((q - s) // 2 for q, s in zip(origin, source_origin))
    ph, pw = size[0] // 2, size[1] // 2
    if (any(v % 2 for v in (*origin, *size)) or min(cy, cx) < 0
            or cy + ph > sh or cx + pw > sw):
        raise ValueError("Frame queries must be complete cells inside the source window")
    region = (slice(cy, cy + ph), slice(cx, cx + pw))
    packed = F.pixel_unshuffle(raw.flatten(0, 1)[:, None], 2)
    packed_kind = F.pixel_unshuffle(kinds.flatten(0, 1)[:, None], 2)
    expected = lowpass(packed, FRAME_LOWPASS_RADIUS, packed_kind <= 2)
    packed_ref_all = packed.reshape(b, count, 4, sh, sw)[:, 0]
    ref_valid_full = packed_kind.reshape(b, count, 4, sh, sw)[:, 0] <= 2
    ref_full = torch.where(ref_valid_full, packed_ref_all, 0.)
    # Compute reference spatial gradient squared on full source window before slicing to region (tile-exact).
    ref_pad = replicate_pad_2d(ref_full, (1, 1, 1, 1))
    val_pad = replicate_pad_2d(ref_valid_full.to(ref_full.dtype), (1, 1, 1, 1))
    dx_r = (ref_pad[..., 1:-1, 2:] - ref_full).square() * val_pad[..., 1:-1, 2:]
    dx_l = (ref_full - ref_pad[..., 1:-1, :-2]).square() * val_pad[..., 1:-1, :-2]
    wx = (val_pad[..., 1:-1, 2:] + val_pad[..., 1:-1, :-2]).clamp_min(1.0)
    dy_d = (ref_pad[..., 2:, 1:-1] - ref_full).square() * val_pad[..., 2:, 1:-1]
    dy_u = (ref_full - ref_pad[..., :-2, 1:-1]).square() * val_pad[..., :-2, 1:-1]
    wy = (val_pad[..., 2:, 1:-1] + val_pad[..., :-2, 1:-1]).clamp_min(1.0)
    grad_sq_ref = torch.where(ref_valid_full, 0.25 * ((dx_r + dx_l) / wx + (dy_d + dy_u) / wy), 0.)[..., region[0], region[1]]
    reference_kind = packed_kind.reshape(b, count, 4, sh, sw)[:, 0, :, region[0], region[1]]
    reference_valid = reference_kind <= 2
    reference = ref_full[..., region[0], region[1]]
    base = expected.reshape(b, count, 4, sh, sw)[:, 0, :, region[0], region[1]]
    alpha, beta = evidence["noise_alpha"].float(), evidence["noise_beta"].float()
    amplitude = radiometric_scale(base.mean(1, keepdim=True), alpha[:, 0].mean(1)[:, None, None, None],
                                  beta[:, 0].mean(1)[:, None, None, None])
    fields = evidence["flow"].float().flatten(0, 1)
    yy, xx = torch.meshgrid(torch.arange(ph, device=raw.device).float() * 2 + origin[0],
                            torch.arange(pw, device=raw.device).float() * 2 + origin[1], indexing="ij")
    values, availability, censored, differences, z_taylor_sq = [], [], [], [], []
    for p in range(4):
        py, px = divmod(p, 2)
        shift = flow_at(fields, xx + px, yy + py, origin=source_origin)
        # Compute global source positions first, so tiles round like a whole image.
        sx = (xx + px + shift[..., 0] - source_origin[1] - px) / 2
        sy = (yy + py + shift[..., 1] - source_origin[0] - py) / 2
        x0, y0 = sx.floor(), sy.floor()
        fx, fy = sx - x0, sy - y0
        plane, kind_plane = packed[:, p:p + 1], packed_kind[:, p:p + 1]
        variance_plane = (alpha[:, :, p].reshape(b * count, 1, 1, 1) * expected[:, p:p + 1].clamp_min(0)
                          + beta[:, :, p].reshape(b * count, 1, 1, 1))
        mass, total, clipped, propagated = (raw.new_zeros(b * count, ph, pw) for _ in range(4))
        for dx, dy, weight in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                               (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            ix, iy = x0 + dx, y0 + dy
            kind = gather(kind_plane, ix, iy)[:, 0]
            valid = (kind <= 2) & (ix >= 0) & (ix < sw) & (iy >= 0) & (iy < sh)
            share = weight * valid
            value = torch.where(valid, gather(plane, ix, iy)[:, 0], 0.)
            mass, total = mass + share, total + share * value
            clipped = clipped + share * ((kind == 1) | (kind == 2))
            propagated = propagated + share.square() * gather(variance_plane, ix, iy)[:, 0]
        denominator = mass.clamp_min(1e-6)
        value = (total / denominator).reshape(b, count, ph, pw)
        seen = mass.reshape(b, count, ph, pw)
        clipped = (clipped / denominator).reshape(b, count, ph, pw)
        source_var = (propagated / denominator.square()).reshape(b, count, ph, pw)
        base_p = base[:, None, p].clamp_min(0)
        sigma_base = (alpha[:, :1, p, None, None] * base_p + beta[:, :1, p, None, None]).clamp_min(1e-16).sqrt()
        ref_signal = torch.where(reference_kind[:, None, p] == 0,
                                 torch.minimum(base_p, reference[:, None, p].clamp_min(0) + 3.0 * sigma_base),
                                 base_p)
        ref_var = alpha[:, :1, p, None, None] * ref_signal + beta[:, :1, p, None, None]
        paired = (seen > 0) & reference_valid[:, None, p]
        raw_diff = value - reference[:, None, p]
        difference = torch.where(paired, raw_diff / (source_var + ref_var).clamp_min(1e-16).sqrt(), 0.)
        taylor_var = source_var + ref_var + (TAYLOR_POS_SIGMA ** 2) * grad_sq_ref[:, None, p]
        z_taylor_sq.append(torch.where(paired, raw_diff.square() / taylor_var.clamp_min(1e-16), 0.))
        values.append(torch.where(paired, (value - base[:, None, p]) / amplitude, 0.))
        availability.append(seen)
        censored.append(clipped)
        differences.append(difference)
    available = torch.stack(availability, 2)
    reliability = evidence["reliability"][..., region[0], region[1]].float().clamp(0, 1)
    paired = (available > 0) & reference_valid[:, None]
    ref_input = torch.where(paired, ((reference - base) / amplitude)[:, None], 0.)
    groups = torch.stack((network_input(torch.stack(values, 2), input_dtype), network_input(ref_input, input_dtype),
                          network_input(torch.stack(differences, 2), input_dtype)), 2)
    order = canonical_cfa_order(evidence["cfa"])
    groups = groups.gather(3, order[:, None, None, :, None, None].expand_as(groups)).flatten(2, 3)
    mask = (available * reference_valid[:, None]).mean(2)
    fx_c, fy_c = xx + .5, yy + .5
    f_center = flow_at(fields, fx_c, fy_c, origin=source_origin)
    f_dx = flow_at(fields, fx_c + 8., fy_c, origin=source_origin) - flow_at(fields, fx_c - 8., fy_c, origin=source_origin)
    f_dy = flow_at(fields, fx_c, fy_c + 8., origin=source_origin) - flow_at(fields, fx_c, fy_c - 8., origin=source_origin)
    grad_sq = f_dx.square().sum(-1) + f_dy.square().sum(-1)
    flow_grad = torch.log1p(torch.where(grad_sq > 0, grad_sq.clamp_min(1e-24).sqrt(), 0.)).reshape(b, count, 1, ph, pw)
    f_lap = (flow_at(fields, fx_c + 16., fy_c, origin=source_origin)
             + flow_at(fields, fx_c - 16., fy_c, origin=source_origin)
             + flow_at(fields, fx_c, fy_c + 16., origin=source_origin)
             + flow_at(fields, fx_c, fy_c - 16., origin=source_origin)
             - 4. * f_center)
    lap_sq = f_lap.square().sum(-1)
    flow_lap = torch.log1p(torch.where(lap_sq > 0, lap_sq.clamp_min(1e-24).sqrt(), 0.)).reshape(b, count, 1, ph, pw)
    has_paired = (mask > 0)[:, :, None]
    flow_grad = torch.where(has_paired, flow_grad, 0.)
    flow_lap = torch.where(has_paired, flow_lap, 0.)
    full_size = evidence.get("full_size", (h, w))
    flow_model = evidence.get("flow_model")
    if flow_model is None:
        flow_model = fit_robust_flow_model(evidence["flow"], full_size, source_origin=source_origin)
    else:
        flow_model = flow_model.to(device=raw.device, dtype=torch.float32)
    h_full, w_full = float(full_size[0]), float(full_size[1])
    f_scale = max(h_full, w_full, 1.0)
    xn_c = ((fx_c - 0.5 * w_full) / f_scale)[None, None]
    yn_c = ((fy_c - 0.5 * h_full) / f_scale)[None, None]
    h_pred = (flow_model[:, :, 0, None, None, :]
              + flow_model[:, :, 1, None, None, :] * xn_c[..., None]
              + flow_model[:, :, 2, None, None, :] * yn_c[..., None])
    out_sq = (f_center.reshape(b, count, ph, pw, 2) - h_pred).square().sum(dim=-1, keepdim=True).movedim(-1, 2)
    flow_outlier = torch.log1p(torch.where(out_sq > 0, out_sq.clamp_min(1e-24).sqrt(), 0.))
    flow_outlier = torch.where(has_paired, flow_outlier, 0.)
    paired_count = paired.to(raw.dtype).sum(dim=2, keepdim=True)
    z_mean_sq = torch.stack(z_taylor_sq, 2).sum(dim=2, keepdim=True) / paired_count.clamp_min(1.0)
    z_taylor = torch.where(has_paired, torch.log1p(torch.where(z_mean_sq > 0, z_mean_sq.clamp_min(1e-24).sqrt(), 0.)), 0.)
    inputs = torch.cat((groups, network_input((reliability * mask)[:, :, None], input_dtype),
                        network_input(flow_grad, input_dtype), network_input(flow_lap, input_dtype),
                        network_input(flow_outlier, input_dtype), network_input(z_taylor, input_dtype)), 2)
    return dict(inputs=inputs, reference=reference, reference_valid=reference_valid,
                available=available, censored=torch.stack(censored, 2), reliability=reliability)


class N7Pipeline(nn.Module):
    """N7Config or S/M/L pipeline; AMP affects convolutions, never sensor geometry.

    forward returns output/physical [B,3,2h,2w], confidence [B,F,3,h/2,w/2],
    offset [B,F,2,h/2,w/2], amplitude [B,1,h/2,w/2]. Optional origin/size
    selects a global native query window inside the supplied source window.
    Streaming supplies additional source context for flow and frame checking.
    positions and return_positions replay or expose unfold's global sampling
    coordinates. Injected coordinates are detached from the displacement path.
    """

    def __init__(self, config="S", *, frame_check=True, offset=True, fill_levels=6, lowpass_radius=1):
        super().__init__()
        self.config = SIZES[config] if isinstance(config, str) else config
        if not isinstance(self.config, N7Config):
            raise TypeError("config must be N7Config or one of S/M/L")
        if fill_levels < 0 or lowpass_radius < 0:
            raise ValueError("Fill depth and lowpass radius must be nonnegative")
        self.frame_check_enabled, self.offset_enabled = bool(frame_check), bool(offset)
        self.fill_levels, self.lowpass_radius = int(fill_levels), int(lowpass_radius)
        self.frame_check = FrameCheck(self.config.frame_width, self.config.frame_layers, self.config.frame_gap)
        with torch.no_grad():
            self.frame_check.head.weight.zero_()
            self.frame_check.head.bias[:-2].fill_(math.log(99.))
            self.frame_check.head.bias[-2:].zero_()
        self.prior = Prior(self.config)

    def forward(self, evidence, *, origin=None, size=None, positions=None, return_positions=False):
        validate(evidence)
        raw = evidence["raw"]
        network_dtype = self.prior.head.weight.dtype
        if torch.is_autocast_enabled(raw.device.type):
            network_dtype = torch.get_autocast_dtype(raw.device.type)
        b, count, h, w = raw.shape
        source_origin = evidence.get("source_origin", (0, 0))
        origin = source_origin if origin is None else tuple(origin)
        size = (h, w) if size is None else tuple(size)
        y, x = (v - s for v, s in zip(origin, source_origin))
        if any(v % 2 for v in (*origin, *size)) or min(y, x) < 0 or y + size[0] > h or x + size[1] > w:
            raise ValueError("Pipeline query must cover complete CFA cells inside the source window")
        if any(v % 32 for v in origin):
            raise ValueError("Pipeline query origin must align to 32 native pixels")
        # Only predict the frame map where unfolding needs it (including 1-cell bilinear border), plus conv context.
        r = 2 * (self.config.frame_layers + self.config.frame_gap + 1) if self.frame_check_enabled else 0
        fy, fx = max(source_origin[0], origin[0] - r), max(source_origin[1], origin[1] - r)
        fb = min(source_origin[0] + h, origin[0] + size[0] + r)
        fr = min(source_origin[1] + w, origin[1] + size[1] + r)
        fh, fw = (fb - fy) // 2, (fr - fx) // 2
        # Keep sensor arithmetic FP32 even when a caller enables autocast.
        with torch.autocast(device_type=raw.device.type, enabled=False):
            observations = frame_inputs(evidence, origin=(fy, fx), size=(fb - fy, fr - fx), input_dtype=network_dtype)
        shape = (b, count, 3, fh, fw)
        confidence = raw.new_ones(shape, dtype=torch.float32)
        correction = raw.new_zeros(b, count, 2, fh, fw, dtype=torch.float32)
        if self.frame_check_enabled and count > 1:
            inputs = observations["inputs"][:, 1:].flatten(0, 1)
            trust, delta = self.frame_check(inputs)
            confidence = torch.cat((confidence[:, :1], trust.reshape(b, count - 1, 3, fh, fw)), 1)
            if self.offset_enabled:
                correction = torch.cat((correction[:, :1], delta.reshape(b, count - 1, 2, fh, fw)), 1)
            del inputs, trust, delta
        del observations["inputs"]
        with torch.autocast(device_type=raw.device.type, enabled=False):
            stats = unfold(raw, evidence["kinds"], evidence["flow"], evidence["cfa"],
                           origin=origin, size=size, confidence=confidence if self.frame_check_enabled else None,
                           offset=correction if self.frame_check_enabled and self.offset_enabled else None,
                           source_origin=source_origin, map_origin=(fy, fx), compute_c=True,
                           positions=positions, return_positions=return_positions)
            sampled_positions = stats.pop("positions", None)
            full_size = evidence.get("full_size", (h, w))
            physical = fill(stats["S"], stats["W"], self.fill_levels,
                            origin=tuple(2 * v for v in origin), full_size=tuple(2 * v for v in full_size))
            region = (slice((origin[0] - fy) // 2, (origin[0] - fy + size[0]) // 2),
                      slice((origin[1] - fx) // 2, (origin[1] - fx + size[1]) // 2))
            confidence, correction = confidence[..., region[0], region[1]], correction[..., region[0], region[1]]
            observations = {k: v[..., region[0], region[1]] for k, v in observations.items() if k != "inputs"}
            normalized = normalize(stats, physical, evidence, observations, confidence,
                                   lowpass_radius=self.lowpass_radius, feature_dtype=network_dtype)
        del stats, observations
        ph, pw = normalized["amplitude"].shape[-2:]
        pad = (0, (-pw) % 16, 0, (-ph) % 16)
        statistics, auxiliary, amplitude, sigma, sigma_read, white, uncensored_cell = (
            normalized[k] for k in ("statistics", "auxiliary", "amplitude", "sigma",
                                    "sigma_read", "white", "uncensored_cell"))
        del normalized
        if any(pad):
            statistics = replicate_pad_2d(statistics, tuple(4 * v for v in pad))
            auxiliary = replicate_pad_2d(auxiliary, pad)
        residual = self.prior(statistics, auxiliary).float()[..., :2 * size[0], :2 * size[1]]
        output = apply_residual(physical, amplitude, residual, sigma=sigma,
                                sigma_read=sigma_read, white=white, uncensored_mask=uncensored_cell)
        result = dict(output=output, physical=physical, confidence=confidence, offset=correction, amplitude=amplitude)
        if return_positions:
            result["positions"] = sampled_positions
        return result

    def model_config(self):
        return dict(network=asdict(self.config), frame_check=self.frame_check_enabled,
                    offset=self.offset_enabled, fill_levels=self.fill_levels, lowpass_radius=self.lowpass_radius)

    def save_checkpoint(self, path, **training_state):
        """Export weights-only-loadable configuration, weights and caller training state.

        Supply ordinary torch Tensors/Parameters, builtin scalars (including
        None/bytes), and dict/OrderedDict/list/tuple containers. Tensors are
        detached to CPU; other objects are rejected BEFORE creating the file.
        Convert NumPy RNG arrays/scalars to tensors/lists and builtin scalars;
        Python random.getstate() and torch RNG byte tensors already qualify.
        ema, when supplied, is a raw state_dict with the same keys as model.
        Optimizer/EMA/scheduler/RNG restoration is the training caller's job.
        """
        reserved = {"contract", "model_config", "model"}
        if reserved.intersection(training_state):
            raise ValueError("Training state cannot replace checkpoint identity fields")
        training_state = _checkpoint_value(training_state)
        state = dict(contract=CONTRACT, model_config=self.model_config(),
                     model=_checkpoint_value(self.state_dict()), **training_state)
        with Path(path).open("xb") as stream:
            torch.save(state, stream)


def _checkpoint_value(value):
    if type(value) in (torch.Tensor, nn.Parameter):
        return value.detach().cpu()
    if type(value) in (str, int, float, bool, bytes, type(None)):
        return value
    if type(value) in (dict, OrderedDict):
        if any(type(k) not in (str, int, float, bool, bytes, type(None)) for k in value):
            raise TypeError("Checkpoint dictionary keys must be builtin scalars")
        return {k: _checkpoint_value(v) for k, v in value.items()}
    if type(value) in (list, tuple):
        return type(value)(_checkpoint_value(v) for v in value)
    raise TypeError(f"Unsupported checkpoint object {type(value).__name__}; use tensors and builtin containers/scalars")


def load_checkpoint(path, device="cpu", *, weights=None):
    """Load explicit weights or the checkpoint's selection (legacy default: model).

    v1/v2/v3/v4 weights are rejected because FrameCheck inputs, auxiliary
    channels, FiLM/support modules, and opponent heads changed in v5. Return
    (selected model, full caller training state).
    """
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("contract") != CONTRACT:
        raise ValueError("Checkpoint has an incompatible N7 contract")
    weights = state.get("selected_weights", "model") if weights is None else weights
    if weights not in ("model", "ema"):
        raise ValueError("weights must be model or ema")
    options = dict(state["model_config"])
    network = dict(options.pop("network"))
    for k in ("widths", "encoder", "decoder"):
        network[k] = tuple(network[k])
    model = N7Pipeline(N7Config(**network), **options)
    if weights not in state or not isinstance(state[weights], dict):
        raise ValueError(f"Checkpoint has no {weights} weights")
    model.load_state_dict(state[weights], strict=True)
    return model.to(device), state
