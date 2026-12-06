"""Local radiometric normalization, with no image-wide statistics.

The 18 lattice channels are colour-major (6 per colour R, G, B):
  [0] (physical - B_2x) / A_2x
  [1] (S - W * B_2x) / ((W + lambda_w) * A_2x)
  [2] log2(1 + W)
  [3] MX / (W + lambda_w)
  [4] MY / (W + lambda_w)
  [5] C / (W + lambda_w)
with smooth damping denominator W + lambda_w (lambda_w = 0.25), C-infinity
smooth for all W >= 0. Centering before scaling keeps constant fields at zero
innovation and bounded samples decay smoothly to zero as W -> 0 without
small-W noise amplification.

B is a separable binomial Gaussian lowpass (default radius 1, kernel [1,2,1]/4)
on the packed physical image (4x4 lattice averaging) with replicated true image
boundaries. Amplitude A is computed per packed cell as
A_cell = Bbar_cell + 2*sqrt(alpha_bar*Bbar_cell + beta_bar) and smoothed in the
log domain with the same Gaussian kernel (geometric mean), preserving exact
radiometric scaling equivariance while limiting bright-edge bleed. Both B and A
are bilinearly upsampled (align_corners=False) to the 2x lattice for statistics
and residual reconstruction.

The 24 packed auxiliary channels are:
  0:4   canonical [R, Gr, Gb, B] reference, (RAW - B_colour) / A;
  4:8   canonical [R, Gr, Gb, B] censored fraction over available frames;
  8:11  available trusted frame counts for R, G, B (the two greens averaged);
  11    mean front-end reliability over frames;
  12    log2(A) / 8 (the physical residual still uses the linear A);
  13:16 single-sample sigma_R,G,B / A;
  16:18 CFA spatial indicators (red_row, red_col) in {0, 1};
  18:21 per-colour white headroom asinh(max(white_c - B_c, 0) / A);
  21:24 1x-cell detrended G plane slopes (gx/A, gy/A) and log1p(var_res / denom_var).

Noise coefficients are averaged over frames, then over the phases of each
colour. Bar coefficients use 1:2:1 colour weights: this is the noise of a
representative sensor sample, not the variance of a fused RGB average.
Only the noise estimate clips negative light; B, RAW and output remain signed.
A variance floor of 1e-16 is solely for the degenerate zero-noise/zero-light
case, not a radiometric amplitude floor such as the old 0.015.

FP16/BF16 network inputs are clamped to +/-1024 before conversion. This covers
ordinary radiometric features and differences of over a thousand noise sigmas;
it protects degenerate zero-noise signed data without changing physical A or
clipping the reconstructed image. FP32 features are not range-clipped.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

FEATURE_LIMIT = 1024.
FRAME_LOWPASS_RADIUS = 4
WEIGHT_SMOOTHING = 0.25
UNCENSORED_CEILING_MAX_CENSORED = 0.05
UNCENSORED_CEILING_MIN_SUPPORT = 0.5


def resolve_white(white, ref):
    """Broadcast camera-domain white level to [B, 3, 1, 1] (or [B, 3, H, W]) on ref's device/dtype."""
    b = ref.shape[0]
    if white is None:
        return ref.new_ones((b, 3, 1, 1))
    if isinstance(white, (int, float)):
        return ref.new_full((b, 3, 1, 1), float(white))
    tensor = torch.as_tensor(white, device=ref.device, dtype=ref.dtype)
    if tensor.ndim == 0:
        return tensor.reshape(1, 1, 1, 1).expand(b, 3, 1, 1)
    if tensor.ndim == 1 and tensor.shape[0] == 3:
        return tensor.reshape(1, 3, 1, 1).expand(b, 3, 1, 1)
    if tensor.ndim == 2 and tensor.shape == (b, 3):
        return tensor[:, :, None, None]
    if tensor.ndim == 4 and tensor.shape[1] == 3:
        return tensor
    raise ValueError(f"Unsupported white level shape {tuple(tensor.shape)} for batch size {b}")


def network_input(value, dtype):
    """Bound normalized features before, never after, a low-precision conversion."""
    if dtype in (torch.float16, torch.bfloat16):
        value = value.clamp(-FEATURE_LIMIT, FEATURE_LIMIT)
    return value.to(dtype)


def replicate_pad_2d(x, pad):
    """Deterministic 2D replicate padding via pure torch.cat (safe under CUDA/ROCm deterministic backward)."""
    left, right, top, bottom = pad
    if top or bottom:
        parts = []
        if top:
            parts.append(x[..., :1, :].expand(*x.shape[:-2], top, x.shape[-1]))
        parts.append(x)
        if bottom:
            parts.append(x[..., -1:, :].expand(*x.shape[:-2], bottom, x.shape[-1]))
        x = torch.cat(parts, dim=-2)
    if left or right:
        parts = []
        if left:
            parts.append(x[..., :, :1].expand(*x.shape[:-1], left))
        parts.append(x)
        if right:
            parts.append(x[..., :, -1:].expand(*x.shape[:-1], right))
        x = torch.cat(parts, dim=-1)
    return x


def lowpass(value, radius=4, valid=None):
    """Packed-grid box mean with replicated boundaries and optional missing taps."""
    if radius < 0:
        raise ValueError("lowpass radius must be nonnegative")
    if valid is not None:
        value = torch.where(valid, value, 0.)
    if not radius:
        return value
    pad = (radius,) * 4
    result = F.avg_pool2d(replicate_pad_2d(value, pad), 2 * radius + 1, 1)
    if valid is not None:
        mass = F.avg_pool2d(replicate_pad_2d(valid.to(value.dtype), pad), 2 * radius + 1, 1)
        result = result / mass.clamp_min(1e-6)
    return result


def _binomial_kernel(radius, *, device, dtype):
    kernel = [1.0]
    for _ in range(radius):
        padded = [0.0, 0.0] + kernel + [0.0, 0.0]
        kernel = [0.25 * padded[i] + 0.5 * padded[i + 1] + 0.25 * padded[i + 2]
                  for i in range(len(kernel) + 2)]
    return torch.tensor(kernel, device=device, dtype=dtype)


def gaussian_lowpass(value, radius=1):
    """Packed-grid separable binomial Gaussian smooth with replicated boundaries."""
    if radius < 0:
        raise ValueError("lowpass radius must be nonnegative")
    if not radius:
        return value
    kernel = _binomial_kernel(radius, device=value.device, dtype=value.dtype)
    channels = value.shape[1]
    padded = replicate_pad_2d(value, (radius,) * 4)
    kh = kernel.reshape(1, 1, 1, -1).expand(channels, 1, 1, -1)
    kv = kernel.reshape(1, 1, -1, 1).expand(channels, 1, -1, 1)
    return F.conv2d(F.conv2d(padded, kh, groups=channels), kv, groups=channels)


def compat_lowpass(value, amplitude_cell, radius=1):
    """Packed-grid [1,2,1]/4 bilateral smooth gated by scale-invariant Weber compatibility."""
    if radius < 0:
        raise ValueError("lowpass radius must be nonnegative")
    if not radius:
        return value
    w1d = value.new_tensor((0.25, 0.5, 0.25))
    w2d = (w1d[:, None] * w1d[None, :]).reshape(9)
    amp = amplitude_cell.clamp_min(1e-24)
    a_pad = replicate_pad_2d(amp, (1, 1, 1, 1))
    h, w = amp.shape[-2:]
    weights = []
    idx = 0
    for dy in range(3):
        for dx in range(3):
            if dy == 1 and dx == 1:
                compat = torch.ones_like(amp)
            else:
                a_n = a_pad[..., dy:dy + h, dx:dx + w]
                ratio = torch.minimum(amp, a_n) / torch.maximum(amp, a_n)
                compat = (2.0 * ratio / (1.0 + ratio.square())).square()
            weights.append(w2d[idx] * compat)
            idx += 1
    w_stack = torch.stack(weights, dim=1)
    w_stack = w_stack / w_stack.sum(dim=1, keepdim=True)
    out = value
    for _ in range(radius):
        v_pad = replicate_pad_2d(out, (1, 1, 1, 1))
        acc = torch.zeros_like(out)
        k = 0
        for dy in range(3):
            for dx in range(3):
                acc = acc + w_stack[:, k] * v_pad[..., dy:dy + h, dx:dx + w]
                k += 1
        out = acc
    return out


def radiometric_scale(brightness, alpha, beta):
    """A=Bbar+2*sigma(Bbar); the tiny variance floor only guards zero-noise inputs."""
    brightness = brightness.clamp_min(0)
    return brightness + 2 * (alpha * brightness + beta).clamp_min(1e-16).sqrt()


def apply_residual(physical, amplitude, residual, *, sigma=None, sigma_read=None,
                   white=None, uncensored_mask=None):
    """Apply packed amplitude bilinearly upsampled to the 2x lattice, with C1 soft bounds.

    Lower bound: smooth -3*sigma_read knee with -4*sigma_read asymptote (using zero-light
    read noise sigma_read = sqrt(beta) when supplied, falling back to sigma for callers
    that pass only sigma), anchored at min(physical, -3*sigma_read) so zero residual
    remains bitwise identical to physical.

    Upper bound (when uncensored_mask is supplied): smooth white + 2*sigma_2x knee with
    white + 3*sigma_2x asymptote strictly on packed-cell uncensored & supported sites
    (censored_color < 0.05 & support > 0.5 upsampled to 2x), anchored at
    max(physical, white + 2*sigma_2x) so censored highlight headroom and zero-residual
    identity are strictly preserved.
    """
    size_2x = physical.shape[-2:]
    scale = F.interpolate(amplitude, size=size_2x, mode="bilinear", align_corners=False)
    raw_out = physical + residual * scale
    if sigma is None:
        sigma_2x = 0.5 * scale
    elif sigma.shape[-2:] == (1, 1):
        sigma_2x = sigma
    else:
        sigma_2x = F.interpolate(sigma, size=size_2x, mode="bilinear", align_corners=False)
    sigma_2x = sigma_2x.clamp_min(1e-24)
    if sigma_read is None:
        sigma_lo = sigma_2x
    elif sigma_read.shape[-2:] == (1, 1):
        sigma_lo = sigma_read.clamp_min(1e-24)
    else:
        sigma_lo = F.interpolate(sigma_read, size=size_2x, mode="bilinear", align_corners=False).clamp_min(1e-24)
    floor = torch.minimum(physical, -3.0 * sigma_lo)
    excess_lo = raw_out - floor
    scaled_lo = (excess_lo.clamp_max(0.0) / sigma_lo).clamp_min(-1e6)
    clamped_lo = floor + sigma_lo * torch.tanh(torch.asinh(scaled_lo))
    out = torch.where(excess_lo < 0.0, clamped_lo, raw_out)
    if uncensored_mask is not None:
        white_2x = resolve_white(white, physical)
        if uncensored_mask.shape[-2:] != size_2x:
            gate = F.interpolate(uncensored_mask.to(physical.dtype), size=size_2x, mode="nearest") > 0.5
        else:
            gate = uncensored_mask.bool()
        ceil_val = torch.maximum(physical, white_2x + 2.0 * sigma_2x)
        excess_hi = out - ceil_val
        scaled_hi = (excess_hi.clamp_min(0.0) / sigma_2x).clamp_max(1e6)
        clamped_hi = ceil_val + sigma_2x * torch.tanh(torch.asinh(scaled_hi))
        out = torch.where(gate & (excess_hi > 0.0), clamped_hi, out)
    return out


def _green_plane_features(physical_g, amplitude, sigma_g):
    """1x-cell detrended G plane slopes (gx/A, gy/A) and guarded residual energy log1p(var_res/denom_var)."""
    cells = F.pixel_unshuffle(physical_g, 4)                                # [B, 16, h, w]
    coords = physical_g.new_tensor((-1.5, -0.5, 0.5, 1.5))
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    x_vec = xx.reshape(1, 16, 1, 1)
    y_vec = yy.reshape(1, 16, 1, 1)
    mean = cells.mean(dim=1, keepdim=True)
    centered = cells - mean
    gx = (centered * x_vec).sum(dim=1, keepdim=True) / 20.0                 # sum(x^2) = 20 on 4x4 grid
    gy = (centered * y_vec).sum(dim=1, keepdim=True) / 20.0
    plane_res = centered - gx * x_vec - gy * y_vec
    var_res = plane_res.square().mean(dim=1, keepdim=True)
    amp_safe = amplitude.clamp_min(1e-24)
    denom_var = sigma_g.square().clamp_min((1e-4 * amp_safe).square()).clamp_min(1e-24)
    return torch.cat((gx / amp_safe, gy / amp_safe, torch.log1p(var_res / denom_var)), dim=1)


def phase_to_colour(values, cfa):
    """Average physical phases into RGB; values are [B,...,4,H,W]."""
    colours = torch.arange(3, device=cfa.device)[None, :, None]
    selection = (cfa[:, None] == colours).to(values.dtype)
    selection = selection / selection.sum(-1, keepdim=True).clamp_min(1)
    return torch.einsum("bcp,b...phw->b...chw", selection, values)


def canonical_cfa_order(cfa):
    """Physical phase indices in canonical [R, Gr, Gb, B] order, shape [B, 4]."""
    red = (cfa == 0).long().argmax(1)
    blue = (cfa == 2).long().argmax(1)
    return torch.stack((red, red ^ 1, blue ^ 1, blue), 1)


def normalize(statistics, physical, evidence, observations, confidence, *, lowpass_radius=1, feature_dtype=None):
    """Return normalized statistics, auxiliary, packed amplitude and RGB lowpass.

    observations/confidence cover the output window, while evidence supplies
    only the frame/phase noise and CFA constants. Arithmetic is FP32 or higher.
    Features are written one channel group at a time into their final buffer;
    slice assignment retains autograd for training.
    """
    if lowpass_radius < 0:
        raise ValueError("lowpass_radius must be nonnegative")
    if "C" not in statistics:
        raise KeyError("normalize requires statistics['C'] (call unfold(..., compute_c=True))")
    packed = F.avg_pool2d(physical, 4)
    cfa = evidence["cfa"]
    alpha = phase_to_colour(evidence["noise_alpha"].mean(1)[..., None, None], cfa)
    beta = phase_to_colour(evidence["noise_beta"].mean(1)[..., None, None], cfa)
    luminance = physical.new_tensor([.25, .5, .25])[None, :, None, None]
    brightness_cell = (packed * luminance).sum(1, keepdim=True).clamp_min(0)
    alpha_bar = (alpha * luminance).sum(1, keepdim=True)
    beta_bar = (beta * luminance).sum(1, keepdim=True)
    amplitude_cell = radiometric_scale(brightness_cell, alpha_bar, beta_bar)
    base = compat_lowpass(packed, amplitude_cell, lowpass_radius)
    if lowpass_radius:
        amplitude = torch.exp(gaussian_lowpass(amplitude_cell.clamp_min(1e-12).log(), lowpass_radius))
    else:
        amplitude = amplitude_cell
    sigma = (alpha * base.clamp_min(0) + beta).clamp_min(1e-30).sqrt()
    sigma_read = beta.clamp_min(1e-30).sqrt()
    white_rgb = resolve_white(evidence.get("white"), base)
    b, _, h, w = base.shape
    size_2x = (4 * h, 4 * w)
    base_2x = F.interpolate(base, size=size_2x, mode="bilinear", align_corners=False)
    amplitude_2x = F.interpolate(amplitude, size=size_2x, mode="bilinear", align_corners=False)
    weight = statistics["W"]
    denom = weight + WEIGHT_SMOOTHING
    dtype = physical.dtype if feature_dtype is None else feature_dtype
    features = physical.new_empty(b, 3, 6, 4 * h, 4 * w, dtype=dtype)
    features[:, :, 0] = network_input((physical - base_2x) / amplitude_2x, dtype)
    features[:, :, 1] = network_input((statistics["S"] - weight * base_2x) / (denom * amplitude_2x), dtype)
    features[:, :, 2] = network_input(torch.log1p(weight) / math.log(2), dtype)
    for channel, name in ((3, "MX"), (4, "MY"), (5, "C")):
        features[:, :, channel] = network_input(statistics[name] / denom, dtype)
    features = features.flatten(1, 2)
    del base_2x, amplitude_2x, denom
    order = canonical_cfa_order(cfa)
    order_map = order[:, :, None, None].expand(-1, -1, h, w)
    phase_base = base.gather(1, cfa[:, :, None, None].long().expand(-1, -1, h, w))
    reference = torch.where(observations["reference_valid"],
                            (observations["reference"] - phase_base) / amplitude, 0.)
    reference = reference.gather(1, order_map)
    available = observations["available"]
    censored_phase = (observations["censored"] * available).sum(1) / available.sum(1).clamp_min(1e-6)
    censored_color = phase_to_colour(censored_phase, cfa)
    censored = censored_phase.gather(1, order_map)
    support = (phase_to_colour(available, cfa) * confidence).sum(1)
    uncensored_cell = (censored_color < UNCENSORED_CEILING_MAX_CENSORED) & (support > UNCENSORED_CEILING_MIN_SUPPORT)
    reliability = observations["reliability"].mean(1, keepdim=True)
    red = order[:, 0]
    cfa_pos = torch.stack(((red // 2).to(base.dtype), (red % 2).to(base.dtype)), 1)[:, :, None, None].expand(b, 2, h, w)
    white_headroom = torch.asinh((white_rgb - base).clamp_min(0.0) / amplitude.clamp_min(1e-24))
    green_plane = _green_plane_features(physical[:, 1:2], amplitude, sigma[:, 1:2])
    auxiliary = torch.cat((reference, censored, support, reliability, amplitude.log2() / 8,
                           sigma / amplitude, cfa_pos, white_headroom, green_plane), 1)
    auxiliary = network_input(auxiliary, dtype)
    return dict(statistics=features, auxiliary=auxiliary, amplitude=amplitude, lowpass=base,
                sigma=sigma, sigma_read=sigma_read, white=white_rgb, uncensored_cell=uncensored_cell)
