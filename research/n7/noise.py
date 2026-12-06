"""Calibrated Bayer noise, before white balance or exposure/gain correction.

Each regime's four 5x5 kernels act on packed R, G1, G2, B lattices. Horizontal
and vertical taps are independent; the kernels retain central symmetry. A coupling
also mixes the four native diagonal neighbours of the two green phases. Both
steps have unit marginal variance, including at image boundaries (fresh random
halos, not reflected noise). Negative kernel taps are intentional.

For a flat field, the shot/read construction is
    z = (sqrt(a*mu)*eps_poisson + sqrt(b)*eps_normal) / sqrt(a*mu+b),
    noise = sqrt(a*mu+b) * correlate(z).
eps_poisson is a centred, standardized Poisson draw; at zero charge its unused
value is replaced by a unit Gaussian. For varying signals, z is still spatially
white with unit variance: filtering precedes the local standard-deviation
multiplier. This preserves the Poisson/read first two moments, not Poisson
marginals after filtering. The clean signal is never convolved.
"""
from __future__ import annotations

from functools import lru_cache
import math

import torch
import torch.nn.functional as F

COLORS = ("R", "G1", "G2", "B")
CFA_PATTERNS = ((0, 1, 1, 2), (1, 0, 2, 1), (1, 2, 0, 1), (2, 1, 1, 0))
REGIMES = ("night", "day")


@lru_cache(maxsize=32)
def _cached_correlation_constants(kernel_key, t, device, dtype):
    if len(kernel_key) != 4 or any(len(k) != 25 for k in kernel_key):
        raise ValueError("calibration requires four unit-energy 5x5 kernels")
    for k in kernel_key:
        if any(not math.isfinite(v) for v in k) or abs(sum(v * v for v in k) - 1.) > 2e-6:
            raise ValueError("calibration requires four unit-energy 5x5 kernels")
    if not math.isfinite(t):
        raise ValueError("green coupling must be finite")
    kernels = torch.tensor(kernel_key, device=device, dtype=dtype).reshape(4, 5, 5)
    box = kernels.new_full((1, 1, 2, 2), .25)
    energy = F.conv2d(kernels[1:3, None], box, padding=1).square().sum((1, 2, 3))
    return kernels, t, (1 + t * t * energy[1]).sqrt(), (1 + t * t * energy[0]).sqrt()


def _correlation_constants(white, calibration):
    kernel_key = tuple(tuple(float(v) for row in calibration["kernels"][c] for v in row) for c in COLORS)
    return _cached_correlation_constants(kernel_key, float(calibration["green_coupling"]), white.device, white.dtype)


@lru_cache(maxsize=16)
def _cached_profile_bundle(profile_key, device, dtype):
    variance_scale, default_jitter, effective_code_step, row_ratio, column_ratio, corr_keys = profile_key
    for regime_vals in variance_scale:
        if any(not math.isfinite(v) or v <= 0 for v in regime_vals):
            raise ValueError("calibrated variance scales must be positive")
    for regime_vals in effective_code_step:
        if any(not math.isfinite(v) or v <= 0 for v in regime_vals):
            raise ValueError("effective code steps must be positive and finite")
    for pair in (row_ratio, column_ratio):
        for regime_vals in pair:
            if any(not math.isfinite(v) or v < 0 for v in regime_vals):
                raise ValueError("row/column ratios must be finite and nonnegative")
    tables = dict(
        variance_scale=torch.tensor(variance_scale, device=device, dtype=dtype),
        effective_code_step=torch.tensor(effective_code_step, device=device, dtype=dtype),
        row_ratio=torch.tensor(row_ratio, device=device, dtype=dtype),
        column_ratio=torch.tensor(column_ratio, device=device, dtype=dtype),
    )
    if default_jitter is not None:
        tables["default_jitter"] = torch.tensor(default_jitter, device=device, dtype=dtype)
    constants = tuple(_cached_correlation_constants(k_key, t, device, dtype) for k_key, t in corr_keys)
    patterns = torch.tensor(CFA_PATTERNS, device=device)
    return tables, constants, patterns


def _profile_bundle(profiles, *, include_jitter, device, dtype):
    def extract(name):
        return tuple(tuple(float(profile[name][c]) for c in COLORS) for profile in profiles)

    jitter = (tuple(tuple((float(profile["default_jitter"][c][0]), float(profile["default_jitter"][c][1]))
                          for c in COLORS) for profile in profiles)
              if include_jitter else None)
    corr_keys = tuple((tuple(tuple(float(v) for row in profile["kernels"][c] for v in row) for c in COLORS),
                       float(profile["green_coupling"]))
                      for profile in profiles)
    key = (extract("variance_scale"), jitter, extract("effective_code_step"),
           extract("row_ratio"), extract("column_ratio"), corr_keys)
    return _cached_profile_bundle(key, device, dtype)


def correlate_white(white, calibration, green_first_column, *, _constants=None):
    """BFx4x(H+6)x(W+6) unit white noise -> BFx4xHxW correlated noise.

    Channels are R,G1,G2,B, with greens ordered by their physical CFA indices.
    green_first_column is one 0/1 per BF image. Every output has full random
    context. The extra green mixer is normalized using its actual filter energy.
    """
    kernels, t, norm1, norm2 = _correlation_constants(white, calibration) if _constants is None else _constants
    field = F.conv2d(white, kernels[:, None], groups=4)
    centre = field[..., 1:-1, 1:-1]
    # G1 is on native row 0. Its G2 neighbours straddle packed rows -1 and 0;
    # the column offsets depend on which of the two Bayer orientations is used.
    avg = F.avg_pool2d(field[:, 1:3], 2, stride=1)
    upper_left, upper_right = avg[:, 1, :-1, :-1], avg[:, 1, :-1, 1:]
    lower_left, lower_right = avg[:, 0, 1:, :-1], avg[:, 0, 1:, 1:]
    right = green_first_column.reshape(-1, 1, 1).bool()
    neighbours1 = torch.where(right, upper_right, upper_left)
    neighbours2 = torch.where(right, lower_left, lower_right)
    green1 = (centre[:, 1] + t * neighbours1) / norm1
    green2 = (centre[:, 2] + t * neighbours2) / norm2
    return torch.stack((centre[:, 0], green1, green2, centre[:, 3]), 1)


@torch.no_grad()
def sensor_noise(clean, cfa, alpha, beta, calibration, *, regime, seed,
                 jitter=None, shot_model="poisson", black=2112,
                 white=16380, quantize=True, beta_includes_quantization=True,
                 effective_quantization=True, _validate_inputs=True):
    """Generate BxFxHxW observations on the input's CPU, MPS or CUDA device.

    cfa is [4] or [B,4], with 0=R,1=G,2=B. alpha/beta broadcast to [B,F,4]
    in physical phase order. Inputs are normalized sensor-domain values; there
    is no implicit white balance. Acquisition runs in FP32 (FP64 is retained).
    calibration is the complete n7/calibration/noise.json object. regime is
    'night'/'day', a scalar profile index, or a B-element vector of names or
    indices (0=night,1=day). Scalar profiles avoid device-side selection.
    It is explicit: four captures do not establish a general ISO classifier.

    Every path applies the regime's fitted variance_scale. jitter=None uses its
    default, mean-one per-colour bounds; (1,1) disables only the jitter. Other
    (lo,hi) bounds multiply the calibration too. One uniform draw per burst is
    shared by all frames, alpha/beta and colours, with per-colour amplitudes.
    This is a gain-variation assumption, not four independently measured gains.

    noise_declared is exactly the supplied alpha/beta, broadcast to BxFx4x2.
    Feed THIS to the model. `noise` is a compatibility alias of noise_declared.
    noise_actual is the generating coefficient pair after calibration/jitter
    and the ADC variance floor; it is diagnostic, not model input. The q^2/12
    term describes quantization approximately; censored moments are different.

    beta includes ADC variance by default, as in exported native evidence. The
    effective code steps are rounded to integer native ADC steps. Their variance
    is removed before synthesis and restored once in noise_actual; the final
    native rounding does not add another independent q^2/12 on this same grid.
    unachievably small beta is floored at the ADC variance. Set the flag False
    for pre-ADC read variances such as the old simulator's `read` argument.
    kind: 0=ordinary (including signed values below black), 1=code>=white,
    2=code<=0, classified AFTER rounding and BEFORE clamping, as in Route B.
    Reproducibility is for a fixed backend, shape, dtype and seed, not bitwise
    equality between backends. A sequence of B seeds gives each burst the
    same draws as a B=1 call. No global random state is changed.
    """
    if clean.ndim != 4 or not clean.is_floating_point():
        raise ValueError("clean must be floating point BxFxHxW Bayer")
    batch, frames, height, width = clean.shape
    if min(clean.shape) <= 0 or height % 2 or width % 2:
        raise ValueError("positive dimensions and even Bayer height/width required")
    if not (math.isfinite(black) and math.isfinite(white) and 0 <= black < white):
        raise ValueError("invalid ADC black/white levels")
    if shot_model not in ("poisson", "gaussian"):
        raise ValueError("shot_model must be poisson or gaussian")
    with torch.autocast(device_type=clean.device.type, enabled=False):
        dtype = torch.float64 if clean.dtype == torch.float64 else torch.float32
        device = clean.device
        independent = isinstance(seed, (tuple, list))
        seeds = seed if independent else (seed,)
        if independent and len(seeds) != batch:
            raise ValueError("seed must supply one integer per burst")
        generators = [torch.Generator(device=device).manual_seed(int(value)) for value in seeds]

        def draw(function, shape):
            if not independent:
                return function(shape, device=device, dtype=dtype, generator=generators[0])
            block = (shape[0]//batch, *shape[1:])
            return torch.cat([function(block, device=device, dtype=dtype, generator=generator)
                              for generator in generators])

        cfa = torch.as_tensor(cfa, device=device)
        cfa = torch.broadcast_to(cfa, (batch, 4))
        profiles = [calibration["profiles"][name]["fit"] for name in REGIMES]
        tables, constants, patterns = _profile_bundle(profiles, include_jitter=(jitter is None),
                                                      device=device, dtype=dtype)
        if isinstance(regime, str):
            regime = REGIMES.index(regime)
        uniform_regime = regime if type(regime) is int else None
        if isinstance(regime, (list, tuple)) and regime and isinstance(regime[0], str):
            regime = [REGIMES.index(name) for name in regime]
        regimes = torch.broadcast_to(torch.as_tensor(regime, device=device), (batch,))
        alpha = torch.broadcast_to(torch.as_tensor(alpha, device=device, dtype=dtype), (batch, frames, 4))
        beta = torch.broadcast_to(torch.as_tensor(beta, device=device, dtype=dtype), alpha.shape)
        if _validate_inputs:
            clean_ok = torch.isfinite(clean).all()
            cfa_ok = (cfa[:, None] == patterns[None]).all(-1).any(-1).all()
            if uniform_regime is not None:
                if uniform_regime not in (0, 1):
                    raise ValueError("regime must select night (0) or day (1) per burst")
                regime_ok = clean_ok
            else:
                regime_ok = ((regimes == 0) | (regimes == 1)).all()
            coeff_ok = (torch.isfinite(alpha) & (alpha >= 0) & torch.isfinite(beta) & (beta >= 0)).all()
            if not bool(clean_ok & cfa_ok & regime_ok & coeff_ok):
                if not bool(clean_ok):
                    raise ValueError("clean must be finite")
                if not bool(cfa_ok):
                    raise ValueError("CFA must be RGGB, GRBG, GBRG or BGGR")
                if not bool(regime_ok):
                    raise ValueError("regime must select night (0) or day (1) per burst")
                raise ValueError("alpha and beta must be finite and nonnegative")
        elif uniform_regime is not None and uniform_regime not in (0, 1):
            raise ValueError("regime must select night (0) or day (1) per burst")
        clean = clean.to(dtype).clamp_min(0)
        phase_color = torch.where(cfa == 0, 0, torch.where(cfa == 2, 3, (cfa == 1).cumsum(-1)))
        color_phase = phase_color.argsort(-1)
        regimes = regimes.long()
        declared = torch.stack((alpha, beta), -1)
        color_scale = tables["variance_scale"][regimes]
        scales = color_scale.gather(1, phase_color)[:, None]
        uniform = draw(torch.rand, (batch, 1, 1))
        if jitter is None:
            bounds = tables["default_jitter"][regimes]
            factors = bounds[:, None, :, 0]+(bounds[:, None, :, 1]-bounds[:, None, :, 0])*uniform
            factors = factors.gather(2, phase_color[:, None])
        else:
            lo, hi = map(float, jitter)
            if not (math.isfinite(lo) and math.isfinite(hi) and 0 <= lo <= hi):
                raise ValueError("jitter requires finite 0 <= lo <= hi")
            factors = (uniform*(hi-lo)+lo).expand(batch, 1, 4)
        alpha_scale = beta_scale = scales*factors
        alpha, beta = alpha * alpha_scale, beta * beta_scale
        span = float(white - black)
        step_color = tables["effective_code_step"][regimes]
        if not effective_quantization:
            step_color = torch.full_like(step_color, 1/span)
        # Two incommensurate rounding grids produce code-dependent mean bias.
        # Keep the measured fine/coarse distinction on the native integer ADC.
        step_color = (step_color*span).round().clamp_min(1)/span
        coarse = step_color > 1.5/span
        adc_color = step_color.square()/12 if quantize else torch.zeros_like(step_color)
        adc_variance = adc_color.gather(1, phase_color)[:, None]
        read = (beta - adc_variance).clamp_min(0) if beta_includes_quantization else beta
        # Pack in colour order so mixed-CFA batches share the same four filters.
        gather = color_phase[:, None, :, None, None].expand(batch, frames, 4, height//2, width//2)
        packed = F.pixel_unshuffle(clean.reshape(batch*frames, 1, height, width), 2)
        packed = packed.reshape(batch, frames, 4, height//2, width//2).gather(2, gather)
        index = color_phase[:, None].expand(batch, frames, 4)
        shot = alpha.gather(2, index)[..., None, None] * packed
        read_color = read.gather(2, index)[..., None, None]
        variance = shot + read_color
        packed_shape = (batch * frames, 4, height//2, width//2)
        padded_shape = (batch * frames, 4, height//2 + 6, width//2 + 6)
        if shot_model == "gaussian":
            unit = draw(torch.randn, padded_shape)
        else:
            a = alpha.gather(2, index)[..., None, None]
            rate = torch.where(a > 0, packed / a.clamp_min(1e-20), 0.)
            rate = F.pad(rate.reshape(packed_shape), (3, 3, 3, 3), mode="replicate")
            poisson = (torch.cat([torch.poisson(block, generator=generator)
                                   for block, generator in zip(rate.split(frames), generators)])
                       if independent else torch.poisson(rate, generator=generators[0]))
            poisson = (poisson-rate)/rate.sqrt().clamp_min(1e-10)
            # Where rate == 0, shot == 0 so fraction == 0 and poisson is multiplied by zero.
            poisson = torch.where(rate > 0, poisson, 0.)
            fraction = shot / variance.clamp_min(1e-20)
            fraction = F.pad(fraction.reshape(packed_shape), (3, 3, 3, 3), mode="replicate")
            unit = fraction.sqrt() * poisson + (1-fraction).clamp_min(0).sqrt() * draw(torch.randn, padded_shape)
        green_column = (color_phase[:, 1] % 2)[:, None].expand(batch, frames).reshape(-1)
        if uniform_regime is None:
            flat_regimes = regimes[:, None].expand(batch, frames).reshape(-1)
            if device.type == "cpu":
                pixel = torch.empty(packed_shape, device=device, dtype=dtype)
                for i, profile in enumerate(profiles):
                    selected = flat_regimes == i
                    if bool(selected.any()):
                        pixel[selected] = correlate_white(unit[selected], profile, green_column[selected],
                                                          _constants=constants[i])
            else:
                night_pixel = correlate_white(unit, profiles[0], green_column, _constants=constants[0])
                day_pixel = correlate_white(unit, profiles[1], green_column, _constants=constants[1])
                pixel = torch.where(flat_regimes[:, None, None, None].bool(), day_pixel, night_pixel)
        else:
            pixel = correlate_white(unit, profiles[uniform_regime], green_column, _constants=constants[uniform_regime])
        pixel = pixel.reshape_as(packed)
        row = tables["row_ratio"][regimes][:, None, :, None, None]
        column = tables["column_ratio"][regimes][:, None, :, None, None]
        # A native sensor row/column is shared by its two colours. Scaling by
        # local sigma keeps the measured flat-field ratios at all signal levels.
        rows = draw(torch.randn, (batch, frames, height, 1))
        columns = draw(torch.randn, (batch, frames, 1, width))
        rows = torch.stack([rows[..., p//2::2, :] for p in range(4)], 2)
        columns = torch.stack([columns[..., :, p%2::2] for p in range(4)], 2)
        rows = rows.gather(2, color_phase[:, None, :, None, None].expand_as(rows))
        columns = columns.gather(2, color_phase[:, None, :, None, None].expand_as(columns))
        perturbation = (pixel + row * rows + column * columns) / (1 + row.square() + column.square()).sqrt()
        observed = packed + variance.sqrt() * perturbation
        if quantize:
            step = step_color[:, None, :, None, None]
            observed = torch.where(coarse[:, None, :, None, None], (observed/step).round()*step, observed)
        observed = observed.gather(2, phase_color[:, None, :, None, None].expand_as(observed))
        raw = F.pixel_shuffle(observed.reshape(packed_shape), 2).reshape_as(clean)
        code = raw * span + black
        if quantize:
            code = code.round()
        kind = torch.where(code >= white, 1, torch.where(code <= 0, 2, 0)).to(torch.uint8)
        raw = (code.clamp(0, white) - black) / span
        actual = torch.stack((alpha, read + adc_variance), -1)
        return dict(raw=raw, kind=kind, noise_declared=declared, noise_actual=actual,
                    noise=declared, white=torch.ones_like(alpha), regime=regimes,
                    alpha_scale=alpha_scale, beta_scale=beta_scale, jitter_factor=factors,
                    quantization_step=step_color.gather(1, phase_color)[:, None].expand(batch, frames, 4))
