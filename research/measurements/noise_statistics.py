"""Repeatable temporal-noise calibration from native seven-frame evidence.

Selectors use only frames 2,4,6; measurements use 1,3,5 minus reference 0.
RAW is never interpolated or shifted: frame-invariant additive pattern cancels.
Independent pilot flatness, temporal agreement, a motion/gradient budget and
an expanded footprint limit scene leakage. Report all three flatness cuts.

On each same-colour n x n difference, four quadrants form
    z = (d00 - d10 - d01 + d11) / 2.
This annihilates arbitrary additive rows/columns. Its variance and short-lag
covariance equal those of pixel noise if the quadrant separation exceeds the
covariance support plus the measured lag. Unlike subtracting estimated row
means, it does not insert a -1/n short-lag correlation. Rows/columns are measured
by cross-covariance of line means in two strips separated by eight sites; pixel
noise's finite-sample contribution has zero expectation. An affine line trend
is projected out, with n-2 degrees of freedom. Negative pooled excess variance
is retained as a diagnostic and truncated only when converting it to an SD.

This estimates short-range temporal noise and stochastic row/column offsets,
not fixed pattern, frame-wide offsets or arbitrary long-range covariance. The
distance-3 diagnostic and the spatial-window bootstrap expose limits of that model.

Usage: noise_statistics.py measure /tmp/n7-evidence [--write]
       noise_statistics.py synth-check [--device cpu|mps|cuda]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from n7.noise import CFA_PATTERNS, COLORS, sensor_noise  # noqa: E402

SCENES = ("night", "scene-1", "scene-2", "scene-3")
CORRELATIONS = dict(corr_1_h=((0, 1),), corr_1_v=((1, 0),), corr_sqrt2=((1, 1), (1, -1)),
                    corr_2_h=((0, 2),), corr_2_v=((2, 0),),
                    holdout_3_h=((0, 3),), holdout_3_v=((3, 0),))
FIT_CORRELATIONS = tuple(CORRELATIONS)[:5]
HOLDOUT = tuple(CORRELATIONS)[5:]
METRICS = ("variance_ratio", "row_ratio", "column_ratio", *FIT_CORRELATIONS)
ROW, COLUMN, DIRECT = 1+len(CORRELATIONS), 2+len(CORRELATIONS), 3+len(CORRELATIONS)
NATIVE_STEP = 1/(16380-2112)
DEFAULT_CALIBRATION = ROOT / "n7/calibration/noise.json"
METHOD = dict(window_native=64, stride_native=64, pilot_frames=[2, 4, 6],
              measured_frames=[1, 3, 5], reference_frame=0, pilot_sigma_same_color=1.5,
              halo_native=16, flatness_cuts=[.22, .30, .40], primary_flatness=.30,
              temporal_rms_max=.35, reliability_mean_min=.90, gradient_motion_max=.15,
              motion_p90_max_native=16., mean_plus_six_sigma_max=.85,
              row_column_strip_gap_same_color=8, bootstrap_replicates=512, bootstrap_seed=7,
              high_order_flatness=.22, high_order_frames=[0, 1, 3, 5],
              high_order_reliability_gate=False, code_fft_size=16384,
              code_period_search_native=[4, 32], code_coherence_threshold=.15, signal_bins=16,
              heldout_distance_same_color=3)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def phase_order(cfa):
    cfa = tuple(cfa)
    if cfa not in CFA_PATTERNS:
        raise ValueError("unsupported Bayer CFA")
    return (cfa.index(0), *(p for p in range(4) if cfa[p] == 1), cfa.index(2))


def green_offsets(cfa):
    first, second = phase_order(cfa)[1:3]
    return tuple(((first//2 + y - second//2)//2, (first%2 + x - second%2)//2)
                 for y in (-1, 1) for x in (-1, 1))


def lag_views(a, b, dy, dx):
    h, w = a.shape[-2:]
    return (a[..., max(0, -dy):h-max(0, dy), max(0, -dx):w-max(0, dx)],
            b[..., max(0, dy):h-max(0, -dy), max(0, dx):w-max(0, -dx)])


def difference_moments(difference, cfa):
    """Shared real/synthetic estimator; input 4xnxn standardized R,G1,G2,B.

    Returns [pixel variance, directional covariances, row excess,
    column excess, ordinary spatial difference variance], and green covariance.
    No observation-dependent clipping, trimming or outlier removal is applied.
    """
    d = np.asarray(difference, dtype=np.float64)
    if d.ndim != 3 or d.shape[0] != 4 or d.shape[1] != d.shape[2] or d.shape[1] < 24 or d.shape[1] % 2:
        raise ValueError("differences must have shape 4 x even n x n, n>=24")
    if not np.isfinite(d).all():
        raise ValueError("nonfinite difference")
    n, q = d.shape[-1], d.shape[-1]//2
    z = (d[:, :q, :q] - d[:, q:, :q] - d[:, :q, q:] + d[:, q:, q:]) / 2
    out = [(z*z).mean((1, 2))]
    for offsets in CORRELATIONS.values():
        products = [np.mean(a*b, axis=(-2, -1)) for a, b in
                    (lag_views(z, z, dy, dx) for dy, dx in offsets)]
        out.append(np.mean(products, axis=0))
    m = (n - METHOD["row_column_strip_gap_same_color"])//2
    axis = np.arange(n) - (n-1)/2
    for dimension in (-1, -2):
        a = (d[:, :, :m] if dimension == -1 else d[:, :m, :]).mean(dimension)
        b = (d[:, :, -m:] if dimension == -1 else d[:, -m:, :]).mean(dimension)
        a = a - a.mean(-1, keepdims=True) - (a*axis).sum(-1, keepdims=True) * axis / (axis*axis).sum()
        b = b - b.mean(-1, keepdims=True) - (b*axis).sum(-1, keepdims=True) * axis / (axis*axis).sum()
        out.append((a*b).sum(-1)/(n-2))
    out.append(d.var((1, 2), ddof=1))
    cross = np.mean([np.mean(a*b) for a, b in
                     (lag_views(z[1], z[2], dy, dx) for dy, dx in green_offsets(cfa))])
    return np.stack(out, 1), float(cross)


def measure_pair(reference, support, alpha, beta, cfa, kinds=None):
    """Measure a native Bayer pair; alpha/beta are [2,4] physical phases.

    A selected rectangular window must be wholly valid. A caller passes kinds
    from both frames; rejecting a whole affected window avoids biased partial
    line means and excludes censored/invalid samples from every statistic.
    """
    if reference.shape != support.shape or reference.ndim != 2 or any(s % 2 for s in reference.shape):
        raise ValueError("matching even-sized Bayer windows required")
    if kinds is not None and np.any(np.asarray(kinds) != 0):
        raise ValueError("censored or invalid samples in measurement window")
    order = phase_order(cfa)
    pair = np.stack([np.stack((reference[p//2::2, p%2::2], support[p//2::2, p%2::2]))
                     for p in order]).astype(np.float64)
    means = pair.mean((-2, -1))
    alpha, beta = np.asarray(alpha, np.float64), np.asarray(beta, np.float64)
    expected = (alpha[:, order].T * np.maximum(means, 0) + beta[:, order].T).sum(1)
    if not np.isfinite(expected).all() or np.any(expected <= 0):
        raise ValueError("declared difference variance must be finite and positive")
    moments, cross = difference_moments((pair[:, 1]-pair[:, 0])/np.sqrt(expected)[:, None, None], cfa)
    return moments, cross, means.mean(1)


def summarize(moments, green):
    m = np.asarray(moments).mean(0)
    result = {}
    for c, v in zip(COLORS, m):
        pixel = float(v[0])
        result[c] = dict(variance_ratio=float(pixel + max(v[ROW], 0) + max(v[COLUMN], 0)),
                         pixel_variance_ratio=pixel, row_ratio=float(np.sqrt(max(v[ROW], 0)/pixel)),
                         column_ratio=float(np.sqrt(max(v[COLUMN], 0)/pixel)),
                         row_excess_signed=float(v[ROW]), column_excess_signed=float(v[COLUMN]),
                         direct_difference_variance_ratio=float(v[DIRECT]),
                         **{k: float(v[i+1]/pixel) for i, k in enumerate(CORRELATIONS)})
    return dict(colors=result, green_cross=float(np.mean(green)/np.sqrt(m[1, 0]*m[2, 0])))


def bootstrap(moments, green, positions):
    """Resample spatial windows, keeping their shared reference/support pairs together."""
    _, group = np.unique(positions[:, 1:3], axis=0, return_inverse=True)
    count = np.bincount(group)
    sums = np.zeros((len(count), 4, moments.shape[-1]))
    cross = np.zeros(len(count))
    np.add.at(sums, group, moments)
    np.add.at(cross, group, green)
    rng = np.random.default_rng(METHOD["bootstrap_seed"])
    estimates, draws = [], []
    for _ in range(METHOD["bootstrap_replicates"]):
        chosen = rng.integers(len(count), size=len(count))
        n = count[chosen].sum()
        mean = sums[chosen].sum(0)/n
        draws.append(mean)
        estimates.append(summarize(mean[None], [cross[chosen].sum()/n]))
    result = {c: {k: np.quantile([v["colors"][c][k] for v in estimates], [.025, .975]).tolist()
                  for k in (*METRICS, *HOLDOUT, "row_excess_signed", "column_excess_signed")} for c in COLORS}
    result["green_cross"] = np.quantile([v["green_cross"] for v in estimates], [.025, .975]).tolist()
    return result, np.asarray(draws)


def temporal_cumulants(raw, declared_variance, cfa):
    """Unbiased four-frame k-statistics, averaged over pixels after normalization.

    Each pixel has its own unknown temporal mean. The normalizer is estimated
    from independent pilot frames (or known clean synthetic signal), not these
    four observations. Pool k2/k3/k4 before forming skewness and excess kurtosis.
    IID temporal noise and a static signal are assumptions, not established by
    having only four frames. There is no spatial detrending or tail clipping.
    """
    if raw.shape[0] != 4 or not np.isfinite(raw).all():
        raise ValueError("four finite frames required for temporal cumulants")
    planes = np.stack([raw[:, p//2::2, p%2::2] for p in phase_order(cfa)]).astype(np.float64)
    d = (planes-planes.mean(1, keepdims=True))/np.sqrt(declared_variance)[:, None, None, None]
    m2, m3, m4 = (np.mean(d**power, axis=1) for power in (2, 3, 4))
    return np.stack(((4/3*m2).mean((1, 2)), (8/3*m3).mean((1, 2)),
                     (40/3*m4-24*m2*m2).mean((1, 2))), 1)


def higher_summary(cumulants):
    k = np.asarray(cumulants).mean(0)
    return {c: dict(temporal_variance=float(v[0]), skewness=float(v[1]/v[0]**1.5),
                    excess_kurtosis=float(v[2]/v[0]**2)) for c, v in zip(COLORS, k)}


def higher_bootstrap(cumulants):
    rng = np.random.default_rng(METHOD["bootstrap_seed"])
    draws = [higher_summary(cumulants[rng.integers(len(cumulants), size=len(cumulants))])
             for _ in range(METHOD["bootstrap_replicates"])]
    return {c: {k: np.quantile([d[c][k] for d in draws], [.025, .975]).tolist()
                for k in ("temporal_variance", "skewness", "excess_kurtosis")} for c in COLORS}


def code_spacing(raw, declared_variance, cfa):
    """Separate the finest occupied ADC grid from a strong histogram comb.

    A minimum/median unique-value gap misses populous coarse clusters separated
    by sparse fine codes. The histogram's characteristic-function magnitude
    detects these clusters; no skewness/kurtosis enters this estimate.
    """
    out = []
    for i, p in enumerate(phase_order(cfa)):
        values = np.asarray(raw[:, p//2::2, p%2::2], np.float64).ravel()
        gaps = np.diff(np.unique(values))
        gaps = gaps[gaps > NATIVE_STEP/4]
        finest = float(np.quantile(gaps, .1)) if len(gaps) else NATIVE_STEP
        codes = np.rint(values/NATIVE_STEP).astype(np.int64)
        histogram = np.bincount(codes-codes.min())
        frequency = np.fft.rfftfreq(METHOD["code_fft_size"])
        spectrum = np.abs(np.fft.rfft(histogram, n=METHOD["code_fft_size"]))/len(codes)
        low, high = METHOD["code_period_search_native"]
        selected = np.flatnonzero((frequency >= 1/high) & (frequency <= 1/low))
        best = selected[np.argmax(spectrum[selected])]
        step = float(NATIVE_STEP/frequency[best])
        coherence = float(spectrum[best])
        effective = step if coherence > METHOD["code_coherence_threshold"] else NATIVE_STEP
        out.append([finest, step, coherence, effective, effective/np.sqrt(declared_variance[i])])
    return np.asarray(out)


def spacing_summary(records):
    values = np.asarray(records)
    return {c: dict(finest_step=float(np.median(values[:, i, 0])),
                    peak_spacing=float(np.median(values[:, i, 1])),
                    coherence=float(np.median(values[:, i, 2])),
                    strong_fraction=float(np.mean(values[:, i, 2] > METHOD["code_coherence_threshold"])),
                    effective_step=float(np.median(values[:, i, 3])),
                    step_over_declared_sigma_p10_p50_p90=np.quantile(values[:, i, 4], [.1, .5, .9]).tolist())
            for i, c in enumerate(COLORS)}


def signal_histogram(levels, count=16):
    """Joint colour means and weights, not RAW pixels or per-frame evidence."""
    values = np.asarray(levels)
    groups = np.array_split(np.argsort(values[:, 1:3].mean(1)), min(len(values), count))
    return [dict(weight=len(g)/len(values), mean=values[g].mean(0).tolist(), windows=len(g)) for g in groups]


def load_evidence(root, scene):
    folder = Path(root)/scene
    meta = json.loads((folder/"metadata.json").read_text())
    h, w, frames = meta["height"], meta["width"], meta["frames"]
    if frames != 7 or h % 2 or w % 2 or meta["reference_frame"] != 0:
        raise ValueError(f"{scene}: expected seven even-sized frames with reference 0")
    expected = dict(raw=((7, h, w), "<f4"), kinds=((7, h, w), "u1"),
                    flow=((7, -(-h//16), -(-w//16), 2), "<f4"),
                    reliability=((7, h//2, w//2), "<f4"))
    arrays, identity = {}, {}
    for name, (shape, dtype) in expected.items():
        record = meta["arrays"][name]
        path = folder/record["path"]
        digest = sha256(path)
        if tuple(record["shape"]) != shape or np.dtype(record["dtype"]) != np.dtype(dtype):
            raise ValueError(f"{scene}/{name}: wrong shape/dtype")
        if path.stat().st_size != np.prod(shape)*np.dtype(dtype).itemsize or digest != record["sha256"]:
            raise ValueError(f"{scene}/{name}: evidence bytes/hash mismatch")
        arrays[name] = np.memmap(path, dtype, "r", shape=shape)
        identity[name] = dict(record, content_hash_checked=True)
    return meta, arrays, dict(metadata_sha256=sha256(folder/"metadata.json"), arrays=identity)


def measure_scene(root, scene):
    meta, arrays, identity = load_evidence(root, scene)
    raw, kinds, flow, reliability = (arrays[k] for k in ("raw", "kinds", "flow", "reliability"))
    cfa, order = meta["cfa"], phase_order(meta["cfa"])
    alpha, beta = np.array(meta["noise_alpha"]), np.array(meta["noise_beta"])
    if alpha.shape != (7, 4) or beta.shape != (7, 4) or not np.isfinite(alpha+beta).all() or min(alpha.min(), beta.min()) < 0:
        raise ValueError(f"{scene}: invalid noise coefficients")
    n, halo = METHOD["window_native"]//2, METHOD["halo_native"]//2
    side = n+2*halo
    axis = np.arange(side)-(side-1)/2
    ygrid, xgrid = np.meshgrid(axis, axis, indexing="ij")
    design = np.stack((np.ones_like(ygrid), ygrid, xgrid))
    energy = (design*design).sum((1, 2))
    pilots = METHOD["pilot_frames"]
    pilot = np.stack([np.stack([gaussian_filter(np.asarray(raw[f, p//2::2, p%2::2]),
                                                METHOD["pilot_sigma_same_color"]) for p in order]) for f in pilots])
    moments, cross, quality, positions, means = [], [], [], [], []
    higher, higher_levels, spacing = [], [], []
    counts = dict(candidate_spatial_windows=0, pilot_valid=0, pilot_flat_static=0,
                  measured_valid_pairs=0, reliable_pairs=0, motion_gradient_pairs=0)
    for y in range(16, raw.shape[1]//2-n-16, n):
        for x in range(16, raw.shape[2]//2-n-16, n):
            counts["candidate_spatial_windows"] += 1
            if np.any(kinds[pilots, 2*(y-halo):2*(y+n+halo), 2*(x-halo):2*(x+n+halo)] != 0):
                continue
            counts["pilot_valid"] += 1
            p = pilot[:, :, y-halo:y+n+halo, x-halo:x+n+halo].astype(np.float64)
            mean = p.mean((0, 2, 3))
            sigma = np.sqrt(alpha[pilots][:, order].mean(0)*np.maximum(mean, 0) + beta[pilots][:, order].mean(0))
            if not np.isfinite(p).all() or np.any(sigma <= 0):
                continue
            average = p.mean(0)
            coefficients = (average[:, None]*design).sum((-2, -1))/energy
            residual = average - (coefficients[:, :, None, None]*design).sum(1)
            flatness = float(np.max(np.sqrt((residual*residual).mean((1, 2)))/sigma))
            temporal = float(np.max(np.sqrt(((p-average[None])**2).mean((0, 2, 3)))/sigma))
            if (flatness > max(METHOD["flatness_cuts"]) or temporal > METHOD["temporal_rms_max"]
                    or np.any(mean+6*sigma > METHOD["mean_plus_six_sigma_max"])):
                continue
            counts["pilot_flat_static"] += 1
            area = (slice(2*y, 2*(y+n)), slice(2*x, 2*(x+n)))
            levels = p[:, :, halo:halo+n, halo:halo+n].mean((0, 2, 3))
            declared = alpha[0, order]*np.maximum(levels, 0)+beta[0, order]
            geometry = {}
            for frame in METHOD["measured_frames"]:
                field = flow[frame, 2*y//16:-(-2*(y+n)//16), 2*x//16:-(-2*(x+n)//16)]
                motion = float(np.quantile(np.linalg.norm(field, axis=-1), .9))
                budget = float(np.max(np.linalg.norm(coefficients[:, 1:], axis=1)*motion/(2*sigma)))
                if np.isfinite(motion) and motion <= METHOD["motion_p90_max_native"] and budget <= METHOD["gradient_motion_max"]:
                    geometry[frame] = (motion, budget)
            four = METHOD["high_order_frames"]
            four_valid = not np.any(kinds[four, area[0], area[1]] != 0)
            if four_valid and len(geometry) == 3 and flatness <= METHOD["high_order_flatness"]:
                higher.append(temporal_cumulants(raw[four, area[0], area[1]], declared, cfa))
                higher_levels.append(levels)
            before = len(moments)
            for frame in METHOD["measured_frames"]:
                kind = kinds[[0, frame], area[0], area[1]]
                if np.any(kind != 0):
                    continue
                counts["measured_valid_pairs"] += 1
                trust = float(reliability[frame, y:y+n, x:x+n].mean())
                if not np.isfinite(trust) or trust < METHOD["reliability_mean_min"]:
                    continue
                counts["reliable_pairs"] += 1
                if frame not in geometry:
                    continue
                motion, budget = geometry[frame]
                counts["motion_gradient_pairs"] += 1
                v, g, level = measure_pair(raw[0][area], raw[frame][area], alpha[[0, frame]], beta[[0, frame]], cfa, kind)
                moments.append(v)
                cross.append(g)
                quality.append((flatness, motion, budget, temporal, trust))
                positions.append((frame, y, x))
                means.append(level)
            if len(moments) > before and four_valid and flatness <= METHOD["primary_flatness"]:
                spacing.append(code_spacing(raw[four, area[0], area[1]], declared, cfa))
    moments, cross, quality, positions, means = map(np.asarray, (moments, cross, quality, positions, means))
    if not len(moments):
        raise ValueError(f"{scene}: no eligible windows")
    controls = {}
    for cut in METHOD["flatness_cuts"]:
        chosen = quality[:, 0] <= cut
        if not np.any(chosen):
            raise ValueError(f"{scene}: no windows at flatness {cut}")
        control = summarize(moments[chosen], cross[chosen])
        control.update(pair_windows=int(chosen.sum()), spatial_windows=int(len(np.unique(positions[chosen, 1:], axis=0))))
        controls[f"{cut:.2f}"] = control
    selected = quality[:, 0] <= METHOD["primary_flatness"]
    result = dict(controls[f'{METHOD["primary_flatness"]:.2f}'])
    number = int(selected.sum())
    intervals, draws = bootstrap(moments[selected], cross[selected], positions[selected])
    higher = np.asarray(higher)
    if len(higher) < 2 or not spacing:
        raise ValueError(f"{scene}: insufficient valid high-order/code-spacing windows")
    result.update(cfa=cfa, noise_alpha=meta["noise_alpha"], noise_beta=meta["noise_beta"],
                  sample_counts=dict(differences_per_color=number*n*n, raw_samples_per_color=2*number*n*n,
                                     contrasts_per_color=number*(n//2)**2,
                                     corr_1_h_pairs_per_color=number*(n//2)*(n//2-1),
                                     corr_1_v_pairs_per_color=number*(n//2)*(n//2-1),
                                     corr_sqrt2_pairs_per_color=number*2*(n//2-1)**2,
                                     corr_2_h_pairs_per_color=number*(n//2)*(n//2-2),
                                     corr_2_v_pairs_per_color=number*(n//2)*(n//2-2),
                                     holdout_3_h_pairs_per_color=number*(n//2)*(n//2-3),
                                     holdout_3_v_pairs_per_color=number*(n//2)*(n//2-3),
                                     green_cross_pairs=number*(n-1)**2),
                  mean_signal=dict(zip(COLORS, means[selected].mean(0).tolist())),
                  selection_counts=counts, controls=controls,
                  selection_sha256=hashlib.sha256(positions[selected].astype("<i4").tobytes()).hexdigest(),
                  selection_diagnostics=dict(motion_p90_mean=float(quality[selected, 1].mean()),
                                             gradient_motion_max=float(quality[selected, 2].max()),
                                             pilot_temporal_max=float(quality[selected, 3].max()),
                                             reliability_mean_min=float(quality[selected, 4].min())),
                  bootstrap_95=intervals, evidence=identity,
                  signal_histogram=signal_histogram(means[selected], METHOD["signal_bins"]),
                  code_spacing=dict(windows=len(spacing), colors=spacing_summary(spacing),
                                    metadata_noise_approximation=meta["source"]["noise_approximation"]),
                  high_order=dict(windows=len(higher), temporal_pixels_per_color=len(higher)*n*n,
                                  limited_windows=len(higher) < 30,
                                  colors=higher_summary(higher), bootstrap_95=higher_bootstrap(higher),
                                  signal_histogram=signal_histogram(higher_levels, METHOD["signal_bins"]),
                                  assumption="四帧静态且时间独立；独立pilot归一；不以配准可靠度筛选被测噪声；少量日景窗口的区间不稳定。"),
                  _bootstrap_moments=draws, _levels=means[selected])
    return result


def make_kernel(taps):
    k = np.zeros((5, 5))
    k[2, 2] = 1.
    for value, offsets in zip(taps, (((0, 1), (0, -1)), ((1, 0), (-1, 0)),
                                     ((1, 1), (1, -1), (-1, 1), (-1, -1)),
                                     ((0, 2), (0, -2)), ((2, 0), (-2, 0)))):
        for y, x in offsets:
            k[2+y, 2+x] = value
    return k/np.sqrt(np.sum(k*k))


def covariance(a, b, dy, dx):
    # Filter coefficients refer to input offsets: output lag reverses their shift.
    left, right = lag_views(a, b, -dy, -dx)
    return float(np.sum(left*right))


def model_correlations(kernels, coupling):
    def response(k, offsets=((0, 0),)):
        out = np.zeros((9, 9))
        for y, x in offsets:
            out[2+y:7+y, 2+x:7+x] += k/len(offsets)
        return out
    first, second = kernels["G1"], kernels["G2"]
    offsets = green_offsets((2, 1, 1, 0))
    green1 = np.stack((response(first), coupling*response(second, offsets)))
    green2 = np.stack((coupling*response(first, tuple((-y, -x) for y, x in offsets)), response(second)))
    green1 /= np.sqrt((green1*green1).sum())
    green2 /= np.sqrt((green2*green2).sum())
    fields = {"R": response(kernels["R"])[None], "G1": green1,
              "G2": green2, "B": response(kernels["B"])[None]}
    result = {c: {name: float(np.mean([covariance(k, k, y, x) for y, x in shifts]))
                  for name, shifts in CORRELATIONS.items()} for c, k in fields.items()}
    result["green_cross"] = float(np.mean([covariance(green1, green2, y, x) for y, x in offsets]))
    return result


def fit_profile(scenes, regime):
    """Fit signed moments within one acquisition regime, with one final constraint.

    Independent q^2/12 ADC errors are an approximation checked by synthesis.
    Pre-ADC covariance is corrected for this measured quantization contribution;
    neither third/fourth moments nor distance 3 enters the optimization.
    """
    names = ("night",) if regime == "night" else SCENES[1:]
    sources = [scenes[s] for s in names]
    rng = np.random.default_rng(83)
    draws = np.mean([np.asarray(s["_bootstrap_moments"])[rng.permutation(METHOD["bootstrap_replicates"])]
                     for s in sources], axis=0)
    measured_steps = {c: float(np.median([s["code_spacing"]["colors"][c]["effective_step"] for s in sources])) for c in COLORS}
    steps = {c: max(1, round(q/NATIVE_STEP))*NATIVE_STEP for c, q in measured_steps.items()}
    quantum = {c: q*q/12 for c, q in steps.items()}
    variance, row, column, line_fit, latent, attenuation, target = {}, {}, {}, {}, {}, {}, {}
    pixel_variance = {}
    for i, c in enumerate(COLORS):
        records = [s["colors"][c] for s in sources]
        pixel = float(np.mean([r["pixel_variance_ratio"] for r in records]))
        pixel_variance[c] = pixel
        qratio = []
        for s in sources:
            phase = phase_order(s["cfa"])[i]
            a, b = s["noise_alpha"][0][phase], s["noise_beta"][0][phase]
            qratio.append(np.mean(quantum[c]/(a*np.maximum(np.asarray(s["_levels"])[:, i], 0)+b)))
        before_adc = pixel-float(np.mean(qratio))
        if before_adc <= 0:
            raise ValueError(f"{regime}/{c}: measured ADC step exceeds the noise variance")
        line_fit[c] = {}
        fitted_lines = []
        for name, index in (("row", ROW), ("column", COLUMN)):
            signed = float(np.mean([r[f"{name}_excess_signed"] for r in records]))
            ci = np.quantile(draws[:, i, index], [.025, .975]).tolist()
            fitted = max(signed, 0.) if ci[0] > 0 else 0.
            fitted_lines.append(fitted)
            line_fit[c][name] = dict(signed_mean=signed, bootstrap_95=ci, fitted_variance=fitted,
                                     shrunk_to_zero=ci[0] <= 0, negative_interval=ci[1] < 0)
        vr, vc = fitted_lines
        variance[c] = pixel+vr+vc
        row[c], column[c] = float(np.sqrt(vr/before_adc)), float(np.sqrt(vc/before_adc))
        attenuation[c] = before_adc/pixel
        target[c] = {k: float(np.mean([r[k] for r in records])) for k in FIT_CORRELATIONS}
        latent[c] = {k: v/attenuation[c] for k, v in target[c].items()}
    target["green_cross"] = float(np.mean([s["green_cross"] for s in sources]))
    green_amplitude = []
    for s in sources:
        normalized = []
        for i, c in ((1, "G1"), (2, "G2")):
            phase = phase_order(s["cfa"])[i]
            declared = s["noise_alpha"][0][phase]*np.maximum(np.asarray(s["_levels"])[:, i], 0)+s["noise_beta"][0][phase]
            normalized.append((variance[c]-quantum[c]/declared)/(1+row[c]**2+column[c]**2))
        green_amplitude.append(np.mean(np.sqrt(normalized[0]*normalized[1])))
    green_attenuation = float(np.mean(green_amplitude)/np.sqrt(pixel_variance["G1"]*pixel_variance["G2"]))
    latent["green_cross"] = target["green_cross"]/green_attenuation
    def unpack(parameters):
        return {c: make_kernel(parameters[5*i:5*i+5]) for i, c in enumerate(COLORS)}
    def residual(parameters):
        predicted = model_correlations(unpack(parameters), parameters[-1])
        return np.array([predicted[c][k]-latent[c][k] for c in COLORS for k in FIT_CORRELATIONS]
                        + [predicted["green_cross"]-latent["green_cross"]])
    initial = np.array([latent[c][k]/2 for c in COLORS for k in FIT_CORRELATIONS]+[.5])
    solution = least_squares(residual, initial, bounds=([-0.4]*20+[0.], [.4]*20+[2.]),
                             xtol=1e-12, ftol=1e-12, gtol=1e-12)
    if not solution.success or np.max(np.abs(residual(solution.x))) > .005:
        raise ValueError(f"{regime}: directional kernel fit failed")
    kernels = unpack(solution.x)
    predicted = model_correlations(kernels, solution.x[-1])
    holdout = {}
    for c in COLORS:
        holdout[c] = {}
        for metric in HOLDOUT:
            value = predicted[c][metric]*attenuation[c]
            center = float(np.mean([s["colors"][c][metric] for s in sources]))
            interval = [min(s["bootstrap_95"][c][metric][0] for s in sources),
                        max(s["bootstrap_95"][c][metric][1] for s in sources)]
            holdout[c][metric] = dict(measured=center, predicted=value, measured_95_envelope=interval,
                                      outside_interval=not interval[0] <= value <= interval[1], fitted=False)
    jitter = {}
    for c in COLORS:
        if regime == "night":
            half = .15
        else:
            lo = min(s["bootstrap_95"][c]["variance_ratio"][0] for s in sources)
            hi = max(s["bootstrap_95"][c]["variance_ratio"][1] for s in sources)
            half = max(.05, abs(lo/variance[c]-1), abs(hi/variance[c]-1))
        jitter[c] = [1-half, 1+half]
    return dict(scenes=list(names), fit=dict(kernels={c: k.tolist() for c, k in kernels.items()},
                green_coupling=float(solution.x[-1]), variance_scale=variance,
                row_ratio=row, column_ratio=column, effective_code_step=steps,
                measured_effective_code_step=measured_steps,
                quantization_variance=quantum, default_jitter=jitter, line_fit=line_fit,
                target_correlations=target, latent_target_correlations=latent,
                predicted_latent_correlations=predicted,
                quantization_attenuation=attenuation, green_quantization_attenuation=green_attenuation,
                max_correlation_fit_error=float(np.max(np.abs(residual(solution.x))))),
                ranges=empirical_ranges({name: scenes[name] for name in names}),
                known_differences=dict(distance_3=holdout,
                    higher_order="偏度和峰度未拟合。实拍红蓝的负超额峰度不能由未量化的泊松/高斯线性组合产生；有效码距的作用须看synth-check同seed对照，不能据二阶通过声称高阶已匹配。",
                    code_structure="硬量化只复现主要码距；实拍还含稀疏细码、非线性码距及可能的后处理。日景2蓝色的码距比其他日景大，单个日景档不能覆盖完整的亮度依赖。"),
                jitter_reason=("只有一个夜景；围绕标定倍率±15%是保守假设，未经跨夜景验证。" if regime == "night" else
                               "逐色对称范围覆盖三日景方差比的95%区间，最小半宽5%；α、β共享因子。"),
                notes=["档内各景等权；有符号行列估计合并后，仅95%区间下界>0才保留。",
                       "code_step是强取值频数周期的有效间距；不是唯一值的最小间距，也不是已识别的物理ADC位深。",
                       "生成码距取最近原生ADC整数步，保留未取整测量值；避免不相容的两次取整造成均值偏差，并且量化方差只计一次。",
                       "q²/12近似计入实际β；先从连续噪声扣除，再在相关化后量化；方向核拟合补偿相应相关衰减。",
                       "高阶矩与距离3未参与拟合；其差异独立报告，不作为核心二阶统计验收通过的依据。"])


def empirical_ranges(scenes):
    result = {c: {k: [min(s["colors"][c][k] for s in scenes.values()),
                       max(s["colors"][c][k] for s in scenes.values())] for k in (*METRICS, *HOLDOUT)} for c in COLORS}
    result["green_cross"] = [min(s["green_cross"] for s in scenes.values()), max(s["green_cross"] for s in scenes.values())]
    return result


def print_scene(name, scene):
    counts = scene["sample_counts"]
    print(f"\n{name}: 空间窗口={scene['spatial_windows']} 帧对窗口={scene['pair_windows']} "
          f"每色差分样本={counts['differences_per_color']} 原始样本={counts['raw_samples_per_color']} "
          f"对比样本={counts['contrasts_per_color']}")
    print("颜色   方差比     行比      列比       ρ1水平    ρ1垂直    ρ√2       ρ2水平    ρ2垂直    留出ρ3水平 留出ρ3垂直")
    for c in COLORS:
        r = scene["colors"][c]
        print(f"{c:<4} " + " ".join(f"{r[k]:+9.5f}" for k in (*METRICS, *HOLDOUT)))
    print(f"跨绿原生对角相关={scene['green_cross']:.6f} "
          f"95%空间窗口bootstrap={scene['bootstrap_95']['green_cross'][0]:.6f}..{scene['bootstrap_95']['green_cross'][1]:.6f}")
    print("平坦度检查  帧对窗口   方差比(R/G1/G2/B)                     跨绿相关   相对主测量最大相关差")
    for cut, control in scene["controls"].items():
        delta = max(abs(control["colors"][c][k]-scene["colors"][c][k]) for c in COLORS for k in FIT_CORRELATIONS)
        ratios = "/".join(f"{control['colors'][c]['variance_ratio']:.4f}" for c in COLORS)
        print(f"{cut:>8} {control['pair_windows']:9d}   {ratios:<35} {control['green_cross']:.6f}   {delta:.6f}")
    print(f"四帧高阶矩：严格独立选窗={scene['high_order']['windows']}，每色时间像素={scene['high_order']['temporal_pixels_per_color']}；不加可靠度门。")
    print("颜色  偏度[95%]                         超额峰度[95%]                     最细码距    有效码距    频数周期强度 q/σ中位")
    for c in COLORS:
        r, ci = scene["high_order"]["colors"][c], scene["high_order"]["bootstrap_95"][c]
        q = scene["code_spacing"]["colors"][c]
        print(f"{c:<3} {r['skewness']:+.4f}[{ci['skewness'][0]:+.4f},{ci['skewness'][1]:+.4f}] "
              f"{r['excess_kurtosis']:+.4f}[{ci['excess_kurtosis'][0]:+.4f},{ci['excess_kurtosis'][1]:+.4f}] "
              f"{q['finest_step']:.7f} {q['effective_step']:.7f} {q['coherence']:.4f} "
              f"{q['step_over_declared_sigma_p10_p50_p90'][1]:.4f}")


def day_green_separation(scenes):
    result = {}
    for c in ("G1", "G2"):
        second = scenes["scene-2"]["bootstrap_95"][c]["variance_ratio"]
        others = {s: scenes[s]["bootstrap_95"][c]["variance_ratio"] for s in ("scene-1", "scene-3")}
        result[c] = dict(scene_2_95=second, other_scenes_95=others,
                         disjoint=all(second[0] > ci[1] for ci in others.values()))
    return dict(colors=result, conclusion="日景2的两绿方差比95%区间均与日景1、3分离；日景默认抖动覆盖三景区间。只有三景，不据此推定完整ISO/亮度模型。")


def measure(args):
    print("64×64原生窗口；帧2/4/6独立筛选，帧1/3/5减参考0；RAW不插值、不平移。")
    print("16像素保护区；可靠度均值≥0.90；位移P90≤16；梯度×位移≤0.15σ；静态RMS≤0.35σ。")
    print("平坦度为独立均值低通后去平面的RMS/σ，主阈值0.30；排除非0类别及均值+6σ>0.85窗口。")
    print("方差分母为两帧各自α·max(mean,0)+β之和；β含量化。档内有符号行列方差合并后再约束，95%下界≤0则收缩为零。")
    print("短距相关由四象限差消除行列；行列用隔开8格的条带交叉估计。样本计数不代表相互独立。")
    scenes = {}
    for name in SCENES:
        scenes[name] = measure_scene(args.evidence, name)
        print_scene(name, scenes[name])
    profiles = {name: fit_profile(scenes, name) for name in ("night", "day")}
    for name, profile in profiles.items():
        fit = profile["fit"]
        print(f"\n{name}独立拟合：中心/h1/v1/对角/h2/v2；单位能量；距离3与高阶矩未参加拟合。")
        for c in COLORS:
            k = np.asarray(fit["kernels"][c])
            taps = (k[2, 2], k[2, 3], k[3, 2], k[3, 3], k[2, 4], k[4, 2])
            bounds = fit["default_jitter"][c]
            print(f"{c:<3} " + "/".join(f"{v:+.6f}" for v in taps)
                  + f" 能量={np.sum(k*k):.10f} 方差倍率={fit['variance_scale'][c]:.6f} "
                  f"行/列={fit['row_ratio'][c]:.5f}/{fit['column_ratio'][c]:.5f} "
                  f"抖动=[{bounds[0]:.5f},{bounds[1]:.5f}] q={fit['effective_code_step'][c]:.7f}")
        print(f"跨绿混合={fit['green_coupling']:.8f} 最大拟合误差={fit['max_correlation_fit_error']:.3e}")
        print(profile["jitter_reason"])
    separation = day_green_separation(scenes)
    print(separation["conclusion"])
    print("已核验四景16个数组SHA-256；日景高阶窗口较少，尤其日景2，仅作诊断。")
    if args.write:
        result = dict(schema="n7-noise-calibration-v2", method=METHOD,
                      scenes={name: {k: v for k, v in scene.items() if not k.startswith("_")} for name, scene in scenes.items()},
                      profiles=profiles, day_green_separation=separation,
                      command=[sys.executable, "-B", *sys.argv], environment={"PYTHONDONTWRITEBYTECODE": "1"},
                      source_sha256={"measurements/noise_statistics.py": sha256(__file__),
                                     "n7/noise.py": sha256(ROOT/"n7/noise.py")},
                      notes=["仅标定噪声统计；四景像素不进入训练、蒸馏或选模目标。",
                             "原坐标差分抵消时不变加性固定图案；独立帧平坦度、静态与位移检查限制信号残差，但不证明其严格为零。",
                             "方差比为像素与额外行列方差之和除以声明差分方差；另存直接差分空间方差作诊断。",
                             "距离1、2区分水平和垂直；对角距离√2仍为两方向平均；跨绿按四个原生对角方向等权平均。",
                             "有限支撑、平稳噪声是假设；距离3及高阶矩是未参与拟合的独立诊断，允许暴露模型不足。",
                             "行列比截零前的估计及空间窗口bootstrap区间均保留；共享参考帧的帧对一同重采样。",
                             "负行列区间也可能提示长程协方差/去趋势假设偏差；不把其全部解释为没有物理行列噪声。",
                             "默认生成使用标定倍率×档内抖动；noise_declared（兼容别名noise）交给模型，noise_actual仅用于诊断。",
                             "夜景半宽T=sqrt(u_real²+u_synth²)，u=max(|点估计-95%bootstrap端点|)。",
                             "日景只使用三日景点范围及其bootstrap包络；两端分别与合成bootstrap半宽平方和合成。行列零收缩因此与测量不确定性一致。",
                             "有效码距来自频数谱的强周期；稀疏细码仍存在，单个硬量化级不能完整模拟交付RAW编码/后处理。",
                             "已知差异由synth-check打印：保留14位量化对照、有效码距版本、高阶矩及距离3留出结果；不以这些统计回拟核。"])
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
        print(f"已写入 {args.write}")


def synthetic_measurement(calibration, *, mode, seed, bursts, device, higher=False, effective=True):
    """Default public API, matched signal histogram, declared metadata denominator."""
    sources = [calibration["scenes"][s] for s in calibration["profiles"][mode]["scenes"]]
    entries, weights = [], []
    for source in sources:
        histogram = source["high_order"]["signal_histogram"] if higher else source["signal_histogram"]
        for item in histogram:
            entries.append((source, item["mean"]))
            weights.append(item["weight"]/len(sources))
    chosen = np.searchsorted(np.cumsum(weights), (np.arange(bursts)+.5)/bursts)
    side, chunk = METHOD["window_native"], 32
    moments, crosses, positions, cumulants, biases = [], [], [], [], []
    for start in range(0, bursts, chunk):
        records = [entries[i] for i in chosen[start:start+chunk]]
        size = len(records)
        clean = np.empty((size, 4, side, side), np.float32)
        cfa = np.array([s["cfa"] for s, _ in records])
        alpha = np.array([s["noise_alpha"][0] for s, _ in records], np.float32)[:, None]
        beta = np.array([s["noise_beta"][0] for s, _ in records], np.float32)[:, None]
        for b, (_, levels) in enumerate(records):
            for p, level in zip(phase_order(cfa[b]), levels):
                clean[b, :, p//2::2, p%2::2] = level
        observation = sensor_noise(torch.as_tensor(clean, device=device), cfa, alpha, beta, calibration,
                                   regime=mode, seed=seed+104729*start, effective_quantization=effective)
        raw, kinds = observation["raw"].cpu().numpy(), observation["kind"].cpu().numpy()
        declared = observation["noise_declared"].cpu().numpy()
        if not (np.array_equal(declared[..., 0], np.broadcast_to(alpha, (size, 4, 4)))
                and np.array_equal(declared[..., 1], np.broadcast_to(beta, (size, 4, 4)))
                and torch.equal(observation["noise"], observation["noise_declared"])):
            raise ValueError("model metadata differs from the declared input")
        if np.any(kinds != 0):
            raise ValueError("synthetic validation unexpectedly encountered ADC censoring")
        for b, (_, levels) in enumerate(records):
            order = phase_order(cfa[b])
            normalizer = declared[b, 0, order, 0]*np.maximum(levels, 0)+declared[b, 0, order, 1]
            biases.append([(raw[b, :, p//2::2, p%2::2].mean()-level)/np.sqrt(v)
                           for p, level, v in zip(order, levels, normalizer)])
            if higher:
                cumulants.append(temporal_cumulants(raw[b], normalizer, cfa[b]))
            else:
                for f in range(1, 4):
                    v, g, _ = measure_pair(raw[b, 0], raw[b, f], declared[b, [0, f], :, 0],
                                           declared[b, [0, f], :, 1], cfa[b], kinds[b, [0, f]])
                    moments.append(v)
                    crosses.append(g)
                    positions.append((f, start+b, 0))
    if higher:
        result = dict(colors=higher_summary(cumulants), bootstrap_95=higher_bootstrap(np.asarray(cumulants)))
    else:
        result = summarize(moments, crosses)
        result["bootstrap_95"], _ = bootstrap(np.asarray(moments), np.asarray(crosses), np.asarray(positions))
        result["pair_windows"] = len(moments)
    bias = np.asarray(biases)
    result.update(bursts=bursts, mean_bias_sigma=dict(zip(COLORS, bias.mean(0).tolist())),
                  mean_bias_se=dict(zip(COLORS, (bias.std(0, ddof=1)/np.sqrt(bursts)).tolist())))
    return result


def acceptance_interval(sources, color, metric, synthetic, higher=False):
    """Independent real/synthetic 95% bootstrap radii combined in quadrature.

    Night: m_r +/- sqrt(u_r^2+u_s^2), each u=max(m-L,U-m).
    Day: [min(m_r)-sqrt(u_lo^2+u_s^2), max(m_r)+sqrt(u_hi^2+u_s^2)],
    u_lo=min(m_r)-min(L_r), u_hi=max(U_r)-max(m_r), using ONLY day scenes.
    The envelope includes uncertainty needed to allow insignificant line terms
    to shrink to zero. Point ranges are retained separately in calibration.
    """
    if higher:
        sources = [s["high_order"] for s in sources]
    if color is None:
        points = [s[metric] for s in sources]
        intervals = [s["bootstrap_95"][metric] for s in sources]
        value, ci = synthetic[metric], synthetic["bootstrap_95"][metric]
    else:
        points = [s["colors"][color][metric] for s in sources]
        intervals = [s["bootstrap_95"][color][metric] for s in sources]
        value, ci = synthetic["colors"][color][metric], synthetic["bootstrap_95"][color][metric]
    us = max(abs(value-ci[0]), abs(ci[1]-value))
    lo, hi = min(points), max(points)
    ulo = max(0., lo-min(c[0] for c in intervals))
    uhi = max(0., max(c[1] for c in intervals)-hi)
    if len(points) == 1:
        ulo = uhi = max(ulo, uhi)
    return (lo-np.hypot(ulo, us), hi+np.hypot(uhi, us)), float(np.mean(points))


def synth_check(args):
    calibration = json.loads(args.calibration.read_text())
    for path, digest in calibration["source_sha256"].items():
        if sha256(ROOT/path) != digest:
            raise ValueError(f"{path} changed: rerun measure --write before synth-check")
    failures, heldout_differences, higher_differences, limited_higher = 0, 0, 0, 0
    report = {}
    print(f"分档检查：device={args.device} seed={args.seed} 每档{args.bursts}组×4帧×64×64；默认调用，泊松/读出/有效码距/抖动开启。")
    print("分母只取返回的noise_declared，已逐值核对等于传入声明值；noise别名也等于noise_declared。")
    print("夜景容差T=√(u实拍²+u合成²)，u=max(|估计-95%bootstrap端点|)；合成按独立burst重采样。")
    print("日景只取三日景点范围及bootstrap包络，两端不确定度分别与u合成平方和合成；不使用夜景并集。")
    print("亮度按实拍逐色联合均值直方图匹配；核心共用measure_pair，高阶共用四帧k统计量。")
    print("距离3与偏度/峰度为未参与拟合的诊断，DIFF明确记录为已知差异，不计入核心二阶统计通过数。")
    for i, mode in enumerate(("night", "day")):
        sources = [calibration["scenes"][s] for s in calibration["profiles"][mode]["scenes"]]
        measured = synthetic_measurement(calibration, mode=mode, seed=args.seed+1000003*i,
                                         bursts=args.bursts, device=args.device)
        print(f"\n{mode}: 帧对窗口={measured['pair_windows']}；实拍中心为档内各景等权平均。")
        print("颜色  指标                实拍中心    合成         差           档内验收区间                 结果")
        for c in COLORS:
            for metric in METRICS:
                value = measured["colors"][c][metric]
                (lo, hi), center = acceptance_interval(sources, c, metric, measured)
                passed = lo <= value <= hi
                failures += not passed
                print(f"{c:<4} {metric:<18} {center:+.6f}  {value:+.6f}  {value-center:+.6f}  [{lo:+.6f},{hi:+.6f}] {'OK' if passed else 'FAIL'}")
        (lo, hi), center = acceptance_interval(sources, None, "green_cross", measured)
        value = measured["green_cross"]
        passed = lo <= value <= hi
        failures += not passed
        print(f"G1G2 green_cross        {center:+.6f}  {value:+.6f}  {value-center:+.6f}  [{lo:+.6f},{hi:+.6f}] {'OK' if passed else 'FAIL'}")
        print("留出距离3（未拟合）：")
        for c in COLORS:
            for metric in HOLDOUT:
                (lo, hi), center = acceptance_interval(sources, c, metric, measured)
                value = measured["colors"][c][metric]
                matched = lo <= value <= hi
                heldout_differences += not matched
                print(f"{c:<3} {metric:<13} 实拍={center:+.6f} 合成={value:+.6f} 差={value-center:+.6f} {'MATCH' if matched else 'DIFF'}")
        count = min(args.bursts, 1024)
        high = synthetic_measurement(calibration, mode=mode, seed=args.seed+1000003*i+900001,
                                     bursts=count, device=args.device, higher=True)
        fine = synthetic_measurement(calibration, mode=mode, seed=args.seed+1000003*i+900001,
                                     bursts=count, device=args.device, higher=True, effective=False)
        print(f"四帧单帧矩诊断：{count}组，匹配严格窗口亮度；14位对照/有效码距使用相同seed和标定。")
        limited = any(s["high_order"]["limited_windows"] for s in sources)
        if limited:
            print("该档含少于30个独立高阶窗口的场景；以下为探索性对照，LOW_N不表示统计匹配。")
        print("颜色 指标               实拍       仅14位对照  有效码距合成  合成-实拍   结果")
        for c in COLORS:
            for metric in ("skewness", "excess_kurtosis"):
                (lo, hi), center = acceptance_interval(sources, c, metric, high, higher=True)
                value = high["colors"][c][metric]
                matched = lo <= value <= hi
                higher_differences += not matched and not limited
                limited_higher += limited
                status = "LOW_N" if limited else ("MATCH" if matched else "DIFF")
                print(f"{c:<3} {metric:<17} {center:+.6f}  {fine['colors'][c][metric]:+.6f}  {value:+.6f}  {value-center:+.6f} {status}")
        report[mode] = dict(second_order=measured, high_order=high, native_adc_control=fine)
    print(f"\n{'通过' if failures == 0 else '失败'}：核心二阶统计{66-failures}/66；距离3差异{heldout_differences}/16；高阶差异{higher_differences}，低样本项{limited_higher}（共16项）。")
    if args.report:
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    return int(failures != 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("measure", help="测量四景，核验数组身份，拟合噪声")
    command.add_argument("evidence", type=Path)
    command.add_argument("--write", nargs="?", const=DEFAULT_CALIBRATION, type=Path)
    command = sub.add_parser("synth-check", help="夜/日合成平场与四景范围对照")
    command.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    command.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    command.add_argument("--seed", type=int, default=7001)
    command.add_argument("--bursts", type=int, default=2048)
    command.add_argument("--report", type=Path, help="可选：写入/tmp下的完整合成统计")
    args = parser.parse_args()
    torch.set_num_threads(8)
    if args.command == "measure":
        measure(args)
        return 0
    if args.bursts <= 0:
        parser.error("--bursts must be positive")
    return synth_check(args)


if __name__ == "__main__":
    raise SystemExit(main())
