"""Q2 camera-domain held-out consistency, synthetic audit and frozen four-scene adapter.

The score is a predictive chi-square, not a reconstruction MSE. Global nuisance
parameters can remove real reconstruction errors; ``synthetic`` reports inversions
without changing the metric to make its ranking agree with ground truth.

CPU implementation. Images are HWC RGB on the J/2-.25 lattice. Flows may be dense
source-to-reference fields, or the frozen reference-to-source 16-pixel grid. Only
uncensored, reliable, static observations contribute. Source blocks with even
checkerboard parity fit the global model; odd blocks are scored, using opposite
0:7 / 9:16 row halves for the two local shifts. All bounds are in native pixels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys
import time

import numpy as np
from scipy import ndimage, fft

ROOT = Path(__file__).resolve().parents[1]
CONTEXT = ROOT.parent / "GlassCam-SR-Context"
WORK = Path("/tmp/n7-codex/work/heldout")
SCENES = ("night", "scene-1", "scene-2", "scene-3")
HELDOUT = {"night": (8, 9, 10, 11), "scene-1": (1, 9, 10, 11),
           "scene-2": (1, 2, 3, 4), "scene-3": (8, 9, 10, 11)}
REGIONS = ("flat", "texture", "edge")
BLOCK, PRIOR, LIMIT = 16, .35, .5
KERNEL_SIGMA = .6
BAND = .5 * 5656 / 4032


def flow_at(flow, x, y, *, dense=False):
    """Border-clamped bilinear lookup, dx/dy, in the frozen coordinate convention."""
    xx, yy = (x, y) if dense else ((x + .5) / 16 - .5, (y + .5) / 16 - .5)
    return np.stack([ndimage.map_coordinates(flow[..., c], [yy, xx], order=1,
                                             mode="nearest", prefilter=False) for c in range(2)], -1)


def reference_positions(flow, x, y, shape, direction="reference_to_source"):
    """Invert reference->source flow; negating flow at a source pixel is insufficient."""
    dense = flow.shape[:2] == tuple(shape)
    if direction == "source_to_reference":
        delta = flow_at(flow, x, y, dense=dense)
        return x + delta[..., 0], y + delta[..., 1], np.ones(x.shape, bool)
    if direction != "reference_to_source":
        raise ValueError("Unknown flow direction")
    rx, ry = x.copy(), y.copy()
    for _ in range(6):
        delta = flow_at(flow, rx, ry, dense=dense)
        rx, ry = x - delta[..., 0], y - delta[..., 1]
    delta = flow_at(flow, rx, ry, dense=dense)
    converged = np.hypot(rx + delta[..., 0] - x, ry + delta[..., 1] - y) < .02
    return rx, ry, converged


def aperture_coefficients(camera):
    """Cubic coefficients after averaging a native pixel's four 2x lattice sites.

    The resulting plane at index (2*y,2*x) is centred at native (x,y).
    This implements pixel aperture before interpolation, not point sampling.
    """
    h, w, channels = camera.shape
    if channels != 3 or h % 2 or w % 2:
        raise ValueError("Expected an even-sized HWC 2x RGB image")
    out = np.empty((3, h, w), np.float32)
    for c in range(3):
        plane = np.asarray(camera[..., c], np.float32)
        if not np.isfinite(plane).all():
            raise ValueError("Nonfinite camera image")
        averaged = (plane[:-1, :-1] + plane[:-1, 1:] + plane[1:, :-1] + plane[1:, 1:]) * .25
        padded = np.pad(averaged, ((0, 1), (0, 1)), mode="edge")
        ndimage.spline_filter(padded, order=3, output=out[c], mode="mirror")
    return out


def sample(coefficients, x, y, colour, *, gradient=False):
    """Sample the aperture-filtered RGB plane at native coordinates and CFA colours."""
    value = np.empty(x.shape, np.float32)
    gx, gy = (np.empty_like(value), np.empty_like(value)) if gradient else (None, None)
    for c in range(3):
        take = colour == c
        coordinates = np.stack((2 * y[take], 2 * x[take]))

        def at(dy=0., dx=0.):
            return ndimage.map_coordinates(coefficients[c], coordinates + np.array([[dy], [dx]], np.float32),
                                           order=3, mode="mirror", prefilter=False)

        value[take] = at()
        if gradient:
            # Symmetric derivative of the actual interpolant, including its pixel aperture.
            gx[take] = (at(dx=.1) - at(dx=-.1)) / .1
            gy[take] = (at(dy=.1) - at(dy=-.1)) / .1
    return (value, gx, gy) if gradient else value


def guide_from_raw(raw, cfa):
    """Independent reference-frame RGB guide at packed-cell centres (2*i+.5)."""
    phases = np.stack([raw[dy::2, dx::2] for dy in range(2) for dx in range(2)], -1)
    guide = np.stack([phases[..., np.asarray(cfa) == c].mean(-1) for c in range(3)], -1)
    return ndimage.gaussian_filter(guide, (1., 1., 0), mode="reflect").astype(np.float32)


def classify_regions(guide, alpha, beta):
    """Method-independent block classes from a smoothed synthesis reference, not a candidate."""
    h, w = guide.shape[:2]
    gh, gw = h // 8, w // 8
    green = guide[:8 * gh, :8 * gw, 1]
    gy, gx = np.gradient(green)

    def pool(a):
        return a.reshape(gh, 8, gw, 8).mean((1, 3))

    mean = pool(green)
    spread = np.sqrt(np.maximum(pool(green * green) - mean * mean, 0))
    noise = np.sqrt(alpha * np.maximum(mean, 0) + beta)
    xx, yy, xy = pool(gx * gx), pool(gy * gy), pool(gx * gy)
    coherence = np.hypot(xx - yy, 2 * xy) / np.maximum(xx + yy, 1e-20)
    flat = spread < np.maximum(.5 * noise, .003 * np.maximum(mean, 0))
    edge = ~flat & (coherence > .8) & (np.sqrt(xx + yy) > .5 * noise)
    return np.where(flat, 0, np.where(edge, 2, 1)).astype(np.uint8)


def static_blocks(flow, reliability, shape):
    """Conservative motion proxy: reliable flow within 1 px of a robust quadratic field.

    The frontend exports no independent motion label. This additional geometric
    gate can reject parallax or registration failures; it cannot prove zero motion.
    It never uses a candidate or its residual. Callers with motion labels can pass
    an explicit static mask instead.
    """
    gh, gw = -(-shape[0] // 16), -(-shape[1] // 16)
    yy, xx = np.mgrid[:gh, :gw].astype(np.float32)
    x, y = (xx + .5) / gw * 2 - 1, (yy + .5) / gh * 2 - 1
    design = np.stack((np.ones_like(x), x, y, x * x, x * y, y * y), -1).reshape(-1, 6)
    masks = []
    for f in range(len(flow)):
        target = flow_at(flow[f], 16 * xx + 7.5, 16 * yy + 7.5,
                         dense=flow.shape[1:3] == tuple(shape)).reshape(-1, 2)
        trust = ndimage.map_coordinates(reliability[f], [8 * yy + 3.5, 8 * xx + 3.5],
                                       order=1, mode="nearest").reshape(-1) > .9
        weight = trust.astype(np.float64)
        residual = np.full(len(target), np.inf)
        for _ in range(6):
            root = np.sqrt(weight)
            fit = np.linalg.lstsq(design * root[:, None], target * root[:, None], rcond=None)[0]
            residual = np.linalg.norm(target - design @ fit, axis=-1)
            scale = max(.12, 1.4826 * float(np.median(residual[trust]))) if trust.any() else .12
            weight = trust / (1 + (residual / (2.5 * scale)) ** 2)
        masks.append(ndimage.binary_erosion((residual <= 1.).reshape(gh, gw), border_value=0))
    return np.stack(masks)


def _noise_parameters(value, frames):
    value = np.asarray(value, np.float32)
    return np.broadcast_to(value, (frames, 4))


def _observations(raw, kinds, flow, reliability, alpha, beta, cfa, blocks, frames,
                  direction, regions, static, guide, fallback_means):
    h, w = raw.shape[1:]
    by, bx = blocks.T
    ys = by[:, None, None] * 16 + np.arange(16)[None, :, None]
    xs = bx[:, None, None] * 16 + np.arange(16)[None, None, :]
    yy, xx = np.broadcast_arrays(ys, xs)
    phase = np.broadcast_to((np.arange(16)[:, None] % 2) * 2 + np.arange(16)[None, :] % 2, xx.shape)
    colour = np.asarray(cfa, np.uint8)[phase]
    values = {key: [] for key in ("x", "y", "obs", "colour", "variance", "valid", "region", "block", "frame")}
    for f in frames:
        rx, ry, converged = reference_positions(flow[f], xx.astype(np.float32), yy.astype(np.float32),
                                                (h, w), direction)
        cy, cx = np.clip((ry / 2).astype(int), 0, h // 2 - 1), np.clip((rx / 2).astype(int), 0, w // 2 - 1)
        iy, ix = np.clip((ry / 16).astype(int), 0, regions.shape[0] - 1), np.clip((rx / 16).astype(int), 0, regions.shape[1] - 1)
        observed = np.asarray(raw[f, yy, xx], np.float32)
        valid = ((kinds[f, yy, xx] == 0) & converged & np.isfinite(observed)
                 & (reliability[f, cy, cx] >= .9) & static[f, iy, ix]
                 & (rx >= 16) & (rx < w - 16) & (ry >= 16) & (ry < h - 16))
        observed = np.where(np.isfinite(observed), observed, 0)
        if guide is None:
            mean = fallback_means[f, by, bx][:, None, None, :]
            mean = np.take_along_axis(np.broadcast_to(mean, (*xx.shape, 4)), phase[..., None], -1)[..., 0]
        else:
            mean = np.empty_like(rx)
            for c in range(3):
                chosen = colour == c
                mean[chosen] = ndimage.map_coordinates(guide[..., c], [(ry[chosen] - .5) / 2, (rx[chosen] - .5) / 2],
                                                       order=1, mode="nearest", prefilter=False)
        variance = alpha[f][phase] * np.maximum(mean, 0) + beta[f][phase]
        valid &= np.isfinite(variance) & (variance > 0)
        for key, value in (("x", rx), ("y", ry), ("obs", observed), ("colour", colour),
                           ("variance", np.maximum(variance, 1e-12)), ("valid", valid),
                           ("region", regions[iy, ix]), ("block", blocks),
                           ("frame", np.full(len(blocks), f, int))):
            values[key].append(value)
    return {key: np.concatenate(value) for key, value in values.items()}


def _positions(data, parameters, shape):
    h, w = shape
    u, v = (data["x"] - w / 2) / (w / 2), (data["y"] - h / 2) / (h / 2)
    x = data["x"] + parameters[0] + parameters[2] * u + parameters[3] * v
    y = data["y"] + parameters[1] + parameters[4] * u + parameters[5] * v
    return x, y, u, v


def _refine(coefficients, data, parameters, shape, *, local=True, crossfit=True, iterations=5):
    x, y, _, _ = _positions(data, parameters, shape)
    colour = data["colour"]
    gain, bias = parameters[6:9][colour], parameters[9:12][colour]
    rows = np.arange(16)[None, :, None]
    used = (rows < 7) | (rows >= 9)
    weight = np.where(data["valid"] & used, 1 / data["variance"], 0)
    halves = ((rows < 7), (rows >= 9))
    shift = np.zeros((len(x), 2, 2), np.float32)

    def expand(s, reverse=False):
        top, bottom = (s[:, 1], s[:, 0]) if reverse else (s[:, 0], s[:, 1])
        return np.where((rows < 8)[..., None], top[:, None, None, :], bottom[:, None, None, :])

    if local:
        for _ in range(iterations):
            delta = expand(shift)
            value, gx, gy = sample(coefficients, x + delta[..., 0], y + delta[..., 1], colour, gradient=True)
            residual = data["obs"] - (gain * value + bias)
            gx, gy = gx * gain, gy * gain
            for side, chosen in enumerate(halves):
                wt = weight * chosen
                a = np.sum(wt * gx * gx, (1, 2), dtype=np.float64) + 1 / PRIOR ** 2
                b = np.sum(wt * gx * gy, (1, 2), dtype=np.float64)
                d = np.sum(wt * gy * gy, (1, 2), dtype=np.float64) + 1 / PRIOR ** 2
                r = np.sum(wt * gx * residual, (1, 2), dtype=np.float64) - shift[:, side, 0] / PRIOR ** 2
                s = np.sum(wt * gy * residual, (1, 2), dtype=np.float64) - shift[:, side, 1] / PRIOR ** 2
                determinant = np.maximum(a * d - b * b, 1e-20)
                update = np.stack(((d * r - b * s) / determinant, (a * s - b * r) / determinant), -1)
                shift[:, side] = np.clip(shift[:, side] + np.clip(update, -.25, .25), -LIMIT, LIMIT)
    delta = expand(shift, crossfit)
    return x + delta[..., 0], y + delta[..., 1], shift, weight > 0


def _fit_global(base, kernel, data, shape, *, local, rounds=8):
    parameters = np.array([0.] * 6 + [1.] * 3 + [0.] * 4, np.float64)
    lower = np.array([-2.] * 2 + [-4.] * 4 + [.5] * 3 + [-.1] * 3 + [-1.])
    upper = np.array([2.] * 2 + [4.] * 4 + [2.] * 3 + [.1] * 3 + [1.])
    best, history = (np.inf, parameters.copy()), []
    for _ in range(rounds):
        coefficients = base + np.float32(parameters[-1]) * kernel
        x, y, _, valid = _refine(coefficients, data, parameters, shape, local=local)
        value, gx, gy = sample(coefficients, x, y, data["colour"], gradient=True)
        derivative = sample(kernel, x, y, data["colour"])
        colour = data["colour"]
        gain = parameters[6:9][colour]
        residual = data["obs"] - (gain * value + parameters[9:12][colour])
        loss = float(np.mean((residual ** 2 / data["variance"])[valid]))
        history.append(loss)
        if loss < best[0]:
            best = loss, parameters.copy()
        _, _, u, v = _positions(data, parameters, shape)
        dx, dy = gain * gx, gain * gy
        columns = [dx, dy, dx * u, dx * v, dy * u, dy * v]
        columns += [value * (colour == c) for c in range(3)]
        columns += [(colour == c).astype(np.float32) for c in range(3)]
        columns += [gain * derivative]
        inv = 1 / np.sqrt(data["variance"][valid].astype(np.float64))
        design = np.stack([column[valid] for column in columns], -1).astype(np.float64) * inv[:, None]
        update = np.linalg.lstsq(design, residual[valid] * inv, rcond=1e-7)[0]
        update[:6] = np.clip(update[:6], -.35, .35)
        update[6:9] = np.clip(update[6:9], -.15, .15)
        update[-1] = np.clip(update[-1], -.35, .35)
        parameters = np.clip(parameters + update, lower, upper)
    return best[1], {"loss": best[0], "history": history,
                     "at_bound": np.flatnonzero(np.isclose(best[1], lower) | np.isclose(best[1], upper)).tolist()}


def measure(camera, raw, kinds, flow, reliability, noise_alpha, noise_beta, cfa, *,
            flow_direction="reference_to_source", guide=None, regions=None, static_mask=None,
            global_fit=True, local=True, crossfit=True, fit_blocks=256, batch_blocks=256):
    """Return pooled and 3-region x RGB noise-normalized held-out MSEs.

    guide: independent synthesis-reference RGB [H/2,W/2,3], packed-cell centres.
    Without it, leave-one-frame-out block phase means set the noise variance.
    Variances and all masks are fixed across methods. regions is [H//16,W//16].
    At most fit_blocks evenly spaced blocks from the fitting half are used for
    the 13 global parameters. Every eligible pixel of the scoring half is used.
    Kernel = I + t*(Gaussian(sigma=.6 native)-I), -1 <= t <= 1; t<0 sharpens.
    Affine parameters are displacements at the image's half-width/half-height.
    """
    started = time.perf_counter()
    raw, kinds, flow, reliability = map(np.asarray, (raw, kinds, flow, reliability))
    if raw.ndim != 3 or kinds.shape != raw.shape or len(raw) < 2:
        raise ValueError("Expected at least two raw/kinds held-out frames")
    frames, h, w = raw.shape
    if camera.shape != (2 * h, 2 * w, 3) or flow.shape[0] != frames or flow.shape[-1] != 2:
        raise ValueError("Image/flow geometry mismatch")
    if not np.isfinite(flow).all():
        raise ValueError("Nonfinite flow")
    if reliability.shape != (frames, h // 2, w // 2) or h % 2 or w % 2:
        raise ValueError("Expected frozen half-density reliability")
    if sorted(cfa) != [0, 1, 1, 2] or fit_blocks < 1 or batch_blocks < 1:
        raise ValueError("Invalid CFA or batch size")
    alpha, beta = _noise_parameters(noise_alpha, frames), _noise_parameters(noise_beta, frames)
    if not (np.isfinite(alpha).all() and np.isfinite(beta).all() and (alpha >= 0).all() and (beta > 0).all()):
        raise ValueError("Noise must be finite with alpha >= 0 and beta > 0")
    gh, gw = h // 16, w // 16
    if min(gh, gw) < 4:
        raise ValueError("At least four 16-pixel blocks per axis are required")
    if guide is not None and guide.shape != (h // 2, w // 2, 3):
        raise ValueError("Guide shape mismatch")
    if guide is not None and not np.isfinite(guide).all():
        raise ValueError("Nonfinite independent guide")
    if regions is None:
        independent = guide if guide is not None else guide_from_raw(raw[0], cfa)
        regions = classify_regions(independent, float(alpha[0].mean()), float(beta[0].mean()))
    regions = np.asarray(regions)
    if regions.shape != (gh, gw) or np.any((regions < 0) | (regions > 2)):
        raise ValueError("Invalid region map")
    static = static_blocks(flow, reliability, (h, w)) if static_mask is None else np.asarray(static_mask, bool)
    if static.shape != (frames, -(-h // 16), -(-w // 16)):
        raise ValueError("Static mask shape mismatch")
    means = None
    if guide is None:
        sums = np.empty((frames, gh, gw, 4), np.float32)
        mass = np.empty_like(sums)
        for phase in range(4):
            plane = raw[:, phase // 2:16 * gh:2, phase % 2:16 * gw:2]
            kind = kinds[:, phase // 2:16 * gh:2, phase % 2:16 * gw:2]
            valid = (kind == 0) & np.isfinite(plane)
            sums[..., phase] = np.where(valid, plane, 0).reshape(frames, gh, 8, gw, 8).sum((2, 4))
            mass[..., phase] = valid.reshape(frames, gh, 8, gw, 8).sum((2, 4))
        means = (sums.sum(0, keepdims=True) - sums) / np.maximum(mass.sum(0, keepdims=True) - mass, 1)
    by, bx = np.mgrid[1:gh - 1, 1:gw - 1]
    blocks = np.stack((by.ravel(), bx.ravel()), -1)
    fitting = blocks[blocks.sum(-1) % 2 == 0]
    scoring = blocks[blocks.sum(-1) % 2 == 1]
    selected = fitting[np.linspace(0, len(fitting) - 1, min(fit_blocks, len(fitting)), dtype=int)]

    def observations(chosen, fs):
        return _observations(raw, kinds, flow, reliability, alpha, beta, cfa, chosen, fs,
                             flow_direction, regions, static, guide, means)

    base = aperture_coefficients(camera)
    parameters = np.array([0.] * 6 + [1.] * 3 + [0.] * 4, np.float64)
    fit_info = {"loss": None, "history": [], "at_bound": []}
    if global_fit:
        kernel = ndimage.gaussian_filter(base, (0, 2 * KERNEL_SIGMA, 2 * KERNEL_SIGMA), mode="mirror") - base
        data = observations(selected, range(frames))
        if np.count_nonzero(data["valid"]) < 100:
            raise ValueError("Too few reliable static observations for a global fit")
        parameters, fit_info = _fit_global(base, kernel, data, (h, w), local=local)
        base += np.float32(parameters[-1]) * kernel
        del kernel, data
    fit_seconds = time.perf_counter() - started
    sums, counts = np.zeros((3, 3)), np.zeros((3, 3), np.int64)
    block_sums, block_counts = np.zeros((frames, gh, gw)), np.zeros((frames, gh, gw), np.int64)
    shift_square = clipped = shift_count = 0
    for f in range(frames):
        for start in range(0, len(scoring), batch_blocks):
            chosen = scoring[start:start + batch_blocks]
            data = observations(chosen, [f])
            active = data["valid"].any((1, 2))
            if not active.any():
                continue
            chosen = chosen[active]
            data = {key: value[active] for key, value in data.items()}
            x, y, shifts, valid = _refine(base, data, parameters, (h, w), local=local, crossfit=crossfit)
            prediction = parameters[6:9][data["colour"]] * sample(base, x, y, data["colour"]) + parameters[9:12][data["colour"]]
            squared = (prediction - data["obs"]) ** 2 / data["variance"]
            codes = 3 * data["region"] + data["colour"]
            sums += np.bincount(codes[valid], weights=squared[valid], minlength=9).reshape(3, 3)
            counts += np.bincount(codes[valid], minlength=9).reshape(3, 3)
            yy, xx = chosen.T
            block_sums[f, yy, xx] = np.where(valid, squared, 0).sum((1, 2), dtype=np.float64)
            block_counts[f, yy, xx] = valid.sum((1, 2))
            active = valid.any((1, 2))
            shift_square += float(np.square(shifts[active]).sum())
            clipped += int((np.abs(shifts[active]) >= LIMIT - 1e-5).sum())
            shift_count += shifts[active].size
    if counts.sum() == 0:
        raise ValueError("No reliable static scoring samples")
    scores = np.divide(sums, counts, out=np.full((3, 3), np.nan), where=counts > 0)
    return {"score": float(sums.sum() / counts.sum()), "scores": scores, "counts": counts,
            "parameters": parameters, "fit": fit_info, "fit_blocks": len(selected) * frames,
            "block_sums": block_sums, "block_counts": block_counts,
            "shift_rms": (shift_square / max(shift_count, 1)) ** .5,
            "shift_at_bound": clipped / max(shift_count, 1),
            "fit_seconds": fit_seconds, "seconds": time.perf_counter() - started}


def physical_initial(raw, kinds, flow, cfa, *, device="cpu", output=None):
    """Unfold strips, then call fill once on the whole S/W image, preserving odd pyramid sizes."""
    import torch
    sys.path.insert(0, str(ROOT))
    from reference.unfold import unfold, fill
    torch.set_num_threads(4)
    h, w = raw.shape[1:]
    destination = np.empty((2 * h, 2 * w, 3), np.float32) if output is None else np.memmap(
        output, "<f4", "w+", shape=(2 * h, 2 * w, 3))
    r = torch.from_numpy(np.array(raw, dtype=np.float32)).to(device)
    k = torch.from_numpy(np.array(kinds, dtype=np.uint8)).to(device)
    field = torch.from_numpy(np.array(flow, dtype=np.float32)).to(device)
    with torch.no_grad():
        total_s = torch.empty((3, 2 * h, 2 * w), device=device)
        total_w = torch.empty_like(total_s)
        for y in range(0, h, 256):
            end = min(y + 256, h)
            statistics = unfold(r, k, field, cfa, origin=(y, 0), size=(end - y, w))
            total_s[:, 2 * y:2 * end] = statistics["S"]
            total_w[:, 2 * y:2 * end] = statistics["W"]
            del statistics
        del r, k, field
        image = fill(total_s, total_w)
        for y in range(0, 2 * h, 256):
            destination[y:y + 256] = image[:, y:y + 256].permute(1, 2, 0).cpu().numpy()
    if isinstance(destination, np.memmap):
        destination.flush()
    return destination


def synthetic_burst(label="day", size=192, seed=7):
    """Eleven independent observations; only the first seven form the physical initial image."""
    if size < 96 or size % 48:
        raise ValueError("Synthetic size must be a multiple of 48 and at least 96")
    rng = np.random.default_rng(seed)
    level, strong, weak, alpha, beta = ((.2, .30, .10, 9.868e-5, 2.710e-7) if label == "day"
                                      else (.006, .60, .35, 5.552e-4, 1.113e-6))
    axis = np.fft.fftfreq(2 * size, d=.5)
    radius = np.hypot(axis[:, None], axis[None, :])
    texture = fft.ifft2(fft.fft2(rng.normal(size=(2 * size, 2 * size)))
                        / np.maximum(radius, .03) * np.exp(-(radius / .60) ** 8)).real
    texture /= texture.std()
    y, x = np.mgrid[:2 * size, :2 * size].astype(np.float32) / 2 - .25
    strength = np.where(x < size / 3, strong, np.where(x < 2 * size / 3, weak, 0.))
    strength = ndimage.gaussian_filter(strength, 2.)
    field = level * np.exp(strength * texture - .5 * strength ** 2)
    edge = .5 * (1 + np.tanh((y - .72 * size - .11 * x) / .65))
    field *= 1 + .35 * edge
    truth = np.stack((field * .85, field, field * .70), -1).astype(np.float32)
    cfa = (2, 1, 1, 0)
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    colour = np.asarray(cfa)[(yy.astype(int) % 2) * 2 + xx.astype(int) % 2]
    point_coefficients = np.stack([ndimage.spline_filter(truth[..., c], output=np.float32) for c in range(3)])
    shifts = rng.uniform(-1.5, 1.5, (11, 2)).astype(np.float32)
    shifts[0] = 0
    raw = np.empty((11, size, size), np.float32)
    for f, (dx, dy) in enumerate(shifts):
        mean = np.zeros((size, size), np.float32)
        for c in range(3):
            chosen = colour == c
            # Independent four-point pixel integral, before CFA and noise.
            for oy in (0, 1):
                for ox in (0, 1):
                    mean[chosen] += .25 * ndimage.map_coordinates(point_coefficients[c],
                        [2 * (yy[chosen] - dy) + oy, 2 * (xx[chosen] - dx) + ox],
                        order=3, mode="mirror", prefilter=False)
        raw[f] = mean + np.sqrt(alpha * np.maximum(mean, 0) + beta) * rng.normal(size=mean.shape)
    gh = size // 16
    used_flow = np.broadcast_to(shifts[:7, None, None, :], (7, gh, gh, 2)).copy()
    bx = np.arange(gh)[None, :]
    error_sigma = np.where(bx < gh / 3, .12, .38)
    errors = rng.normal(size=(4, gh, gh, 2)) * error_sigma[None, ..., None]
    held_flow = -shifts[7:, None, None, :] + errors
    held_flow = np.repeat(np.repeat(held_flow, 16, 1), 16, 2).astype(np.float32)
    regions = np.broadcast_to(np.where(bx >= 2 * gh / 3, 0, 1), (gh, gh)).copy().astype(np.uint8)
    by, bx2 = np.mgrid[:gh, :gh]
    regions[np.abs((by + .5) * 16 - .72 * size - .11 * (bx2 + .5) * 16) < 16] = 2
    guide = truth.reshape(gh * 8, 4, gh * 8, 4, 3).mean((1, 3))
    kinds = np.zeros(raw.shape, np.uint8)
    reliability = np.ones((4, size // 2, size // 2), np.float32)
    static = np.ones((4, gh, gh), bool)
    physical = physical_initial(raw[:7], kinds[:7], used_flow, cfa)
    blurred = ndimage.gaussian_filter(truth, (1.2, 1.2, 0), mode="reflect")
    mild = ndimage.gaussian_filter(truth, (.76, .76, 0), mode="reflect")
    selective = truth.copy()
    weak_blocks = (bx2 >= gh / 3) & (bx2 < 2 * gh / 3) & (regions == 1)
    weak_area = np.repeat(np.repeat(weak_blocks, 32, 0), 32, 1)
    selective[weak_area] = mild[weak_area]
    sigma = np.sqrt(alpha * level + beta)
    false = sigma * np.sin(2 * np.pi * (.43 * x + .21 * y))[..., None] * np.array([1., -.5, 1.])
    candidates = {"truth": truth, "unfold+fill": physical, "blur-all": blurred, "blur-weak": selective,
                  "oversharp": truth + (truth - blurred),
                  "noise": truth + .5 * sigma * rng.normal(size=truth.shape).astype(np.float32),
                  "false-texture": (truth + false).astype(np.float32)}
    inputs = dict(raw=raw[7:], kinds=kinds[7:], flow=held_flow, reliability=reliability,
                  noise_alpha=alpha, noise_beta=beta, cfa=cfa, flow_direction="source_to_reference",
                  guide=guide, regions=regions, static_mask=static)
    return truth, candidates, inputs, errors, level


def band_error(camera, truth):
    """Equal-RGB MSE in the circular 24MP passband, excluding 16 native border pixels."""
    h, w = truth.shape[:2]
    fy, fx = fft.fftfreq(h, d=.5), fft.fftfreq(w, d=.5)
    keep = np.hypot(fy[:, None], fx[None, :]) <= BAND
    difference = fft.ifft2(fft.fft2(camera - truth, axes=(0, 1)) * keep[..., None], axes=(0, 1)).real
    return float(np.mean(difference[32:-32, 32:-32].astype(np.float64) ** 2))


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items() if k not in ("block_sums", "block_counts")}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def synthetic(args):
    all_results = {}
    print(f"合成 Q2：seed={args.seed}, {args.size}x{args.size} native, 11帧=7合成+4留出；CPU")
    print(f"带内真值误差：半径 <= {BAND:.8f} cycles/native-px，RGB等权；Q2按有效Bayer样本汇总。")
    print("全局核固定为 I+t*(G(sigma=0.6)-I), t∈[-1,1]；局部±0.5，先验sigma=0.35。")
    print("合成噪声：独立Gaussian，方差alpha*mean+beta；配准误差在源16像素块内恒定。")
    print("blur-weak只改中间弱纹理带的texture块，排除边缘；弱区区分度也只统计这些块。")
    for label in ("day", "night"):
        truth, candidates, inputs, errors, level = synthetic_burst(label, args.size, args.seed)
        results = {}
        gh = args.size // 16
        bx = np.arange(gh)[None, :]
        weak_blocks = (bx >= gh // 3) & (bx < 2 * gh // 3) & (inputs["regions"] == 1)
        strong, weak = errors[:, :, :gh // 3], errors[:, :, gh // 3:2 * gh // 3]
        print(f"\n{label}: level={level}, flow误差RMS/轴 强={np.sqrt(np.mean(strong**2)):.4f}, 弱={np.sqrt(np.mean(weak**2)):.4f} px", flush=True)
        for name, image in candidates.items():
            result = measure(image, **inputs, fit_blocks=args.fit_blocks)
            result["truth_mse"] = band_error(image, truth)
            weak_sum = result["block_sums"][:, weak_blocks].sum()
            weak_count = result["block_counts"][:, weak_blocks].sum()
            result["weak_score"] = float(weak_sum / weak_count)
            results[name] = result
        q_order = sorted(results, key=lambda key: results[key]["score"])
        gt_order = sorted(results, key=lambda key: results[key]["truth_mse"])
        gt_groups = []
        for name in gt_order:
            if gt_groups and np.isclose(results[name]["truth_mse"], results[gt_groups[-1][0]]["truth_mse"], rtol=1e-5, atol=1e-15):
                gt_groups[-1].append(name)
            else:
                gt_groups.append([name])
        gt_ranks = {name: 1 + sum(len(g) for g in gt_groups[:i]) for i, group in enumerate(gt_groups) for name in group}
        print("方法                Q2          带内GT-MSE       Q2序 GT序   弱区Q2    核t    秒")
        for name, result in results.items():
            print(f"{name:16s} {result['score']:10.6f} {result['truth_mse']:15.8g}"
                  f" {q_order.index(name)+1:5d} {gt_ranks[name]:4d} {result['weak_score']:10.6f}"
                  f" {result['parameters'][-1]:7.3f} {result['seconds']:6.2f}")
        print("Q2排序: " + " < ".join(q_order))
        print("真值排序: " + " < ".join(" = ".join(group) for group in gt_groups))
        print("GT并列容差: 相对1e-5（Float32退化的舍入）；并列不计逆序。")
        perfect = results["truth"]
        print(f"真值局部平移: RMS/轴={perfect['shift_rms']:.4f}px, 触及±0.5={100*perfect['shift_at_bound']:.3f}%；"
              f"高斯配准误差超过平移上限的分量={100*np.mean(np.abs(errors)>.5):.3f}%")
        inversions = []
        for i, better in enumerate(gt_order):
            for worse in gt_order[i + 1:]:
                if gt_ranks[better] < gt_ranks[worse] and results[better]["score"] > results[worse]["score"]:
                    a, b = results[better], results[worse]
                    n = a["block_counts"].sum(0)
                    d = (a["block_sums"] - b["block_sums"]).sum(0)[n > 0] / n[n > 0]
                    se = float(d.std(ddof=1) / np.sqrt(len(d)))
                    gap = a["score"] - b["score"]
                    inversions.append({"gt_better": better, "q2_better": worse, "gap": gap, "paired_block_se": se})
                    print(f"逆序: GT偏好 {better}，Q2偏好 {worse}；Q2差={gap:.6f}，配对块SE≈{se:.6f}"
                          + ("（不足2SE）" if gap < 2 * se else ""))
        delta = results["blur-weak"]["weak_score"] - results["truth"]["weak_score"]
        a, b = results["blur-weak"], results["truth"]
        n = a["block_counts"][:, weak_blocks].sum(0)
        d = (a["block_sums"] - b["block_sums"])[:, weak_blocks].sum(0)[n > 0] / n[n > 0]
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        print(f"弱区涂抹相对真值: 分数差 {100*delta:+.4f} 个百分点（1=100），相对差 {100*delta/results['truth']['weak_score']:+.4f}%")
        print(f"弱区差的配对块SE≈{100*se:.4f}个百分点；忽略相邻块相关，仅作区分度诊断。")
        print(f"排序完全一致: {not inversions}")
        all_results[label] = dict(results=results, q2_order=q_order, truth_order=gt_groups, inversions=inversions,
                                 weak_difference=delta, weak_paired_block_se=se)
    passed = all(not row["inversions"] for row in all_results.values())
    print(f"\nplan.md 首行终止条件: {'未触发（仅限本次合成条件）' if passed else '已触发；Q2降为参考，不作判据。'}")
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "synthetic.json").write_text(json.dumps(_jsonable(all_results), indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_evidence(folder):
    folder = Path(folder)
    meta = json.loads((folder / "metadata.json").read_text())
    arrays = {}
    for name in ("raw", "kinds", "flow", "reliability"):
        spec = meta["arrays"][name]
        path = folder / spec["path"]
        if path.stat().st_size != spec["bytes"]:
            raise ValueError(f"Wrong evidence size: {path}")
        arrays[name] = np.memmap(path, spec["dtype"], "r", shape=tuple(spec["shape"]))
    return meta, arrays


def _decode_identity(frame):
    metadata = {k: v for k, v in frame["metadata"].items()
                if k not in ("photographic", "sourceSHA256", "aperture", "opcodes")}
    metadata["opcodes"] = [op for op in frame["metadata"]["opcodes"] if op["list"] != 3]
    return metadata, frame["raster"], frame["actualExposure"], frame["actualISO"]


def prepare_heldout(context, scene, original, destination):
    """Rebind proven-identical decoder records into a temporary RS5F; run real native alignment."""
    context, destination = Path(context), Path(destination)
    if not destination.resolve().is_relative_to(WORK.resolve()):
        raise ValueError("Held-out intermediates must stay under /tmp/n7-codex/work/heldout")
    protocol = json.loads((context / "tools/benchmark/protocol.json").read_text())
    item = protocol["scenes"][scene]
    source = context / item["spec"]["path"]
    if digest(source) != item["spec"]["sha256"]:
        raise ValueError("Frozen source spec identity changed")
    selection = json.loads(source.with_suffix(".spec.json").read_text())
    bundle = Path(selection["burst_dir"])
    burst = json.loads((bundle / "burst.json").read_text())
    records = {row["burstIndex"] + 1: row for row in burst["frames"]}
    reference = item["reference_frame_1based"]
    overlap = [f for f in item["frames_1based"] if f != reference][:2]
    order = [reference, *HELDOUT[scene], *overlap]
    if set(HELDOUT[scene]) & set(item["frames_1based"]) or len(set(order)) != 7:
        raise ValueError("Held-out and synthesis frames overlap")
    if any(_decode_identity(records[f]) != _decode_identity(records[reference]) for f in order):
        raise ValueError("Per-frame decoding differs: cannot rebind the frozen decoder record")
    data = source.read_bytes()
    if struct.unpack_from("<3I", data) != (0x46355352, 7, 2):
        raise ValueError("Expected RS5F")
    position = 120 + 4 * struct.unpack_from("<I", data, 116)[0]
    header, decoders = data[:position], []
    for _ in range(7):
        length = struct.unpack_from("<I", data, position)[0]
        position += 4 + length
        count = struct.unpack_from("<I", data, position + 256)[0]
        end = position + 260 + 4 * count
        decoders.append(data[position:end])
        position = end
    if position != len(data) or any(record != decoders[0] for record in decoders):
        raise ValueError("Decoder records are not identical; automatic spec rebinding is unavailable")
    pieces, identities = [header], []
    for f in order:
        for key in ("mosaic", "dng"):
            record = records[f][key]
            path = bundle / record["path"]
            if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
                raise ValueError(f"Original input identity mismatch: {path}")
            identities.append(dict(frame_1based=f, kind=key, **record))
        encoded = str(bundle / records[f]["mosaic"]["path"]).encode()
        pieces.extend((struct.pack("<I", len(encoded)), encoded, decoders[0]))
    destination.mkdir(parents=True, exist_ok=True)
    spec = destination / "heldout.spec"
    payload = b"".join(pieces)
    if spec.exists():
        if spec.read_bytes() != payload:
            raise ValueError("Existing temporary spec differs")
    else:
        spec.write_bytes(payload)
        metadata = dict(selection, burst_indices=[f - 1 for f in order], frames_1based=order,
                        source_spec_sha256=digest(source), decoder_identity_checked=True, inputs=identities)
        spec.with_suffix(".spec.json").write_text(json.dumps(metadata, indent=2) + "\n")
    exported = destination / "evidence"
    if not exported.exists():
        command = [sys.executable, "-B", str(context / "tools/route_b/native/run.py"), "--build",
                   str(context / "tools/route_b/native/build"), "export", "--input", str(spec), "--output", str(exported)]
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        process = subprocess.run(command, check=True, text=True, capture_output=True, env=environment)
        (destination / "export.log").write_text(process.stdout + process.stderr)
    meta, arrays = load_evidence(exported)
    if meta["provenance"]["input_sha256"] != digest(spec) or not meta["registration"]["actual_native"]:
        raise ValueError("Held-out evidence is not the actual registered temporary input")
    old_meta, old = load_evidence(original)
    if old_meta["comparison"]["frames_1based"] != item["frames_1based"]:
        raise ValueError("Original evidence frame order mismatch")
    checks = []
    for new_index, f in ((0, reference), (5, overlap[0]), (6, overlap[1])):
        old_index = item["frames_1based"].index(f)
        delta = arrays["flow"][new_index].astype(np.float64) - old["flow"][old_index]
        length = np.linalg.norm(delta, axis=-1)
        check = {"frame": f, "flow_rms": float(np.sqrt(np.mean(delta ** 2))),
                 "flow_p95": float(np.quantile(length, .95)), "flow_max": float(length.max()),
                 "raw_equal": bool(np.array_equal(arrays["raw"][new_index], old["raw"][old_index])),
                 "kinds_equal": bool(np.array_equal(arrays["kinds"][new_index], old["kinds"][old_index]))}
        checks.append(check)
        if not check["raw_equal"] or not check["kinds_equal"] or check["flow_max"] > 1e-4:
            raise ValueError(f"Original-frame cross-check failed: {check}")
    return item, meta, arrays, old_meta, old, order, checks


def k7_camera(context, scene, item, destination):
    """Undo documented uint16 encoding and the 5-DN sensor headroom, without WB/Stage3."""
    import tifffile
    context = Path(context)
    if scene == "night":
        folder = context / "research/evidence/f5-raw-fusion/night-1over17-fiveway-r1"
        paths = list((folder / "k7-output").rglob("*.dng"))
        source_info = json.loads((folder / "k7-output-metadata.json").read_text())["dng"]
        if len(paths) != 1 or digest(paths[0]) != source_info["sha256"].lower():
            raise ValueError("Night K7 DNG identity mismatch")
        path, gain = paths[0], source_info["encoding_gain"]
    else:
        folder = context / "references/k7" / scene
        path = folder / "source.dng"
        source_info = json.loads((folder / "metadata/source.json").read_text())
        gain = source_info["encoding_gain"]
    sensor_scale = (item["white_level_dn"] - item["black_level_dn"] - 5) / (item["white_level_dn"] - item["black_level_dn"])
    factor = sensor_scale / (65535 * gain)
    with tifffile.TiffFile(path) as tiff:
        page = tiff.pages[0].pages[0]
        if page.shape != (6048, 8064, 3) or page.dtype != np.uint16 or int(page.photometric) != 34892:
            raise ValueError("Expected a 2x linear-RAW RGB K7 SubIFD")
        if page.tags[50717].value != 65535 or tuple(page.tags[50714].value) != (0, 0, 0):
            raise ValueError("Unexpected K7 black/white encoding")
        encoded = page.asarray()
        camera = np.memmap(destination, "<f4", "w+", shape=page.shape)
        for y in range(0, len(camera), 256):
            camera[y:y + 256] = encoded[y:y + 256].astype(np.float32) * factor
        camera.flush()
    return camera, dict(path=str(path), encoding_gain=gain, sensor_unit_scale=sensor_scale, normalization_factor=factor)


def print_result(name, result):
    print(f"\n{name}: 总分={result['score']:.6f}, 有效样本={result['counts'].sum()}, "
          f"全局拟合={result['fit_blocks']}块, CPU度量={result['seconds']:.2f}s（准备/全局拟合={result['fit_seconds']:.2f}s）")
    print("区域            R          G          B          样本数(R/G/B)")
    for region, score, count in zip(REGIONS, result["scores"], result["counts"]):
        print(f"{region:9s} {score[0]:10.6f} {score[1]:10.6f} {score[2]:10.6f}   {count[0]}/{count[1]}/{count[2]}")
    p = result["parameters"]
    print(f"全局: shift=({p[0]:+.6f},{p[1]:+.6f}), affine=({p[2]:+.6f},{p[3]:+.6f},{p[4]:+.6f},{p[5]:+.6f})")
    print(f"      gain=({p[6]:.6f},{p[7]:.6f},{p[8]:.6f}), bias=({p[9]:+.7f},{p[10]:+.7f},{p[11]:+.7f}), kernel_t={p[12]:+.6f}")
    print(f"局部平移: RMS/轴={result['shift_rms']:.5f}px, 触及±0.5的分量={100*result['shift_at_bound']:.3f}%; 全局触界索引={result['fit']['at_bound']}", flush=True)


def real(args):
    began = time.perf_counter()
    folder = WORK / args.scene
    print(f"实拍 {args.scene}: CPU Q2；物理初值设备={args.device}；新Python进程，未主动预读，OS缓存状态未控制。", flush=True)
    item, meta, arrays, old_meta, old, order, checks = prepare_heldout(args.context, args.scene,
        Path(args.evidence) / args.scene, folder)
    print(f"配准输入顺序(1-based)={order}；留出={list(HELDOUT[args.scene])}；真实冻结前端配准。")
    for check in checks:
        print(f"重配准校验 帧{check['frame']}: flow RMS/轴={check['flow_rms']:.9g}px, |差|P95={check['flow_p95']:.9g}px,"
              f" max={check['flow_max']:.9g}px, raw相同={check['raw_equal']}, kinds相同={check['kinds_equal']}")
    guide = guide_from_raw(old["raw"][0], meta["cfa"])
    regions = classify_regions(guide, np.mean(meta["noise_alpha"][0]), np.mean(meta["noise_beta"][0]))
    data = {name: values[1:5] for name, values in arrays.items()}
    static = static_blocks(data["flow"], data["reliability"], data["raw"].shape[1:])
    inputs = dict(**data, noise_alpha=np.asarray(meta["noise_alpha"])[1:5], noise_beta=np.asarray(meta["noise_beta"])[1:5],
                  cfa=meta["cfa"], guide=guide, regions=regions, static_mask=static, fit_blocks=args.fit_blocks)
    print(f"固定区域块数(flat/texture/edge)={np.bincount(regions.ravel(), minlength=3).tolist()}；"
          f"几何静态门保留={100*static.mean():.3f}%，另逐像素要求reliability>=0.9、kinds=0。")
    print("静态门=可靠flow相对稳健二次场偏差<=1px并腐蚀1块；前端没有独立运动标签，这是保守代理。", flush=True)
    camera, normalization = k7_camera(args.context, args.scene, item, folder / "k7-camera.f32")
    print(f"K7编码反解: gain={normalization['encoding_gain']:.12g}, sensor_scale={normalization['sensor_unit_scale']:.12g},"
          f" factor={normalization['normalization_factor']:.12g}", flush=True)
    results = {"K7": measure(camera, **inputs)}
    print_result("K7", results["K7"])
    del camera
    start = time.perf_counter()
    camera = physical_initial(old["raw"], old["kinds"], old["flow"], old_meta["cfa"], device=args.device,
                              output=folder / "physical-camera.f32")
    physical_seconds = time.perf_counter() - start
    print(f"七帧 reference/unfold+fill 生成={physical_seconds:.2f}s；展开条带256 native行，fill整幅一次。", flush=True)
    results["unfold+fill"] = measure(camera, **inputs)
    print_result("unfold+fill", results["unfold+fill"])
    del camera
    for specification in args.candidate:
        name, separator, path = specification.partition("=")
        if not separator or not name or name in results:
            raise ValueError("Expected a unique --candidate NAME=camera.f32")
        shape = (2 * meta["height"], 2 * meta["width"], 3)
        if Path(path).stat().st_size != np.prod(shape) * 4:
            raise ValueError("Candidate must be a full 2x HWC little-endian Float32 RGB image")
        camera = np.memmap(path, "<f4", "r", shape=shape)
        results[name] = measure(camera, **inputs)
        print_result(name, results[name])
        del camera
    elapsed = time.perf_counter() - began
    peak_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    report = dict(scene=args.scene, frames_1based=order, checks=checks, normalization=normalization,
                  results=results, physical_seconds=physical_seconds, total_seconds=elapsed,
                  code_sha256=digest(__file__), peak_process_rss_bytes=peak_bytes,
                  motion_policy="frontend reliability >= .9 and robust quadratic flow residual <= 1 native px; eroded one block",
                  noise_policy="frozen metadata, independent synthesis reference guide; scalar phase noise approximation",
                  scope="measurement only, no quality acceptance; no Stage3/display/resize/encoding")
    (folder / "scores.json").write_text(json.dumps(_jsonable(report), indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"本景总耗时={elapsed:.2f}s（含输入身份核验、必要的导出、K7解码、初值和两个度量；不含显影/缩放/编码）。")
    print(f"整个Python进程峰值RSS={peak_bytes/2**30:.3f}GiB；单次运行，后台负载未隔离。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    simulation = commands.add_parser("synthetic")
    simulation.add_argument("--seed", type=int, default=7)
    simulation.add_argument("--size", type=int, default=192)
    simulation.add_argument("--fit-blocks", type=int, default=256)
    actual = commands.add_parser("real")
    actual.add_argument("--scene", choices=SCENES, required=True)
    actual.add_argument("--context", type=Path, default=CONTEXT)
    actual.add_argument("--evidence", type=Path, default=Path("/tmp/n7-evidence"))
    actual.add_argument("--device", choices=("cpu", "mps"), default="cpu", help="Physical unfold only; metric always has a CPU path")
    actual.add_argument("--fit-blocks", type=int, default=256)
    actual.add_argument("--candidate", action="append", default=[])
    args = parser.parse_args()
    (synthetic if args.command == "synthetic" else real)(args)


if __name__ == "__main__":
    main()
