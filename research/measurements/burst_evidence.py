"""What the real seven-frame bursts provide: registration behaviour, sampling diversity and lattice coverage.

Input is a directory of native evidence, one folder per scene (raw.f32, kinds.u8, flow.f32, reliability.f32,
metadata.json) as written by GlassCam-SR-Context/tools/route_b/native/run.py export.

Usage: python -B burst_evidence.py EVIDENCE_ROOT {registration,diversity,coverage,highlights} [scene ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
from unfold import fill, unfold  # noqa: E402

SCENES = ("night", "scene-1", "scene-2", "scene-3")
BAND = .5 * 5656 / 4032
rng = np.random.default_rng(7)
torch.set_num_threads(8)


def load(root, scene):
    folder = Path(root) / scene
    meta = json.loads((folder / "metadata.json").read_text())
    h, w = meta["height"], meta["width"]
    raw = np.memmap(folder / "raw.f32", "<f4", "r", shape=(7, h, w))
    kinds = np.memmap(folder / "kinds.u8", "u1", "r", shape=(7, h, w))
    flow = np.fromfile(folder / "flow.f32", "<f4").reshape(7, -1, -(-w // 16), 2).astype(np.float64)
    reliability = np.memmap(folder / "reliability.f32", "<f4", "r", shape=(7, h // 2, w // 2))
    return meta, raw, kinds, flow, reliability


def block_reliability(reliability, frame, shape):
    return np.asarray(reliability[frame]).reshape(shape[0], 8, shape[1], 8).mean((1, 3))


def polynomial(h, w, shape, order=2):
    yy, xx = np.meshgrid(16 * np.arange(shape[0]) + 7.5, 16 * np.arange(shape[1]) + 7.5, indexing="ij")
    x, y = ((xx - w / 2) / (w / 2)).reshape(-1), ((yy - h / 2) / (w / 2)).reshape(-1)
    return np.stack([x ** (t - i) * y ** i for t in range(order + 1) for i in range(t + 1)], -1)


def robust_fit(design, target, weight, rounds=8):
    w = weight.copy()
    for _ in range(rounds):
        root = np.sqrt(w)[:, None]
        coefficients, *_ = np.linalg.lstsq(design * root, target * root, rcond=None)
        residual = target - design @ coefficients
        size = np.linalg.norm(residual, axis=1)
        w = weight / (1 + (size / (2.5 * (1.4826 * np.median(size[weight > 0]) + 1e-6))) ** 2)
    return design @ coefficients, residual


def blur(plane, sigma):
    radius = int(3 * sigma + .5)
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    kernel = torch.exp(-x * x / (2 * sigma * sigma))
    kernel /= kernel.sum()
    padded = F.pad(plane[None, None], (radius,) * 4, mode="reflect")
    return F.conv2d(F.conv2d(padded, kernel[None, None, None, :]), kernel[None, None, :, None])[0, 0]


def warp_green(plane, field, shape):
    """Resample one green plane (samples at native (2i+1, 2j)) through a block flow field."""
    ph, pw = plane.shape
    ys, xs = torch.meshgrid(torch.arange(ph, dtype=torch.float32) * 2, torch.arange(pw, dtype=torch.float32) * 2 + 1, indexing="ij")
    grid = torch.stack((2 * ((xs + .5) / 16) / shape[1] - 1, 2 * ((ys + .5) / 16) / shape[0] - 1), -1)[None]
    shift = F.grid_sample(field.permute(2, 0, 1)[None], grid, mode="bilinear", padding_mode="border", align_corners=False)[0]
    u, v = (xs + shift[0] - 1) / 2, (ys + shift[1]) / 2
    sample = torch.stack((2 * (u + .5) / pw - 1, 2 * (v + .5) / ph - 1), -1)[None]
    return F.grid_sample(plane[None, None], sample, mode="bicubic", padding_mode="border", align_corners=False)[0, 0]


def registration(root, scene):
    """Is the block flow real local motion or estimation noise? Compare it with a smooth global model."""
    meta, raw, _, flow, reliability = load(root, scene)
    h, w, shape = meta["height"], meta["width"], flow.shape[1:3]
    alpha, beta = meta["noise_alpha"][0][1], meta["noise_beta"][0][1]
    design = polynomial(h, w, shape)
    reference = blur(torch.from_numpy(np.ascontiguousarray(raw[0, 0::2, 1::2])).float(), 1.)
    sigma = torch.sqrt(alpha * reference.clamp_min(0) + beta)
    texture = (reference / sigma.mean()).reshape(shape[0], 8, shape[1], 8).permute(0, 2, 1, 3).reshape(*shape, 64).std(-1).numpy()
    rows = []
    for frame in range(1, 7):
        trust = block_reliability(reliability, frame, shape)
        model, residual = robust_fit(design, flow[frame].reshape(-1, 2), trust.reshape(-1).astype(np.float64))
        model, residual = model.reshape(*shape, 2), residual.reshape(*shape, 2)
        good = trust > .9
        size = np.linalg.norm(residual, axis=-1)
        low, high = np.quantile(texture[good], [.25, .75])
        flat, textured = good & (texture <= low), good & (texture > high)
        clipped = np.clip(residual, -3, 3)
        a, b = clipped[:, :-1][good[:, :-1] & good[:, 1:]], clipped[:, 1:][good[:, :-1] & good[:, 1:]]
        a, b = a - a.mean(0), b - b.mean(0)
        neighbour = float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
        moving = torch.from_numpy(np.ascontiguousarray(raw[frame, 0::2, 1::2])).float()
        mask = torch.from_numpy(np.repeat(np.repeat(textured, 8, 0), 8, 1))
        mismatch = []
        for field in (np.zeros_like(model), model, flow[frame]):
            warped = blur(warp_green(moving, torch.from_numpy(field).float(), shape), 1.)
            mismatch.append(float(((warped - reference) ** 2 / (2 * (alpha * reference.clamp_min(0) + beta)))[mask].mean()))
        rows.append([np.median(flow[frame].reshape(-1, 2), 0)[0], np.median(flow[frame].reshape(-1, 2), 0)[1], 100 * good.mean(),
                     np.median(size[flat]), np.median(size[textured]), neighbour, *mismatch])
    rows = np.array(rows)
    print(f"\n=== {scene}: block flow against a smooth second-order model ===")
    print("  frame  median shift px   reliable%  |flow-model| flat / textured px  neighbour corr   mismatch none / model / block flow")
    for frame, row in enumerate(rows, 1):
        print(f"  {frame}     ({row[0]:+6.2f},{row[1]:+6.2f})   {row[2]:5.1f}      {row[3]:5.3f} / {row[4]:5.3f}             {row[5]:+.2f}          {row[6]:8.3f} / {row[7]:6.3f} / {row[8]:6.3f}")
    print(f"  mean                                    {rows[:, 3].mean():5.3f} / {rows[:, 4].mean():5.3f}             {rows[:, 5].mean():+.2f}          {rows[:, 6].mean():8.3f} / {rows[:, 7].mean():6.3f} / {rows[:, 8].mean():6.3f}")
    print("  mismatch: squared difference of the blurred green plane to the reference in textured blocks, in units of the noise variance")


def aliases(f0, lattice):
    out = []
    for m in range(-4, 5):
        for n in range(-4, 5):
            if lattice == "G" and (m + n) % 2:
                continue
            f = f0 + np.array([m, n]) / 2
            if abs(f[0]) <= BAND and abs(f[1]) <= BAND:
                out.append(f)
    return np.array(out)


def frequencies(lattice, count=48):
    out = []
    while len(out) < count:
        f = rng.uniform(-.5, .5, 2)
        if (lattice == "RB" and max(abs(f)) <= .25) or (lattice == "G" and abs(f[0]) + abs(f[1]) <= .5):
            out.append(aliases(f, lattice))
    return out


FREQUENCIES = {lattice: frequencies(lattice) for lattice in ("G", "RB")}


def measured(shifts, lattice):
    """Share of alias components whose noise variance stays below 100x the ideal, and whether all of them do."""
    usable_count = total = complete = 0
    for target in FREQUENCIES[lattice]:
        singular = np.linalg.svd(np.exp(2j * np.pi * shifts @ target.T), compute_uv=False)
        usable = (singular ** 2 / len(shifts)) > 1e-2
        usable_count += int(usable.sum())             # seven frames yield at most seven singular values
        total += len(target)
        complete += int(len(singular) == len(target) and usable.all())
    return usable_count / total, complete == len(FREQUENCIES[lattice])


def diversity(root, scene):
    """Counting of frames_information.py, with the measured offsets of textured blocks instead of random ones."""
    meta, raw, _, flow, reliability = load(root, scene)
    shape = flow.shape[1:3]
    green = np.asarray(raw[0, 0::2, 1::2], dtype=np.float64)
    texture = green.reshape(shape[0], 8, shape[1], 8).transpose(0, 2, 1, 3).reshape(*shape, 64).std(-1) / (np.abs(green).reshape(shape[0], 8, shape[1], 8).mean((1, 3)) + 1e-4)
    good = np.stack([block_reliability(reliability, f, shape) > .9 for f in range(1, 7)]).all(0)
    textured = good & (texture > np.quantile(texture[good], .75))
    spread = np.sqrt(((flow[:, textured] - flow[:, textured].mean(0)) ** 2).sum(-1).mean())
    index = np.argwhere(textured)
    pick = index[rng.choice(len(index), size=min(400, len(index)), replace=False)]
    print(f"\n=== {scene}: rms spread of the seven sampling offsets {spread:.2f} native px ===")
    for lattice in ("G", "RB"):
        rows = np.array([measured(flow[:, y, x], lattice) for y, x in pick], dtype=float)
        print(f"  {lattice:>2}: measured share of the 24MP band {100 * rows[:, 0].mean():5.1f}%, blocks where every component is measured {100 * rows[:, 1].mean():5.1f}%")


WINDOWS = {"night": {"sky": (96, 64), "wall": (1889, 1055), "dark foliage": (3279, 1803)},
           "scene-1": {"centre": (1834, 1330)}, "scene-2": {"centre": (1834, 1330)}, "scene-3": {"centre": (1834, 1330)}}


def coverage(root, scene, size=256):
    """How full the 2x lattice is after unfolding seven frames."""
    meta, raw, kinds, flow, _ = load(root, scene)
    cfa = tuple(meta["cfa"])
    field = torch.from_numpy(flow).float()
    print(f"\n=== {scene}: evidence per 2x site after unfolding (W = 1 is one full sample) ===")
    for label, (x, y) in WINDOWS[scene].items():
        area = (slice(max(y - 256, 0), y + size + 256), slice(max(x - 256, 0), x + size + 256))
        frames = torch.zeros(7, meta["height"], meta["width"])
        usable = torch.full((7, meta["height"], meta["width"]), 3, dtype=torch.uint8)
        frames[(slice(None), *area)] = torch.from_numpy(np.ascontiguousarray(raw[(slice(None), *area)]))
        usable[(slice(None), *area)] = torch.from_numpy(np.ascontiguousarray(kinds[(slice(None), *area)]))
        stats = unfold(frames, usable, field, cfa, origin=(y, x), size=(size, size))
        image = fill(stats["S"], stats["W"])
        for c, name in enumerate("RGB"):
            weight = stats["W"][c]
            print(f"  {label:<13} {name}: mean W {float(weight.mean()):.3f}, sites with W>0.25 {100 * float((weight > .25).float().mean()):4.1f}%,"
                  f" empty (<0.02) {100 * float((weight < .02).float().mean()):4.1f}%, filled image mean {float(image[c].mean()):.5f}")


CLIPPED = {"night": {"lit window": (2592, 804, 372, 372)}}          # x, y, width, height in native px
GATE = (.90, .98)                                                    # the frozen render blends its highlight handling in over this range of green / white


def highlights(root, scene, margin=64):
    """Green of the physical starting image where the green evidence is clipped."""
    meta, raw, kinds, flow, _ = load(root, scene)
    cfa, field = tuple(meta["cfa"]), torch.from_numpy(flow).float()
    for label, (x, y, w, h) in CLIPPED.get(scene, {}).items():
        area = (slice(None), slice(y - margin - 16, y + h + margin + 16), slice(x - margin - 16, x + w + margin + 16))
        frames = torch.zeros(7, meta["height"], meta["width"])
        kind = torch.full((7, meta["height"], meta["width"]), 3, dtype=torch.uint8)
        frames[area] = torch.from_numpy(np.ascontiguousarray(raw[area]))
        kind[area] = torch.from_numpy(np.ascontiguousarray(kinds[area]))
        dropped = kind.clone()
        dropped[kind == 1] = 3                                       # the earlier rule: a clipped sample is no evidence
        window = dict(origin=(y - margin, x - margin), size=(h + 2 * margin, w + 2 * margin))
        inner = (slice(2 * margin, -2 * margin), slice(2 * margin, -2 * margin))
        counted, without = unfold(frames, kind, field, cfa, **window), unfold(frames, dropped, field, cfa, **window)
        share = (counted["C"][1] / counted["W"][1].clamp_min(1e-9))[inner]
        chosen = share >= .5
        print(f"\n=== {scene}, {label}: {int(chosen.sum())} green sites with at least half of their evidence clipped"
              f" ({100 * float(chosen.float().mean()):.2f}% of the window); white level 1 ===")
        for name, stats in (("clipped samples counted at white", counted), ("clipped samples left out", without)):
            green = fill(stats["S"], stats["W"])[1][inner][chosen]
            print(f"  {name:34s} mean green {float(green.mean()):.3f}, 5th percentile {float(green.quantile(.05)):.3f};"
                  f" highlight handling fully on (>= {GATE[1]}) {100 * float((green >= GATE[1]).float().mean()):4.1f}%,"
                  f" fully off (<= {GATE[0]}) {100 * float((green <= GATE[0]).float().mean()):4.1f}%")


if __name__ == "__main__":
    modes = {"registration": registration, "diversity": diversity, "coverage": coverage, "highlights": highlights}
    if len(sys.argv) < 3 or sys.argv[2] not in modes:
        raise SystemExit(__doc__)
    for name in sys.argv[3:] or (CLIPPED if sys.argv[2] == "highlights" else SCENES):
        modes[sys.argv[2]](sys.argv[1], name)
