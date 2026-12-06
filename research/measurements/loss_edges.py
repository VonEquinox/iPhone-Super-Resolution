"""Multi-scale loss at the edge of a bright window in deep shadow: which normalisation is safe?

One row of 2x sites, shadow at 0.002 on the left and a window at 0.8 on the right. Two shadow sites next to
the edge carry an error the network cannot remove (a slightly soft edge); every other site is free. A sound
loss leaves the free sites essentially where they are. Three ways of writing the multi-scale term are
minimised over the free sites:

    pool of ratios, smoothed scale   Pool_k(e / s), s from a 16-px low-pass of the truth
    pool of ratios, per-site scale   Pool_k(e / s), s from the truth at each site
    ratio of pools, per-site scale   Pool_k(e) / Pool_k(s)

The second part prints how much weight the term gives an error of fixed size at different spatial frequencies,
relative to a constant error: the term is built to punish blotches, so fine texture counts for much less.

Usage: python -B loss_edges.py
"""
import math

import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)
ALPHA, BETA = 5.552e-4, 1.113e-6           # night scene
SITES, EDGE = 256, 128
LEVELS = (1, 2, 4, 8, 16)


def scale_of(level):
    return level + 2 * torch.sqrt(ALPHA * level + BETA)


def pooled(values, size, shift):
    return F.avg_pool1d(torch.roll(values, shift)[None, None], size)[0, 0]


def loss(error, scale, ratio_of_pools):
    total = 0.
    for size in LEVELS:
        terms = []
        for shift in range(size):                                # every block alignment, as random crops see it
            value = pooled(error, size, shift) / pooled(scale, size, shift) if ratio_of_pools else pooled(error / scale, size, shift)
            terms.append(torch.sqrt(value * value + 1e-6).mean())
        total = total + size * torch.stack(terms).mean()
    return total


def frequency_weights(size=512, amplitude=.05):
    """Two-dimensional version of the term on an error already in units of the scale."""
    yy, xx = torch.meshgrid(torch.arange(size) * .5, torch.arange(size) * .5, indexing="ij")     # native px

    def term(error, squared):
        total = 0.
        for level in LEVELS:
            parts = []
            for shift in range(0, level, max(level // 4, 1)):
                value = F.avg_pool2d(torch.roll(error, (shift, shift), (0, 1))[None, None], level)
                parts.append((value * value).mean() if squared else torch.sqrt(value * value + 1e-6).mean())
            total = total + level * torch.stack(parts).mean()
        return float(total)

    constant = torch.full((size, size), amplitude)
    print("\nweight of an error of the same rms, relative to a constant error (squared penalty / Charbonnier)")
    for frequency in (.03, .1, .2, .35, .5):
        wave = amplitude * math.sqrt(2) * torch.sin(2 * math.pi * frequency * (.8 * xx + .6 * yy))
        print(f"  {frequency:.2f} cycles per native px: {term(wave, True) / term(constant, True):.2f} / {term(wave, False) / term(constant, False):.2f}")


if __name__ == "__main__":
    truth = torch.full((SITES,), .002)
    truth[EDGE:] = .8
    per_site = scale_of(truth)
    kernel = torch.exp(-.5 * (torch.arange(-96., 97.) / 32) ** 2)   # 16 native px are 32 sites
    smoothed = scale_of(F.conv1d(F.pad(truth[None, None], (96, 96), mode="replicate"), (kernel / kernel.sum())[None, None])[0, 0])
    stuck = torch.zeros(SITES)
    stuck[EDGE - 2:EDGE] = .02
    free = torch.ones(SITES)
    free[EDGE - 2:EDGE] = 0
    for name, scale, ratio_of_pools in (("pool of ratios, smoothed scale", smoothed, False),
                                        ("pool of ratios, per-site scale", per_site, False),
                                        ("ratio of pools, per-site scale", per_site, True)):
        unit = torch.zeros(SITES, requires_grad=True)               # free error in units of the per-site scale
        optimiser = torch.optim.LBFGS([unit], max_iter=4000, tolerance_grad=1e-12, tolerance_change=1e-14, line_search_fn="strong_wolfe")

        def closure():
            optimiser.zero_grad()
            value = loss(stuck + unit * per_site * free, scale, ratio_of_pools)
            value.backward()
            return value

        optimiser.step(closure)
        with torch.no_grad():
            error = stuck + unit * per_site * free
            honest, best = float(loss(stuck, scale, ratio_of_pools)), float(loss(error, scale, ratio_of_pools))
        window = error[EDGE:EDGE + 32]
        print(f"{name}\n  loss of the honest answer {honest:.3f}, of the minimiser {best:.3f} ({best / honest - 1:+.0%})\n"
              f"  window side of the minimiser: deepest error {float(window.min()):+.3f}, {float(window.min()) / .8:+.1%} of the window level\n"
              f"  weight of a shadow error 4 native px from the window, relative to open shadow: {float(per_site[EDGE - 8] / scale[EDGE - 8]):.3f}")
    frequency_weights()
