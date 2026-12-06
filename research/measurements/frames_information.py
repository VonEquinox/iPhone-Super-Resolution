"""How much of the output band can N hand-held Bayer frames measure, by sampling geometry alone?

Per colour plane, a frame shifted by d gives one linear equation per base frequency f0 in the alias components
that fold onto it:  Y_j(f0) = sum_g exp(2*pi*i*(f0+g).d_j) X(f0+g) + noise, with g on the reciprocal lattice of
that colour's sampling lattice. Unknowns are the aliases inside the output band. No lens MTF and no prior:
this is counting and conditioning only, with offsets drawn uniformly at random.

Usage: python -B frames_information.py
"""
import numpy as np

rng = np.random.default_rng(20261128)
BANDS = (("24MP output band (5656x4242)", .5 * 5656 / 4032), ("2x grid band (8064x6048)", 1.0))


def aliases(f0, lattice, band):
    out = []
    for m in range(-4, 5):
        for n in range(-4, 5):
            if lattice == "G" and (m + n) % 2:
                continue                      # quincunx: reciprocal vectors (m/2, n/2) with m+n even
            f = f0 + np.array([m, n]) / 2
            if abs(f[0]) <= band and abs(f[1]) <= band:
                out.append(f)
    return np.array(out)


def base_frequency(lattice):
    while True:
        f = rng.uniform(-.5, .5, 2)
        if (lattice == "RB" and max(abs(f)) <= .25) or (lattice == "G" and abs(f[0]) + abs(f[1]) <= .5):
            return f


def study(lattice, frames, band, trials=4000):
    unknown, unresolved, gains = [], [], []
    for _ in range(trials):
        target = aliases(base_frequency(lattice), lattice, band)
        shifts = rng.uniform(0, 2, (frames, 2))
        shifts[0] = 0
        system = np.exp(2j * np.pi * shifts @ target.T)
        singular = np.linalg.svd(system, compute_uv=False)
        rank = int((singular > 1e-6 * singular[0]).sum())
        unknown.append(len(target))
        unresolved.append(len(target) - rank)
        if rank == len(target):
            gains.append(frames * np.real(np.trace(np.linalg.inv(system.conj().T @ system))) / len(target))
    unknown, unresolved = np.array(unknown), np.array(unresolved)
    text = (f"{lattice:>2} {frames:>2} frames: unknowns per frequency {unknown.mean():.2f} (max {unknown.max()}), "
            f"measured share {100 * (1 - unresolved.sum() / unknown.sum()):5.1f}%, "
            f"fully determined frequencies {100 * (unresolved == 0).mean():5.1f}%")
    if gains:
        text += f", noise variance vs ideal sampling: median {np.median(gains):.2f}, p90 {np.percentile(gains, 90):.2f}"
    print(text)


for label, band in BANDS:
    print(f"\n=== {label} ===")
    for lattice in ("G", "RB"):
        for frames in (5, 7, 11, 12, 14):
            study(lattice, frames, band)
