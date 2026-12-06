"""What a frame gate costs on a flat, dark field when it looks at the sample it is about to weight.

Seven equal-exposure samples of one site, Poisson shot noise plus read noise with the night-scene parameters.
A support sample is kept when it agrees with the reference sample. Two things are reported against plain
averaging: the bias of the fused mean, in units of the shot coefficient alpha, and the variance. The last row
applies the same gate with the same rejection rate, but lets other cells decide.

Usage: python -B frame_gate.py
"""
import numpy as np

rng = np.random.default_rng(3)
ALPHA, BETA = 5.552e-4, 1.113e-6           # night scene, from the frozen front end
TRIALS = 2_000_000


def burst(level):
    return rng.poisson(level / ALPHA, size=(TRIALS, 7)) * ALPHA + rng.normal(0, np.sqrt(BETA), size=(TRIALS, 7))


def fuse(samples, weights):
    return (samples[:, 0] + (weights * samples[:, 1:]).sum(1)) / (1 + weights.sum(1))


def difference(samples, variance):
    return np.abs(samples[:, 1:] - samples[:, :1]) / np.sqrt(variance)


if __name__ == "__main__":
    for level in (.0005, .002, .006):
        samples, others = burst(level), burst(level)
        sigma = np.sqrt(ALPHA * level + BETA)
        plain = samples.mean(1)
        print(f"\nlevel {level}: {level / ALPHA:.1f} electrons per sample, noise {sigma:.5f};"
              f" the bias is known to +-{plain.std() / np.sqrt(TRIALS) / ALPHA:.4f} alpha")
        rows = []
        for threshold in (1.5, 2.5):
            for label, variance in (("expected noise from the true level", 2 * sigma ** 2),
                                    ("expected noise from the two samples", ALPHA * np.clip(samples[:, 1:] + samples[:, :1], 0, None) + 2 * BETA)):
                rows.append((f"own samples, {threshold} sigma, {label}", samples, difference(samples, variance) < threshold))
            rows.append((f"other cells, {threshold} sigma", samples, difference(others, 2 * sigma ** 2) < threshold))
        for label, values, keep in rows:
            fused = fuse(values, keep.astype(float))
            print(f"  {label:58s} kept {keep.mean():6.1%}   bias {np.mean(fused - level) / ALPHA:+.4f} alpha"
                  f" ({np.mean(fused - level) / level:+.2%})   variance x{fused.var() / plain.var():.2f}")
