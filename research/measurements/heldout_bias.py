"""Held-out frame check on a synthetic scene: can a smeared result score better than the truth?

A held-out frame is registered with some error. With an error of standard deviation s the squared mismatch at
frequency w is smallest for a result whose response is exp(-s^2 w^2 / 2), not 1: a result blurred by about the
registration error fits the held-out frame better than the true scene does. One global kernel per method can
absorb this only if the error is the same everywhere, and on the real bursts it is not (about 0.12 px on
strong texture, up to 0.38 px on weak texture).

The scene here has a strongly textured half, registered to 0.12 px, and a weakly textured half, registered to
0.38 px. Every candidate is scored twice on the same four held-out frames: with the global kernel only, and
with an extra shift per 16-px block that is estimated on one half of the block and scored on the other half,
two guard rows apart.

Usage: python -B heldout_bias.py
"""
import numpy as np
from scipy import ndimage

rng = np.random.default_rng(7)
FINE = 4                                   # scene samples per native pixel
SIZE = 192                                 # native pixels per side
BLOCK = 16
GRID = np.arange(-.5, .5001, .125)         # shifts tried per block, native px
PRIOR = .35                                # standard deviation of the shift prior, native px


def texture(cutoff=.7):
    n = SIZE * FINE
    f = np.fft.fftfreq(n, d=1 / FINE)
    radius = np.hypot(*np.meshgrid(f, f, indexing="ij"))
    field = np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) / np.maximum(radius, .02) * np.exp(-(radius / cutoff) ** 8)).real
    return field / field.std()


def gaussian(image, sigma):
    """Blur by sigma native px; a negative sigma applies the inverse factor (sharpening)."""
    f = np.fft.fftfreq(image.shape[0], d=1 / FINE)
    return np.fft.ifft2(np.fft.fft2(image) * np.exp(-np.sign(sigma) * 2 * np.pi ** 2 * sigma ** 2 * np.add.outer(f * f, f * f))).real


def spline(image):
    return ndimage.spline_filter(image, order=3, mode="grid-wrap")


def sample(coefficients, y, x):
    return ndimage.map_coordinates(coefficients, [y * FINE, x * FINE], order=3, mode="grid-wrap", prefilter=False)


def refine(cost, index):
    """Parabola through the cost around its smallest grid value."""
    if index in (0, len(GRID) - 1):
        return GRID[index]
    a, b, c = cost[index - 1], cost[index], cost[index + 1]
    return GRID[index] + .5 * (GRID[1] - GRID[0]) * (a - c) / max(a - 2 * b + c, 1e-12)


def block_shifts(residuals, chosen, block_y, block_x):
    """Per pixel, the shift that the `chosen` rows of its block prefer."""
    dy, dx = np.zeros(chosen.shape), np.zeros(chosen.shape)
    penalty = np.add.outer(GRID ** 2, GRID ** 2) / (2 * PRIOR ** 2)
    for by in range(block_y.min(), block_y.max() + 1):
        for bx in range(block_x.min(), block_x.max() + 1):
            inside = (block_y == by) & (block_x == bx)
            cost = .5 * (residuals[:, :, inside & chosen] ** 2).sum(-1) + penalty
            iy, ix = np.unravel_index(cost.argmin(), cost.shape)
            dy[inside], dx[inside] = refine(cost[:, ix], iy), refine(cost[iy, :], ix)
    return dy, dx


def run(label, level, alpha, beta, contrast_strong, contrast_weak):
    left = np.arange(SIZE * FINE) < SIZE * FINE // 2
    scene = level * (1 + np.where(left[None, :], contrast_strong, contrast_weak) * texture())
    sigma = np.sqrt(alpha * level + beta)
    yy, xx = np.meshgrid(np.arange(float(BLOCK), SIZE - BLOCK), np.arange(float(BLOCK), SIZE - BLOCK), indexing="ij")    # whole blocks only
    strong = xx < SIZE / 2
    block_y, block_x = (yy // BLOCK).astype(int), (xx // BLOCK).astype(int)
    row = (yy % BLOCK).astype(int)
    top, bottom = row <= 6, row >= 9                                 # rows 7 and 8 separate the two halves
    fitted = (block_y + block_x) % 2 == 0                            # blocks that fit the global kernel
    scored = ~fitted & (top | bottom)
    frames, exact = [], spline(scene)
    for _ in range(4):
        shift = rng.uniform(-2, 2, size=2)
        error = np.where((np.arange(SIZE // BLOCK) < SIZE // BLOCK // 2)[None, :, None], .12, .38) * rng.normal(size=(SIZE // BLOCK, SIZE // BLOCK, 2))
        observed = sample(exact, yy - shift[0], xx - shift[1]) + sigma * rng.normal(size=yy.shape)
        frames.append((observed, yy - shift[0] + error[block_y, block_x, 0], xx - shift[1] + error[block_y, block_x, 1]))

    smeared = gaussian(scene, .38)
    selective = np.where(left[None, :], scene, smeared)
    candidates = {"truth": scene, "smeared by 0.38 px in the weak half": selective, "smeared by 0.38 px everywhere": smeared,
                  "smeared by 0.6 px everywhere": gaussian(scene, .6),
                  "truth plus fine noise of 0.5 sigma": scene + .5 * sigma * ndimage.zoom(rng.normal(size=(SIZE * 2, SIZE * 2)), 2, order=0)}
    print(f"\n{label}: level {level}, noise sigma {sigma:.5f}, texture rms {contrast_strong * level:.4f} (strong half), {contrast_weak * level:.4f} (weak half)")
    print(f"  {'candidate':38s}  global kernel only: kernel, strong / weak    with block shift: kernel, strong / weak")
    scores = {}
    for name, image in candidates.items():
        trials = {"plain": [], "aligned": []}
        for kernel in (-.3, -.2, 0., .15, .2, .25, .3, .35, .4, .5):
            filtered = spline(gaussian(image, kernel) if kernel else image)
            plain, aligned = [], []
            for obs, py, px in frames:
                plain.append(((obs - sample(filtered, py, px)) / sigma) ** 2)
                residuals = np.stack([[(obs - sample(filtered, py + dy, px + dx)) / sigma for dx in GRID] for dy in GRID])
                from_top, from_bottom = block_shifts(residuals, top, block_y, block_x), block_shifts(residuals, bottom, block_y, block_x)
                dy, dx = np.where(top, from_bottom[0], from_top[0]), np.where(top, from_bottom[1], from_top[1])
                aligned.append(((obs - sample(filtered, py + dy, px + dx)) / sigma) ** 2)
            for key, values in (("plain", np.stack(plain)), ("aligned", np.stack(aligned))):
                trials[key].append((float(values[:, fitted & (top | bottom)].mean()), kernel,
                                    float(values[:, scored & strong].mean()), float(values[:, scored & ~strong].mean())))
        (_, k0, s0, w0), (_, k1, s1, w1) = min(trials["plain"]), min(trials["aligned"])
        scores[name] = (s0, w0, s1, w1)
        print(f"  {name:38s}  {k0:27.2f}, {s0:6.3f} / {w0:.3f}  {k1:25.2f}, {s1:6.3f} / {w1:.3f}")
    truth, selective_score = scores["truth"], scores["smeared by 0.38 px in the weak half"]
    print(f"  weak half, selectively smeared against truth: {selective_score[1] / truth[1] - 1:+.1%} with the global kernel only,"
          f" {selective_score[3] / truth[3] - 1:+.1%} with the block shift (negative = the smeared result scores better)")


if __name__ == "__main__":
    # Noise parameters of the fixed bursts: day scene 2 and the night scene.
    run("daylight texture", .2, 9.868e-5, 2.710e-7, .30, .10)
    run("night shadow", .006, 5.552e-4, 1.113e-6, .60, .35)
