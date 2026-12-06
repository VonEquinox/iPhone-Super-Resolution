"""Residual noise of the frozen night results on flat windows, in display code values (0-255, unrounded).

Reads the three baselines' 5656x4242 linear-sRGB float images through the benchmark protocol, applies the
frozen common display, and splits what is left in a flat window into three spatial bands. A candidate's
`linear.tiff` (written by `compare.py render --full-output ... --full-linear-tiff`) can be added.
Windows are fixed here and are not chosen per method. Real scenes have no ground truth: these numbers
describe noise in areas that are flat in every method, nothing else.

Usage: python -B flat_noise.py CONTEXT_ROOT [--candidate NAME=linear.tiff] [--crops NEW_DIRECTORY]
"""
import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .frozen import FROZEN_SHA256, frozen_file
else:
    from frozen import FROZEN_SHA256, frozen_file

# x, y, width, height on the 5656x4242 grid of the night scene, and the widest band its flat surroundings allow.
WINDOWS = {"sky": ((150, 96, 336, 256), 24.), "wall": ((2620, 1530, 400, 85), 6.)}
BANDS = (("fine <1.5px", 0., 1.5), ("mid 1.5-6px", 1.5, 6.), ("coarse 6-24px", 6., 24.))
LUMA = np.array([.2126, .7152, .0722], np.float32)


def frozen_display(protocol):
    record = protocol["renderer"]["display_python"]
    path = frozen_file("shadow_quality.py")
    expected = FROZEN_SHA256["shadow_quality.py"]
    if record["sha256"] != expected:
        raise ValueError(f"Frozen display {path}: expected SHA-256 {expected}, protocol SHA-256 {record['sha256']}")
    spec = importlib.util.spec_from_file_location("glasscam_frozen_display", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return lambda linear, ev: module.encode(module.display(np.asarray(linear, np.float32), 2. ** ev)) * 255.


def low_pass(image, sigma):
    return image if sigma == 0 else cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)


def read_linear(path):
    import tifffile

    return tifffile.memmap(path)


def bands(encoded, margin, widest):
    """encoded: padded window, float code values. Returns {band: (luma, R-G, B-G)} standard deviations."""
    planes = np.stack((encoded @ LUMA, encoded[..., 0] - encoded[..., 1], encoded[..., 2] - encoded[..., 1]), -1)
    out = {}
    for label, low, high in BANDS:
        if high > widest:
            continue
        band = low_pass(planes, low) - low_pass(planes, high)
        out[label] = tuple(float(band[margin:-margin, margin:-margin, c].std()) for c in range(3))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("context", type=Path)
    parser.add_argument("--candidate", action="append", default=[], help="NAME=path to a 5656x4242 linear.tiff")
    parser.add_argument("--crops", type=Path, help="write the padded 0 EV windows, contrast x12 around their mean, to a new directory")
    args = parser.parse_args()
    context = args.context.resolve()
    protocol = json.loads(frozen_file("benchmark/protocol.json").read_text())
    display = frozen_display(protocol)
    sources = {name: context / entry["linear"]["path"] for name, entry in protocol["scenes"]["night"]["baselines"].items()}
    for item in args.candidate:
        name, path = item.split("=", 1)
        sources[name] = Path(path)
    if args.crops:
        args.crops.mkdir(parents=True, exist_ok=False)
    for window, ((x, y, w, h), widest) in WINDOWS.items():
        margin = int(3 * widest)
        shown = [label for label, _, high in BANDS if high <= widest]
        print(f"\n=== night / {window}: x={x} y={y} {w}x{h} (24MP grid), standard deviation in code values ===")
        print(f"  {'method':<12} {'EV':>3}  mean   " + "   ".join(f"{label:<22}" for label in shown))
        print(f"  {'':<12} {'':>3}         " + "   ".join("luma   R-G    B-G    " for _ in shown))
        for name, path in sources.items():
            linear = read_linear(path)
            if linear.shape[:2] != (4242, 5656):
                raise SystemExit(f"{name}: expected a 5656x4242 image")
            crop = np.asarray(linear[y - margin:y + h + margin, x - margin:x + w + margin, :3], np.float32)
            for ev in (0, 2):
                encoded = display(crop, ev)
                row = bands(encoded, margin, widest)
                mean = float((encoded @ LUMA)[margin:-margin, margin:-margin].mean())
                print(f"  {name:<12} {ev:>+3}  {mean:5.1f}  " + "   ".join("  ".join(f"{v:5.2f}" for v in row[label]) + " " for label in shown))
                if args.crops and ev == 0:
                    stretched = np.clip((encoded - encoded[margin:-margin, margin:-margin].mean((0, 1))) * 12 + 128, 0, 255)
                    cv2.imwrite(str(args.crops / f"{window}-{name}.png"), np.rint(stretched).astype(np.uint8)[..., ::-1])


if __name__ == "__main__":
    main()
