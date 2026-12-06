"""Cost of the N7 reference sizes: parameters, multiply-accumulates and time on this machine.

`time` runs both networks over a whole 4032x3024 burst in tiles with a halo (PyTorch MPS) and prints the
best and the median of five passes; run it on an otherwise idle machine, one size per process. Decode,
registration, unfolding, rendering and encoding are not included, and nothing here is a phone measurement.

Usage: python -B network_cost.py [count|time] [S|M|L]
"""
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
from network import AUXILIARY, FRAME_INPUT, SIZES, STATISTICS, FrameCheck, Prior, multiply_accumulates, receptive_radius  # noqa: E402

PACKED_H, PACKED_W = 1512, 2016
K7_PER_CELL = 10.04e6               # static count in the K7 analysis notes


def tiles(core, halo):
    out = []
    for y in range(0, PACKED_H, core):
        for x in range(0, PACKED_W, core):
            h, w = min(core, PACKED_H - y) + 2 * halo, min(core, PACKED_W - x) + 2 * halo
            out.append((-(-h // 16) * 16, -(-w // 16) * 16))
    return out


def time_networks(cfg, core, halo, dtype, device, repeats=5):
    prior = Prior(cfg).to(device, dtype).eval()
    torch.nn.init.normal_(prior.head.weight, std=.01)
    torch.nn.init.normal_(prior.refine_2x[-1].weight, std=.01)
    check = FrameCheck(cfg.frame_width, cfg.frame_layers, cfg.frame_gap).to(device, dtype).eval()
    shapes = tiles(core, halo)

    def run(h, w):
        confidence, _ = check(torch.zeros(6, FRAME_INPUT, h, w, device=device, dtype=dtype))
        image = prior(torch.zeros(1, STATISTICS, 4 * h, 4 * w, device=device, dtype=dtype),
                      torch.zeros(1, AUXILIARY, h, w, device=device, dtype=dtype))
        return float(image.flatten()[0]) + float(confidence.flatten()[0])

    with torch.no_grad():
        for h, w in set(shapes):
            run(h, w)
        torch.mps.synchronize()
        passes = []
        for _ in range(repeats):
            begin = time.perf_counter()
            for h, w in shapes:
                run(h, w)
            torch.mps.synchronize()
            passes.append(time.perf_counter() - begin)
    area = sum(h * w for h, w in shapes) / (PACKED_H * PACKED_W)
    return min(passes), statistics.median(passes), len(shapes), area


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "time"
    chosen = sys.argv[2:] or list(SIZES)
    print(f"torch {torch.__version__}; packed frame {PACKED_W}x{PACKED_H}; stats {STATISTICS} ch, aux {AUXILIARY} ch, frame {FRAME_INPUT} ch")
    for name in chosen:
        cfg = SIZES[name]
        prior, check = Prior(cfg), FrameCheck(cfg.frame_width, cfg.frame_layers, cfg.frame_gap)
        probe = 256
        prior_cost = multiply_accumulates(prior, (1, STATISTICS, 4 * probe, 4 * probe), (1, AUXILIARY, probe, probe)) / probe ** 2
        check_cost = 6 * multiply_accumulates(check, (1, FRAME_INPUT, probe, probe)) / probe ** 2
        total = prior_cost + check_cost
        print(f"\n=== N7-{name}: widths {cfg.widths}, encoder {cfg.encoder}, middle {cfg.middle}, decoder {cfg.decoder}, detail {cfg.detail_width} ===")
        print(f"  parameters: prior {sum(p.numel() for p in prior.parameters()) / 1e6:.2f} M, frame check {sum(p.numel() for p in check.parameters()) / 1e3:.1f} k")
        print(f"  multiply-accumulates per packed cell: prior {prior_cost / 1e3:.0f} k + frame check on six frames {check_cost / 1e3:.0f} k"
              f" = {total / 1e6:.2f} M ({K7_PER_CELL / total:.1f}x below K7)")
        print(f"  whole 12MP frame without overlap {total * PACKED_H * PACKED_W / 1e12:.2f} T; receptive radius {2 * receptive_radius(cfg)} native px")
        blind = 6 * multiply_accumulates(FrameCheck(cfg.frame_width, cfg.frame_layers, 2), (1, FRAME_INPUT, probe, probe)) / probe ** 2
        print(f"  frame check with a 3x3-cell blind spot instead: {blind / 1e3:.0f} k on six frames ({(blind - check_cost) / total:+.1%} of the total)")
        if mode == "count":
            continue
        device = torch.device("mps")
        for core, halo in ((512, 32), (512, 64)):
            for dtype, tag in ((torch.float16, "fp16"), (torch.float32, "fp32")):
                best, median, count, area = time_networks(cfg, core, halo, dtype, device)
                print(f"  tiles of {core} cells, halo {halo} ({count} tiles, {area:.2f}x area), {tag}: best {best:5.2f} s, median {median:5.2f} s")
                torch.mps.empty_cache()


if __name__ == "__main__":
    main()
