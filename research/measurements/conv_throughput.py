"""Convolution throughput of this machine's GPU through PyTorch MPS, in multiply-accumulates per second.

Shows which layer types turn compute into capacity fastest; it is the reason the N7 networks use dense 3x3
convolutions only. Not a phone measurement.

Usage: python -B conv_throughput.py
"""
import time

import torch
import torch.nn as nn

dev = torch.device("mps")
print("torch", torch.__version__)


def bench(module, shape, dtype, repeats=6):
    module = module.to(dev, dtype).eval()
    x = torch.randn(shape, device=dev, dtype=dtype)
    with torch.no_grad():
        for _ in range(2):
            y = module(x)
        torch.mps.synchronize()
        best = 1e9
        for _ in range(repeats):
            t = time.perf_counter()
            y = module(x)
            _ = float(y.flatten()[0])
            torch.mps.synchronize()
            best = min(best, time.perf_counter() - t)
    return best


def stack(c, k, depth, groups=1):
    layers = []
    for _ in range(depth):
        layers += [nn.Conv2d(c, c, k, padding=k // 2, groups=groups), nn.ReLU()]
    return nn.Sequential(*layers)


rows = []
for dtype, tag in ((torch.float16, "fp16"), (torch.float32, "fp32")):
    for c, size in ((16, 1024), (24, 1024), (48, 512), (64, 512), (96, 256), (128, 256), (192, 128), (256, 64)):
        depth = 8
        t = bench(stack(c, 3, depth), (1, c, size, size), dtype)
        mac = depth * 9 * c * c * size * size
        rows.append((tag, f"3x3 dense  C={c:<3} {size}x{size}", mac / t / 1e9, t))
    for c, size in ((48, 512), (96, 256)):
        depth = 8
        t = bench(stack(c, 1, depth), (1, c, size, size), dtype)
        rows.append((tag, f"1x1 dense  C={c:<3} {size}x{size}", depth * c * c * size * size / t / 1e9, t))
        t = bench(stack(c, 3, depth, groups=c), (1, c, size, size), dtype)
        rows.append((tag, f"3x3 depthw C={c:<3} {size}x{size}", depth * 9 * c * size * size / t / 1e9, t))
        t = bench(stack(c, 5, depth, groups=c), (1, c, size, size), dtype)
        rows.append((tag, f"5x5 depthw C={c:<3} {size}x{size}", depth * 25 * c * size * size / t / 1e9, t))
for tag, name, rate, t in rows:
    print(f"{tag}  {name:<32} {rate:8.1f} GMAC/s   ({t * 1e3:7.1f} ms for 8 layers)")
