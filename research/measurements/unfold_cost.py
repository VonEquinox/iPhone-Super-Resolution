"""Timing-only variant of the measurement stage: same result as reference/unfold.py, arranged for the GPU.

One bilinear upsample gives the flow at every site, one gather fetches the nearest sample of each frame, and
the four Bayer phases are accumulated by parity. Checked against the reference before it is timed.

Usage: python -B unfold_cost.py EVIDENCE_SCENE_DIR
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
from unfold import unfold  # noqa: E402


def fast_unfold(raw, kinds, flow_sites, cfa, y0, x0, h, w):
    """raw/kinds: [F, H, W]; flow_sites: [F, 2, 2H, 2W] flow already resampled to every site."""
    count, height, width = raw.shape
    device = raw.device
    jy = torch.arange(2 * y0, 2 * (y0 + h), device=device, dtype=torch.float32)
    jx = torch.arange(2 * x0, 2 * (x0 + w), device=device, dtype=torch.float32)
    qy, qx = torch.meshgrid(jy / 2 - .25, jx / 2 - .25, indexing="ij")
    shift = flow_sites[:, :, 2 * y0:2 * (y0 + h), 2 * x0:2 * (x0 + w)]
    sx, sy = qx + shift[:, 0], qy + shift[:, 1]
    px, py = torch.round(sx), torch.round(sy)
    ox, oy = px - sx, py - sy
    weight = (1 - 2 * ox.abs()).clamp_min(0) * (1 - 2 * oy.abs()).clamp_min(0)
    inside = (px >= 0) & (px < width) & (py >= 0) & (py < height)
    ix, iy = px.clamp(0, width - 1).long(), py.clamp(0, height - 1).long()
    index = (iy * width + ix).reshape(count, -1)
    value = raw.reshape(count, -1).gather(1, index).reshape(sx.shape)
    usable = kinds.reshape(count, -1).gather(1, index).reshape(sx.shape) <= 2      # censored samples count at their bound
    weight = weight * (inside & usable)
    phase = (iy % 2) * 2 + (ix % 2)
    colour = torch.tensor(cfa, device=device)[phase]
    stacked = torch.stack((weight, weight * value, weight * ox * 2, weight * oy * 2), 1)      # [F, 4, 2h, 2w]
    return torch.stack([(stacked * (colour == c)[:, None]).sum(0) for c in range(3)], 1)      # [4, 3, 2h, 2w]


def main():
    folder = Path(sys.argv[1])
    meta = json.loads((folder / "metadata.json").read_text())
    h, w, cfa = meta["height"], meta["width"], tuple(meta["cfa"])
    device = torch.device("mps")
    raw = torch.from_numpy(np.fromfile(folder / "raw.f32", "<f4").reshape(7, h, w)).to(device)
    kinds = torch.from_numpy(np.fromfile(folder / "kinds.u8", "u1").reshape(7, h, w)).to(device)
    flow = torch.from_numpy(np.fromfile(folder / "flow.f32", "<f4").reshape(7, -1, -(-w // 16), 2)).to(device)

    def sites(field):
        return F.interpolate(field.permute(0, 3, 1, 2), scale_factor=32, mode="bilinear", align_corners=False)[:, :, :2 * h, :2 * w]

    reference = unfold(raw, kinds, flow, cfa, origin=(1024, 2048), size=(256, 256))
    candidate = fast_unfold(raw, kinds, sites(flow), cfa, 1024, 2048, 256, 256)
    for index, name in enumerate(("W", "S", "MX", "MY")):
        worst = float((candidate[index] - reference[name]).abs().max())
        scale = float(reference[name].abs().max())
        print(f"agreement with the reference, {name}: max difference {worst:.2e} (largest value {scale:.2e})")
    for tile in (1008, 504):
        best = float("inf")
        for _ in range(4):
            torch.mps.synchronize()
            begin = time.perf_counter()
            field = sites(flow)
            for y in range(0, h, tile):
                for x in range(0, w, tile):
                    out = fast_unfold(raw, kinds, field, cfa, y, x, min(tile, h - y), min(tile, w - x))
                    _ = float(out.flatten()[0])
            torch.mps.synchronize()
            best = min(best, time.perf_counter() - begin)
        print(f"whole frame, seven frames, native tiles of {tile}: {best:.2f} s (MPS, float32)")


if __name__ == "__main__":
    main()
