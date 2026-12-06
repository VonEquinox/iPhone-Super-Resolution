"""N7 measurement stage, reference implementation: unfold a burst onto the 2x lattice of the reference frame.

A Bayer sample at reference position r is shared between the four lattice sites around it with bilinear
weights (site spacing 0.5 native px). Per colour and site q the stage accumulates

    W      = sum w                 how much evidence the site has
    S      = sum w * value         S / W is the weighted mean of that evidence
    MX, MY = sum w * (r - q)       where inside the cell the evidence sits, in site units
    C      = sum w over censored   how much of that evidence is a bound, not a measurement

The geometric weight w never contains a sample value, so equal-exposure frames enter with equal weight. It is
optionally multiplied by a per-frame confidence, which the frame check derives from the data.

A censored sample is stored at the level it was clipped to and is counted there. The target of the method is
clipped at the same white level, so a clipped sample is evidence of the target; leaving it out would average
only the samples that noise pushed below white, and would leave a fully clipped highlight without any evidence.
Invalid samples (kind 3 and above) are left out.

Conventions of the frozen native evidence: sample centres are integers; 2x site J sits at native J/2 - 0.25;
flow is reference->source displacement on a 16-px grid with node i at 16*i + 7.5; colour codes 0=R, 1=G, 2=B
are listed for the phases (0,0),(1,0),(0,1),(1,1). The stage is evaluated per site: the only sample of a frame
that can touch site q is the one nearest to q + flow(q).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

FIELDS = ("W", "S", "MX", "MY", "C")


def flow_at(flow, x, y):
    """Bilinear, border-clamped lookup. flow: [GH, GW, 2] as (dx, dy); x, y: native coordinates of any shape."""
    gh, gw = flow.shape[:2]
    gx = ((x + .5) / 16 - .5).clamp(0, gw - 1)
    gy = ((y + .5) / 16 - .5).clamp(0, gh - 1)
    x0 = gx.floor().clamp(0, max(gw - 2, 0)).long()
    y0 = gy.floor().clamp(0, max(gh - 2, 0)).long()
    x1 = (x0 + 1).clamp(max=gw - 1)
    y1 = (y0 + 1).clamp(max=gh - 1)
    fx = (gx - x0).unsqueeze(-1)
    fy = (gy - y0).unsqueeze(-1)
    top = flow[y0, x0] * (1 - fx) + flow[y0, x1] * fx
    bottom = flow[y1, x0] * (1 - fx) + flow[y1, x1] * fx
    return top * (1 - fy) + bottom * fy


def unfold(raw, kinds, flow, cfa, *, origin=(0, 0), size=None, confidence=None, frames=None):
    """Unfold a native window onto its 2x lattice.

    raw:        [F, H, W] float       flow: [F, GH, GW, 2]
    kinds:      [F, H, W] uint8: 0 measured, 1 clipped at white, 2 clipped at the floor, 3 and above invalid
    cfa:        four colour codes for the phases (0,0),(1,0),(0,1),(1,1)
    origin/size native window (y, x), (h, w); the result covers sites [2*y0, 2*y0+2h) x [2*x0, 2*x0+2w)
    confidence  optional [F, 3, H/2, W/2]: weight per frame, colour and packed cell of the reference grid
    frames      optional subset of frame indices
    returns     dict of [3, 2h, 2w] tensors named in FIELDS
    """
    count, height, width = raw.shape
    y0, x0 = origin
    h, w = size if size is not None else (height - y0, width - x0)
    device = raw.device
    jy = torch.arange(2 * y0, 2 * (y0 + h), device=device)
    jx = torch.arange(2 * x0, 2 * (x0 + w), device=device)
    qy, qx = torch.meshgrid(jy.float() / 2 - .25, jx.float() / 2 - .25, indexing="ij")
    colour_of_phase = torch.tensor(cfa, device=device, dtype=torch.long)
    out = {name: torch.zeros(3, 2 * h, 2 * w, device=device) for name in FIELDS}
    for f in (range(count) if frames is None else frames):
        shift = flow_at(flow[f], qx, qy)
        sx, sy = qx + shift[..., 0], qy + shift[..., 1]
        px, py = torch.round(sx), torch.round(sy)
        ox, oy = px - sx, py - sy                     # sample minus site, native px, within half a pixel
        tent_x, tent_y = 1 - 2 * ox.abs(), 1 - 2 * oy.abs()
        weight = torch.where(tent_x > 0, tent_x, 0.) * torch.where(tent_y > 0, tent_y, 0.)
        inside = (px >= 0) & (px < width) & (py >= 0) & (py < height)
        ix, iy = px.clamp(0, width - 1).long(), py.clamp(0, height - 1).long()
        value, kind = raw[f][iy, ix], kinds[f][iy, ix]
        weight = weight * (inside & (kind <= 2))
        censored = (kind == 1) | (kind == 2)
        colour = colour_of_phase[(iy % 2) * 2 + (ix % 2)]
        if confidence is not None:
            cell = confidence[f][:, torch.div(jy, 4, rounding_mode="floor")][:, :, torch.div(jx, 4, rounding_mode="floor")]
            weight = weight * cell.gather(0, colour[None])[0]
        for c in range(3):
            share = weight * (colour == c)
            out["W"][c] += share
            out["S"][c] += share * value
            out["MX"][c] += share * ox * 2
            out["MY"][c] += share * oy * 2
            out["C"][c] += share * censored
    return out


def fill(S, W, levels=6, floor=1e-6):
    """Hole-free weighted mean of (S, W).

    A site whose weight reaches 1 keeps its own mean; emptier sites lean on the next coarser level, which
    pools 2x2 sites. The coarsest mean tapers to zero below mass 1e-3 when a pyramid exists.
    For nonnegative W, trust has slope one below 1 (including at 0) and slope zero at and above 1.
    """
    pyramid = [(S, W)]
    for _ in range(levels):
        s, w = pyramid[-1]
        if min(s.shape[-2:]) < 4:
            break
        pad = (0, s.shape[-1] % 2, 0, s.shape[-2] % 2)
        s, w = F.pad(s, pad), F.pad(w, pad)
        pyramid.append((F.avg_pool2d(s[None], 2)[0] * 4, F.avg_pool2d(w[None], 2)[0] * 4))
    s, w = pyramid[-1]
    if len(pyramid) == 1:
        return s / w.clamp_min(floor)
    min_mass = max(floor, 1e-3)
    sparse = w < min_mass
    denominator = torch.where(sparse, min_mass, w)
    fraction = torch.where(sparse, w / min_mass, 1.)
    estimate = (s / denominator) * (fraction * (3 - 2 * fraction))
    for s, w in reversed(pyramid[:-1]):
        coarse = F.interpolate(estimate[None], size=s.shape[-2:], mode="bilinear", align_corners=False)[0]
        trust = torch.where(w < 1, w, 1.)
        estimate = trust * (s / w.clamp_min(floor)) + (1 - trust) * coarse
    return estimate
