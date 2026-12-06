"""Batched gather-only measurement stage, in the coordinates of reference.unfold.

Geometry and accumulation stay at least FP32, including under autocast. Corrections
are piecewise differentiable: round chooses the sample, while its tent weight and
position moments retain derivatives with respect to the displacement.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

FIELDS = ("W", "S", "MX", "MY", "C")
COARSE_FILL_MASS = 1e-3


def gather(image, x, y):
    """Read [B,C,H,W] without copying strided Bayer planes; clamp at the border."""
    b, c, h, w = image.shape
    x, y = torch.broadcast_tensors(x, y)
    if x.ndim == 2:
        x, y = x[None].expand(b, -1, -1), y[None].expand(b, -1, -1)
    ix, iy = x.clamp(0, w - 1).long(), y.clamp(0, h - 1).long()
    if h == 1 or w == 1 or image.stride(2) == w * image.stride(3):
        index = (iy * w + ix).flatten(1)
        return image.flatten(2).gather(2, index[:, None].expand(-1, c, -1)).reshape(b, c, *x.shape[1:])
    tail = (1,) * (x.ndim - 1)
    batch = torch.arange(b, device=image.device).reshape(b, 1, *tail)
    channel = torch.arange(c, device=image.device).reshape(1, c, *tail)
    return image[batch, channel, iy[:, None], ix[:, None]]


def bilinear(image, x, y):
    """Border-clamped bilinear gather; coordinates have shape [B,Hq,Wq] or [Hq,Wq]."""
    h, w = image.shape[-2:]
    x, y = x.clamp(0, w - 1), y.clamp(0, h - 1)
    x0, y0 = x.floor().clamp(max=max(w - 2, 0)), y.floor().clamp(max=max(h - 2, 0))
    fx, fy = x - x0, y - y0
    if fx.ndim == 2:
        fx, fy = fx[None], fy[None]
    fx, fy = fx[:, None], fy[:, None]
    top = gather(image, x0, y0) * (1 - fx) + gather(image, x0 + 1, y0) * fx
    bottom = gather(image, x0, y0 + 1) * (1 - fx) + gather(image, x0 + 1, y0 + 1) * fx
    return top * (1 - fy) + bottom * fy


def flow_at(flow, x, y, *, origin=(0, 0)):
    """[B,GH,GW,2] flow at native coordinates; node i is origin + 16*i + 7.5."""
    return bilinear(flow.permute(0, 3, 1, 2), (x + .5 - origin[1]) / 16 - .5,
                    (y + .5 - origin[0]) / 16 - .5).movedim(1, -1)


def unfold(raw, kinds, flow, cfa, *, origin=(0, 0), size=None, confidence=None,
           offset=None, frames=None, source_origin=(0, 0), flow_origin=None,
           map_origin=None, compute_c=True, positions=None, return_positions=False):
    """Unfold a native (y,x)/(h,w) window into five [B,3,2h,2w] statistics.

    raw/kinds: [B,F,H,W], flow: [B,F,GH,GW,2], cfa: [B,4] physical phases.
    confidence: [B,F,3,Hc,Wc], offset: [B,F,2,Hc,Wc] in native (dx,dy).
    Both maps are constant within each reference 2x2 cell. source_origin,
    flow_origin and map_origin locate cropped inputs in the same native grid;
    the latter two default to source_origin. All frames are processed together.
    No source-dependent weight, atomic scatter, grid_sample or CPU sampling is used. compute_c=False omits both
    allocation and accumulation of C when only the four prior statistics are used.
    positions, if supplied, has shape [B,F,2,2h,2w] in global native
    coordinates. It replaces qx + shift and is treated as detached geometry,
    so no gradient flows through injected positions. return_positions adds the
    same tensor to the result, including positions of any unselected frames.
    """
    b, count, height, width = raw.shape
    y0, x0 = origin
    h, w = size if size is not None else (height + source_origin[0] - y0,
                                          width + source_origin[1] - x0)
    if h <= 0 or w <= 0:
        raise ValueError("The output window must be nonempty")
    flow_origin = source_origin if flow_origin is None else flow_origin
    map_origin = source_origin if map_origin is None else map_origin
    dtype = torch.float64 if raw.dtype == torch.float64 else torch.float32
    raw, flow = raw.to(dtype), flow.to(dtype)
    if positions is not None:
        if positions.shape != (b, count, 2, 2 * h, 2 * w):
            raise ValueError("positions must have shape [B,F,2,2h,2w]")
        if positions.device != raw.device or positions.dtype != dtype:
            raise ValueError("positions must match the unfolding device and dtype")
        positions = positions.detach()
    jy = torch.arange(2 * y0, 2 * (y0 + h), device=raw.device)
    jx = torch.arange(2 * x0, 2 * (x0 + w), device=raw.device)
    qy, qx = torch.meshgrid(jy.to(dtype) / 2 - .25, jx.to(dtype) / 2 - .25, indexing="ij")
    selected = list(range(count)) if frames is None else list(frames)
    every = selected == list(range(count))
    def at_sites(cells):
        """Bilinearly interpolate [B,F,C,Hc,Wc] cell maps onto the 2x lattice [B,F,C,2h,2w]."""
        cells = cells.to(dtype)
        hc, wc = cells.shape[-2:]
        yc = ((jy.to(dtype) + .5) * .25 - .5 - map_origin[0] * .5).clamp(0, max(hc - 1, 0))
        xc = ((jx.to(dtype) + .5) * .25 - .5 - map_origin[1] * .5).clamp(0, max(wc - 1, 0))
        y0_i = yc.floor().clamp(max=max(hc - 2, 0)).long()
        x0_i = xc.floor().clamp(max=max(wc - 2, 0)).long()
        y1_i = (y0_i + 1).clamp(max=max(hc - 1, 0))
        x1_i = (x0_i + 1).clamp(max=max(wc - 1, 0))
        wy = (yc - y0_i.to(dtype))[:, None]
        wx = (xc - x0_i.to(dtype))[None, :]
        rows = cells.index_select(-2, y0_i) * (1 - wy) + cells.index_select(-2, y1_i) * wy
        return rows.index_select(-1, x0_i) * (1 - wx) + rows.index_select(-1, x1_i) * wx

    def sample_positions(indices):
        """Global native sampling positions of the chosen frames, two [B,F,2h,2w] tensors."""
        whole = indices == list(range(count))
        if positions is not None:
            chosen = positions if whole else positions[:, indices]
            return chosen[:, :, 0], chosen[:, :, 1]
        fields = flow if whole else flow[:, indices]
        shift = flow_at(fields.flatten(0, 1), qx, qy, origin=flow_origin).reshape(b, len(indices), 2 * h, 2 * w, 2)
        shift_x, shift_y = shift[..., 0], shift[..., 1]
        if offset is not None:
            correction = at_sites(offset if whole else offset[:, indices])
            shift_x, shift_y = shift_x + correction[:, :, 0], shift_y + correction[:, :, 1]
        return qx + shift_x, qy + shift_y

    if not selected:
        out = {name: raw.new_zeros(b, 3, 2 * h, 2 * w) for name in (FIELDS if compute_c else FIELDS[:-1])}
    else:
        sx, sy = sample_positions(selected)
        px, py = torch.round(sx), torch.round(sy)
        ox, oy = px - sx, py - sy
        tent_x, tent_y = 1 - 2 * ox.abs(), 1 - 2 * oy.abs()
        weight = torch.where(tent_x > 0, tent_x, 0.) * torch.where(tent_y > 0, tent_y, 0.)
        lx, ly = px - source_origin[1], py - source_origin[0]
        inside = (lx >= 0) & (lx < width) & (ly >= 0) & (ly < height)
        ix, iy = lx.clamp(0, width - 1).long(), ly.clamp(0, height - 1).long()
        index = (iy * width + ix).flatten(2)
        planes = raw if every else raw[:, selected]
        kind_planes = kinds if every else kinds[:, selected]
        value = planes.flatten(2).gather(2, index).reshape_as(sx)
        kind = kind_planes.flatten(2).gather(2, index).reshape_as(sx)
        valid = inside & (kind <= 2)
        value = torch.where(valid, value, 0.)
        weight = weight * valid
        phase = ((iy + source_origin[0]) % 2) * 2 + (ix + source_origin[1]) % 2
        colour = cfa.long().gather(1, phase.flatten(1)).reshape_as(phase)
        colours = torch.arange(3, device=raw.device)[None, None, :, None, None]
        matches_colour = colour[:, :, None] == colours
        if confidence is not None:
            confidence_at_sites = at_sites(confidence if every else confidence[:, selected])
            # A confidence for a color the tap did not observe must not affect the tap.
            raw_share = weight[:, :, None] * torch.where(matches_colour, confidence_at_sites, 0.)
        else:
            raw_share = weight[:, :, None] * matches_colour
        w_uncens = (raw_share * (kind == 0)[:, :, None]).sum(1, keepdim=True)
        censor_decay = torch.where(w_uncens > .25, torch.exp(-4. * w_uncens), 1.)
        is_support = torch.tensor([f >= 1 for f in selected], device=raw.device, dtype=torch.bool)[None, :, None, None, None]
        upper_support = is_support & (kind == 1)[:, :, None]
        share = torch.where(upper_support, raw_share * censor_decay, raw_share)
        out = dict(W=share.sum(1), S=(share * value[:, :, None]).sum(1),
                   MX=(share * (ox * 2)[:, :, None]).sum(1), MY=(share * (oy * 2)[:, :, None]).sum(1))
        if compute_c:
            out["C"] = (raw_share * ((kind == 1) | (kind == 2))[:, :, None]).sum(1)
    if return_positions:
        if selected and every:
            out["positions"] = torch.stack((sx.detach(), sy.detach()), 2)
        else:
            out["positions"] = torch.stack([value.detach() for value in sample_positions(list(range(count)))], 2)
    return out


def pyramid_shapes(size, levels):
    """Global pyramid sizes, including the reference's right/bottom zero padding."""
    shapes = [tuple(size)]
    for _ in range(levels):
        h, w = shapes[-1]
        if min(h, w) < 4:
            break
        shapes.append(((h + 1) // 2, (w + 1) // 2))
    return shapes


def fill(S, W, levels=6, floor=1e-6, *, origin=(0, 0), full_size=None):
    """Batched reference fill, optionally for an aligned crop of a global pyramid.

    origin/full_size are in 2x lattice sites, not native pixels. A crop origin
    must be divisible by 2**effective_levels. Interpolation uses GLOBAL sizes:
    resizing each cropped pyramid independently is wrong for odd global sizes.
    Interior crop edges are only trustworthy after discarding the fill halo.
    The coarsest estimate of a fill pyramid tapers toward zero below the
    minimum reliable coarse mass. With no pyramid, return the floored mean.
    For nonnegative W, trust has slope one below 1 (including at 0) and
    slope zero at and above 1.
    """
    if levels < 0 or S.shape != W.shape or S.ndim != 4:
        raise ValueError("fill needs matching BCHW tensors and nonnegative levels")
    full_size = S.shape[-2:] if full_size is None else tuple(full_size)
    shapes = pyramid_shapes(full_size, levels)
    alignment = 2 ** (len(shapes) - 1)
    if any(p % alignment for p in origin):
        raise ValueError("fill crop origin must align with the global pooling pyramid")
    pyramid = [(S, W)]
    for _ in shapes[1:]:
        s, w = pyramid[-1]
        pad = (0, s.shape[-1] % 2, 0, s.shape[-2] % 2)
        pyramid.append((F.avg_pool2d(F.pad(s, pad), 2) * 4,
                        F.avg_pool2d(F.pad(w, pad), 2) * 4))
    s, w = pyramid[-1]
    if len(pyramid) == 1:
        return s / w.clamp_min(floor)
    min_mass = max(floor, COARSE_FILL_MASS)
    sparse = w < min_mass
    denominator = torch.where(sparse, min_mass, w)
    fraction = torch.where(sparse, w / min_mass, 1.)
    estimate = (s / denominator) * (fraction * (3 - 2 * fraction))
    for level in range(len(pyramid) - 2, -1, -1):
        s, w = pyramid[level]
        oy, ox = origin[0] // (2 ** level), origin[1] // (2 ** level)
        gh, gw = shapes[level]
        ch, cw = shapes[level + 1]
        if (gh == 2 * ch and gw == 2 * cw and s.shape[-2] == 2 * estimate.shape[-2]
                and s.shape[-1] == 2 * estimate.shape[-1]):
            # This gather kernel avoids materializing four full RGB corner reads.
            coarse = F.interpolate(estimate, size=s.shape[-2:], mode="bilinear", align_corners=False)
        else:
            yy = (torch.arange(oy, oy + s.shape[-2], device=S.device, dtype=S.dtype) + .5) * (ch / gh) - .5
            xx = (torch.arange(ox, ox + s.shape[-1], device=S.device, dtype=S.dtype) + .5) * (cw / gw) - .5
            yy, xx = torch.meshgrid(yy.clamp(0, ch - 1) - oy // 2,
                                    xx.clamp(0, cw - 1) - ox // 2, indexing="ij")
            coarse = bilinear(estimate, xx, yy)
        trust = torch.where(w < 1, w, 1.)
        estimate = trust * (s / w.clamp_min(floor)) + (1 - trust) * coarse
    return estimate
