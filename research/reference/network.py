"""N7 networks, reference structure for cost accounting and timing. Nothing here is trained.

Both networks use dense 3x3 convolutions. The prior works on the packed grid (one cell = 2x2 native pixels)
and coarser, then forms the output in two steps: packed -> native resolution, where it meets the unfolded
evidence again, -> the 2x grid of the benchmark (16 output sites per packed cell).
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

STATISTICS = 18                  # at 2x resolution, per colour: phys_norm, evid_norm, weight, two moments, censored
AUXILIARY = 24                   # per packed cell: canonical ref 4, censored 4, support 3, reliability 1, level 1, noise 3, CFA pos 2, white headroom 3, G plane 3
FRAME_INPUT = 17                 # per packed cell: frame Bayer 4, reference Bayer 4, normalised difference 4, reliability 1, flow grad 1, flow lap 1, flow outlier 1, z_taylor 1
FRAME_OUTPUT = 3                 # shared confidence 1, sub-pixel offset correction 2
PACKED_INPUT = 16 * STATISTICS + AUXILIARY
REFINE_FEATURES = 11             # 2x projected features: 3 (base) + 11 (f2x) + 18 (statistics) = 32
REFINE_WIDTH = 16                # dense 3x3 anti-aliasing refinement width at 2x resolution
DECODER_UP_SCALE = 0.85
DECODER_SKIP_SCALE = math.sqrt(1.0 - DECODER_UP_SCALE ** 2)
# Exact invertible integer basis change M: [dR, dG, dB] -> [dG, d(R-G), d(B-G)] (|det(M)| = 1).
OPPONENT_BASIS_M = torch.tensor(
    ((0.0, 1.0, 0.0), (1.0, -1.0, 0.0), (0.0, -1.0, 1.0)),
    dtype=torch.float32,
)


def rgb_to_opponent_conv(weight: torch.Tensor, bias: torch.Tensor, scale: int = 1):
    """Exact invertible linear basis transform of [3*r^2, Cin, kH, kW] conv RGB weights to opponent basis."""
    if not isinstance(scale, int) or isinstance(scale, bool) or scale < 1:
        raise ValueError("scale must be a positive integer")
    r2 = scale * scale
    expected = 3 * r2
    if weight.ndim != 4 or weight.shape[0] != expected or bias.shape != (expected,):
        raise ValueError(f"Expected weight [{expected}, Cin, kH, kW] and bias [{expected}], got {tuple(weight.shape)} / {tuple(bias.shape)}")
    basis = OPPONENT_BASIS_M.to(device=weight.device, dtype=weight.dtype)
    w_grp = weight.reshape(3, r2, *weight.shape[1:])
    b_grp = bias.reshape(3, r2)
    w_opp = torch.einsum("ij,jp...->ip...", basis, w_grp).reshape_as(weight).contiguous()
    b_opp = torch.einsum("ij,jp->ip", basis.to(device=bias.device, dtype=bias.dtype), b_grp).reshape_as(bias).contiguous()
    return w_opp, b_opp


def opponent_to_rgb(opp: torch.Tensor) -> torch.Tensor:
    """Reconstruct [dR, dG, dB] from [dG, d(R-G), d(B-G)] on [B, 3, H, W]."""
    dg, drg, dbg = opp[:, 0:1], opp[:, 1:2], opp[:, 2:3]
    return torch.cat((dg + drg, dg, dg + dbg), dim=1)


@dataclass(frozen=True)
class N7Config:
    widths: tuple = (64, 96, 128, 192, 256)     # packed, then 1/4, 1/8, 1/16, 1/32 of native
    encoder: tuple = (2, 2, 4, 4)               # residual blocks per encoder level
    middle: int = 6
    decoder: tuple = (2, 2, 2, 2)
    detail_width: int = 32                      # native-resolution output stage
    frame_width: int = 32
    frame_layers: int = 3
    frame_gap: int = 0                          # 2 gives the frame check a 3x3-cell blind spot


SIZES = {
    "S": N7Config(widths=(48, 64, 96, 128, 160), encoder=(2, 2, 2, 4), middle=4, detail_width=24, frame_width=24),
    "M": N7Config(),
    "L": N7Config(widths=(96, 128, 192, 256, 320), encoder=(3, 3, 4, 6), middle=6, decoder=(3, 3, 3, 2)),
}


def icnr_init_(target, scale: int = 2, *, jitter: float = 0.0):
    """Initialize a sub-pixel Conv2d or weight tensor with phase-balanced ICNR."""
    if not isinstance(scale, int) or isinstance(scale, bool) or scale < 1:
        raise ValueError("scale must be a positive integer")
    if jitter < 0 or not math.isfinite(jitter):
        raise ValueError("jitter must be finite and nonnegative")
    weight = target.weight if isinstance(target, nn.Module) else target
    if not isinstance(weight, torch.Tensor) or weight.ndim != 4:
        raise TypeError("target must be a 2D convolution module or 4D weight tensor")
    r2 = scale * scale
    if weight.shape[0] == 0 or weight.shape[0] % r2 != 0:
        raise ValueError(f"out_channels ({weight.shape[0]}) must be a positive multiple of scale**2 ({r2})")
    with torch.no_grad():
        if weight.is_meta:
            return target
        groups = weight.shape[0] // r2
        subkernel = torch.empty((groups, *weight.shape[1:]), device=weight.device, dtype=weight.dtype)
        nn.init.kaiming_uniform_(subkernel, a=math.sqrt(5))
        grouped = subkernel[:, None].expand(groups, r2, *weight.shape[1:]).clone()
        if jitter > 0 and r2 > 1:
            scale_std = subkernel.float().std(unbiased=False).clamp_min(1e-8).to(grouped.dtype)
            delta = torch.randn_like(grouped) * (jitter * scale_std)
            grouped.add_(delta - delta.mean(dim=1, keepdim=True))
        weight.copy_(grouped.reshape_as(weight))
        if isinstance(target, nn.Module) and getattr(target, "bias", None) is not None:
            nn.init.zeros_(target.bias)
    return target


def _replicate_pad_1(x: torch.Tensor) -> torch.Tensor:
    """Deterministic 1-pixel 2D replicate padding via pure torch.cat (safe under CUDA/ROCm deterministic backward)."""
    x = torch.cat((x[..., :1, :], x, x[..., -1:, :]), dim=-2)
    return torch.cat((x[..., :, :1], x, x[..., :, -1:]), dim=-1)


class Block(nn.Module):
    """Pre-activation residual block with variance-preserving Kaiming init."""

    def __init__(self, channels):
        super().__init__()
        self.first = nn.Conv2d(channels, channels, 3, padding=1)
        self.second = nn.Conv2d(channels, channels, 3, padding=1)
        nn.init.kaiming_normal_(self.first.weight, nonlinearity="relu")
        nn.init.kaiming_normal_(self.second.weight, nonlinearity="relu")
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), .5))

    def forward(self, x):
        return x + self.scale * self.second(F.silu(self.first(F.silu(x))))


SIDES = ((-1, 0), (1, 0), (0, -1), (0, 1))                  # up, down, left, right as (rows, columns)


class OneSided(nn.Conv2d):
    """3x3 convolution without the taps on the far side, so a stack of them only ever looks towards `side`."""

    def __init__(self, inputs, outputs, side):
        super().__init__(inputs, outputs, 3, padding=1)
        keep = torch.ones(1, 1, 3, 3)
        if side[0]:
            keep[:, :, 1 - side[0], :] = 0
        else:
            keep[:, :, :, 1 - side[1]] = 0
        self.register_buffer("keep", keep, persistent=False)

    def forward(self, x):
        return F.conv2d(x, self.weight * self.keep, self.bias, padding=1)


class FrameCheck(nn.Module):
    """Shared per-frame network: how far does a support frame agree with the reference, cell by cell?

    gap = 0 is the plain network: three 3x3 layers that see the cell they judge. With gap > 0 the confidence
    of a cell comes from four one-sided branches that start `gap` cells away, so it cannot depend on the
    samples in the (2 * gap - 1)^2 cells around it: a weight never looks at the sample it is applied to.
    """

    def __init__(self, width, layers, gap=0):
        super().__init__()
        self.gap = gap
        if gap:
            def branch(side):
                body = [OneSided(FRAME_INPUT, width // 2, side)]
                for _ in range(layers - 1):
                    body += [nn.SiLU(), OneSided(width // 2, width // 2, side)]
                return nn.Sequential(*body)

            self.body = nn.ModuleList(branch(side) for side in SIDES)
            self.head = nn.Conv2d(4 * (width // 2), FRAME_OUTPUT, 1)
        else:
            body = [nn.Conv2d(FRAME_INPUT, width, 3, padding=1)]
            for _ in range(layers - 1):
                body += [nn.SiLU(), nn.Conv2d(width, width, 3, padding=1)]
            self.body = nn.Sequential(*body)
            self.head = nn.Conv2d(width, FRAME_OUTPUT, 1)
        for layer in self.body.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")

    def features(self, x):
        if not self.gap:
            return self.body(x)
        h, w, g = x.shape[-2], x.shape[-1], self.gap
        moved = []
        for (rows, columns), branch in zip(SIDES, self.body):      # a branch that looks up is read `gap` cells further down
            padded = F.pad(branch(x), (g, g, g, g))
            moved.append(padded[..., g + rows * g:g + rows * g + h, g + columns * g:g + columns * g + w])
        return torch.cat(moved, 1)

    def forward(self, x):                                   # [frames, FRAME_INPUT, h, w]
        y = self.head(F.silu(self.features(x))).float()
        confidence = torch.sigmoid(y[:, :1]).expand(-1, 3, -1, -1)
        return confidence, .5 * torch.tanh(y[:, 1:].clamp(-20.0, 20.0))  # shared confidence [N,3,h,w], offset [N,2,h,w] in native px


class Prior(nn.Module):
    """Single-stream multi-scale network over the unfolded statistics; returns a residual on the 2x grid."""

    def __init__(self, cfg: N7Config):
        super().__init__()
        w, d = cfg.widths, cfg.detail_width
        self.stem = nn.Conv2d(PACKED_INPUT, w[0], 3, padding=0)
        self.encode = nn.ModuleList(nn.Sequential(*[Block(w[i]) for _ in range(cfg.encoder[i])]) for i in range(4))
        self.down = nn.ModuleList(nn.Conv2d(w[i], w[i + 1], 2, stride=2) for i in range(4))
        self.middle_film = nn.Conv2d(4, 2 * w[4], 1)
        nn.init.zeros_(self.middle_film.weight)             # zero-init SNR/noise FiLM starts as identity
        nn.init.zeros_(self.middle_film.bias)
        self.middle = nn.Sequential(*[Block(w[4]) for _ in range(cfg.middle)])
        self.up = nn.ModuleList(nn.Conv2d(w[i + 1], 4 * w[i], 1) for i in range(4))
        for conv in (*self.down, *self.up):
            nn.init.kaiming_normal_(conv.weight, nonlinearity="linear")
        self.support_proj = nn.ModuleList(nn.Conv2d(3, w[i], 1) for i in (1, 2, 3))
        for proj in self.support_proj:
            nn.init.zeros_(proj.weight)                     # zero-init multi-scale support starts as identity
            nn.init.zeros_(proj.bias)
        self.decode = nn.ModuleList(nn.Sequential(*[Block(w[i]) for _ in range(cfg.decoder[i])]) for i in range(4))
        self.to_native = nn.Conv2d(2 * w[0], 4 * d, 3, padding=1)
        icnr_init_(self.to_native, scale=2)
        self.gate = nn.Conv2d(d, d, 3, padding=1)
        self.evidence = nn.Conv2d(4 * STATISTICS, d, 3, padding=1)
        self.detail_film = nn.Conv2d(4, 2 * d, 1)
        nn.init.zeros_(self.detail_film.weight)
        nn.init.zeros_(self.detail_film.bias)
        self.detail = nn.Sequential(
            nn.Conv2d(d, d, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(d, d, 3, padding=1),
        )
        self.head = nn.Conv2d(d, 12, 3, padding=1)          # opponent [dG, d(R-G), d(B-G)] x 4 phases
        nn.init.zeros_(self.head.weight)                    # training starts from the physical image
        nn.init.zeros_(self.head.bias)
        self.to_2x = nn.Conv2d(d, 4 * REFINE_FEATURES, 1)
        icnr_init_(self.to_2x, scale=2)
        self.refine_2x = nn.Sequential(
            nn.Conv2d(3 + REFINE_FEATURES + STATISTICS, REFINE_WIDTH, 3, padding=0),
            nn.SiLU(),
            nn.Conv2d(REFINE_WIDTH, 3, 3, padding=0),       # opponent [dG, d(R-G), d(B-G)] refinement
        )
        nn.init.kaiming_normal_(self.refine_2x[0].weight, nonlinearity="relu")
        nn.init.zeros_(self.refine_2x[2].weight)            # additive 2x refinement starts as identity
        nn.init.zeros_(self.refine_2x[2].bias)

    def forward(self, statistics, auxiliary):
        """statistics: [B, 18, 4h, 4w] on the 2x grid; auxiliary: [B, 24, h, w]; h and w multiples of 16."""
        cond = auxiliary[:, 12:16]                          # (log2(A)/8, sigma_RGB/A)
        sup_norm = torch.log1p(auxiliary[:, 8:11].clamp_min(0.0)) / math.log(8.0)
        packed_in = torch.cat((F.pixel_unshuffle(statistics, 4), auxiliary), 1)
        first = self.stem(_replicate_pad_1(packed_in))
        skips, y = [], first
        for level in range(4):
            y = self.encode[level](y)
            skips.append(y)
            y = self.down[level](y)
        cond_mid = F.avg_pool2d(cond, 16)
        gm, bm = self.middle_film(cond_mid).chunk(2, dim=1)
        y = y * (1.0 + 0.25 * torch.tanh(gm.clamp(-10.0, 10.0))) + bm
        y = self.middle(y)
        for level in (3, 2, 1, 0):
            y = DECODER_UP_SCALE * F.pixel_shuffle(self.up[level](y), 2) + DECODER_SKIP_SCALE * skips[level]
            if level >= 1:
                y = y + self.support_proj[level - 1](F.avg_pool2d(sup_norm, 2 ** level))
            y = self.decode[level](y)
        feat = F.pixel_shuffle(self.to_native(torch.cat((y, first), 1)), 2)
        gate = torch.sigmoid(self.gate(F.silu(feat)))
        evid = self.evidence(F.pixel_unshuffle(statistics, 2))
        y = feat + gate * evid
        cond_1x = F.interpolate(cond, scale_factor=2, mode="bilinear", align_corners=False)
        gd, bd = self.detail_film(cond_1x).chunk(2, dim=1)
        y = y * (1.0 + 0.25 * torch.tanh(gd.clamp(-10.0, 10.0))) + bd
        y = y + self.detail(F.silu(y))
        act = F.silu(y)
        base = opponent_to_rgb(F.pixel_shuffle(self.head(act), 2))      # [B, 3, 4h, 4w]
        f2x = F.pixel_shuffle(self.to_2x(act), 2)                       # [B, 11, 4h, 4w]
        ref_in = torch.cat((base, f2x, statistics), 1)
        ref_h = self.refine_2x[1](self.refine_2x[0](_replicate_pad_1(ref_in)))
        ref_opp = self.refine_2x[2](_replicate_pad_1(ref_h))
        return base + opponent_to_rgb(ref_opp)


def multiply_accumulates(module, *shapes):
    """Multiply-accumulates of every convolution for one set of inputs of the given shapes."""
    total = 0

    def count(layer, _inputs, output):
        nonlocal total
        kernel = layer.kernel_size[0] * layer.kernel_size[1]
        total += output.shape[0] * output.shape[2] * output.shape[3] * layer.out_channels * (layer.in_channels // layer.groups) * kernel

    hooks = [layer.register_forward_hook(count) for layer in module.modules() if isinstance(layer, nn.Conv2d)]
    with torch.no_grad():
        module(*(torch.zeros(shape) for shape in shapes))
    for hook in hooks:
        hook.remove()
    return total


def receptive_radius(cfg: N7Config):
    """Largest distance, in packed cells, from which an input can reach an output of the prior."""
    radius, stride = 1, 1
    for level in range(4):
        radius += 2 * cfg.encoder[level] * stride
        stride *= 2
    radius += 2 * cfg.middle * stride
    for level in (3, 2, 1, 0):
        stride //= 2
        radius += 2 * cfg.decoder[level] * stride
    return radius + 6                                       # to_native, four native layers (gate, two detail, head), two 2x layers
