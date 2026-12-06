"""Clean camera-radiance scenes; no real bursts, model outputs or sensor noise.

The camera matrices, sensitivities, EVs, analytic frequencies/contrasts and
B2/B3 darkening below come from tools/route_b/data/simulator.py and
refinement/{config,coverage}.py. Flat fields and finite bright windows are new
controlled scenes. Their sampling fractions and topology are coverage choices,
not measurements of scene prevalence. All coordinates are native pixel centres;
the high-resolution lattice has centres j/2 - .25.

Half of samples use a row-normalized device base matrix decomposed from the
four benchmark protocol matrices. Their R/B white-balance gains are sampled
log-uniformly over the measured envelope expanded by 5 percent, with G fixed
to one. The other half use the four legacy matrices and their sensitivity
augmentation. Night samples multiply only the camera_to_linear matrix by a
log-uniform display gain centred at the measured neutral-G gain with a
half-width of 0.5 EV. Day samples multiply only the camera_to_linear matrix by
a log-uniform display gain centred at the measured Stage3 median gain (1.9x)
with a half-width of 0.35 EV (~[1.49, 2.42]). These are coverage assumptions,
and display gain never changes RAW, target radiance or noise.
"""
from __future__ import annotations

import json
from functools import lru_cache
import math
import numbers
from pathlib import Path

import torch

FAMILIES = ("natural", "analytic", "flat", "bright_window")
CAMERAS = (((.49, .35, .16), (.10, .83, .07), (.04, .20, .76)),
           ((.61, .29, .10), (.14, .77, .09), (.07, .27, .66)),
           ((.55, .34, .11), (.10, .79, .11), (.05, .24, .71)),
           ((.67, .23, .10), (.17, .74, .09), (.04, .30, .66)))
CAMERA_CALIBRATION = Path(__file__).with_name("calibration")/"camera.json"
DAY_STAGE3_DISPLAY_GAIN_CENTER = 1.9
DAY_STAGE3_DISPLAY_GAIN_HALF_EV = .35
STAGE3_CORNER_GAIN_RANGE = (3.5, 6.1)
STAGE3_RADIAL_POWER = 2.2


@lru_cache(maxsize=1)
def camera_calibration():
    """Read device colour support without importing preparation-only packages."""
    if not CAMERA_CALIBRATION.is_file():
        raise FileNotFoundError(CAMERA_CALIBRATION)
    return json.loads(CAMERA_CALIBRATION.read_text())


def inverse_camera(matrix):
    """Fixed-order 3x3 inverse, independent of batched LAPACK/cuSOLVER choices."""
    a, b, c = matrix.unbind(1)
    def cross(x, y):
        return torch.stack((x[:, 1]*y[:, 2]-x[:, 2]*y[:, 1], x[:, 2]*y[:, 0]-x[:, 0]*y[:, 2],
                            x[:, 0]*y[:, 1]-x[:, 1]*y[:, 0]), 1)
    first = cross(b, c)
    determinant = a[:, 0]*first[:, 0]+a[:, 1]*first[:, 1]+a[:, 2]*first[:, 2]
    return torch.stack((first, cross(c, a), cross(a, b)), 2)/determinant[:, None, None]


def pointwise(function, value):
    """Keep each sample on the same SIMD lanes, including small parameter draws.

    CPU scalar and vector transcendental kernels can differ by an ulp. Padding
    each ID's work to 32 elements avoids batch-dependent scalar tail kernels;
    it does not consume extra random numbers or serialize image operations.
    """
    flat = value.reshape(len(value), -1)
    count = flat.shape[1]
    if count % 32:
        flat = torch.cat((flat, flat.new_ones(len(value), (-count) % 32)), 1)
    return function(flat)[:, :count].reshape_as(value)


def lower_median(values):
    """Take the lower middle of each row, rejecting NaN before sorting."""
    if bool(values.isnan().any()):
        raise ValueError("lower_median received NaN")
    middle = (values.shape[-1]-1)//2
    return values.sort(dim=-1).values.select(-1, middle).clone()


def probability_cdf(weights):
    """Last-axis prefix sums with a fixed addition tree and FP64 accumulation."""
    if weights.device.type == "mps":
        return weights.cumsum(-1)
    prefix = weights.to(torch.float64)
    stride = 1
    while stride < weights.shape[-1]:
        prefix = torch.cat((prefix[..., :stride], prefix[..., stride:] + prefix[..., :-stride]), dim=-1)
        stride *= 2
    return prefix.to(weights.dtype)


def sample_seeds(seed, batch, device="cpu"):
    """Scalar s means [s, s+1, ..., s+B-1] modulo 2**63; lists address IDs.

    A sample ID is independent of batch size/order. Stages use separate counters.
    Integers may be supplied on any device; IDs are not floating point seeds.
    """
    mask = 2**63-1
    if isinstance(seed, numbers.Integral):
        offsets = torch.arange(batch, device=device, dtype=torch.int64)
        return (offsets + (int(seed) & mask)) & mask
    values = torch.as_tensor(seed, device=device)
    if values.shape != (batch,) or values.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("seed must be an integer or B integer sample IDs")
    return values.to(torch.int64) & mask


class Random:
    """Counter-addressed SplitMix64, open-interval 23-bit uniforms, Box-Muller.

    The ID determines the initial state and the stage determines an odd
    increment. Distinct stages cannot share two consecutive full states.
    Signed multiplication wraps mod 2**64. Individual states and projected
    23-bit outputs can coincide. The contract is addressed replay.
    """
    def __init__(self, seeds, stage):
        self.key = self.mix(seeds-7046029254386353131)
        self.increment = -7046029254386353131+2*stage
        self.counter = 0

    @staticmethod
    def mix(value):
        value = (value ^ ((value >> 30) & (2**34-1)))*(-4658895280553007687)
        value = (value ^ ((value >> 27) & (2**37-1)))*(-7723592293110705685)
        return value ^ ((value >> 31) & (2**33-1))

    def rand(self, shape, lo=0., hi=1.):
        if shape[0] != len(self.key):
            raise ValueError("random shape must start with the sample batch")
        n = math.prod(shape[1:])
        index = torch.arange(self.counter, self.counter+n, device=self.key.device, dtype=torch.int64)
        self.counter += n
        x = self.mix(self.key[:, None]+(index+1)*self.increment)
        unit = (((x >> 41) & (2**23-1)).to(torch.float32)+.5)*(1./2**23)
        return (unit*(hi-lo)+lo).reshape(shape)

    def normal(self, shape):
        u, v = self.rand(shape), self.rand(shape)
        return pointwise(torch.sqrt, -2*pointwise(torch.log, u))*pointwise(torch.cos, 2*math.pi*v)


def random_scenes(config, batch, device, seed):
    """Draw the same source-independent event labels used by every capture.

    Counting these draws measures sample/event frequency, not affected pixel
    area. Random streams are addressed per sample and independent of batch shape.
    Independent chroma is R/B-opponent, G-constant and is protected from later
    scene replacements. Default probability is .25*.15 = .0375 of all samples.
    """
    c = config
    seeds_63 = sample_seeds(seed, batch, device)
    rand = Random(seeds_63, 17).rand
    u = rand((batch,))
    family = torch.zeros(batch, device=device, dtype=torch.long)
    family = torch.where(u < c.analytic_probability, 1, family)
    family = torch.where((u >= c.analytic_probability) & (u < c.analytic_probability+c.flat_probability), 2, family)
    family = torch.where(u >= 1-c.bright_probability, 3, family)
    if c.scene_family is not None:
        family.fill_(FAMILIES.index(c.scene_family))
    night = rand((batch,)) < c.night_probability
    chroma = (family == 1) & (rand((batch,)) < c.chroma_probability)
    ordinary = family <= 1
    hdr = ordinary & (rand((batch,)) < c.hdr_probability)
    partial = (family == 1) & ~chroma & (rand((batch,)) < c.partial_clip_probability)
    deep = ordinary & night & ~hdr & ~partial & (rand((batch,)) < c.deep_dark_probability)
    bright_mode = (rand((batch,)) >= .5).long()  # 0 partial-frame, 1 all-frame saturation.
    if c.highlight_mode is not None:
        bright_mode.fill_(("partial", "all").index(c.highlight_mode))
    reference_event = ordinary & ~chroma & ~partial & (rand((batch,)) < c.reference_event_probability)
    occluded = (rand((batch, 7)) < c.occlusion_probability) & ordinary[:, None] & ~chroma[:, None]
    occluded[:, 0] = False
    hard = occluded & (rand((batch, 7)) < c.hard_occlusion_probability)
    presence = rand((batch, 6)).argsort(dim=1, stable=True).argsort(1) < torch.floor(rand((batch, 1), 0, 3))
    presence = torch.cat((torch.ones(batch, 1, device=device, dtype=torch.bool), presence), 1) & reference_event[:, None]
    ev = torch.where(night, rand((batch,), -4.7, -.6), rand((batch,), -1.1, .7))
    ev = torch.where(hdr, rand((batch,), .6, 2.1), ev)
    if c.exposure_ev is not None:
        ev.fill_(c.exposure_ev)
    calibration = camera_calibration()
    device_camera = rand((batch,)) < calibration["sampling"]["device_matrix_probability"]
    index = torch.floor(rand((batch,), 0, 4)).long()
    simulated_base = torch.tensor(CAMERAS, device=device, dtype=torch.float32)[index]
    device_index = torch.floor(rand((batch,), 0, len(calibration["entries"]))).long()
    device_base = torch.tensor([entry["base_camera_matrix"] for entry in calibration["entries"]],
                               device=device, dtype=torch.float32)[device_index]
    white_balance_low, white_balance_high = (torch.tensor(calibration["sampling"]["white_balance_range"][key],
                                                          device=device, dtype=torch.float32)
                                             for key in ("low", "high"))
    device_white_balance = torch.exp(rand((batch, 3), white_balance_low.log(), white_balance_high.log()))
    device_white_balance[:, 1] = 1.
    simulated_sensitivity = torch.stack((rand((batch,), .35, .62),
                                         torch.ones(batch, device=device, dtype=torch.float32),
                                         rand((batch,), .39, .68)), 1)
    device_sensitivity = torch.stack((1/device_white_balance[:, 0], device_white_balance[:, 1],
                                      1/device_white_balance[:, 2]), 1)
    sensitivity = torch.where(device_camera[:, None], device_sensitivity, simulated_sensitivity)
    base = torch.where(device_camera[:, None, None], device_base, simulated_base)
    matrix = base*sensitivity[:, :, None]
    night_center = ev.new_tensor(calibration["sampling"]["display_gain"]["night"]["center"])
    night_half_ev = calibration["sampling"]["display_gain"]["night"]["half_width_ev"]
    day_cfg = calibration["sampling"]["display_gain"].get("day", {})
    day_center = ev.new_tensor(day_cfg.get("center", DAY_STAGE3_DISPLAY_GAIN_CENTER))
    day_half_ev = float(day_cfg.get("half_width_ev", DAY_STAGE3_DISPLAY_GAIN_HALF_EV))
    gain_unit = rand((batch,))
    night_gain = pointwise(torch.exp2, night_center.log2() - night_half_ev + 2 * night_half_ev * gain_unit)
    day_gain = pointwise(torch.exp2, day_center.log2() - day_half_ev + 2 * day_half_ev * gain_unit)
    base_display_gain = torch.where(night, night_gain, day_gain)
    optics_probe = Random(seeds_63, 103)
    _ = optics_probe.rand((batch, 1))
    field_radius = pointwise(torch.sqrt, optics_probe.rand((batch,)))
    field_angle = optics_probe.rand((batch,), -math.pi, math.pi)
    stage3_rng = Random(seeds_63, 31)
    g_corner = stage3_rng.rand((batch,), STAGE3_CORNER_GAIN_RANGE[0], STAGE3_CORNER_GAIN_RANGE[1])
    r_stage3 = pointwise(torch.exp, STAGE3_RADIAL_POWER * pointwise(torch.log, field_radius.clamp_min(1e-12)))
    stage3_gain = 1. + (g_corner - 1.) * r_stage3
    display_gain = base_display_gain * stage3_gain
    if not c.camera_response:
        matrix = torch.eye(3, device=device, dtype=torch.float32)[None].expand(batch, -1, -1).clone()
        sensitivity = torch.ones_like(sensitivity)
        device_camera.zero_()
        base_display_gain.fill_(1.)
        stage3_gain.fill_(1.)
        display_gain.fill_(1.)
    level = pointwise(torch.exp, torch.where(night, rand((batch,), math.log(.0005), math.log(.035)),
                                             rand((batch,), math.log(.02), math.log(.6))))
    flat_rgb = level[:, None] * sensitivity
    if c.flat_level is not None:
        flat_rgb = torch.as_tensor(c.flat_level, device=device, dtype=torch.float32).broadcast_to((batch, 3)).clone()
    prim_rng = Random(seeds_63, 29)
    red_lamp_prob = float(getattr(c, "red_lamp_probability", 0.) or 0.)
    window_bars_prob = float(getattr(c, "window_bars_probability", 0.) or 0.)
    thin_struct_prob = float(getattr(c, "thin_structure_probability", 0.) or 0.)
    red_lamp_draw = prim_rng.rand((batch,))
    window_bars_draw = prim_rng.rand((batch,))
    thin_struct_draw = prim_rng.rand((batch,))
    if c.scene_family is None:
        red_lamp_elig = hdr | ((family == 3) & (c.highlight_mode is None))
    else:
        red_lamp_elig = (family != 2) & ~chroma
    red_lamp = red_lamp_elig & (red_lamp_draw < red_lamp_prob) if red_lamp_prob > 0 else torch.zeros(batch, device=device, dtype=torch.bool)
    window_bars = (hdr | (family == 3)) & (window_bars_draw < window_bars_prob) if window_bars_prob > 0 else torch.zeros(batch, device=device, dtype=torch.bool)
    thin_structure = (ordinary & ~chroma & ~partial & (thin_struct_draw < thin_struct_prob)
                      if thin_struct_prob > 0 else torch.zeros(batch, device=device, dtype=torch.bool))
    lamp_centre = prim_rng.rand((batch, 2), .26, .74)
    lamp_extent = prim_rng.rand((batch, 2), .05, .13)
    lamp_angle = prim_rng.rand((batch,), -math.pi, math.pi)
    lamp_mode = torch.floor(prim_rng.rand((batch, 1, 1), 0., 3.)).long()
    lamp_r_hdr = pointwise(torch.exp, prim_rng.rand((batch, 1, 1), math.log(1.5), math.log(10.0)))
    lamp_r_low = prim_rng.rand((batch, 1, 1), .08, .75)
    lamp_g = prim_rng.rand((batch, 1, 1), .25, .78)
    lamp_b_warm = prim_rng.rand((batch, 1, 1), .04, .35)
    lamp_b_mag_unsat = prim_rng.rand((batch, 1, 1), .50, .88)
    lamp_b_hdr = pointwise(torch.exp, prim_rng.rand((batch, 1, 1), math.log(1.5), math.log(8.0)))
    lamp_mag_b_clip = prim_rng.rand((batch, 1, 1)) < .50
    lamp_b_mag = torch.where(lamp_mag_b_clip, lamp_b_hdr, lamp_b_mag_unsat)
    # mode 0: warm red/amber HDR (R in 1.5..10x, G,B < 0.8);
    # mode 1: magenta/pink neon (R in 1.5..10x, G < 0.78, B either 0.5..0.88 or 1.5..8x);
    # mode 2: electric blue/violet HDR neon (B in 1.5..8x, R,G < 0.78).
    lamp_r = torch.where(lamp_mode == 2, lamp_r_low, lamp_r_hdr)
    lamp_b = torch.where(lamp_mode == 0, lamp_b_warm, torch.where(lamp_mode == 1, lamp_b_mag, lamp_b_hdr))
    lamp_rgb = torch.stack((lamp_r, lamp_g, lamp_b), 1)
    bar_width = prim_rng.rand((batch, 1, 1), 1.5, 3.5)
    bar_pitch = prim_rng.rand((batch, 1, 1), 10.0, 22.0)
    bar_tilt = (prim_rng.rand((batch,), -math.radians(12.), math.radians(12.))
                + torch.floor(prim_rng.rand((batch,), 0., 2.)) * (.5 * math.pi))
    bar_2d = prim_rng.rand((batch, 1, 1)) < .45
    bar_phase = prim_rng.rand((batch, 2, 1, 1), 0., 1.)
    bar_dark = pointwise(torch.exp, prim_rng.rand((batch, 1, 1, 1), math.log(.035), math.log(.12))) * sensitivity[:, :, None, None]
    wire_centre = prim_rng.rand((batch, 2), .22, .78)
    wire_angle = prim_rng.rand((batch,), -math.pi, math.pi)
    wire_width = prim_rng.rand((batch, 1, 1), .70, 1.50)
    wire_bright = prim_rng.rand((batch, 1, 1, 1)) < .35
    wire_contrast = torch.where(wire_bright, prim_rng.rand((batch, 1, 1, 1), 1.45, 2.30),
                                prim_rng.rand((batch, 1, 1, 1), .22, .58))
    corner_vertex = prim_rng.rand((batch, 2), .20, .44)
    corner_base_angle = prim_rng.rand((batch,), -math.pi, math.pi)
    corner_open_angle = prim_rng.rand((batch,), math.radians(55.), math.radians(105.))
    corner_width = prim_rng.rand((batch, 1, 1), 1.0, 1.85)
    corner_len = prim_rng.rand((batch, 1, 1), .10, .18)
    corner_contrast = torch.where(prim_rng.rand((batch, 1, 1, 1)) < .5,
                                  prim_rng.rand((batch, 1, 1, 1), .18, .40),
                                  prim_rng.rand((batch, 1, 1, 1), 1.70, 2.60))
    stroke_centre = prim_rng.rand((batch, 2), .58, .80)
    stroke_angle = prim_rng.rand((batch,), -math.radians(10.), math.radians(10.))
    stroke_width = prim_rng.rand((batch, 1, 1), 1.0, 1.75)
    stroke_gap = prim_rng.rand((batch, 1, 1), 1.40, 2.15)
    stroke_yellow = prim_rng.rand((batch, 1, 1, 1)) < .55
    stroke_plate_gain = prim_rng.rand((batch, 1, 1, 1), 1.6, 2.8)
    stroke_ink_ratio = prim_rng.rand((batch, 1, 1, 1), .10, .24)
    labels = dict(family=family, night=night, device_camera=device_camera,
                  independent_chroma=chroma, hdr=hdr,
                  partial_clip=partial | ((family == 3) & (bright_mode == 0)) | red_lamp,
                  highlight=hdr | partial | (family == 3) | red_lamp, deep_dark_requested=deep,
                  occlusion=occluded.any(1), hard_occlusion=hard.any(1), reference_event=reference_event,
                  red_lamp=red_lamp, window_bars=window_bars, thin_structure=thin_structure)
    green_requested = pointwise(torch.exp, rand((batch,), math.log(c.deep_dark_range[0]), math.log(c.deep_dark_range[1])))
    ordinary_green = pointwise(torch.exp, rand((batch,), math.log(.002), math.log(.035)))
    relative_extent = rand((batch, 7, 2), 4., max(4., .20*c.observed_size))
    fixed_extent = pointwise(torch.exp, rand((batch, 7, 2), math.log(4.), math.log(32.)))
    fixed_size = rand((batch, 7, 1)) < c.fixed_occluder_probability
    dc = rand((batch, 1, 1, 1), .06, .55)
    modulation = rand((batch, 1, 1, 1), .15, .85)
    amplitude = torch.minimum(dc, 1. - dc) * modulation
    base_contrast = rand((batch, 1, 1, 1), .5, 1.)
    neutral_grating = rand((batch, 1, 1, 1)) < .80
    tint_jitter = rand((batch, 3, 1, 1), .85, 1.15)
    colour_contrast = torch.where(neutral_grating, base_contrast.expand(batch, 3, 1, 1),
                                  (base_contrast * tint_jitter).clamp_max(1.))
    full_angle = rand((batch,), -math.pi, math.pi)
    shallow_mask = rand((batch,)) < .40
    axis_quarter = torch.floor(rand((batch,), 0., 4.)) * (math.pi / 2.)
    tilt_sign = torch.where(rand((batch,)) < .5, full_angle.new_tensor(-1.), full_angle.new_tensor(1.))
    tilt_rad = rand((batch,), math.radians(1.5), math.radians(15.))
    shallow_angle = axis_quarter + tilt_sign * tilt_rad
    shallow_angle = torch.where(shallow_angle > math.pi, shallow_angle - 2 * math.pi, shallow_angle)
    angle = torch.where(shallow_mask, shallow_angle, full_angle)
    frequency = pointwise(torch.exp, rand((batch,), math.log(.05), math.log(.55)))
    frequency_other = pointwise(torch.exp, rand((batch,), math.log(.08), math.log(.55)))
    return dict(labels=labels, ev=ev, camera_matrix=matrix, sensitivity=sensitivity,
                analytic_mode=torch.floor(rand((batch,), 0, 3)).long(),
                angle=angle, frequency=frequency,
                frequency_other=frequency_other, phase=rand((batch,), -math.pi, math.pi),
                dc=dc, amplitude=amplitude,
                colour_contrast=colour_contrast, chroma_dc=rand((batch, 1, 1, 1), .08, .30),
                green_requested=green_requested, ordinary_green=ordinary_green,
                flat_rgb=flat_rgb, bright_mode=bright_mode, display_gain=display_gain,
                base_display_gain=base_display_gain, stage3_gain=stage3_gain,
                field_radius=field_radius, field_angle=field_angle,
                lamp_centre=lamp_centre, lamp_extent=lamp_extent, lamp_angle=lamp_angle, lamp_rgb=lamp_rgb,
                bar_width=bar_width, bar_pitch=bar_pitch, bar_tilt=bar_tilt, bar_2d=bar_2d,
                bar_phase=bar_phase, bar_dark=bar_dark,
                wire_centre=wire_centre, wire_angle=wire_angle, wire_width=wire_width, wire_contrast=wire_contrast,
                corner_vertex=corner_vertex, corner_base_angle=corner_base_angle,
                corner_open_angle=corner_open_angle, corner_width=corner_width,
                corner_len=corner_len, corner_contrast=corner_contrast,
                stroke_centre=stroke_centre, stroke_angle=stroke_angle, stroke_width=stroke_width,
                stroke_gap=stroke_gap, stroke_yellow=stroke_yellow,
                stroke_plate_gain=stroke_plate_gain, stroke_ink_ratio=stroke_ink_ratio,
                camera_index=device_index, simulated_camera_index=index,
                window_centre=rand((batch, 2), .35, .65), window_extent=rand((batch, 2), .12, .24),
                partial_dark=pointwise(torch.exp, rand((batch, 3, 1, 1), math.log(.001), math.log(.05))),
                partial_bright=rand((batch, 3, 1, 1), 1.05, 1.8),
                partial_colours=torch.floor(rand((batch,), 1, 7)).long(),
                reference_presence=presence, foreground_colour=rand((batch, 3, 1, 1), .4, 1.8),
                foreground_ratio=torch.where(rand((batch, 1, 1, 1)) < .5,
                                              rand((batch, 1, 1, 1), 1.7, 4.), rand((batch, 1, 1, 1), .15, .60)),
                occluded=occluded, hard=hard, occlusion_dark=rand((batch, 7)) < .5,
                occlusion_centre=rand((batch, 7, 2), .2, .8),
                occlusion_extent=torch.where(fixed_size, fixed_extent, relative_extent),
                occlusion_fixed_size=fixed_size[..., 0],
                occlusion_tint=rand((batch, 7, 1, 1), .03, .24), occlusion_factor=rand((batch, 7, 1, 1), .05, .8),
                edge_offset=rand((batch,), -.22*c.observed_size, .22*c.observed_size))


def make_scenes(source, source_linear, config, parameters):
    """Return background, reference-time scene and unclipped clean target.

    source is original uint8 sRGB or floating [0,1] RGB. A larger input is centre
    cropped, never resized. source_linear may be a bool or B booleans. Flat and
    window levels are already in camera units, with no EV applied a second time.
    All saturated target sites remain valid: N7 supervises the clipped scene.
    """
    c, p = config, parameters
    b = source.shape[0]
    if source.ndim != 4 or source.shape[1] != 3 or source.shape[-1] != source.shape[-2] or source.shape[-1] < c.source_side:
        raise ValueError(f"source must be Bx3xSxS with S >= {c.source_side}")
    if source.dtype != torch.uint8 and not source.is_floating_point():
        raise ValueError("source must be uint8 sRGB or floating RGB")
    rgb = source.float() / 255 if source.dtype == torch.uint8 else source.float()
    if not bool(torch.isfinite(rgb).all() & (rgb >= 0).all() & (rgb <= 1).all()):
        raise ValueError("source must be finite and in [0,1]")
    crop = (source.shape[-1] - c.source_side) // 2
    rgb = rgb[..., crop:crop+c.source_side, crop:crop+c.source_side]
    if source_linear is True:
        if source.dtype == torch.uint8:
            raise ValueError("linear sources require floating point RGB")
    else:
        linear = torch.as_tensor(source_linear, device=source.device)
        if linear.dtype != torch.bool or linear.ndim > 1 or (linear.ndim == 1 and linear.shape != (b,)):
            raise ValueError("source_linear must be bool or B booleans")
        if source.dtype == torch.uint8 and bool(linear.any()):
            raise ValueError("linear sources require floating point RGB")
        inverse = torch.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055).pow(2.4))
        rgb = torch.where(linear.reshape(-1, 1, 1, 1), rgb, inverse)
    axis = torch.arange(c.source_side, device=source.device, dtype=torch.float32)/2 - .25 - c.render_margin
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    angle = p["angle"][:, None, None]
    cosine, sine = pointwise(torch.cos, angle), pointwise(torch.sin, angle)
    u, v = x*cosine+y*sine, -x*sine+y*cosine
    wave = torch.sin(2*math.pi*p["frequency"][:, None, None]*u + p["phase"][:, None, None])
    other = torch.sin(2*math.pi*p["frequency_other"][:, None, None]*v - p["phase"][:, None, None])
    mode = p["analytic_mode"][:, None, None]
    signal = torch.where(mode == 1, torch.tanh(3.5*wave), torch.where(mode == 2, (wave+other)*.5, wave))
    analytic = (p["dc"] + p["amplitude"]*signal[:, None]*p["colour_contrast"]).clamp_min(0)
    family = p["labels"]["family"]
    scene = torch.where((family == 1)[:, None, None, None], analytic, rgb)
    matrix = p["camera_matrix"]
    gain = pointwise(torch.exp2, p["ev"])[:, None, None, None]
    camera = sum(matrix[:, :, k, None, None]*scene[:, k:k+1] for k in range(3))*gain
    opponent = camera.new_tensor((1., 0., -1.))[None, :, None, None]
    chroma = (p["chroma_dc"]*p["sensitivity"][:, :, None, None] + .012*wave[:, None]*opponent)*gain
    camera = torch.where(p["labels"]["independent_chroma"][:, None, None, None], chroma, camera)
    m, h = 2*c.render_margin, 2*c.observed_size
    before = lower_median(camera[:, 1, m:m+h:4, m:m+h:4].flatten(1))
    scale = torch.where(p["labels"]["deep_dark_requested"], (p["green_requested"]/before.clamp_min(1e-8)).clamp(max=1.), 1.)
    if c.recipe == "default" and c.exposure_ev is None:
        ordinary_night = (family <= 1) & p["labels"]["night"] & ~p["labels"]["deep_dark_requested"] & ~p["labels"]["highlight"]
        scale = torch.where(ordinary_night, p["ordinary_green"]/before.clamp_min(1e-8), scale)
    camera = camera*scale[:, None, None, None]
    # B3/B5 partial clipping, including channel-asymmetric clipping.
    edge_coordinate = (x-(c.observed_size-1)/2)*cosine+(y-(c.observed_size-1)/2)*sine
    edge = (edge_coordinate > p["edge_offset"][:, None, None])[:, None]
    colours = (p["partial_colours"][:, None] & (1 << torch.arange(3, device=source.device))) != 0
    bright = torch.where(colours[:, :, None, None], p["partial_bright"], .5*p["partial_bright"])
    partial = torch.where(edge, bright, p["partial_dark"])*camera.new_tensor(c.white_level)[None, :, None, None]
    replace = p["labels"]["partial_clip"] & (family == 1)
    camera = torch.where(replace[:, None, None, None], partial, camera)
    camera = torch.where((family == 2)[:, None, None, None], p["flat_rgb"][:, :, None, None], camera)
    centre, extent = p["window_centre"]*c.observed_size, p["window_extent"]*c.observed_size
    window = ((x-centre[:, 0, None, None]).abs() < extent[:, 0, None, None]) & ((y-centre[:, 1, None, None]).abs() < extent[:, 1, None, None])
    white = camera.new_tensor(c.white_level)[None, :, None, None]
    bright_value = torch.where(p["bright_mode"] == 0, p["ev"].new_full((b,), c.partial_window_level),
                                p["ev"].new_full((b,), c.all_window_level))[:, None, None, None]
    dark = torch.where(p["labels"]["night"], p["ev"].new_full((b,), .002), p["ev"].new_full((b,), .02))[:, None, None, None]
    bright_scene = torch.where(window[:, None], bright_value*white, dark*white)
    camera = torch.where((family == 3)[:, None, None, None], bright_scene, camera)
    if "thin_structure" in p["labels"] and float(getattr(c, "thin_structure_probability", 0.) or 0.) > 0:
        thin_on = p["labels"]["thin_structure"][:, None, None, None].float()
        bg_med = lower_median(camera[:, 1, m:m+h:4, m:m+h:4].flatten(1)).clamp_min(5e-4)[:, None, None, None]
        ch_mean = camera[:, :, m:m+h, m:m+h].mean((-1, -2), keepdim=True)
        wb_shape = (ch_mean / ch_mean[:, 1:2].clamp_min(1e-6)).clamp(.25, 2.5)
        base_rad = bg_med * wb_shape
        # (1) Isolated 1-2 px thin wire across observed crop.
        wcx, wcy = p["wire_centre"][:, 0, None, None] * c.observed_size, p["wire_centre"][:, 1, None, None] * c.observed_size
        wca, wsa = pointwise(torch.cos, p["wire_angle"])[:, None, None], pointwise(torch.sin, p["wire_angle"])[:, None, None]
        d_wire = (-(x - wcx) * wsa + (y - wcy) * wca).abs()
        wire_alpha = ((.5 * p["wire_width"] + .25 - d_wire) / .5).clamp(0., 1.)[:, None] * thin_on
        wire_rad = (camera * p["wire_contrast"]).clamp_min(0.).minimum(.92 * white)
        camera = camera * (1. - wire_alpha) + wire_rad * wire_alpha
        # (2) Sharp L/V stroke corner (exact two-ray vertex, zero corner rounding).
        vx, vy = p["corner_vertex"][:, 0, None, None] * c.observed_size, p["corner_vertex"][:, 1, None, None] * c.observed_size
        arm = (p["corner_len"] * c.observed_size).clamp_min(4.0)
        a1 = p["corner_base_angle"]
        a2 = a1 + p["corner_open_angle"]
        dx_c, dy_c = x - vx, y - vy
        d_seg = None
        for ang in (a1, a2):
            ux_c, uy_c = pointwise(torch.cos, ang)[:, None, None], pointwise(torch.sin, ang)[:, None, None]
            proj = (dx_c * ux_c + dy_c * uy_c).clamp(0., 1e6).minimum(arm)
            dist = ((dx_c - proj * ux_c).square() + (dy_c - proj * uy_c).square()).clamp_min(1e-12).sqrt()
            d_seg = dist if d_seg is None else torch.minimum(d_seg, dist)
        corner_alpha = ((.5 * p["corner_width"] + .25 - d_seg) / .5).clamp(0., 1.)[:, None] * thin_on
        corner_rad = (base_rad * p["corner_contrast"]).clamp_min(0.).minimum(.92 * white)
        camera = camera * (1. - corner_alpha) + corner_rad * corner_alpha
        # (3) Compact badge with 3 parallel strokes separated by 2-3 rendered-px (1.4-2.15 nat-px) gaps.
        scx, scy = p["stroke_centre"][:, 0, None, None] * c.observed_size, p["stroke_centre"][:, 1, None, None] * c.observed_size
        sca, ssa = pointwise(torch.cos, p["stroke_angle"])[:, None, None], pointwise(torch.sin, p["stroke_angle"])[:, None, None]
        su = (x - scx) * sca + (y - scy) * ssa
        sv = -(x - scx) * ssa + (y - scy) * sca
        sw, sg = p["stroke_width"], p["stroke_gap"]
        pitch_s = sw + sg
        half_w_plate = 1.5 * sw + sg + 2.0
        half_h_plate = (2.6 * sw + 2.0).clamp_min(4.5)
        plate_box = torch.minimum((half_w_plate - su.abs()) / .5, (half_h_plate - sv.abs()) / .5).clamp(0., 1.)[:, None] * thin_on
        yellow_tint = camera.new_tensor((1.0, .88, .22))[None, :, None, None]
        plate_tint = torch.where(p["stroke_yellow"], yellow_tint, torch.ones_like(yellow_tint))
        plate_rad = (base_rad * p["stroke_plate_gain"] * plate_tint).clamp_min(3e-3).minimum(.90 * white)
        d_strokes = torch.minimum(su.abs(), torch.minimum((su - pitch_s).abs(), (su + pitch_s).abs()))
        in_stroke_y = ((half_h_plate - 1.5 - sv.abs()) / .5).clamp(0., 1.)
        stroke_mask = (((.5 * sw + .25 - d_strokes) / .5).clamp(0., 1.) * in_stroke_y)[:, None]
        badge_rad = plate_rad * (1. - stroke_mask * (1. - p["stroke_ink_ratio"]))
        camera = camera * (1. - plate_box) + badge_rad * plate_box
    if "red_lamp" in p["labels"] and float(getattr(c, "red_lamp_probability", 0.) or 0.) > 0:
        lcx, lcy = p["lamp_centre"][:, 0, None, None] * c.observed_size, p["lamp_centre"][:, 1, None, None] * c.observed_size
        lrx = (p["lamp_extent"][:, 0, None, None] * c.observed_size).clamp_min(2.5)
        lry = (p["lamp_extent"][:, 1, None, None] * c.observed_size).clamp_min(2.5)
        lca, lsa = pointwise(torch.cos, p["lamp_angle"])[:, None, None], pointwise(torch.sin, p["lamp_angle"])[:, None, None]
        dx_l, dy_l = x - lcx, y - lcy
        ux_l = (dx_l * lca + dy_l * lsa) / lrx
        uy_l = (-dx_l * lsa + dy_l * lca) / lry
        dist_l = (ux_l.square() + uy_l.square()).clamp_min(1e-12).sqrt()
        lamp_edge = (torch.minimum(lrx, lry) / 1.2).clamp_min(1.5)
        lamp_alpha = ((1. - dist_l) * lamp_edge).clamp(0., 1.)[:, None] * p["labels"]["red_lamp"][:, None, None, None].float()
        mod_c = 1. + .05 * wave[:, None]
        r_base, g_base, b_base = p["lamp_rgb"][:, 0:1], p["lamp_rgb"][:, 1:2], p["lamp_rgb"][:, 2:3]
        r_lamp = torch.where(r_base > 1.0, (r_base * mod_c).clamp(1.20, 10.5), (r_base * mod_c).clamp(.04, .82))
        g_lamp = (g_base * mod_c).clamp(.22, .84)
        b_lamp = torch.where(b_base > 1.0, (b_base * mod_c).clamp(1.20, 8.5), (b_base * mod_c).clamp(.03, .92))
        lamp_rad = torch.cat((r_lamp, g_lamp, b_lamp), 1) * white
        camera = camera * (1. - lamp_alpha) + lamp_rad * lamp_alpha
    if "window_bars" in p["labels"] and float(getattr(c, "window_bars_probability", 0.) or 0.) > 0:
        bars_on = p["labels"]["window_bars"][:, None, None, None].float()
        hdr_win = ((family != 3)[:, None, None, None] & window[:, None])
        # Ensure HDR bar samples also have an over-white window patch when natural scene is dimmer.
        hdr_boost = hdr_win.float() * bars_on * (family != 3)[:, None, None, None].float()
        camera = torch.where(hdr_boost > 0, torch.maximum(camera, 1.15 * white), camera)
        cb, sb = pointwise(torch.cos, p["bar_tilt"])[:, None, None], pointwise(torch.sin, p["bar_tilt"])[:, None, None]
        ub, vb = x * cb + y * sb, -x * sb + y * cb
        du = ((ub / p["bar_pitch"] + p["bar_phase"][:, 0]).remainder(1.) - .5).abs() * p["bar_pitch"]
        dv = ((vb / p["bar_pitch"] + p["bar_phase"][:, 1]).remainder(1.) - .5).abs() * p["bar_pitch"]
        d_bar = torch.where(p["bar_2d"], torch.minimum(du, dv), du)
        bar_prof = ((.5 * p["bar_width"] + .25 - d_bar) / .5).clamp(0., 1.)[:, None]
        in_bright_zone = (window[:, None] | (camera[:, 1:2] > .75 * white[:, 1:2])).float()
        bar_alpha = bar_prof * in_bright_zone * bars_on
        camera = camera * (1. - bar_alpha) + (p["bar_dark"] * white) * bar_alpha
    reference_mask = window[:, None] & p["labels"]["reference_event"][:, None, None, None]
    foreground = before[:, None, None, None]*scale[:, None, None, None]*p["foreground_ratio"]*p["foreground_colour"]
    foreground = foreground*(1+.25*wave[:, None])
    reference = torch.where(reference_mask, foreground, camera)
    region = (slice(m, m+h), slice(m, m+h))
    return dict(background=camera, reference_scene=reference, target=reference[..., region[0], region[1]].contiguous(),
                reference_mask=reference_mask[..., region[0], region[1]],
                highlight_mask=window[:, None, region[0], region[1]] & (family == 3)[:, None, None, None],
                camera_to_linear=inverse_camera(p["camera_matrix"])*p["display_gain"][:, None, None],
                display_gain=p["display_gain"], clean_scale=scale,
                green_median_before=before, green_median_requested=p["green_requested"])
