"""N7 acquisition checks; Chinese numeric reports and nonzero failed-gate exits.

motion --write creates ONLY n7/calibration/motion.json from read-only real flow.
bias/highlights exercise N7Pipeline(frame_check=False), with its untouched zero
prior head. Real coverage uses reference.unfold; simulated crops use the same
absolute-coordinate unfolding as N7Pipeline. Both use the frozen W thresholds,
the same diversity selection, and
registration_error.benchmark_metrics (burst_evidence's robust polynomial fit).
noise sends simulator flat fields through noise_statistics.measure_pair and its
spatial/burst bootstrap. It does not compare the calibration's prediction with
itself. Real noise summaries are hash-bound measured records in noise.json;
--remeasure-noise reruns their measurement on the read-only four captures.

real-summary exports scalar statistics and provenance for read-only check jobs.
Distribution, sweeps and attribution use synthetic bursts on the chosen device.
Job artifacts stay under N7_CHECK_OUTPUT. Real captures are comparison data.
"""
from __future__ import annotations

import argparse
from copy import copy
from dataclasses import replace
from functools import partial
import hashlib
import importlib.util
from itertools import groupby, product
import json
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from measurements.frozen import frozen_file
from n7.evidence import KEYS
from n7.scenes import CAMERAS, FAMILIES, make_scenes
from n7.simulate import (MOTIONS, SENSOR_SIZE, N7Simulator, SimulatorConfig, _local_at, motion_at, radiometric_targets,
                         render_bayer, roi_origin)
from n7.unfold import unfold as unfold_crop
from reference.unfold import unfold

WORK = Path("/tmp/n7-codex/work/simulator-fix5").resolve()
MOTION = ROOT/"n7/calibration/motion.json"
CAMERA = ROOT/"n7/calibration/camera.json"
NOISE = ROOT/"n7/calibration/noise.json"
LOCAL_PNGS = ROOT.parent/"evidence/f5-raw-fusion/datasets/DIV2K_valid_HR"
QUANTILES = (.01, .10, .50, .90, .99)
SCENES = ("night", "scene-1", "scene-2", "scene-3")
REGIMES = {"night": SCENES[:1], "day": SCENES[1:]}
ACQUISITION_KEYS = ("g_above", "rb_above", "g_empty", "rb_empty", "spread", "g_q10",
                    "g_q50", "g_q90", "high_censored", "low_censored", "invalid")
COVERAGE_KEYS = ACQUISITION_KEYS[:4]
REGISTRATION_KEYS = ("flat", "textured", "neighbour", "confidence_one", "confidence_zero", "confidence_mean")
GATE_KEYS = ACQUISITION_KEYS + REGISTRATION_KEYS
REAL_SCHEMA = "n7-real-summary-v1"
REAL_RULES = dict(night_factor=2., day_factor=1.5,
                  distribution="envelope of real scene points, expanded by regime factor away from zero",
                  noise="real 95% bootstrap envelope expanded in quadrature by the synthetic 95% radius; "
                        "symmetrize real radii about the point for a single scene",
                  w_above=.25, w_empty=.02)


def burst_tools():
    """Keep the evidence module's import-time thread setting local to its CLI."""
    threads = torch.get_num_threads()
    try:
        from measurements import burst_evidence
    finally:
        if torch.get_num_threads() != threads:
            torch.set_num_threads(threads)
    return burst_evidence


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def temporary_json(path, value):
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    pending = Path(stream.name)
    try:
        with stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def artifact_path(path, directory, default):
    """Resolve a report within the job/output directory when one is configured."""
    if directory is None:
        return Path(path).resolve() if path is not None else None
    root = Path(directory).resolve()
    target = (root/(path or default)).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"输出文件必须位于 {root}: {target}")
    return target


def camera_decomposition(matrix):
    """Split camera-to-linear metadata into row-normalized colour and gains."""
    forward = np.linalg.inv(np.asarray(matrix, dtype=np.float64).reshape(3, 3))
    sensitivity = forward.sum(-1)
    base = forward/sensitivity[:, None]
    white_balance = sensitivity[1]/sensitivity
    base_to_linear = np.linalg.inv(base)
    off_diagonal = base_to_linear*(1-np.eye(3))
    energy = (off_diagonal**2).sum(-1)/(base_to_linear**2).sum(-1)
    return dict(forward_matrix=forward, base_camera_matrix=base,
                base_camera_to_linear=base_to_linear,
                white_balance=white_balance, neutral_gain=1/sensitivity[1],
                off_diagonal_energy=energy)


def camera_command(args):
    """Write device colour calibration from frozen protocol metadata only."""
    path = frozen_file("benchmark/protocol.json")
    protocol = json.loads(path.read_text())
    entries, matrices = [], []
    for scene in protocol["scene_order"]:
        source = protocol["scenes"][scene]
        matrix = np.asarray(source["numerical_spec"]["camera_to_linear_srgb_float32"], np.float32).reshape(3, 3)
        decomposition = camera_decomposition(matrix)
        matrices.append(matrix)
        entries.append(dict(
            scene=scene,
            numerical_spec_sha256=source["numerical_spec"]["path_independent_sha256"],
            camera_to_linear_srgb=matrix.tolist(),
            forward_matrix=decomposition["forward_matrix"].tolist(),
            base_camera_matrix=decomposition["base_camera_matrix"].tolist(),
            base_camera_to_linear=decomposition["base_camera_to_linear"].tolist(),
            white_balance=decomposition["white_balance"].tolist(),
            neutral_gain=float(decomposition["neutral_gain"]),
            off_diagonal_energy=decomposition["off_diagonal_energy"].tolist()))
    wb = np.asarray([entry["white_balance"] for entry in entries])
    expansion = .05
    sampling = dict(
        device_matrix_probability=.50,
        white_balance_expansion_fraction=expansion,
        white_balance_range=dict(low=(wb.min(0)*(.95)).tolist(), high=(wb.max(0)*1.05).tolist()),
        display_gain=dict(
            night=dict(center=float(entries[0]["neutral_gain"]), half_width_ev=.5,
                       distribution="log-uniform in log2 gain"),
            day=dict(value=1., distribution="fixed")))
    old_metrics = []
    for camera in CAMERAS:
        old_metrics.append(camera_decomposition(np.linalg.inv(np.asarray(camera, dtype=np.float64))).get("off_diagonal_energy"))
    calibrated_metrics = np.asarray([entry["off_diagonal_energy"] for entry in entries])
    night_high = entries[0]["neutral_gain"]*2**sampling["display_gain"]["night"]["half_width_ev"]
    support = dict(
        white_balance=[sampling["white_balance_range"]["low"], sampling["white_balance_range"]["high"]],
        off_diagonal_energy=[np.minimum(np.min(np.asarray(old_metrics), 0), calibrated_metrics.min(0)).tolist(),
                             np.maximum(np.max(np.asarray(old_metrics), 0), calibrated_metrics.max(0)).tolist()],
        neutral_gain=[1., float(max(1.01, night_high))])
    sampling["reported_support"] = support
    calibration = dict(
        schema="n7-camera-v1",
        contract="camera-domain-forward-rows-and-linear-srgb-inverse",
        source=dict(protocol_path=str(path), protocol_sha256=digest(path),
                    scene_order=list(protocol["scene_order"])),
        entries=entries,
        sampling=sampling,
        assumptions=dict(
            device_fraction="一半样本抽真机去白平衡基矩阵，一半保留四组模拟相机作增广。",
            white_balance="实测四景 R/G/B 范围各向外扩5%后独立对数均匀抽样；G固定为1。",
            display_gain="夜景以实测中性G增益为中心，在±0.5 EV内对数均匀抽样；日景固定1。显示增益只乘camera_to_linear。",
            source="协议numerical_spec中的camera_to_linear_srgb_float32；不读取实拍像素。"),
        provenance=dict(reason="覆盖真机相机颜色和夜景显示增益。",
                        iteration_value="后续相机域损失和显示域验证可复用同一设备标定。",
                        consumer="n7.scenes.random_scenes / N7Simulator",
                        real_pixels_are_training_targets=False))
    print("相机标定：读取四景协议矩阵，未读取实拍像素。")
    for entry in entries:
        print(f"{entry['scene']:7s} WB={np.asarray(entry['white_balance']).round(6).tolist()} "
              f"offdiag={np.asarray(entry['off_diagonal_energy']).round(6).tolist()} "
              f"neutral_gain={entry['neutral_gain']:.6f}")
    print("白平衡抽样范围="+json.dumps(sampling["white_balance_range"], ensure_ascii=False))
    print("模拟支持包络="+json.dumps(support, ensure_ascii=False))
    for entry in entries:
        values = np.asarray(entry["white_balance"])
        wb_inside = bool((values >= np.asarray(support["white_balance"][0])).all() &
                         (values <= np.asarray(support["white_balance"][1])).all())
        energy = np.asarray(entry["off_diagonal_energy"])
        energy_inside = bool((energy >= np.asarray(support["off_diagonal_energy"][0])).all() &
                             (energy <= np.asarray(support["off_diagonal_energy"][1])).all())
        neutral_inside = support["neutral_gain"][0] <= entry["neutral_gain"] <= support["neutral_gain"][1]
        print(f"  {entry['scene']:7s} 矩阵位置 WB={'范围内' if wb_inside else '范围外'} "
              f"offdiag={'范围内' if energy_inside else '范围外'} "
              f"neutral={'范围内' if neutral_inside else '范围外'}")
    print("显示增益假设="+json.dumps(sampling["display_gain"], ensure_ascii=False))
    if args.write:
        if CAMERA.exists() and CAMERA.stat().st_nlink != 1:
            raise ValueError("camera.json has hard links; refusing in-place replacement")
        CAMERA.write_text(json.dumps(calibration, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
        print(f"写入 {CAMERA} sha256={digest(CAMERA)}")
    return 0


def diversity_value(raw, flow, reliability, cfa):
    """burst_evidence.diversity's exact good/texture/spread definition.

    Its fixed physical green phase is generalized to each batch's actual CFA.
    Undefined selections are reported, never treated as successful samples.
    """
    burst = burst_tools()
    shape = flow.shape[1:3]
    p = list(cfa).index(1)
    green = np.asarray(raw[0, p//2::2, p%2::2], dtype=np.float64)
    blocks = green.reshape(shape[0], 8, shape[1], 8)
    texture = blocks.transpose(0, 2, 1, 3).reshape(*shape, 64).std(-1)/(np.abs(blocks).mean((1, 3))+1e-4)
    good = np.stack([burst.block_reliability(reliability, f, shape) > .9 for f in range(1, 7)]).all(0)
    if not good.any():
        return None
    textured = good & (texture > np.quantile(texture[good], .75))
    if not textured.any():
        return None
    return float(np.sqrt(((flow[:, textured]-flow[:, textured].mean(0))**2).sum(-1).mean()))


def registration_values(raw, flow, reliability, alpha, beta, cfa):
    burst = burst_tools()
    from measurements.registration_error import benchmark_metrics, benchmark_texture

    shape = flow.shape[1:3]
    p = list(cfa).index(1)
    # The retained helper assumes top-row green. Bayer phase translation does
    # not change its block std; pack the selected phase in that slot explicitly.
    if p != 1:
        green = np.asarray(raw[0, p//2::2, p%2::2]).copy()
        proxy = np.zeros((1, *raw.shape[-2:]), np.float32)
        proxy[0, 0::2, 1::2] = green
    else:
        proxy = raw
    texture = benchmark_texture(proxy, alpha[0][p], beta[0][p], shape)
    trust = np.stack([burst.block_reliability(reliability, f, shape) for f in range(7)])
    one = np.array([(reliability[f] == 1).mean() for f in range(7)])
    row = benchmark_metrics(flow, trust, texture, one)
    row["confidence_zero"] = float((reliability[1:] == 0).mean())
    row["confidence_mean"] = float(reliability[1:].mean())
    return row, texture, trust


def motion_command(args):
    burst = burst_tools()
    scenes = {}
    quantiles = (.1, .25, .5, .7, .75, .9, .95, .99)
    print("运动测量：四景等权；位移为参考到支持，单位为原生像素。残差含真实运动和配准误差，不能当作EPE。")
    print("场景        整体离散度  纹理块离散度  支持帧>6px   纹理残差p50/p70/p90  纹理残差>1px")
    jumps = 0
    for name in burst.SCENES:
        meta, raw, _, flow, reliability = burst.load(args.evidence, name)
        row, texture, trust = registration_values(raw, flow, reliability, meta["noise_alpha"], meta["noise_beta"], meta["cfa"])
        raw_medians = np.median(flow.reshape(7, -1, 2), 1)
        # Flat blocks often lock at zero. A full-array median would turn the
        # night burst's 1.57 px sampling spread into just .08 px global motion.
        # Use reliable textured blocks to estimate the actual camera trajectory.
        medians = np.stack([np.median(flow[f][(trust[f] > .9) & (texture > np.quantile(texture[trust[f] > .9], .75))], 0)
                            for f in range(7)])
        common = (trust[1:] > .9).all(0)
        selected = common & (texture > np.quantile(texture[common], .75))
        # Local trajectories preserve the spatially varying rigid/rotational
        # sampling phases that a whole-image median cancels. Store 4x4 region
        # medians, not per-block evidence or any image intensities.
        trajectories = []
        for y0, y1 in zip(np.linspace(0, selected.shape[0], 5).astype(int)[:-1], np.linspace(0, selected.shape[0], 5).astype(int)[1:]):
            for x0, x1 in zip(np.linspace(0, selected.shape[1], 5).astype(int)[:-1], np.linspace(0, selected.shape[1], 5).astype(int)[1:]):
                local = selected[y0:y1, x0:x1]
                trajectories.append(np.median(flow[:, y0:y1, x0:x1][:, local], 1) if local.any() else medians)
        global_spread = float(np.sqrt(((medians-medians.mean(0))**2).sum(1).mean()))
        spread = diversity_value(raw, flow, reliability, meta["cfa"])
        jump_count = int((np.linalg.norm(medians[1:], axis=-1) > 6).sum())
        jumps += jump_count
        design = burst.polynomial(meta["height"], meta["width"], flow.shape[1:3])
        residuals, all_residuals, frame_rows = [], [], []
        for f in range(1, 7):
            good = trust[f] > .9
            _, residual = burst.robust_fit(design, flow[f].reshape(-1, 2), trust[f].reshape(-1).astype(np.float64))
            sizes = np.linalg.norm(residual.reshape(*good.shape, 2), axis=-1)
            selected = good & (texture > np.quantile(texture[good], .75))
            values = sizes[selected]
            residuals.append(values)
            all_residuals.append(sizes.ravel())
            frame_rows.append(dict(frame=f, median_shift=medians[f].tolist(),
                                   textured_residual_quantiles=np.quantile(values, quantiles).tolist(),
                                   textured_gt1_fraction=float((values > 1).mean())))
        residuals = np.concatenate(residuals)
        q = np.quantile(residuals, quantiles)
        all_residuals = np.concatenate(all_residuals)
        scenes[name] = dict(frame_medians=medians.tolist(), trajectory_prototypes=np.asarray(trajectories).tolist(),
                            unselected_frame_medians=raw_medians.tolist(), global_spread=global_spread,
                            textured_spread=spread, support_jump_count=jump_count,
                            frame_to_frame_jump=np.linalg.norm(np.diff(medians, axis=0), axis=-1).tolist(),
                            textured_residual_quantiles=q.tolist(), textured_gt1_fraction=float((residuals > 1).mean()),
                            all_blocks_residual_quantiles=np.quantile(all_residuals, quantiles).tolist(),
                            all_blocks_gt1_fraction=float((all_residuals > 1).mean()),
                            frames=frame_rows, metadata_sha256=digest(args.evidence/name/"metadata.json"),
                            flow_sha256=digest(args.evidence/name/"flow.f32"))
        print(f"{name:9s} {global_spread:11.5f} {spread:13.5f} {jump_count:4d}/6       "
              f"{q[2]:.5f}/{q[3]:.5f}/{q[5]:.5f}       {100*(residuals > 1).mean():.3f}% (全块{100*(all_residuals > 1).mean():.3f}%)")
    empirical = .6
    jump_weight = (1-empirical)*(jumps/24)/(4/6)
    remainder = (1-empirical-jump_weight)/5
    mixture = dict(empirical=empirical, spread=remainder, tiny=remainder, one_direction=remainder,
                   near_integer=remainder, jump7=jump_weight, rotation=remainder)
    medians = [s["textured_residual_quantiles"][2] for s in scenes.values()]
    calibration = dict(schema="n7-motion-v2", units="native pixels", quantile_probabilities=list(quantiles), scenes=scenes,
                       night_prototype_spatial_scale=5.0,
                       measured_support_jump_fraction=jumps/24, mixture=mixture,
                       nonrigid=dict(probability=.5, strong_probability=.25,
                                     rms_range_native=[min(medians)/math.sqrt(math.log(2)), max(medians)/math.sqrt(math.log(2))],
                                     strong_rms_range_native=[.9, 1.2], knot_spacing_native=32,
                                     moving_region_radius_fraction=.42, moving_region_centre_fraction=[.35, .65],
                                     moving_region_plateau_radius_fraction=.7,
                                     interpretation="平滑模型残差是运动尺度上界代理，包含配准误差；强档用于覆盖约三成块>1px，不声称逐帧真值标定。"),
                       assumptions=dict(empirical_fraction="0.60为保留实拍采样形状且给压力模式留40%的假设；四景原型等权、与日夜独立抽样。",
                                        mixture="显式jump7把4/6支持帧移到7px；其概率补足实测>6px支持帧比例；剩余5类等分。",
                                        prototype_jitter="4×4区域内共同可靠且纹理最高四分位块的七帧中位轨迹，空区域用整体中位；加0.05px Gaussian，抖动为假设。",
                                        night_prototype_spatial_scale="夜景只有一景，保留四景口径但把夜景4×4原型的空间斜率乘5.0，使普通自然子集的256px测量窗口spread以1.57px实拍值为中心；这是覆盖假设，不是第二个夜景真值。",
                                        nonrigid="50%连拍有低频非刚性，其中25%强档（四景之一有明显树叶运动）；两者是覆盖假设。",
                                        rms="弱档由四景纹理残差中位/Rayleigh中位系数；强档0.9--1.2px是覆盖假设。",
                                        support="非刚性场乘有限区域：半径为窗口0.42倍，中心0.35--0.65，0.7半径内不衰减，外侧余弦过渡；用于保留静态背景的假设。",
                                        local_motion_mask="局部位移模>0.05px的支持单元为运动对象监督；阈值是保守标签假设。"),
                       provenance=dict(command="measurements/simulation_checks.py motion --evidence /tmp/n7-evidence --write",
                                       consumer="n7.simulate.N7Simulator", reason="训练采集需要实拍位移离散度、跳变与局部运动尺度。",
                                       iteration_value="配准重拟合后可复算并区分真实非刚性与估计误差。",
                                       measured_by="burst_evidence robust_fit/polynomial/diversity definitions",
                                       real_pixels_are_training_targets=False))
    day_fraction = sum(scenes[name]["support_jump_count"] for name in burst.SCENES[1:])/18
    day_jump = .4*day_fraction/(4/6)
    def recipe_motion(jump):
        remainder = (1-.6-jump)/5
        return dict(empirical=.6, spread=remainder, tiny=remainder, one_direction=remainder,
                    near_integer=remainder, jump7=jump, rotation=remainder)
    calibration["recipes"] = dict(
        default=dict(family_probability=dict(natural=.67, analytic=.25, flat=.05, bright_window=.03),
                     night_probability=.60, deep_dark_probability=.35, deep_dark_green_range=[.0005, .002],
                     ordinary_night_green_range=[.002, .035], hdr_probability=.05, partial_clip_probability=.08,
                     support_occlusion_probability=.06, hard_occlusion_probability=.5, reference_event_probability=.10,
                     fixed_occluder_probability=.5, fixed_half_extent_native=[4, 32], fixed_extent_distribution="log-uniform per axis",
                     nonrigid_probability=.30, strong_nonrigid_probability=.25,
                     mixture_by_regime=dict(night=recipe_motion(.03), day=recipe_motion(day_jump)),
                     prototype_regime="same night/day; day scenes and 4x4 regional trajectories equiprobable",
                     source="用户评审决定的待试训超参数；不是四景事件发生率估计。日景大跳变支持比例取4/18，夜景实测0/6、保留3%跳变压力连拍。"),
        stress=dict(family_probability=dict(natural=.65, analytic=.25, flat=.05, bright_window=.05),
                    night_probability=.60, deep_dark_probability=.85, deep_dark_green_range=[.0005, .006],
                    hdr_probability=.12, partial_clip_probability=.20, support_occlusion_probability=.18,
                    hard_occlusion_probability=.5, reference_event_probability=.25, fixed_occluder_probability=0.,
                    nonrigid_probability=.50, strong_nonrigid_probability=.25, mixture=mixture,
                    source="原N7/Route B/B2/B3/B4高比例配方；新光学、软监督和按样本寻址仍适用。"))
    calibration["assumptions"].update(
        constrained_motion="仅rotation模式有旋转。随机非刚性事件若抽到tiny/one_direction/near_integer，换为empirical轨迹并改标签，保留事件概率和实际运动标签的语义。显式强制的三种约束模式禁用非刚性。",
        optical_sampling="工程选择：2x源用16 tap Lanczos-8插至4x，再用cardinal cubic；传感器2x场上用16 tap Gaussian×continuous-square-aperture FIR。MTF相位门槛见测试。",
        offset_identifiability="沿真实残余方向移动一个位移头范围，干净光学辐射差的均方/实际噪声方差>4（两倍噪声标准差），且最优限幅使放置误差下降；为可辨识性假设。",
        ordinary_natural="无高光、深暗、遮挡、参考前景、非刚性、跳变、旋转，以及tiny/单向/近整数专项的natural样本。")
    print("stress初始运动混合="+json.dumps(mixture, ensure_ascii=False, sort_keys=True))
    print("default昼夜初始运动混合="+json.dumps(calibration["recipes"]["default"]["mixture_by_regime"], ensure_ascii=False, sort_keys=True))
    print("非刚性配置="+json.dumps(calibration["nonrigid"], ensure_ascii=False))
    if args.write:
        if MOTION.exists() and MOTION.stat().st_nlink != 1:
            raise ValueError("motion.json has hard links; refusing in-place replacement")
        MOTION.write_text(json.dumps(calibration, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
        print(f"写入 {MOTION} sha256={digest(MOTION)}")
    return 0


def source_tensor(config, batch=1, device="cpu"):
    return torch.full((batch, 3, config.source_side, config.source_side), .2, device=device)


def standardized_bias(mean, standard_error):
    """At zero SE, return zero for zero bias and signed infinity otherwise."""
    mean, standard_error = np.asarray(mean, dtype=float), np.asarray(standard_error, dtype=float)
    result = np.zeros_like(mean)
    np.divide(mean, standard_error, out=result, where=standard_error != 0)
    return np.where((standard_error == 0.) & (mean != 0.), np.copysign(np.inf, mean), result)


def bias_command(args):
    from n7.pipeline import N7Pipeline

    if args.bursts < 2:
        raise ValueError("bias SE requires at least two independent bursts per level")
    model = N7Pipeline(frame_check=False).to(args.device).eval()
    failures, report = 0, []
    print(f"物理初值无偏：{args.bursts}个独立连拍/亮度，N7Pipeline(S,frame_check=False)，默认相关噪声、PRNU、ADC；|z|<=3.5。")
    print("统计误差以独立连拍均值估计，包含空间相关、行列和共享PRNU；不把2×格点当作独立样本。")
    print("亮度     色  均值             偏差             SE              z        偏差/实际alpha    |偏差|/信号   结果")
    for level in (.0005, .002, .006, .02):
        config = SimulatorConfig(native_size=args.size, context=0, scene_family="flat", flat_level=level,
                                 night_probability=1., registration_provider="ideal", nonrigid_probability=0.)
        simulator = N7Simulator(config)
        errors, coefficients = [], []
        for start in range(0, args.bursts, args.batch):
            batch = min(args.batch, args.bursts-start)
            sample = simulator.sample(source_tensor(config, batch, args.device), source_linear=True, seed=[args.seed+1009*i for i in range(start, start+batch)])
            physical = model(sample)["physical"]
            errors.extend((physical-sample["target"]).mean((-1, -2)).cpu().tolist())
            coefficients.extend(sample["sigma_alpha"].cpu().tolist())
        errors, coefficients = np.asarray(errors), np.asarray(coefficients)
        mean, se = errors.mean(0), errors.std(0, ddof=1)/math.sqrt(len(errors))
        z = standardized_bias(mean, se)
        for c, name in enumerate("RGB"):
            passed = abs(z[c]) <= 3.5
            failures += not passed
            alpha = float(coefficients[:, c].mean())
            row = dict(level=level, colour=name, bias=float(mean[c]), se=float(se[c]),
                       z=float(z[c]) if math.isfinite(z[c]) else str(float(z[c])),
                       bias_over_alpha=float(mean[c]/alpha) if alpha else None,
                       abs_bias_over_signal=abs(float(mean[c]))/level, passed=bool(passed))
            report.append(row)
            ratio = f"{row['bias_over_alpha']:+10.5f}" if alpha else "n/a"
            print(f"{level:.4f}   {name}   {level+mean[c]:+.9f}   {mean[c]:+.9f}   {se[c]:.9f}   {z[c]:+7.3f}"
                  f"   {ratio}   {row['abs_bias_over_signal']:.6f}     {'通过' if passed else '不过'}")
    print(f"物理初值无偏：{12-failures}/12 {'通过' if not failures else '不过'}")
    if args.report:
        temporary_json(args.report, report)
    return int(failures != 0)


def frozen_display(protocol):
    identity = protocol["renderer"]["display_python"]
    path = frozen_file("shadow_quality.py")
    if digest(path) != identity["sha256"]:
        raise ValueError("frozen highlight/display implementation does not match the protocol")
    spec = importlib.util.spec_from_file_location("n7_frozen_display", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def developed_highlight(camera, matrix, white, display):
    """Common colour/highlight/tone stages with unity synthetic Stage3 gain.

    Measure full smoothstep activation on the pre-resize 2x lattice. The
    green threshold is independent of the RGB correction deficit and tone map.
    """
    camera = camera.permute(1, 2, 0).cpu().numpy()
    green = camera[..., 1]
    linear = camera @ matrix.cpu().numpy().T
    visible = display.display(display.highlight(linear, green, white))
    return green >= .98*white, visible


def highlight_regions(sample):
    """Nearest green ADC kind at correspondence with Chebyshev adjacency <=4 px."""
    kinds = sample["kinds"]
    _, frames, height, width = kinds.shape
    oy, ox = sample["source_origin"]
    device = kinds.device
    yy, xx = torch.meshgrid(torch.arange(2*height, device=device).float()/2-.25+oy,
                            torch.arange(2*width, device=device).float()/2-.25+ox, indexing="ij")
    shift = motion_at(sample["motion"], xx, yy)
    x, y = xx+shift[..., 0]-ox, yy+shift[..., 1]-oy
    parity = (sample["cfa"][:, 0] != 1)[:, None, None, None].float()
    along = ((x+y-parity)/2+.5).floor()
    across = ((x-y-parity)/2+.5).floor()
    ix, iy = (along+across+parity).long(), (along-across).long()
    inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
    index = (iy.clamp(0, height-1)*width+ix.clamp(0, width-1)).flatten(2)
    aligned = kinds.flatten(2).gather(2, index).reshape_as(ix)
    valid = (inside & (aligned < 3)).all(1)
    count = (aligned == 1).sum(1)
    window = sample["highlight_mask"][:, 0] & sample["target_valid"][:, 1]
    dark = ~window & sample["target_valid"][:, 1] & (sample["target"][:, 1] <= .1*sample["white"][:, 1, None, None])
    adjacent = torch.nn.functional.max_pool2d(dark[:, None].float(), 17, stride=1, padding=8)[:, 0].bool()
    return dict(window=window, partial=window & valid & (count > 0) & (count < frames),
                all=window & valid & (count == frames), dark_adjacent=adjacent)


def highlight_fixture_mask(regions, mode):
    """Require 16 2x sites and one percent of the window for stable ratios."""
    mask = regions[mode]
    if mode == "all":
        mask = mask & regions["dark_adjacent"]
    minimum = (regions["window"].sum((-2, -1))*.01).ceil().clamp_min(16)
    meets_floor = mask.sum((-2, -1)) >= minimum
    return mask & meets_floor[:, None, None]


@torch.inference_mode()
def highlights(*, device, size=128, bursts=64, batch=4, seed=71053, protocol=None) -> dict:
    """Compare complete highlight activation. Distinct burst ROIs require serial evaluation."""
    from n7.pipeline import N7Pipeline

    if min(bursts, batch) < 1:
        raise ValueError("highlight counts must be positive")
    path = frozen_file("benchmark/protocol.json")
    if protocol is not None and Path(protocol).resolve() != path.resolve():
        raise ValueError("--protocol must refer to the frozen benchmark protocol")
    display = frozen_display(json.loads(path.read_text()))
    model = N7Pipeline(frame_check=False).to(device).eval()
    report = []
    for mode in ("partial", "all"):
        config = SimulatorConfig(native_size=size, context=0, scene_family="bright_window",
                                 highlight_mode=mode, partial_window_level=1., night_probability=1.,
                                 registration_provider="ideal", nonrigid_probability=0.)
        simulator = N7Simulator(config)
        sums = dict(sites=0, burst_on=0, reference_on=0, burst_visible=0., reference_visible=0.,
                    mixed_sites=0, all_sites=0, dark_adjacent_all_sites=0, window_sites=0, qualifying_bursts=0)
        for index in range(bursts):
            sample_id = seed + 1009*index
            simulator.config = replace(config, source_origin=roi_origin(sample_id, config))
            sample = simulator.sample(source_tensor(config, 1, device), seed=[sample_id], source_linear=True)
            observed = {key: sample[key] for key in KEYS}
            single = {key: (value if key == "cfa" else value[:, :1]) for key, value in observed.items()}
            geometry = {key: sample[key] for key in ("source_origin", "full_size")}
            physical = model(dict(observed, **geometry))["physical"][0]
            reference = model(dict(single, **geometry))["physical"][0]
            regions = highlight_regions(sample)
            mask = highlight_fixture_mask(regions, mode)[0].cpu().numpy()
            sums["mixed_sites"] += int(regions["partial"].sum())
            sums["all_sites"] += int(regions["all"].sum())
            sums["dark_adjacent_all_sites"] += int((regions["all"] & regions["dark_adjacent"]).sum())
            sums["window_sites"] += int(regions["window"].sum())
            area = int(mask.sum())
            if not area:
                continue
            sums["qualifying_bursts"] += 1
            sums["sites"] += area
            for name, image in (("burst", physical), ("reference", reference)):
                on, visible = developed_highlight(image, sample["camera_to_linear"][0],
                                                  float(sample["white"][0, 1]), display)
                sums[name+"_on"] += int(on[mask].sum())
                sums[name+"_visible"] += float(visible[mask].mean(1).sum())
        row = dict(mode=mode, bursts=bursts, **{key: value for key, value in sums.items()
                                                if key.endswith("sites") or key == "qualifying_bursts"})
        row["effective_area_sites"] = sums["sites"]
        row["effective_area_fraction"] = (row["effective_area_sites"] / sums["window_sites"]
                                           if sums["window_sites"] else 0.)
        for key in ("burst_on", "reference_on", "burst_visible", "reference_visible"):
            row[key] = sums[key]/sums["sites"] if sums["sites"] else None
        row["area_valid"] = sums["qualifying_bursts"] == bursts
        row["burst_activation_floor"] = .01
        row["burst_activation_floor_status"] = "provisional"
        row["fixture_valid"] = (row["area_valid"] and row["burst_on"] is not None
                                and row["burst_on"] >= row["burst_activation_floor"])
        row["passed"] = row["fixture_valid"] and row["burst_on"] >= row["reference_on"]
        report.append(row)
    return dict(rows=report, passed=all(row["passed"] for row in report), protocol_sha256=digest(path),
                stage3_gain=1., lattice="pre-resize 2x", full_activation_green_ratio=.98,
                area_unit="2x sites", minimum_area_sites=16, minimum_window_fraction=.01,
                minimum_area_reason="16 2x sites avoids a single-site activation gate; 1% prevents tiny windows",
                dark_adjacency_distance="Chebyshev", dark_adjacency_native_px=4,
                sensor_size=SENSOR_SIZE, roi_alignment=32)


def highlights_command(args):
    report = highlights(device=args.device, size=args.size, bursts=args.bursts, batch=args.batch,
                        seed=args.seed, protocol=getattr(args, "protocol", None))
    print("共同显影高光处理全生效比例。合成场景使用单位 Stage3，在缩放前的 2× 格点统计。")
    print("全饱和夹具要求与暗框的切比雪夫距离 ≤4 原生像素。七帧全生效比例下限暂定 1%。")
    for row in report["rows"]:
        print(json.dumps(row, ensure_ascii=False, sort_keys=True))
    if args.report:
        temporary_json(args.report, report)
    return int(not report["passed"])


def label_statistics(confidence, valid, population):
    values = torch.cat([score[mask].cpu() for score, mask in zip(confidence, valid)]).numpy()
    return dict(mean=float(values.mean(dtype=np.float64)) if values.size else None,
                p05=float(np.quantile(values, .05)) if values.size else None,
                valid_fraction=values.size/population if population else 0.)


def label_gate(stats):
    return (stats["valid_fraction"] >= .95 and stats["mean"] is not None
            and stats["p05"] is not None and stats["mean"] >= .98 and stats["p05"] >= .90)


def deformation_label_probes(simulator, capture, source, ids):
    """Four paired confidence-only runs on the same deformed burst and ADC kinds."""
    config = replace(simulator.config, source_origin=tuple(capture["source_origin"]),
                     full_size=tuple(capture["full_size"]))
    acquisition = copy(simulator)
    acquisition.config = config
    parameters = acquisition.parameters(len(ids), seed=ids, device=source.device)
    clean = make_scenes(source, True, config, parameters)["background"]
    optics = render_bayer(clean, capture["motion"], capture["cfa"], native_size=config.observed_size,
                          context=config.render_margin, source_origin=config.source_origin,
                          psf_sigma=capture["metadata"]["psf_sigma"], colour_shift=capture["metadata"]["colour_shift"],
                          smear=capture["metadata"]["smear"], stripe_rows=config.stripe_rows,
                          render_phase=capture["metadata"]["render_phase"],
                          return_frame_optical=True)["frame_optical"]
    variants = {}
    for name, pointwise, frame_optical in (("nodes_static_optics", False, None),
                                           ("pointwise_static_optics", True, None),
                                           ("nodes_frame_optics", False, optics),
                                           ("pointwise_frame_optics", True, optics)):
        result = radiometric_targets(capture, capture["flow_true"], capture["flow_true_cells"].movedim(-1, 2),
                                     offset_correction=False, pointwise_flow=pointwise, frame_optical=frame_optical)
        variants[name] = {field: result[field] for field in ("confidence_target", "confidence_valid")}
    return variants


@torch.inference_mode()
def labels(*, device, size=64, bursts=16, batch=2, seed=71053) -> dict:
    """Gate pure translation and diagnose deformation on strong texture."""
    if min(bursts, batch) < 1:
        raise ValueError("label counts must be positive")
    rows, deformation = [], []
    for night in (False, True):
        config = SimulatorConfig(native_size=size, context=8, source_origin=(736, 992),
                                 scene_family="natural", registration_provider="ideal", motion_mode="spread",
                                 night_probability=float(night), hdr_probability=0., deep_dark_probability=0.,
                                 occlusion_probability=0., reference_event_probability=0., nonrigid_probability=0.)
        axis = torch.arange(config.source_side, device=device, dtype=torch.float32)/2-.25-config.render_margin
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        texture = .45+.20*torch.sin(1.97*x+1.4*y)+.15*torch.cos(2.91*x-.86*y)+.07*torch.sin(4.18*y)
        simulator = N7Simulator(config)
        population, validity, durations, sites = [], [], [], 0
        core = (..., slice(4, -4), slice(4, -4))
        for start in range(0, bursts, batch):
            length = min(batch, bursts-start)
            source = texture[None, None].expand(length, 3, -1, -1).contiguous()
            synchronize(torch.device(device))
            begin = time.perf_counter()
            sample = simulator.sample(source, seed=[seed+1009*i for i in range(start, start+length)], source_linear=True)
            synchronize(torch.device(device))
            durations.append(time.perf_counter()-begin)
            valid = sample["confidence_valid"][:, 1:][core]
            confidence = sample["confidence_target"][:, 1:][core]
            sites += valid.numel()
            population.append(confidence.cpu())
            validity.append(valid.cpu())
        stats = label_statistics(population, validity, sites)
        regime = "night" if night else "day"
        rows.append(dict(regime=regime, **stats, bursts=bursts, median_batch_seconds=float(np.median(durations)),
                         passed=label_gate(stats)))

        simulator.config = replace(config, nonrigid_probability=1.)
        simulator.motion_calibration["nonrigid"]["strong_probability"] = 1.
        populations, masks, common, moving_masks = {}, {}, [], []
        for start in range(0, bursts, batch):
            length = min(batch, bursts-start)
            source = texture[None, None].expand(length, 3, -1, -1).contiguous()
            ids = [seed+1009*i for i in range(start, start+length)]
            check_roi(simulator, seed, start//batch)
            capture = simulator.capture(source, seed=ids, source_linear=True)
            variants = deformation_label_probes(simulator, capture, source, ids)
            variants["production"] = simulator.assemble(capture)
            for name, result in variants.items():
                populations.setdefault(name, []).append(result["confidence_target"][:, 1:][core].cpu().contiguous())
                masks.setdefault(name, []).append(result["confidence_valid"][:, 1:][core].cpu().contiguous())
            intersection = torch.stack([masks[name][-1] for name in variants if name != "production"]).all(0)
            common.append(intersection)
            moving = variants["production"]["local_motion_mask"][:, 1:, None][core].cpu()
            moving_masks.append(moving.expand_as(intersection))
            del capture, variants
        moving_sites = sum(int(mask.sum()) for mask in moving_masks)
        for name, scores in populations.items():
            valid = masks[name] if name == "production" else common
            moving_valid = [mask & moving for mask, moving in zip(valid, moving_masks)]
            deformation.append(dict(regime=regime, variant=name, bursts=bursts, **label_statistics(scores, valid, sites),
                                    moving_sites=moving_sites,
                                    moving=label_statistics(scores, moving_valid, moving_sites)))
    return dict(rows=rows, deformation=deformation, passed=all(row["passed"] for row in rows),
                minimum_valid_fraction=.95, size=size, seed=seed, batch=batch, provider="ideal",
                deformation_population="paired confidence-only ablations on common valid sites; production uses its own mask",
                registration_calibration_used=False, **simulator.registration_identity())


def labels_command(args):
    report = labels(device=args.device, size=args.size, bursts=args.bursts, batch=args.batch, seed=args.seed)
    print(f"配准标定 {report['registration_model']} sha256={report['registration_calibration_sha256']}，"
          "本检查使用理想配准。")
    for row in report["rows"] + report["deformation"]:
        print(json.dumps(row, ensure_ascii=False, sort_keys=True))
    if args.report:
        temporary_json(args.report, report)
    return int(not report["passed"])


def counts_command(args):
    failures = 0
    for recipe in ("default", "stress"):
        simulator = N7Simulator(SimulatorConfig(recipe=recipe))
        p = simulator.parameters(args.count, seed=args.seed)
        labels = p["labels"]
        print(f"{recipe} 实际事件计数：N={args.count} seed={args.seed}；调用与capture相同的parameters；计数不是配置概率。")
        for key, value in labels.items():
            names = FAMILIES if key == "family" else MOTIONS if key == "motion" else None
            entries = [(name, value == i) for i, name in enumerate(names)] if names else [("", value)]
            for name, selection in entries:
                count = int(selection.sum())
                print(f"{key+('/'+name if name else ''):29s} {count:6d} {100*count/args.count:8.3f}%")
        print(f"day                           {int((~labels['night']).sum()):6d} {100*float((~labels['night']).float().mean()):8.3f}%")
        print(f"支持帧遮挡事件 {int(p['occluded'][:, 1:].sum())}/{6*args.count}；其中固定原生尺寸={int((p['occluded'][:, 1:] & p['occlusion_fixed_size'][:, 1:]).sum())}。")
        for night, name in ((True, "night"), (False, "day")):
            selected = labels["night"] == night
            jumping = p["translation"][selected, 1:].norm(dim=-1) > 6
            print(f"{name} 大跳变支持帧={int(jumping.sum())}/{jumping.numel()} ({100*float(jumping.float().mean()):.3f}%)；"
                  f"大跳变连拍={100*float(jumping.any(1).float().mean()):.3f}%")
            print(name+" × motion: "+", ".join(f"{mode}={int((selected & (labels['motion'] == i)).sum())}" for i, mode in enumerate(MOTIONS[:-1])))
        passed = float(labels["independent_chroma"].float().mean()) >= .05
        failures += not passed
        print("独立色度>=总量5%："+("通过" if passed else "不过"))
    return int(failures != 0)


def flat_noise_measurement(args, regime, calibration):
    from measurements import noise_statistics as noise_stats

    sources = [calibration["scenes"][s] for s in calibration["profiles"][regime]["scenes"]]
    entries, weights = [], []
    for source in sources:
        for item in source["signal_histogram"]:
            entries.append(item["mean"])
            weights.append(item["weight"]/len(sources))
    index = np.searchsorted(np.cumsum(weights), (np.arange(args.bursts)+.5)/args.bursts)
    moments, cross, positions = [], [], []
    for start in range(0, args.bursts, args.batch):
        levels = np.asarray([entries[i] for i in index[start:start+args.batch]])
        rgb = np.stack((levels[:, 0], levels[:, 1:3].mean(1), levels[:, 3]), 1)
        config = SimulatorConfig(native_size=64, context=0, scene_family="flat", flat_level=tuple(map(tuple, rgb)),
                                 night_probability=float(regime == "night"), nonrigid_probability=0.,
                                 motion_mode="zero", registration_provider="ideal")
        sample = N7Simulator(config).capture(source_tensor(config, len(rgb), args.device), source_linear=True,
                                             seed=[args.seed+1009*i+(1000003 if regime == "day" else 0) for i in range(start, start+len(rgb))])
        arrays = {k: sample[k].cpu().numpy() for k in ("raw", "kinds", "noise_alpha", "noise_beta", "cfa")}
        for b in range(len(rgb)):
            for frame in (1, 3, 5):
                m, g, _ = noise_stats.measure_pair(arrays["raw"][b, 0], arrays["raw"][b, frame],
                                                  arrays["noise_alpha"][b, [0, frame]], arrays["noise_beta"][b, [0, frame]],
                                                  arrays["cfa"][b], arrays["kinds"][b, [0, frame]])
                moments.append(m)
                cross.append(g)
                positions.append((frame, start+b, 0))
    result = noise_stats.summarize(moments, cross)
    result["bootstrap_95"], _ = noise_stats.bootstrap(np.asarray(moments), np.asarray(cross), np.asarray(positions))
    return result


def noise_signature():
    names = ("n7/simulate.py", "n7/scenes.py", "n7/noise.py", "n7/calibration/noise.json",
             "n7/calibration/motion.json", "n7/calibration/camera.json",
             "measurements/noise_statistics.py", "measurements/simulation_checks.py")
    result = {name: digest(ROOT/name) for name in names}
    optics = "n7/calibration/optics.json"
    result[optics] = digest(ROOT/optics) if (ROOT/optics).exists() else None
    return result


def noise_comparison(args, calibration, measured_report=None):
    from measurements import noise_statistics as noise_stats

    failures, total, report = 0, 0, {}
    print(f"噪声分档：每档{args.bursts}个模拟器平场×7帧×64²；measure_pair使用1/3/5减参考0。")
    print("静止平场亮度匹配实拍选窗RGB联合直方图；不混入运动造成的源边距无效样本；分母仅用noise_declared。")
    print("验收使用noise_statistics的独立95%bootstrap误差合成。")
    for regime in ("night", "day"):
        sources = [calibration["scenes"][s] for s in calibration["profiles"][regime]["scenes"]]
        measured = flat_noise_measurement(args, regime, calibration) if measured_report is None else measured_report[regime]
        report[regime] = measured
        print(f"{regime}: 色 指标                 实拍中心  模拟       档内验收区间           结果")
        for colour in noise_stats.COLORS:
            for metric in noise_stats.METRICS:
                (lo, hi), centre = noise_stats.acceptance_interval(sources, colour, metric, measured)
                value = measured["colors"][colour][metric]
                passed = lo <= value <= hi
                failures += not passed
                total += 1
                print(f"{colour:3s} {metric:19s} {centre:+.6f} {value:+.6f} [{lo:+.6f},{hi:+.6f}] {'通过' if passed else '不过'}")
        (lo, hi), centre = noise_stats.acceptance_interval(sources, None, "green_cross", measured)
        value = measured["green_cross"]
        passed = lo <= value <= hi
        failures += not passed
        total += 1
        print(f"G1G2 green_cross         {centre:+.6f} {value:+.6f} [{lo:+.6f},{hi:+.6f}] {'通过' if passed else '不过'}")
    print(f"噪声核心二阶分布：{total-failures}/{total} {'通过' if not failures else '不过'}")
    return failures, report


def noise_command(args):
    calibration = json.loads(NOISE.read_text())
    if args.remeasure_noise:
        from measurements import noise_statistics as noise_stats

        for scene in SCENES:
            calibration["scenes"][scene] = noise_stats.measure_scene(args.evidence, scene)
    failures, report = noise_comparison(args, calibration)
    if args.report:
        report["_provenance"] = dict(signature=noise_signature(), seed=args.seed, bursts=args.bursts, device=args.device,
                                     remeasured_real=bool(args.remeasure_noise))
        temporary_json(args.report, report)
    return int(failures != 0)


def coverage_values(raw, kinds, flow, cfa, origin, size, *, source_origin=None):
    if source_origin is None:
        weight = unfold(raw, kinds, flow, cfa, origin=origin, size=(size, size))["W"]
    else:
        absolute = tuple(start+shift for start, shift in zip(source_origin, origin))
        weight = unfold_crop(raw[None], kinds[None], flow[None], torch.as_tensor(cfa, device=raw.device)[None],
                             origin=absolute, size=(size, size), source_origin=source_origin, compute_c=False)["W"][0]
    above = (weight > REAL_RULES["w_above"]).float().mean((-2, -1))
    empty = (weight < REAL_RULES["w_empty"]).float().mean((-2, -1))
    return dict(g_above=float(above[1]), rb_above=float((above[0]+above[2])/2),
                g_empty=float(empty[1]), rb_empty=float((empty[0]+empty[2])/2))


def green_pixels(raw, cfa, margin=0):
    if margin:
        raw = raw[..., margin:-margin, margin:-margin]
    phases = [p for p, colour in enumerate(cfa) if colour == 1]
    return np.concatenate([np.asarray(raw[0, p//2::2, p%2::2]).ravel() for p in phases])


def brightness_values(raw, kinds, cfa, margin=0):
    if margin:
        raw = raw[..., margin:-margin, margin:-margin]
        kinds = kinds[..., margin:-margin, margin:-margin]
    green = green_pixels(raw, cfa)
    return {**{f"g_q{int(q*100):02d}": float(v) for q, v in zip(QUANTILES, np.quantile(green, QUANTILES))},
            "high_censored": float((kinds == 1).mean()), "low_censored": float((kinds == 2).mean()),
            "invalid": float((kinds >= 3).mean())}


def mean_rows(rows, keys):
    return {k: float(np.mean(values)) if (values := [row[k] for row in rows if row.get(k) is not None]) else None for k in keys}


def standard_error(rows, key):
    values = np.asarray([row[key] for row in rows if row.get(key) is not None and math.isfinite(row[key])],
                        dtype=np.float64)
    return float(values.std(ddof=1)/math.sqrt(len(values))) if len(values) > 1 else None


def distribution_interval(values, regime):
    """Four-capture uncertainty allowances requested for the ordinary subset."""
    low, high = min(values), max(values)
    factor = REAL_RULES[f"{regime}_factor"]
    return (low/factor if low >= 0 else low*factor, high*factor if high >= 0 else high/factor)


def within_interval(value, low, high):
    return (value is not None and math.isfinite(value)
            and (low <= value or math.isclose(low, value, rel_tol=1e-12))
            and (value <= high or math.isclose(value, high, rel_tol=1e-12)))


def real_intervals(scenes):
    return {regime: {key: list(distribution_interval([scenes[name][key] for name in names], regime))
                     for key in GATE_KEYS} for regime, names in REGIMES.items()}


def real_noise_summary(calibration):
    fields = ("colors", "green_cross", "bootstrap_95", "signal_histogram")
    profiles, scenes = calibration["profiles"], calibration["scenes"]
    intervals = {}
    for regime, names in REGIMES.items():
        if tuple(profiles[regime]["scenes"]) != names:
            raise ValueError(f"{regime}: noise scene list differs from the distribution protocol")
        values = [scenes[name] for name in names]
        intervals[regime] = {}
        for colour, metrics in values[0]["colors"].items():
            intervals[regime][colour] = {}
            for metric in sorted(metrics.keys() & values[0]["bootstrap_95"][colour].keys()):
                points = [row["colors"][colour][metric] for row in values]
                bounds = [row["bootstrap_95"][colour][metric] for row in values]
                intervals[regime][colour][metric] = real_noise_interval(points, bounds)
        intervals[regime]["green_cross"] = real_noise_interval(
            [row["green_cross"] for row in values], [row["bootstrap_95"]["green_cross"] for row in values])
    return dict(scenes={name: {key: scenes[name][key] for key in fields} for name in SCENES},
                profiles={name: {"scenes": profiles[name]["scenes"]} for name in REGIMES},
                real_intervals=intervals)


def real_noise_interval(points, bounds):
    """The real-only part of noise_statistics.acceptance_interval."""
    low, high = min(points), max(points)
    below = max(0., low-min(pair[0] for pair in bounds))
    above = max(0., max(pair[1] for pair in bounds)-high)
    if len(points) == 1:
        below = above = max(below, above)
    return [low-below, high+above]


def build_real_summary(evidence, size, *, remeasure_noise=False):
    """Read the four native bundles and export only statistics and identities."""
    burst = burst_tools()
    scenes, windows, identities = {}, {}, {}
    calibration = json.loads(NOISE.read_text())
    if remeasure_noise:
        from measurements import noise_statistics as noise_stats

    for name in SCENES:
        folder = evidence/name
        meta, raw, kinds, flow, reliability = burst.load(evidence, name)
        identities[name] = dict(metadata_sha256=digest(folder/"metadata.json"),
                                flow_sha256=digest(folder/"flow.f32"))
        if remeasure_noise:
            calibration["scenes"][name] = noise_stats.measure_scene(evidence, name)
        recorded = calibration["scenes"][name]["evidence"]
        if (recorded["metadata_sha256"] != identities[name]["metadata_sha256"]
                or recorded["arrays"]["flow"]["sha256"] != identities[name]["flow_sha256"]):
            raise ValueError(f"{name}: the real noise statistics belong to different evidence")
        row, _, _ = registration_values(raw, flow, reliability, meta["noise_alpha"], meta["noise_beta"], meta["cfa"])
        row.update(spread=diversity_value(raw, flow, reliability, meta["cfa"]),
                   **brightness_values(raw, kinds, meta["cfa"]))
        zero = torch.zeros(1, dtype=torch.float32).expand(*raw.shape)
        observed_kinds = torch.from_numpy(np.memmap(kinds.filename, dtype=kinds.dtype, shape=kinds.shape, mode="c"))
        field = torch.tensor(flow, dtype=torch.float32)
        windows[name] = {}
        for label, (x, y) in burst.WINDOWS[name].items():
            if y < 0 or x < 0 or y+size > raw.shape[-2] or x+size > raw.shape[-1]:
                raise ValueError(f"{name}/{label}: coverage window lies outside the evidence")
            windows[name][label] = coverage_values(zero, observed_kinds, field, tuple(meta["cfa"]), (y, x), size)
        row.update(mean_rows(windows[name].values(), ("g_above", "rb_above", "g_empty", "rb_empty")))
        scenes[name] = row
        print("实拍 "+name+": "+json.dumps({key: value for key, value in row.items() if key != "frames"},
                                            ensure_ascii=False, sort_keys=True), flush=True)
    return dict(schema=REAL_SCHEMA, size=size, rules=REAL_RULES.copy(), evidence=identities,
                scenes=scenes, coverage_windows=windows, intervals=real_intervals(scenes),
                noise=dict(real_noise_summary(calibration), calibration_sha256=digest(NOISE),
                           remeasured=remeasure_noise))


def read_real_summary(path) -> dict:
    """Read a self-contained real summary and check its version and intervals."""
    summary = json.loads(Path(path).read_text())
    try:
        if (summary["schema"] != REAL_SCHEMA or summary["rules"] != REAL_RULES
                or set(summary["scenes"]) != set(SCENES) or set(summary["evidence"]) != set(SCENES)
                or summary["size"] < 16 or summary["size"] % 16
                or summary["intervals"] != real_intervals(summary["scenes"])):
            raise ValueError("schema, size, rules or intervals differ")
        for row in summary["scenes"].values():
            if not all(math.isfinite(row[key]) for key in GATE_KEYS):
                raise ValueError("non-finite real metric")
        for name in SCENES:
            if not all(len(bytes.fromhex(summary["evidence"][name][key])) == 32
                       for key in ("metadata_sha256", "flow_sha256")):
                raise ValueError("invalid evidence digest")
        if summary["noise"]["real_intervals"] != real_noise_summary(summary["noise"])["real_intervals"]:
            raise ValueError("noise intervals differ")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"无效实拍摘要 {path}: {error}") from error
    return summary


def real_summary_command(args):
    summary = build_real_summary(args.evidence, args.size or 256, remeasure_noise=args.remeasure_noise)
    temporary_json(args.write, summary)
    print(f"写入 {args.write} bytes={args.write.stat().st_size} sha256={digest(args.write)}")
    return 0


def comparison_row(regime, key, value, se, interval, count):
    """Estimate the additional bursts needed for 2 SE to clear the nearest limit."""
    low, high = interval
    passed = within_interval(value, low, high)
    distance = min(abs(value-low), abs(value-high)) if value is not None and math.isfinite(value) else None
    edge = not passed and se is not None and distance is not None and distance <= 2*se
    if distance is None or se is None:
        extra = None
    elif se == 0:
        extra = 0
    elif distance == 0:
        extra = None
    else:
        estimate = count*(2*se/distance)*(2*se/distance)
        extra = max(0, math.floor(estimate)+1-count) if math.isfinite(estimate) else None
    return dict(regime=regime, name=key, simulated=value, standard_error=se, interval=interval,
                status="pass" if passed else "edge" if edge else "fail", passed=passed,
                samples=count, additional_samples=extra,
                depends_on="registration_model" if key in REGISTRATION_KEYS else None)


def pooled_quantiles(pixels):
    """Pooled quantiles with a burst-level delete-group jackknife SE."""
    if not pixels:
        return {}, {}
    names = [f"g_q{int(probability*100):02d}" for probability in QUANTILES]
    points = dict(zip(names, np.quantile(np.concatenate(pixels), QUANTILES).tolist()))
    groups = min(8, len(pixels))
    if groups < 2:
        return points, {}
    chunks = [np.concatenate(pixels[index::groups]) for index in range(groups)]
    removed = np.asarray([np.quantile(np.concatenate(chunks[:index]+chunks[index+1:]), QUANTILES)
                          for index in range(groups)])
    errors = np.sqrt((groups-1)*removed.var(axis=0))
    return points, dict(zip(names, errors.tolist()))


def bounded_head_oracle(offset, limit):
    """Exercise the actual displacement output map at the closest finite logits."""
    from types import SimpleNamespace
    from reference.network import FRAME_OUTPUT, FrameCheck
    ratio = (offset/limit).clamp(-1+torch.finfo(torch.float32).eps, 1-torch.finfo(torch.float32).eps)
    logits = torch.atanh(ratio).flatten(0, 1)
    value = torch.cat((logits.new_zeros(len(logits), FRAME_OUTPUT-2, *logits.shape[-2:]), logits), 1)
    probe = SimpleNamespace(features=lambda x: x, head=lambda x: value)
    _, result = FrameCheck.forward(probe, logits.new_zeros(1))
    return result.reshape_as(offset)


def check_roi(simulator, seed, batch_index):
    origin = roi_origin(seed+batch_index, simulator.config)
    simulator.config = replace(simulator.config, source_origin=origin)
    return origin


def indexed_batches(indices, batch):
    return ((batch_index, list(group)) for batch_index, group in groupby(indices, key=lambda index: index//batch))


def distribution_indices(simulator, count, ordinary_min, seed, *, batch=8):
    """Keep the whole mixture, then rejection-sample the same default recipe.

    Supplemental ordinary natural cases stabilize a rare conditional subset;
    they never enter mixture averages or the requested first-128 offset audit.
    The requested minimum per regime is a measurement-budget choice, not a training rate.
    """
    if ordinary_min == 0:
        return list(range(count))
    indices, counts = [], [0, 0]
    for start in range(0, count+max(100000, 1024*ordinary_min), batch):
        check_roi(simulator, seed, start//batch)
        candidates = range(start, start+batch)
        labels = simulator.parameters(batch, seed=[seed+1009*index for index in candidates])["labels"]
        for index, ordinary, night in zip(candidates, labels["ordinary_natural"].tolist(), labels["night"].tolist()):
            if index < count or (ordinary and counts[int(night)] < ordinary_min):
                indices.append(index)
                counts[int(night)] += int(ordinary)
        if start+batch >= count and min(counts) >= ordinary_min:
            return indices
    raise ValueError("the configured mixture has too few ordinary natural cases")


class PngSources:
    """Sample addressed PNG crops without changing the native texture scale."""

    def __init__(self, directory, side, seed, *, resize=False):
        self.paths = sorted(path for path in Path(directory).glob("*.png") if path.is_file())
        if not self.paths:
            raise ValueError(f"没有 PNG 源图: {directory}")
        self.side, self.seed, self.resize = side, seed, resize

    def __getitem__(self, index):
        path = self.paths[index % len(self.paths)]
        with Image.open(path) as source:
            image = source.convert("RGB")
            if self.resize:
                patch = image.resize((self.side,)*2, Image.Resampling.LANCZOS)
            else:
                if min(image.size) < self.side:
                    raise ValueError(f"源图过小，不改变测量纹理尺度: {path}")
                rng = np.random.default_rng(self.seed+index)
                x = int(rng.integers(image.width-self.side+1))
                y = int(rng.integers(image.height-self.side+1))
                patch = image.crop((x, y, x+self.side, y+self.side))
            return dict(rgb=torch.from_numpy(np.array(patch)).permute(2, 0, 1), source_linear=False)


def natural_sources(args, side, *, resize=False):
    if args.data is not None:
        from n7.data import route_data

        manifest = json.loads(args.mixed_manifest.read_text())
        source_side = min(side, manifest["source_side"]) if resize else side
        return route_data().MixedPatchDataset(args.data, manifest, args.partition, source_side=source_side,
                                              sample_count=2**31, seed=args.seed)
    return PngSources(args.sources or LOCAL_PNGS, side, args.seed, resize=resize)


def natural_batch(sources, indices, device):
    items = [sources[index] for index in indices]
    images = [item["rgb"].float()/255. if item["rgb"].dtype == torch.uint8 else item["rgb"].float()
              for item in items]
    return (torch.stack(images).to(device),
            torch.tensor([item["source_linear"] for item in items], dtype=torch.bool, device=device))


def distribution_config(size):
    return SimulatorConfig(native_size=size, context=16, recipe="default")


def apply_motion_overrides(simulator, overrides):
    for name, value in (overrides or {}).items():
        if name not in ("night_prototype_spatial_scale", "night_prototype_jitter_std"):
            raise ValueError(f"未知或未接入的运动标定参数: {name}")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} 必须为非负有限值")
        simulator.motion_calibration[name] = value


def nonrigid_probes(sample, slot, sample_id, index):
    """Probe the same full-sensor local field in both sizes and ROI strata."""
    full = sample["full_size"]
    motion = {key: value[slot:slot+1] if isinstance(value, torch.Tensor) else value
              for key, value in sample["motion"].items()}
    axis_index, far = divmod(index % 4, 2)
    records = {}
    for size in (256, 512):
        config = replace(distribution_config(size), full_size=full)
        last = tuple((length-config.observed_size)//32*32 for length in full)
        edge = list(roi_origin(sample_id, config))
        edge[axis_index] = last[axis_index] if far else 0
        inset = replace(config, full_size=tuple(length-64 for length in full))
        interior = tuple(value+32 for value in roi_origin(sample_id, inset))
        axis = torch.arange(size//16, device=motion["local"].device, dtype=torch.float32)*16+7.5+config.context
        for region, origin in (("edge", edge), ("interior", interior)):
            y, x = torch.meshgrid(axis+origin[0], axis+origin[1], indexing="ij")
            dx, dy = _local_at(motion, x.expand(1, 7, -1, -1), y.expand(1, 7, -1, -1))
            records[size, region] = torch.hypot(dx[:, 1:], dy[:, 1:]).flatten().cpu().numpy()
    return records


def local_motion_statistics(amplitudes):
    if not amplitudes:
        return dict(samples=0, sites=0, area_over_005=None, area_over_1=None,
                    amplitude_p50=None, amplitude_p90=None, amplitude_p99=None)
    values = np.concatenate(amplitudes)
    p50, p90, p99 = np.quantile(values, (.50, .90, .99)).tolist()
    return dict(samples=len(amplitudes), sites=values.size,
                area_over_005=float((values > .05).mean()), area_over_1=float((values > 1.).mean()),
                amplitude_p50=p50, amplitude_p90=p90, amplitude_p99=p99)


def parse_sweep(sets):
    axes = {}
    for spec in sets:
        name, separator, values = spec.partition("=")
        if not separator or not name or name in axes:
            raise ValueError(f"--set 需要不同的 name=value[,value...] 参数轴: {spec}")
        axis = tuple(dict.fromkeys(float(value) for value in values.split(",")))
        if not all(math.isfinite(value) for value in axis):
            raise ValueError(f"{name} 含非有限值")
        axes[name] = axis
    return [dict(zip(axes, combination)) for combination in product(*axes.values())]


@torch.inference_mode()
def distribution(real_summary, *, device, sources, count, ordinary_min, seed, batch, overrides=None) -> dict:
    """Check the natural subset; sources is an addressed dataset or a PNG directory.

    The CLI also runs the separate flat-field noise gate. Sweep uses count=0
    to measure just the ordinary subset without repeating the offset audit.
    """
    if min(count, ordinary_min) < 0 or count+ordinary_min == 0 or batch < 1:
        raise ValueError("需要有效的样本数和批大小")
    simulated = {name: [] for name in REGIMES}
    nonrigid_records = {(size, region): {"weak": [], "strong": []}
                        for size, region in product((256, 512), ("edge", "interior"))}
    nonrigid_count = 0
    green_samples = {name: {"mixture": [], "ordinary": []} for name in simulated}
    offset = {name: dict(cells=0, valid=0, limited_l1=0., raw_l1=0., components=0) for name in simulated}
    size = real_summary["size"]
    config = distribution_config(size)
    context = config.context
    simulator = N7Simulator(config)
    apply_motion_overrides(simulator, overrides)
    print(f"配准标定 {json.dumps(simulator.registration_identity(), sort_keys=True)}", flush=True)
    if isinstance(sources, (str, Path)):
        sources = PngSources(sources, config.source_side, seed)
    indices = distribution_indices(simulator, count, ordinary_min, seed, batch=batch)
    print(f"full_size={config.sensor_size} ROI=uniform/32 core={size}+{context}边 "
          f"完整混合={count} 普通自然补样={len(indices)-count}", flush=True)
    done = 0
    for batch_index, batch_indices in indexed_batches(indices, batch):
        origin = check_roi(simulator, seed, batch_index)
        source, linear = natural_batch(sources, batch_indices, device)
        sample = simulator.sample(source, seed=[seed+1009*index for index in batch_indices], source_linear=linear)
        arrays = {k: sample[k].cpu().numpy() for k in KEYS}
        true_flow = sample["flow_true"].cpu().numpy()
        labels = {key: value.cpu().tolist() for key, value in sample["labels"].items()}
        for slot, index in enumerate(batch_indices):
            raw, kinds, flow, reliability, alpha, beta, cfa = (arrays[k][slot] for k in KEYS)
            row, _, _ = registration_values(raw, flow, reliability, alpha, beta, cfa)
            true = true_flow[slot]
            for field, prefix in (("flow_true", ""), ("flow", "delivered_")):
                coverage = coverage_values(sample["raw"][slot], sample["kinds"][slot], sample[field][slot],
                                           tuple(cfa), (context, context), size, source_origin=origin)
                row.update({prefix+key: value for key, value in coverage.items()})
            row.update(brightness_values(raw, kinds, cfa, margin=context))
            row.update(spread=diversity_value(raw, true, np.ones_like(reliability), cfa),
                       delivered_spread=diversity_value(raw, flow, reliability, cfa),
                       family=FAMILIES[labels["family"][slot]], ordinary=labels["ordinary_natural"][slot],
                       sample_index=index, source_origin=origin, supplemental=index >= count)
            if row["supplemental"] and not row["ordinary"]:
                raise ValueError("ordinary subset changed between parameter selection and capture")
            regime = "night" if labels["night"][slot] else "day"
            simulated[regime].append(row)
            if not row["supplemental"] and labels["nonrigid"][slot]:
                strength = "strong" if labels["strong_nonrigid"][slot] else "weak"
                for key, amplitudes in nonrigid_probes(sample, slot, seed+1009*index, nonrigid_count).items():
                    nonrigid_records[key][strength].append(amplitudes)
                nonrigid_count += 1
            pixels = green_pixels(raw, cfa, margin=context)
            if not row["supplemental"]:
                green_samples[regime]["mixture"].append(pixels)
            if row["ordinary"]:
                green_samples[regime]["ordinary"].append(pixels)
            if row["supplemental"]:
                continue
            valid = sample["offset_valid"][slot, 1:]
            limited = sample["offset_target_limited"][slot, 1:]
            actual = sample["offset_target"][slot, 1:]
            selected = valid.expand_as(actual)
            offset[regime]["cells"] += valid.numel()
            offset[regime]["valid"] += int(valid.sum())
            offset[regime]["components"] += int(selected.sum())
            oracle = bounded_head_oracle(actual[None], sample["offset_limit"])[0]
            offset[regime]["limited_l1"] += float((oracle-limited)[selected].abs().sum())
            offset[regime]["raw_l1"] += float((actual-limited)[selected].abs().sum())
        del sample, source
        done += len(batch_indices)
        if batch_index % 16 == 0 or done == len(indices):
            print(f"已测模拟样本 {done}/{len(indices)}", flush=True)
    rows, samples, delivered_coverage = [], {}, []
    for regime, records in simulated.items():
        mixture_rows = [row for row in records if not row["supplemental"]]
        mixture = mean_rows(mixture_rows, (*GATE_KEYS, "g_q01", "g_q99", "delivered_spread"))
        if mixture_pixels := green_samples[regime]["mixture"]:
            mixture.update(zip((f"g_q{int(q*100):02d}" for q in QUANTILES),
                               np.quantile(np.concatenate(mixture_pixels), QUANTILES).tolist()))
            print(regime+f" 完整混合 N={len(mixture_rows)}（仅报告）: "+json.dumps(mixture, ensure_ascii=False))
        ordinary = [row for row in records if row["ordinary"]]
        samples[regime] = dict(mixture=len(mixture_rows), ordinary=len(ordinary),
                               supplemental=sum(row["supplemental"] for row in ordinary))
        mean = mean_rows(ordinary, GATE_KEYS)
        pooled, errors = pooled_quantiles(green_samples[regime]["ordinary"])
        mean.update(pooled)
        print(f"{regime} 普通自然 N={len(ordinary)}（含按标签追加的{sum(row['supplemental'] for row in ordinary)}例）；同色格点和像素分位数合并口径不变。")
        for key in GATE_KEYS:
            value, interval = mean[key], real_summary["intervals"][regime][key]
            se = errors.get(key) if key in pooled else standard_error(ordinary, key)
            valid_count = sum(row.get(key) is not None for row in ordinary)
            row = comparison_row(regime, key, value, se, interval, valid_count)
            rows.append(row)
            category = "配准" if row["depends_on"] else "采集"
            display = "n/a" if value is None else f"{value:+.8f}±{se:.8f}" if se is not None else f"{value:+.8f}"
            verdict = {"pass": "通过", "edge": "边缘（≤2SE）", "fail": "不过"}[row["status"]]
            extra = row["additional_samples"] if row["additional_samples"] is not None else "不可估"
            print(f"{category} {key:19s} 模拟={display:>23s} 区间=[{interval[0]:+.8f},{interval[1]:+.8f}] "
                  f"{verdict} 有效N={valid_count} 预计另需={extra}")
        for key in (*COVERAGE_KEYS, "spread"):
            delivered_key = "delivered_"+key
            value = mean_rows(ordinary, (delivered_key,))[delivered_key]
            row = comparison_row(regime, key, value, standard_error(ordinary, delivered_key),
                                 real_summary["intervals"][regime][key],
                                 sum(record[delivered_key] is not None for record in ordinary))
            row["depends_on"] = "registration_model"
            delivered_coverage.append(row)
            print("交付 flow 对照 "+json.dumps(row, ensure_ascii=False, sort_keys=True))
        counts = offset[regime]
        if counts["cells"]:
            print(f"{regime} 位移监督：有效={counts['valid']}/{counts['cells']} ({100*counts['valid']/counts['cells']:.5f}%)；"
                  f"最优限幅输出对限幅目标L1={counts['limited_l1']/max(counts['components'],1):.9f}px；"
                  f"对诊断真实残余仍有L1={counts['raw_l1']/max(counts['components'],1):.7f}px。")
    strata = [dict(size=native_size, roi=region, **local_motion_statistics(groups["weak"]+groups["strong"]),
                   by_strength={name: local_motion_statistics(values) for name, values in groups.items()})
              for (native_size, region), groups in nonrigid_records.items()] if count else []
    return dict(rows=rows, passed=all(row["passed"] for row in rows), samples=samples,
                acquisition_passed=all(row["passed"] for row in rows if not row["depends_on"]),
                registration_passed=all(row["passed"] for row in rows if row["depends_on"]),
                simulated=simulated, offset=offset, overrides=overrides or {}, delivered_coverage=delivered_coverage,
                nonrigid_stratified=strata,
                nonrigid_stratification=dict(population="paired nonrigid whole-mixture IDs, both sizes and ROI classes",
                                              lattice="16 native px block centres in core, six supports, zeros included",
                                              edge="observed window at a first or last legal aligned origin on a sensor axis",
                                              interior="one or more alignment steps from each extreme",
                                              units="native px", report_only=True),
                **simulator.registration_identity())


def resolve_real_summary(args):
    if args.evidence is not None:
        return build_real_summary(args.evidence, args.size or 256, remeasure_noise=args.remeasure_noise)
    staged = os.environ.get("N7_CHECK_INPUTS")
    path = args.real_summary or (Path(staged)/"real-summary.json" if staged else None)
    if path is None or not path.is_file():
        raise ValueError("需要 --real-summary、N7_CHECK_INPUTS/real-summary.json 或显式 --evidence")
    summary = read_real_summary(path)
    if args.size is not None and args.size != summary["size"]:
        raise ValueError("--size 与实拍覆盖窗口不同")
    return summary


def distribution_command(args):
    summary = resolve_real_summary(args)
    sources = natural_sources(args, distribution_config(summary["size"]).source_side)
    report = distribution(summary, device=args.device, sources=sources, count=args.count, ordinary_min=args.ordinary_min,
                          seed=args.seed, batch=args.batch)
    cached = None
    if args.noise_report:
        cached = json.loads(args.noise_report.read_text())
        expected = dict(signature=noise_signature(), seed=args.seed, bursts=args.bursts, device=args.device, remeasured_real=False)
        if (summary["noise"]["remeasured"] or summary["noise"]["calibration_sha256"] != digest(NOISE)
                or cached.get("_provenance") != expected):
            raise ValueError("噪声摘要的代码/标定/seed/采样数/设备不匹配；先重新运行noise子命令")
        print(f"复用已实际测量的噪声摘要 {args.noise_report}；代码/标定哈希和采样参数已核对。")
    noise_failures, noise_report = noise_comparison(args, summary["noise"], cached)
    failures = sum(not row["passed"] for row in report["rows"])+noise_failures
    report.update(real_summary=summary, noise=noise_report, noise_failures=noise_failures,
                  failures=failures, passed=failures == 0)
    for row in report["nonrigid_stratified"]:
        print("非刚性分层 "+json.dumps(row, ensure_ascii=False, sort_keys=True))
    print(f"分布对照 {'通过' if failures == 0 else '不过'}：失败项={failures}（边缘按不过计）。")
    if args.report:
        temporary_json(args.report, report)
    return int(failures != 0)


def sweep_command(args):
    combinations = parse_sweep(args.set)
    simulator = N7Simulator()
    for overrides in combinations:
        apply_motion_overrides(simulator, overrides)
    summary = resolve_real_summary(args)
    sources = natural_sources(args, distribution_config(summary["size"]).source_side)
    reports = []
    for overrides in combinations:
        print(f"参数组合 {json.dumps(overrides, sort_keys=True)}", flush=True)
        result = distribution(summary, device=args.device, sources=sources, count=0, ordinary_min=args.ordinary_min,
                              seed=args.seed, batch=args.batch, overrides=overrides)
        print(f"组合闸门 passed={result['passed']} acquisition_passed={result['acquisition_passed']}", flush=True)
        reports.append(result)
        if args.report:
            identity = {key: reports[0][key] for key in simulator.registration_identity()}
            if any(any(row[key] != value for key, value in identity.items()) for row in reports):
                raise ValueError("registration calibration changed during sweep")
            temporary_json(args.report, dict(real_summary=summary, completed=len(reports),
                                            combinations=len(combinations), results=reports, **identity))
    return 0


def censoring_strata(labels):
    population = np.where(labels["ordinary_natural"], "ordinary",
                          np.where(labels["hdr"], "hdr", "other"))
    return zip(np.where(labels["night"], "night", "day"),
               np.where(labels["device_camera"], "device", "simulated"), population)


def censoring_indices(simulator, count, seed, *, batch=8):
    """Select natural bursts by camera, regime and HDR/ordinary membership."""
    counts = {key: 0 for key in product(REGIMES, ("device", "simulated"), ("ordinary", "hdr", "other"))}
    indices = []
    for start in range(0, max(131072, count*1024), batch):
        check_roi(simulator, seed, start//batch)
        candidates = range(start, start+batch)
        labels = simulator.parameters(len(candidates), seed=[seed+1009*index for index in candidates])["labels"]
        labels = {key: value.numpy() for key, value in labels.items()}
        if np.any(labels["ordinary_natural"] & labels["hdr"]):
            raise ValueError("ordinary_natural contains explicitly tagged HDR")
        for index, family, key in zip(candidates, labels["family"], censoring_strata(labels)):
            if family == 0 and counts[key] < count:
                counts[key] += 1
                indices.append(index)
        if min(counts.values()) >= count:
            return indices
    raise ValueError(f"not enough natural cases for censoring attribution: {counts}")


EV_EDGES = {"night": (-4.7, -3.5, -2.5, -1.5, -.6, .6, 1.35, 2.1),
            "day": (-1.1, -.5, 0., .5, .6, .7, 1.35, 2.1)}


def censoring_rows(records, intervals):
    rows = []
    for regime, camera, population in product(REGIMES, ("device", "simulated"), ("ordinary", "hdr", "other")):
        selected = [row for row in records if (row["regime"], row["camera"], row["population"]) == (regime, camera, population)]
        edges = np.asarray(EV_EDGES[regime], dtype=np.float32)
        groups = [(None, selected)]
        for index, (low, high) in enumerate(zip(edges, edges[1:])):
            group = [row for row in selected if low <= row["ev"] and
                     (row["ev"] <= high if index == len(edges)-2 else row["ev"] < high)]
            groups.append((list(EV_EDGES[regime][index:index+2]), group))
        for interval, group in groups:
            mean = mean_rows(group, ("high_censored", "clean_above_white"))
            row = comparison_row(regime, "high_censored", mean["high_censored"],
                                 standard_error(group, "high_censored"), intervals[regime]["high_censored"], len(group))
            if population != "ordinary" or interval is not None:
                row.update(status="report_only", passed=None)
            row.update(camera=camera, population=population, ev_interval=interval,
                       clean_above_white=mean["clean_above_white"])
            if group and "high_by_frame_colour" in group[0]:
                row["high_by_frame_colour"] = np.mean([item["high_by_frame_colour"] for item in group], axis=0).tolist()
            rows.append(row)
    return rows


def attribute_censoring_command(args):
    summary = resolve_real_summary(args)
    config = distribution_config(summary["size"])
    sources = natural_sources(args, config.source_side)
    simulator = N7Simulator(config)
    print(f"配准标定 {json.dumps(simulator.registration_identity(), sort_keys=True)}，本检查只采集 RAW。", flush=True)
    indices = censoring_indices(simulator, args.count, args.seed, batch=args.batch)
    records = []
    margin = config.context
    colour = torch.arange(config.observed_size, device=args.device) % 2
    phase = 2*colour[:, None]+colour[None, :]
    for batch_index, batch_indices in indexed_batches(indices, args.batch):
        origin = check_roi(simulator, args.seed, batch_index)
        source, linear = natural_batch(sources, batch_indices, args.device)
        capture = simulator.capture(source, seed=[args.seed+1009*index for index in batch_indices], source_linear=linear)
        white = capture["white"].gather(1, capture["cfa"])[:, phase][:, None]
        core = (..., slice(margin, -margin), slice(margin, -margin))
        high_mask = capture["kinds"][core] == 1
        observed = high_mask.float().mean((1, 2, 3)).cpu().tolist()
        phase_high = torch.stack([high_mask[..., index//2::2, index%2::2].float().mean((-2, -1))
                                  for index in range(4)], -1)
        colour_high = []
        for channel in range(3):
            sites = capture["cfa"][:, None] == channel
            colour_high.append((phase_high*sites).sum(-1)/sites.sum(-1))
        colour_high = torch.stack(colour_high, -1).cpu().tolist()
        clean = (capture["clean_raw"][core] >= white[core]).float().mean((1, 2, 3)).cpu().tolist()
        labels = {key: value.cpu().numpy() for key, value in capture["labels"].items()}
        if np.any(labels["ordinary_natural"] & labels["hdr"]):
            raise ValueError("ordinary_natural contains explicitly tagged HDR")
        for index, key, ev, high, above, channels in zip(batch_indices, censoring_strata(labels),
                                                        capture["metadata"]["ev"].cpu().tolist(),
                                                        observed, clean, colour_high):
            records.append(dict(sample_index=index, source_origin=origin, regime=str(key[0]), camera=str(key[1]), population=str(key[2]),
                                ev=ev, high_censored=high, clean_above_white=above, high_by_frame_colour=channels))
        del capture, source
        if batch_index % 32 == 0 or len(records) == len(indices):
            print(f"删失归因样本 {len(records)}/{len(indices)}", flush=True)
    rows = censoring_rows(records, summary["intervals"])
    for row in rows:
        if row["samples"]:
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), flush=True)
    if args.report:
        temporary_json(args.report, dict(rows=rows, samples=records, hdr_in_ordinary=0,
                                         sampling="balanced natural strata; EV bucket counts are conditional",
                                         registration_calibration_used=False, **simulator.registration_identity()))
    return 0


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def benchmark_stages(simulator, source, linear, seed, device, *, profile=False):
    from contextlib import contextmanager
    import n7.simulate as simulation
    timings, original = {}, {}
    operations = {simulation: ("make_scenes", "render_bayer", "_local_at", "_inverse", "_filter_optics",
                               "sensor_noise", "model_registration", "radiometric_targets", "_reference_queries"),
                  simulator: ("sample", "capture", "assemble", "parameters")}
    if profile:
        import n7.registration as registration
        operations[simulation] += ("_optics_kernels", "_upsample_x", "_cubic_planes", "_sample_cubic", "_inverse_parameters",
                                   "frontend_bounds")
        operations[registration] = ("visible_registration", "sample_visible", "raw_primitives",
                                    "raw_structure", "period_lags", "features_from_primitives",
                                    "sample_registration", "apply_frontend_bounds")

    @contextmanager
    def section(name):
        if device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(torch.cuda.current_stream(device))
            yield
            end.record(torch.cuda.current_stream(device))
            timings.setdefault(name, []).append((start, end))
        else:
            synchronize(device)
            start = time.perf_counter()
            yield
            synchronize(device)
            timings.setdefault(name, []).append(time.perf_counter()-start)

    def measure(function, name):
        def wrapped(*values, **options):
            with section(name):
                return function(*values, **options)
        return wrapped

    try:
        if profile:
            original[simulation, "_profile_section"] = simulation._profile_section
            simulation._profile_section = section
        for owner, names in operations.items():
            for name in names:
                function = getattr(owner, name, None)
                if function is None:
                    continue
                original[owner, name] = function
                setattr(owner, name, measure(function, name))
        simulator.sample(source, seed=seed, source_linear=linear)
        synchronize(device)
    finally:
        for (owner, name), function in original.items():
            setattr(owner, name, function)
    if device.type == "cuda":
        return {name: sum(start.elapsed_time(end) for start, end in calls)/1000
                for name, calls in timings.items()}
    return {name: sum(calls) for name, calls in timings.items()}


def benchmark_trace_counts(events):
    """Summarize native runtime waits and physical host/device transfers in a Kineto trace."""
    waits, blocking_copies = {}, {}
    copies = {direction: dict(calls=0, bytes=0, calls_without_byte_count=0) for direction in ("h2d", "d2h")}
    for event in events:
        name, category = event.get("name", ""), event.get("cat", "")
        lowered = name.lower()
        if category in ("cuda_runtime", "hip_runtime", "cuda_driver", "hip_driver"):
            if "synchronize" in lowered:
                waits[name] = waits.get(name, 0)+1
            elif "memcpy" in lowered and "async" not in lowered and "peer" not in lowered:
                blocking_copies[name] = blocking_copies.get(name, 0)+1
        if category != "gpu_memcpy":
            continue
        kind = str(event.get("args", {}).get("copyKind", "")).lower()
        direction = next((key for key, aliases in (
            ("h2d", ("htod", "h2d", "host to device", "hosttodevice")),
            ("d2h", ("dtoh", "d2h", "device to host", "devicetohost")))
            if any(alias in lowered or alias in kind for alias in aliases)), None)
        if direction is None:
            continue
        stats = copies[direction]
        stats["calls"] += 1
        amount = next((value for key, value in event.get("args", {}).items() if key.lower() == "bytes"), None)
        if isinstance(amount, (int, float)):
            stats["bytes"] += int(amount)
        else:
            stats["calls_without_byte_count"] += 1
    return dict(runtime_sync_calls=sum(waits.values()), runtime_sync_breakdown=waits,
                blocking_memcpy_api_calls=sum(blocking_copies.values()), blocking_memcpy_api_breakdown=blocking_copies,
                host_device_copies=copies,
                runtime_events_seen=sum(event.get("cat") in ("cuda_runtime", "hip_runtime") for event in events),
                gpu_memcpy_events_seen=sum(event.get("cat") == "gpu_memcpy" for event in events))


def benchmark_transfer_profile(simulator, source, linear, seed, device, output):
    """Capture one separate batch so benchmark times exclude tracing overhead."""
    from tempfile import TemporaryDirectory

    if device.type != "cuda":
        return dict(status="cpu_no_device" if device.type == "cpu" else "mps_runtime_trace_unavailable")
    from torch.profiler import ProfilerActivity, profile, record_function, supported_activities

    if ProfilerActivity.CUDA not in supported_activities():
        return dict(status="device_activity_unavailable")

    try:
        synchronize(device)
        with profile(activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA)) as trace:
            with record_function("n7_sample_batch"):
                simulator.sample(source, seed=seed, source_linear=linear)
        if output is not None:
            output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output) as directory:
            path = Path(directory)/"kineto.json"
            trace.export_chrome_trace(str(path))
            events = json.loads(path.read_bytes())["traceEvents"]
    except (RuntimeError, OSError, ValueError) as error:
        return dict(status="trace_unavailable", error=str(error))
    spans = [event for event in events if event.get("name") == "n7_sample_batch" and event.get("ph") == "X"]
    if len(spans) != 1:
        return dict(status="batch_span_unavailable")
    begin, duration = spans[0]["ts"], spans[0]["dur"]
    batch_events = [event for event in events if begin <= event.get("ts", -1) < begin+duration]
    correlations = {event.get("args", {}).get("correlation") for event in batch_events
                    if event.get("cat") in ("cuda_runtime", "hip_runtime")}
    correlations.discard(None)
    batch_events.extend(event for event in events if event.get("ts", -1) >= begin+duration
                        and event.get("cat") == "gpu_memcpy"
                        and event.get("args", {}).get("correlation") in correlations)
    counts = benchmark_trace_counts(batch_events)
    status = "ok"
    if not counts["runtime_events_seen"]:
        status = "runtime_events_unavailable"
    elif not counts["gpu_memcpy_events_seen"]:
        status = "memcpy_events_unavailable"
    elif any(stats["calls_without_byte_count"] for stats in counts["host_device_copies"].values()):
        status = "memcpy_byte_counts_incomplete"
    return dict(status=status, **counts)


def benchmark_sync_points(simulator, source, linear, seed, device):
    """Count observable PyTorch host waits when the HIP runtime trace is missing."""
    from collections import Counter
    from torch.utils._python_dispatch import TorchDispatchMode

    waits, calls, sizes = Counter(), Counter(), Counter()

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            name = func._schema.name
            out = func(*args, **kwargs)
            if args and isinstance(args[0], torch.Tensor):
                source = args[1] if name == "aten::copy_" else args[0]
                if args[0].is_cuda and name in ("aten::_local_scalar_dense", "aten::nonzero"):
                    waits[name] += 1
                if name in ("aten::_to_copy", "aten::copy_"):
                    pair = source.device.type, out.device.type
                    direction = {("cpu", "cuda"): "h2d", ("cuda", "cpu"): "d2h"}.get(pair)
                    if direction:
                        calls[direction] += 1
                        sizes[direction] += out.numel()*out.element_size()
                        blocking = args[2] if len(args) > 2 else kwargs.get("non_blocking", False)
                        if not blocking:
                            waits[f"blocking_{direction}"] += 1
            return out

    with Observe():
        simulator.sample(source, seed=seed, source_linear=linear)
    synchronize(device)
    return dict(status="pytorch_dispatch_partial", known_sync_points=sum(waits.values()),
                sync_breakdown=dict(waits), observed_logical_copies={
                    key: dict(calls=calls[key], bytes=sizes[key]) for key in ("h2d", "d2h")},
                scope="one sample batch, excluding timing barriers, backend-internal waits and copies")


def benchmark_sources(args, side, batch):
    dataset = natural_sources(args, side)
    if not isinstance(dataset, PngSources):
        return dataset, range(batch), []
    eligible, skipped = [], []
    for index, path in enumerate(dataset.paths):
        with Image.open(path) as image:
            width, height = image.size
        if min(width, height) >= side:
            eligible.append(index)
        else:
            skipped.append(dict(file=path.name, width=width, height=height, required_side=side))
    indices = []
    if eligible:
        for index in range(batch):
            cycle, slot = divmod(index, len(eligible))
            indices.append(cycle*len(dataset.paths)+eligible[slot])
    return dataset, indices, skipped


def benchmark_assemble_boundary(simulator, source, linear, seed, device):
    """Time the homogeneous training assembly and its resident-source call on one stream."""
    from unittest.mock import patch
    from n7.data import assemble_batch, batch_addresses, srgb_to_linear

    source = torch.stack([rgb if is_linear else srgb_to_linear(rgb) for rgb, is_linear in zip(source, linear)])
    if device.type == "cuda":
        source = source.pin_memory()
    samples = [dict(rgb=rgb, address=address, provider="model")
               for rgb, address in zip(source, batch_addresses(seed, 0, len(source)))]
    original_sample = simulator.sample
    stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
    marks = []

    def mark():
        event = torch.cuda.Event(enable_timing=True) if stream is not None else None
        if event is not None:
            event.record(stream)
        marks.append((time.perf_counter(), event))

    def sample(*values, **options):
        mark()
        result = original_sample(*values, **options)
        mark()
        return result

    synchronize(device)
    with patch.object(simulator, "sample", sample):
        mark()
        assemble_batch(samples, simulator, device, registration_sha256=simulator.registration_calibration_sha256)
        mark()
        synchronize(device)
        stop = time.perf_counter()
    names = ("upload_and_stack", "sample", "training_pack")
    stages = {name: end[0]-begin[0] for name, begin, end in zip(names, marks, marks[1:])}
    stream_stages = ({name: begin[1].elapsed_time(end[1])/1000 for name, begin, end in zip(names, marks, marks[1:])}
                     if stream is not None else None)
    single_upload = None
    if stream is not None:
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record(stream)
        uploaded = source.to(device, non_blocking=True)
        end.record(stream)
        end.synchronize()
        single_upload = begin.elapsed_time(end)/1000
        del uploaded
    return dict(synchronized_seconds=stop-marks[0][0], host_enqueue_seconds=stages,
                stream_seconds=stream_stages, final_wait_seconds=stop-marks[-1][0],
                source_pinned=source.is_pinned(), source_bytes=source.numel()*source.element_size(),
                source_transfers=len(samples) if device.type != "cpu" else 0,
                single_pinned_upload_stream_seconds=single_upload,
                scope="one homogeneous all-model batch; excludes optimizer zero_grad, sampling/decoding and pinning")


def benchmark_case(args, size, batch, device, simulator):
    import resource

    config = simulator.config
    check_roi(simulator, args.seed, 0)
    dataset, indices, skipped = benchmark_sources(args, config.source_side, batch)
    source_info = dict(source_indices=list(indices), skipped_small_sources=skipped)
    if not indices:
        return dict(device=str(device), core=size, batch=batch, error="no PNG large enough for this case",
                    **source_info, **simulator.registration_identity())
    source_host, linear_host = natural_batch(dataset, indices, torch.device("cpu"))
    source, linear = source_host.to(device), linear_host.to(device)
    simulator.sample(source, seed=args.seed, source_linear=linear)
    synchronize(device)
    seconds, peaks = [], []
    origins = []
    for repeat in range(args.repeats):
        origins.append(check_roi(simulator, args.seed, repeat))
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        begin = time.perf_counter()
        sample = simulator.sample(source, seed=args.seed, source_linear=linear)
        synchronize(device)
        seconds.append(time.perf_counter()-begin)
        if device.type == "cuda":
            peaks.append((torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)))
        events = {key: sample["labels"][key].tolist() for key in ("family", "nonrigid", "reference_event")}
        del sample
    stages = benchmark_stages(simulator, source, linear, args.seed, device, profile=args.profile)
    row = dict(device=str(device), core=size, batch=batch, total=float(np.median(seconds)), seconds=seconds,
               stages=stages, sample_excluding_model_registration=stages["sample"]-stages["model_registration"], labels=events,
               threads=torch.get_num_threads(), seed=args.seed, recipe=args.recipe, source_origins=origins,
               render_stripe_rows=config.stripe_rows or (128 if device.type == "cuda" else 64),
               label_stripe_cells=config.label_stripe_cells or (32 if device.type == "cuda" else 16),
               stage_origin=origins[-1], **source_info, **simulator.registration_identity())
    if peaks:
        row.update(peak_allocated_mib=max(allocated for allocated, _ in peaks)/2**20,
                   peak_reserved_mib=max(reserved for _, reserved in peaks)/2**20,
                   stage_clock="CUDA stream events; separate instrumented repeat; inclusive")
    else:
        row["stage_clock"] = "synchronized wall time; separate instrumented repeat; inclusive"
    if device.type == "mps":
        row["driver_allocated_mib"] = torch.mps.driver_allocated_memory()/2**20
    row["process_peak_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform == "darwin" else 2**10)
    if args.profile:
        row["training_assemble"] = benchmark_assemble_boundary(simulator, source_host, linear_host, args.seed, device)
        output = args.report.parent if args.report else None
        transfers = benchmark_transfer_profile(simulator, source, linear, args.seed, device, output)
        if device.type == "cuda" and transfers["status"] != "ok":
            transfers["fallback"] = benchmark_sync_points(simulator, source, linear, args.seed, device)
        row["device_transfers"] = transfers
    return row


def benchmark_command(args):
    from n7.registration import SCHEMA

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA/HIP device unavailable")
    sizes = (args.size,) if args.size else (256, 512)
    cases = [(size, batch) for size in sizes for batch in (
        (args.batch,) if args.batch else (1, 2, 4, 8, 16) if size == 256 else (1, 2, 4, 8))]
    if args.training_shapes:
        if args.size is not None or args.batch is not None:
            raise ValueError("--training-shapes cannot be combined with --size or --batch")
        cases = [(256, 16), (512, 8)]
    elif device.type == "mps" and args.size is None and args.batch is None:
        cases = ((256, 8), (512, 2))
    path = getattr(args, "timing_registration_calibration", None)
    print("同步采集+组装，不含解码、IO或训练。阶段包含嵌套调用，不能相加。", flush=True)
    if path is not None:
        print("使用指定的 v2 配准标定进行计时，报告仅用于性能诊断。", flush=True)
    report = []
    for size, batch in cases:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        simulator = N7Simulator(SimulatorConfig(native_size=size, recipe=args.recipe,
                                                stripe_rows=args.render_stripe_rows,
                                                label_stripe_cells=args.label_stripe_cells),
                                registration_calibration=path)
        if path is not None and simulator.registration_identity()["registration_model"] != SCHEMA:
            raise ValueError("--timing-registration-calibration requires an n7-registration-v2 file")
        try:
            row = benchmark_case(args, size, batch, device, simulator)
        except torch.OutOfMemoryError as error:
            row = dict(device=str(device), core=size, batch=batch, error=str(error), **simulator.registration_identity())
        row.update(timing_only=True, acceptance_evidence=False,
                   deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                   registration_calibration_input="explicit v2 timing override" if path is not None else "installed")
        print(json.dumps(row, ensure_ascii=False, sort_keys=True), flush=True)
        report.append(row)
        if args.report:
            temporary_json(args.report, report)
    return int(any("error" in row for row in report))


def _cubic_axis(coordinates, size, dtype):
    coordinates = coordinates.clamp(0, size-1)
    base = coordinates.floor()
    fraction = coordinates-base
    cube = fraction**3
    weights = torch.stack((-.5*fraction+fraction*fraction-.5*cube,
                           1-2.5*fraction*fraction+1.5*cube,
                           .5*fraction+2*fraction*fraction-1.5*cube,
                           -.5*fraction*fraction+.5*cube), -1)
    taps = torch.arange(-1, 3, device=coordinates.device, dtype=dtype)
    return (base.to(dtype)[..., None]+taps).clamp(0, size-1), weights


def _cubic_reduce(taps, wx, wy):
    centre = taps[..., 1, 1]
    horizontal = ((taps-centre[..., None, None])*wx[:, None, ..., None, :]).sum(-1)
    return centre+(horizontal*wy[:, None]).sum(-1)


def cubic_gather16(image, x, y, colour, *, nhwc=False, int32=True):
    """Benchmark one gather for all taps, keeping the centre-relative formula."""
    if nhwc:
        batch, height, width, channels = image.shape
    else:
        batch, channels, height, width = image.shape
    dtype = torch.int32 if int32 else torch.int64
    ix, wx = _cubic_axis(x, width, dtype)
    iy, wy = _cubic_axis(y, height, dtype)
    spatial = iy[..., :, None]*width+ix[..., None, :]
    if not nhwc and colour is None and not int32:
        taps = image.flatten(2).gather(2, spatial.flatten(1)[:, None].expand(-1, channels, -1))
        taps = taps.reshape(batch, channels, *spatial.shape[1:])
    else:
        batches = torch.arange(batch, device=image.device, dtype=dtype)
        if colour is not None:
            colour = colour.to(dtype)
            if nhwc:
                offset = batches[:, None, None]*(height*width*channels)+colour
                addresses = spatial*channels+offset[..., None, None]
            else:
                offset = (batches[:, None, None]*channels+colour)*(height*width)
                addresses = spatial+offset[..., None, None]
            taps = image.view(-1).index_select(0, addresses.flatten()).reshape(batch, 1, *spatial.shape[1:])
        elif nhwc:
            addresses = spatial+(batches*(height*width))[:, None, None, None, None]
            taps = image.view(-1, channels).index_select(0, addresses.flatten())
            taps = taps.reshape(*spatial.shape, channels).movedim(-1, 1)
        else:
            bands = torch.arange(batch*channels, device=image.device, dtype=dtype).reshape(batch, channels)
            addresses = spatial[:, None]+(bands*(height*width))[..., None, None, None, None]
            taps = image.view(-1).index_select(0, addresses.flatten()).reshape(batch, channels, *spatial.shape[1:])
    return _cubic_reduce(taps.float(), wx, wy)


def cubic_rows_nhwc(image, x, y, colour):
    """Limit scratch to four taps per query while packing RGB in each read."""
    batch, height, width, channels = image.shape
    ix, wx = _cubic_axis(x, width, torch.int32)
    iy, wy = _cubic_axis(y, height, torch.int32)
    base = torch.arange(batch, device=image.device, dtype=torch.int32)[:, None, None]*(height*width)
    if colour is None:
        flat = image.view(-1, channels)

        def read(addresses):
            return flat.index_select(0, addresses.flatten()).reshape(*addresses.shape, channels).movedim(-1, 1)
    else:
        flat, colour = image.view(-1), colour.to(torch.int32)

        def read(addresses):
            bands = colour[..., None] if addresses.ndim == 4 else colour
            addresses = addresses*channels+bands
            return flat.index_select(0, addresses.flatten()).reshape(batch, 1, *addresses.shape[1:])

    centre = read(base+iy[..., 1]*width+ix[..., 1])
    result = centre.clone()
    for row in range(4):
        addresses = (base+iy[..., row]*width)[..., None]+ix
        taps = read(addresses)
        result += ((taps-centre[..., None])*wx[:, None]).sum(-1)*wy[:, None, ..., row]
    return result


def cubic_neighbourhoods(image):
    """Materialize a clamped 4x4 neighbourhood around each integer centre."""
    padded = torch.nn.functional.pad(image, (1, 2, 1, 2), mode="replicate")
    taps = padded.unfold(-2, 4, 1).unfold(-2, 4, 1).contiguous().view(-1, 4, 4)
    return taps, image.shape


def cubic_unfolded(prepared, x, y, colour):
    neighbourhoods, (batch, channels, height, width) = prepared
    ix, wx = _cubic_axis(x, width, torch.int32)
    iy, wy = _cubic_axis(y, height, torch.int32)
    centres = iy[..., 1]*width+ix[..., 1]
    bands = torch.arange(batch*channels, device=x.device, dtype=torch.int32).reshape(batch, channels)
    if colour is None:
        addresses = centres[:, None]+(bands*(height*width))[..., None, None]
    else:
        addresses = centres[:, None]+((bands[:, :1, None]+colour.to(torch.int32))*(height*width))[:, None]
    taps = neighbourhoods.index_select(0, addresses.flatten()).reshape(*addresses.shape, 4, 4)
    return _cubic_reduce(taps, wx, wy)


def cubic_separable(image, x, y, colour, *, groups):
    """Reuse horizontal interpolation on a Cartesian grid for each batch/frame."""
    batch, channels, height, width = image.shape
    x, y = x.unflatten(1, (groups, -1)), y.unflatten(1, (groups, -1))
    ix, wx = _cubic_axis(x[:, :, 0], width, torch.int64)
    iy, wy = _cubic_axis(y[..., 0], height, torch.int64)
    minimum, maximum = torch.aminmax(iy)
    start, stop = torch.stack((minimum, maximum+1)).tolist()
    strip = image[:, None, :, start:stop].expand(-1, groups, -1, -1, -1)
    horizontal_index = ix.flatten(-2)[:, :, None, None].expand(-1, -1, channels, stop-start, -1)
    taps = strip.gather(-1, horizontal_index).unflatten(-1, (-1, 4))
    centre = taps[..., 1]
    horizontal = centre+((taps-centre[..., None])*wx[:, :, None, None]).sum(-1)
    vertical_index = (iy-start).flatten(-2)[:, :, None, :, None].expand(-1, -1, channels, -1, x.shape[-1])
    taps = horizontal.gather(-2, vertical_index).unflatten(-2, (-1, 4))
    centre = taps[..., 1, :]
    result = centre+((taps-centre[..., None, :])*wy[:, :, None, ..., None]).sum(-2)
    result = result.transpose(1, 2).flatten(2, 3)
    return result if colour is None else result.gather(1, colour[:, None])


def cubic_inputs(size, batch, kind, device, seed):
    """Model production stripe shapes, frame locality and Bayer phase without dataset I/O."""
    config = SimulatorConfig(native_size=size)
    observed = config.observed_size
    render = kind.startswith("render")
    translation = kind.endswith("-translation")
    tail = kind.endswith("-tail")
    rows = (observed % 64 or 64) if tail else min(64, observed)
    source_side = 2*config.source_side if render else 4*observed
    channels = 6 if kind.startswith("render-event") else 3
    points_y, points_x = (2*rows+15, 2*observed+15) if render else (64, 2*observed)
    groups = 7 if render else 56
    generator = torch.Generator(device=device).manual_seed(seed)
    image = torch.rand((batch, channels, source_side, source_side), generator=generator, device=device,
                       dtype=torch.float32)
    if channels == 6:
        image[:, 3:] -= image[:, :3]
    offset = torch.rand((batch, groups, 2, 1, 1), generator=generator, device=device, dtype=torch.float32)*8-4
    qx = torch.arange(points_x, device=device, dtype=torch.float32)[None, None, None, :]*2
    qy = torch.arange(points_y, device=device, dtype=torch.float32)[None, None, :, None]*2
    top = observed-rows if tail else (observed-rows)//2
    if render:
        # Keep edge and interior queries at the fractional phases of the sensor lattice.
        margin = (source_side-4*observed)//2-15
        x, y = qx+margin+offset[:, :, 0], qy+margin+4*top+offset[:, :, 1]
        if not translation:
            x, y = x+.013*qy, y-.011*qx
        colour = None
    else:
        query_x, query_y = qx-1, qy+4*top-1
        dx, dy = offset[:, :, 0], offset[:, :, 1]
        if not translation:
            dx, dy = dx+.004*query_y, dy-.002*query_x
        px, py = ((query_x+dx)/4).round(), ((query_y+dy)/4).round()
        phase = (py.to(torch.long)%2)*2+px.to(torch.long)%2
        phase_colours = torch.tensor((0, 1, 1, 2), device=device)
        colour = phase_colours[phase].reshape(batch, -1, points_x)
        x, y = 4*px-dx+.7, 4*py-dy-.9
    shape = (batch, groups, points_y, points_x)
    return image, x.expand(shape).reshape(batch, -1, points_x), y.expand(shape).reshape(batch, -1, points_x), colour, groups


def _cubic_candidate_measure(prepare, sample, inputs, reference, device, warmups, repeats):
    cuda = device.type == "cuda"
    common = torch.cuda.memory_allocated(device) if cuda else None
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for repeat in range(warmups+repeats):
        if cuda:
            events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            stream = torch.cuda.current_stream(device)
            events[0].record(stream)
        else:
            start = time.perf_counter()
        prepared = prepare(inputs[0])
        if cuda:
            events[1].record(stream)
        else:
            prepared_at = time.perf_counter()
        actual = sample(prepared, *inputs[1:])
        if cuda:
            events[2].record(stream)
            events[2].synchronize()
            costs = [events[j].elapsed_time(events[j+1]) for j in range(2)]
        else:
            costs = [(prepared_at-start)*1000, (time.perf_counter()-prepared_at)*1000]
        if repeat >= warmups:
            times.append(costs)
        if repeat != warmups+repeats-1:
            del actual, prepared
    peak = torch.cuda.max_memory_allocated(device) if cuda else None
    reserved = torch.cuda.max_memory_reserved(device) if cuda else None
    delta = torch.zeros((), device=device)
    scale = torch.zeros_like(delta)
    for top in range(0, reference.shape[-2], 128):
        chunk = reference[..., top:top+128, :]
        other = actual[..., top:top+128, :]
        delta = torch.maximum(delta, (other-chunk).abs().amax())
        scale = torch.maximum(scale, chunk.abs().amax())
    max_abs, scale = torch.stack((delta, scale)).tolist()
    relative = max_abs/max(scale, torch.finfo(reference.dtype).tiny)
    prep_ms, query_ms = np.median(times, axis=0).tolist()
    return dict(prepare_ms=prep_ms, query_ms=query_ms, cold_ms=float(np.median(np.sum(times, axis=1))),
                peak_allocated_mib=None if peak is None else peak/2**20,
                peak_extra_mib=None if peak is None else (peak-common)/2**20,
                peak_reserved_mib=None if reserved is None else reserved/2**20,
                max_abs=max_abs if math.isfinite(max_abs) else None,
                relative=relative if math.isfinite(relative) else None,
                within_roundoff=math.isfinite(relative) and relative <= 2e-6)


def cubic_benchmark_case(size, batch, kind, device, seed, warmups, repeats):
    from n7.simulate import _sample_cubic

    *inputs, groups = cubic_inputs(size, batch, kind, device, seed)
    image, x, y, colour = inputs
    if image.numel() > 2**31:
        raise ValueError("cubic-bench shape exceeds the int32 indexing range")
    reference = _sample_cubic(*inputs)
    synchronize(device)
    identity = lambda image: image
    nhwc = lambda image: image.permute(0, 2, 3, 1).contiguous()
    candidates = [
        ("baseline", identity, _sample_cubic),
        ("gather16_nchw_i64", identity, partial(cubic_gather16, int32=False)),
        ("gather16_nchw_i32", identity, cubic_gather16),
        ("gather16_nhwc_i32", nhwc, partial(cubic_gather16, nhwc=True)),
        ("rows_nhwc_i32", nhwc, cubic_rows_nhwc),
        ("unfold_i32", cubic_neighbourhoods, cubic_unfolded),
        ("gather16_nhwc_fp16", lambda image: nhwc(image).half(), partial(cubic_gather16, nhwc=True)),
    ]
    if kind.endswith("-translation"):
        grid_x, grid_y = (value.unflatten(1, (groups, -1)) for value in (x, y))
        if not (torch.equal(grid_x, grid_x[:, :, :1].expand_as(grid_x))
                and torch.equal(grid_y, grid_y[..., :1].expand_as(grid_y))):
            raise ValueError("separable case needs exact Cartesian coordinates")
        candidates.append(("separable", identity, partial(cubic_separable, groups=groups)))
    results = []
    for name, prepare, sample in candidates:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        try:
            row = _cubic_candidate_measure(prepare, sample, inputs, reference, device, warmups, repeats)
        except torch.OutOfMemoryError as error:
            row = dict(status="oom", error=str(error))
        except NotImplementedError as error:
            row = dict(status="unsupported", error=str(error))
        row.update(candidate=name, preserves_fp32_source=name != "gather16_nhwc_fp16")
        results.append(row)
    baseline = results[0].get("query_ms")
    stripe_rows = 32 if colour is not None else 64
    reused_calls = math.ceil((size+32)/stripe_rows)
    for row in results:
        if baseline is not None and "query_ms" in row:
            row["query_speedup"] = baseline/max(row["query_ms"], 1e-12)
            row["prepare_amortized_query_ms"] = row["query_ms"]+row["prepare_ms"]/reused_calls
    return dict(core=size, batch=batch, kind=kind, device=str(device), seed=seed, warmups=warmups, repeats=repeats,
                clock="CUDA/HIP stream events" if device.type == "cuda" else "wall time",
                accelerator=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                torch_version=torch.__version__, hip_version=torch.version.hip,
                inputs="synthetic FP32 source and frame-local coordinates with production stripe dimensions",
                image_shape=list(image.shape), query_shape=list(x.shape), groups=groups,
                prepared_source_reuse_calls=reused_calls,
                coloured=colour is not None, threads=torch.get_num_threads(), candidates=results)


CUBIC_BENCH_KINDS = ("render", "render-tail", "render-event", "render-event-tail", "render-translation",
                     "reference", "reference-translation")


def cubic_benchmark_command(args):
    device = torch.device(args.device)
    if device.type == "mps" or device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("cubic-bench needs CPU or an available CUDA/HIP device")
    if (args.size is None) != (args.batch is None):
        raise ValueError("provide both --size and --batch, or use the training shapes")
    shapes = [(args.size, args.batch)] if args.size is not None else [(256, 16), (512, 8)]
    kinds = args.kind or CUBIC_BENCH_KINDS
    report = []
    for size, batch in shapes:
        for kind in kinds:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            try:
                row = cubic_benchmark_case(size, batch, kind, device, args.seed, args.warmups, args.repeats)
            except torch.OutOfMemoryError as error:
                row = dict(core=size, batch=batch, kind=kind, status="oom", error=str(error))
            print(json.dumps(row, sort_keys=True, allow_nan=False), flush=True)
            report.append(row)
            if args.report:
                temporary_json(args.report, report)
    return int(any("error" in row or "error" in row["candidates"][0] for row in report))


def frontend_accuracy(measured, truth, selected, *, nonrigid=False):
    """Known-truth endpoint and per-frame bias gate, independent of confidence.

    Median displacement-vector error defines robust systematic frame bias;
    means and P95 are also reported. Nonrigid tolerances (.25/.15 native px)
    allow 16px block motion to approximate a field with 32px knots. They are
    engineering allowances, not a refit of the registration error model.
    """
    measured, truth = np.asarray(measured), np.asarray(truth)
    if measured.shape != truth.shape or measured.ndim != 4 or selected.shape != truth.shape[1:3] or not selected.any():
        raise ValueError("frontend accuracy requires matching seven-frame node arrays and nonempty textured selection")
    error = measured[1:, selected]-truth[1:, selected]
    lengths = np.linalg.norm(error, axis=-1)
    median_bias = np.median(error, axis=1)
    mean_bias = error.mean(1)
    median, p95 = float(np.median(lengths)), float(np.quantile(lengths, .95))
    bias = float(max(np.linalg.norm(median_bias, axis=-1).max(), np.linalg.norm(mean_bias, axis=-1).max()))
    median_limit, bias_limit = (.25, .15) if nonrigid else (.1, .05)
    return dict(median_epe=median, p95_epe=p95, frame_median_bias=median_bias.tolist(),
                frame_mean_bias=mean_bias.tolist(), max_frame_bias=bias, blocks=int(selected.sum()),
                median_limit=median_limit, bias_limit=bias_limit,
                wrong_sign_median=float(np.median(np.linalg.norm(-measured[1:, selected]-truth[1:, selected], axis=-1))),
                half_pixel_median=float(np.median(np.linalg.norm(measured[1:, selected]+.5-truth[1:, selected], axis=-1))),
                passed=bool(np.isfinite(lengths).all() and median < median_limit and bias < bias_limit))


def large_command(args):
    """Actual native frontend EPE checks for four >=1024-native motion cases.

    A resized clean RGB proxy supplies texture for the geometry check.
    No capture/K7 pixels are targets. All exchange payloads are deleted even
    after a failed frontend gate. Low-noise RAW is generated by the same chain.
    """
    import resource
    import shutil
    import tempfile
    if args.frontend:
        burst_tools()
        from measurements.registration_error import run_frontend

    if args.size < 1024:
        raise ValueError("large correctness checks require at least 1024 native pixels")
    base = SimulatorConfig(native_size=args.size, context=0, full_size=(args.size,)*2,
                           scene_family="natural", camera_response=False,
                           exposure_ev=0., night_probability=0., hdr_probability=0., deep_dark_probability=0.,
                           occlusion_probability=0., reference_event_probability=0., registration_provider="ideal",
                           psf_sigma=(.3, .3), colour_shift_std=0., smear=False, noise_jitter=(.01, .01),
                           prnu_std=0., quantize=False)
    dataset = natural_sources(args, base.source_side, resize=True)
    source, linear = natural_batch(dataset, [0], args.device)
    original = tuple(source.shape[-2:])
    if original != (base.source_side,)*2:
        source = torch.nn.functional.interpolate(source, size=(base.source_side,)*2,
                                                mode="bicubic", align_corners=False, antialias=True).clamp_(0, 1)
    work = args.report.parent if args.report else WORK
    work.mkdir(parents=True, exist_ok=True)
    print(f"大幅面正确性：源=[{original[0]},{original[1]}] → {base.source_side}²，native={args.size}²。", flush=True)
    print("强纹理=参考干净结构最高四分位，排除外侧32原生像素；不按前端置信度筛选。")
    print("刚性：median EPE<.10且每支持帧中位/均值误差向量模<.05；非刚性放宽为.25/.15，P95完整报告。")
    report, failures = [], 0
    diagnostics = []
    translation_blocks = None
    for label, mode, nonrigid in (("translation", "spread", False), ("rotation", "rotation", False),
                                   ("jump", "jump7", False), ("nonrigid", "spread", True)):
        config = replace(base, motion_mode=mode, nonrigid_probability=float(nonrigid))
        simulator = N7Simulator(config)
        if nonrigid:
            simulator.motion_calibration["nonrigid"]["strong_probability"] = 1.
        synchronize(torch.device(args.device))
        begin = time.perf_counter()
        capture = simulator.capture(source, seed=[args.seed], source_linear=linear)
        synchronize(torch.device(args.device))
        print(f"{label}: 采集 {time.perf_counter()-begin:.4f}s RAW={tuple(capture['raw'].shape)}", flush=True)
        row = dict(case=label)
        if args.frontend:
            arrays = {k: capture[k][0].cpu().numpy() for k in ("raw", "kinds", "noise_alpha", "noise_beta", "cfa")}
            directory = Path(tempfile.mkdtemp(prefix="native-"+label+"-", dir=work))
            try:
                begin = time.perf_counter()
                native, _, output = run_frontend(arrays, directory, args.build)
                print(f"{label}: 真实Mac前端 {time.perf_counter()-begin:.4f}s；{output}", flush=True)
                texture = capture["structure"]["strength"][0].cpu().numpy()
                core = np.ones(texture.shape, bool)
                core[:2] = core[-2:] = False
                core[:, :2] = core[:, -2:] = False
                selected = core & (texture >= np.quantile(texture[core], .75))
                if label == "translation":
                    translation_blocks = selected
                truth = capture["flow_true"][0].cpu().numpy()
                row.update(frontend_accuracy(native["flow"], truth, selected, nonrigid=nonrigid))
                if nonrigid:
                    moving = capture["registration_conditions"]["local_motion_rms"][0, 1:].mean(0).cpu().numpy() > .1
                    if (selected & moving).any():
                        row["moving_subset"] = frontend_accuracy(native["flow"], truth, selected & moving, nonrigid=True)
                sample = simulator.assemble(capture, provider="external", flow=native["flow"][None], reliability=native["reliability"][None])
                assert torch.equal(sample["raw"], capture["raw"]) and torch.equal(sample["kinds"], capture["kinds"])
                np.testing.assert_array_equal(sample["flow"][0].cpu().numpy(), native["flow"])
                np.testing.assert_array_equal(sample["reliability"][0].cpu().numpy(), native["reliability"])
                print(json.dumps(row, ensure_ascii=False, sort_keys=True), flush=True)
                print(f"{label}: {'通过' if row['passed'] else '不过'}；外部数组/RAW/kinds逐位核验通过。", flush=True)
                failures += not row["passed"]
                del sample
            finally:
                shutil.rmtree(directory)
        else:
            print(label+": 未调用真实前端，只完成容量检查；没有EPE通过结论。", flush=True)
        report.append(row)
        del capture
    if args.frontend and args.diagnostics:
        print("前端偏置实验：沿用translation的seed与纹理块，分别关闭颜色位移、拖影、逐色PSF差别，扫描整体亚像素相位。")
        variants = (
            ("baseline", {}, (0., 0.)),
            ("no_colour_shift", dict(colour_shift_std=0.), (0., 0.)),
            ("no_smear", dict(smear=False), (0., 0.)),
            ("no_psf_colour", {}, (0., 0.)),
            ("all_off", dict(colour_shift_std=0., smear=False), (0., 0.)),
            *(("phase", {}, phase) for phase in ((0., 0.), (.125, 0.), (.25, 0.), (.375, .125), (.5, 0.))))

        class SharedGreenPsf(N7Simulator):
            def parameters(self, *args, **kwargs):
                parameters = super().parameters(*args, **kwargs)
                parameters["psf_sigma"] = parameters["psf_sigma"][:, 1:2].expand(-1, 3)
                return parameters

        diagnostic_base = replace(base, motion_mode="spread", nonrigid_probability=0.,
                                  psf_sigma=(.18, .58), colour_shift_std=.06, smear=True)
        for label, options, phase in variants:
            config = replace(diagnostic_base, render_phase=phase, **options)
            factory = SharedGreenPsf if label in ("no_psf_colour", "all_off") else N7Simulator
            simulator = factory(config)
            capture = simulator.capture(source, seed=[args.seed], source_linear=linear)
            arrays = {k: capture[k][0].cpu().numpy() for k in ("raw", "kinds", "noise_alpha", "noise_beta", "cfa")}
            directory = Path(tempfile.mkdtemp(prefix="native-diagnostic-"+label+"-", dir=work))
            try:
                begin = time.perf_counter()
                native, _, _ = run_frontend(arrays, directory, args.build)
                truth = capture["flow_true"][0].cpu().numpy()
                row = frontend_accuracy(native["flow"], truth, translation_blocks)
                row.update(experiment=label, phase=list(phase), frontend_seconds=time.perf_counter()-begin)
                diagnostics.append(row)
                print("诊断 "+json.dumps(row, ensure_ascii=False, sort_keys=True), flush=True)
            finally:
                shutil.rmtree(directory)
            del capture
    maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mib = maximum/(2**20 if sys.platform == "darwin" else 2**10)
    print(f"父进程峰值RSS={mib:.2f} MiB；不保留逐帧证据；前端失败情形={failures}。")
    if args.report:
        temporary_json(args.report, dict(cases=report, diagnostics=diagnostics))
    return int(failures != 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    natural_commands = ("distribution", "sweep", "attribute-censoring", "benchmark", "large")
    summary_commands = ("distribution", "sweep", "attribute-censoring")
    for name, function in (("motion", motion_command), ("camera", camera_command), ("bias", bias_command), ("highlights", highlights_command),
                            ("counts", counts_command), ("noise", noise_command), ("labels", labels_command), ("real-summary", real_summary_command),
                            ("distribution", distribution_command), ("sweep", sweep_command),
                            ("attribute-censoring", attribute_censoring_command),
                            ("benchmark", benchmark_command), ("cubic-bench", cubic_benchmark_command),
                            ("large", large_command)):
        command = commands.add_parser(name, allow_abbrev=False)
        command.set_defaults(function=function)
        command.add_argument("--seed", type=int, default=71053)
        command.add_argument("--recipe", choices=("default", "stress"), default="default")
        command.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
        command.add_argument("--batch", type=int, default=None if name in ("benchmark", "cubic-bench") else 8 if name in (*summary_commands, "noise") else 4)
        command.add_argument("--size", type=int, default={"large": 2048, "bias": 64, "highlights": 128, "labels": 64}.get(name))
        command.add_argument("--bursts", type=int, default=64 if name in ("bias", "highlights", "labels") else 256)
        if name == "highlights":
            command.add_argument("--protocol", type=Path)
        command.add_argument("--count", type=int, default={"counts": 10000, "attribute-censoring": 512}.get(name, 32))
        command.add_argument("--report", type=Path)
        command.add_argument("--output", type=Path, help="report directory when N7_CHECK_OUTPUT is unset")
        if name in ("motion", "noise", "real-summary"):
            command.add_argument("--evidence", type=Path, default=None)
        if name in ("motion", "camera"):
            command.add_argument("--write", action="store_true")
        if name == "real-summary":
            command.add_argument("--write", type=Path, help="summary JSON path")
        if name in ("noise", "real-summary", *summary_commands):
            command.add_argument("--remeasure-noise", action="store_true")
        if name in natural_commands:
            source = command.add_mutually_exclusive_group()
            source.add_argument("--sources", type=Path, help="clean PNG source directory")
            source.add_argument("--data", type=Path, help="root for the mixed source manifest")
            command.add_argument("--mixed-manifest", type=Path)
            command.add_argument("--partition", choices=("train", "valid", "test"), default="valid")
        if name in summary_commands:
            real = command.add_mutually_exclusive_group()
            real.add_argument("--real-summary", type=Path)
            real.add_argument("--evidence", type=Path)
        if name in ("distribution", "sweep"):
            command.add_argument("--ordinary-min", type=int, default=512,
                                 help="minimum ordinary natural bursts in each day/night regime")
        if name == "distribution":
            command.add_argument("--noise-report", type=Path, help="reuse a noise command report only after provenance checks")
        if name == "sweep":
            command.add_argument("--set", action="append", required=True, metavar="NAME=VALUE[,VALUE...]")
        if name == "benchmark":
            command.add_argument("--repeats", type=int, default=3)
            command.add_argument("--profile", action="store_true", help="time sub-stages and trace runtime waits/transfers")
            command.add_argument("--training-shapes", action="store_true", help="only run core 256 x B16 and core 512 x B8")
            command.add_argument("--render-stripe-rows", type=int, help="override native rows processed at once")
            command.add_argument("--label-stripe-cells", type=int, help="override half-density cell rows processed at once")
            command.add_argument("--timing-registration-calibration", type=Path,
                                 help="profile with this v2 file; the report carries no acceptance status")
            command.add_argument("--strict-determinism", action="store_true",
                                 help="run with torch deterministic algorithms enabled")
        if name == "cubic-bench":
            command.add_argument("--repeats", type=int, default=5)
            command.add_argument("--warmups", type=int, default=2)
            command.add_argument("--kind", action="append", choices=CUBIC_BENCH_KINDS)
        if name == "large":
            command.add_argument("--frontend", action="store_true")
            command.add_argument("--diagnostics", action="store_true", help="add optical ablations and phase scan")
            command.add_argument("--build", type=Path, default=ROOT.parent/"GlassCam-SR-Context/tools/route_b/native/build")
    args = parser.parse_args()
    if (min(args.count, args.bursts, getattr(args, "repeats", 1)) < 1
            or getattr(args, "warmups", 0) < 0
            or args.batch is not None and args.batch < 1
            or args.size is not None and (args.size < 16 or args.size % 16)):
        parser.error("positive counts and size divisible by 16 required")
    if args.command in ("distribution", "sweep") and args.ordinary_min < (1 if args.command == "sweep" else 0):
        parser.error("invalid --ordinary-min")
    job = os.environ.get("N7_CHECK_OUTPUT")
    output = job or args.output
    try:
        args.report = artifact_path(args.report, output, args.command+".json")
        if args.command in natural_commands:
            if (args.data is None) != (args.mixed_manifest is None):
                raise ValueError("--data and --mixed-manifest must be supplied together")
            if job and not (args.data or args.sources):
                raise ValueError("check jobs require explicit --sources or --data/--mixed-manifest")
        if args.command in summary_commands and args.remeasure_noise and args.evidence is None:
            raise ValueError("--remeasure-noise requires explicit --evidence")
        if args.command in ("motion", "noise") and args.evidence is None and not job:
            args.evidence = Path("/tmp/n7-evidence")
        if args.command == "real-summary":
            if args.evidence is None:
                raise ValueError("real-summary requires --evidence")
            args.write = artifact_path(args.write or args.report, output, "real-summary.json")
            if args.write is None:
                raise ValueError("real-summary requires --write, --report or --output")
        if args.command in ("motion", "camera") and job and args.write:
            raise ValueError("calibration writes are local only")
        if (args.command == "motion" or args.command == "noise" and args.remeasure_noise) and args.evidence is None:
            raise ValueError("this command requires explicit --evidence")
        if args.command == "large" and (args.diagnostics and not args.frontend or args.frontend and sys.platform != "darwin"):
            raise ValueError("Metal --frontend requires macOS; --diagnostics requires --frontend")
        threads = os.environ.get("OMP_NUM_THREADS") or os.environ.get("SLURM_CPUS_PER_TASK")
        if threads:
            torch.set_num_threads(int(threads))
    except ValueError as error:
        parser.error(str(error))
    with torch.inference_mode():
        if not getattr(args, "strict_determinism", False):
            return args.function(args)
        previous = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            return args.function(args)
        finally:
            torch.use_deterministic_algorithms(previous, warn_only=warn_only)


if __name__ == "__main__":
    raise SystemExit(main())
