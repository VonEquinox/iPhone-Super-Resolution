#!/usr/bin/env python3
"""Export canonical N7V5 EMA weights to GlassCam FP16 binary format and generate
stage-by-stage PyTorch numerical parity fixtures.

Run from the public repository root with the original Release checkpoint:
    python3 -B tools/original-export/export_n7v5.py --checkpoint weights/step-00008624.pt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SR_NEXT_ROOT = ROOT / "research"
DEFAULT_CHECKPOINT = ROOT / "weights/step-00008624.pt"
EXPECTED_CHECKPOINT_SHA256 = (
    "0bb336fc8801f21de935233746ad80c90a80e90bb383e6aff49d23b68530ee08"
)
EXPECTED_CONTRACT = "n7-camera-linear-2x-v5"
EXPECTED_STEP = 8624
EXPECTED_TENSOR_COUNT = 184
EXPECTED_PARAM_COUNT = 14_953_214
MAGIC = b"N7V5"
FORMAT_VERSION = 1
ALIGNMENT = 64

DEFAULT_OUTPUT_DIR = ROOT / "out-export/weights"
DEFAULT_PARITY_DIR = ROOT / "out-export/parity"

if str(SR_NEXT_ROOT) not in sys.path:
    sys.path.insert(0, str(SR_NEXT_ROOT))

from n7.infer import predict_tiled, tiling_requirements  # noqa: E402
from n7.normalize import apply_residual, normalize  # noqa: E402
from n7.pipeline import (  # noqa: E402
    CONTRACT,
    N7Pipeline,
    fit_robust_flow_model,
    frame_inputs,
    load_checkpoint,
)
from n7.unfold import fill, unfold  # noqa: E402


def align_up(value: int, alignment: int = ALIGNMENT) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def export_weights(
    checkpoint_path: Path,
    output_dir: Path,
) -> dict:
    """Verify source checkpoint and export EMA weights into N7V5 v1 FP16 binary + manifest.json."""
    print(f"[export] Hashing source checkpoint: {checkpoint_path}")
    actual_sha = sha256_file(checkpoint_path)
    if actual_sha != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError(
            f"Checkpoint SHA-256 mismatch: got {actual_sha}, expected {EXPECTED_CHECKPOINT_SHA256}"
        )

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    contract = state.get("contract")
    step = state.get("step")
    if contract != EXPECTED_CONTRACT:
        raise RuntimeError(f"Unexpected contract: {contract!r}")
    if step != EXPECTED_STEP:
        raise RuntimeError(f"Unexpected step: {step!r}")

    ema = state.get("ema")
    if not isinstance(ema, dict):
        raise RuntimeError("Checkpoint does not contain dict state['ema']")

    # Cross-check against canonical N7Pipeline instantiation.
    model, _ = load_checkpoint(checkpoint_path, device="cpu", weights="ema")
    model_keys = list(model.state_dict().keys())
    ema_keys = list(ema.keys())
    if ema_keys != model_keys:
        raise RuntimeError(
            f"EMA key ordering/set mismatch vs N7Pipeline.state_dict() ({len(ema_keys)} vs {len(model_keys)})"
        )
    if len(ema_keys) != EXPECTED_TENSOR_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_TENSOR_COUNT} tensors, got {len(ema_keys)}"
        )

    total_params = sum(int(t.numel()) for t in ema.values())
    if total_params != EXPECTED_PARAM_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_PARAM_COUNT} params, got {total_params}"
        )

    frame_check_params = sum(
        int(t.numel()) for k, t in ema.items() if k.startswith("frame_check.")
    )
    prior_params = sum(
        int(t.numel()) for k, t in ema.items() if k.startswith("prior.")
    )
    if frame_check_params + prior_params != total_params:
        raise RuntimeError("Unexpected tensor prefix outside frame_check./prior.")

    # Build aligned FP16 payload.
    payload_parts: list[bytes] = []
    rel_tensors: list[dict] = []
    cursor = 0
    max_abs_fp16_err = 0.0
    max_abs_weight = 0.0
    for name in ema_keys:
        t_orig = ema[name]
        t_f32 = t_orig.detach().cpu().to(torch.float32).contiguous()
        if not torch.isfinite(t_f32).all():
            raise RuntimeError(f"Non-finite FP32 value in tensor {name}")
        t_f16 = t_f32.to(torch.float16).contiguous()
        if not torch.isfinite(t_f16).all():
            raise RuntimeError(f"Non-finite FP16 value after cast in tensor {name}")

        err = float((t_f16.float() - t_f32).abs().max().item())
        max_abs_fp16_err = max(max_abs_fp16_err, err)
        max_abs_weight = max(max_abs_weight, float(t_f32.abs().max().item()))

        if cursor % ALIGNMENT != 0:
            pad_len = ALIGNMENT - (cursor % ALIGNMENT)
            payload_parts.append(b"\x00" * pad_len)
            cursor += pad_len

        arr_f16 = np.ascontiguousarray(t_f16.numpy(), dtype="<f2")
        raw_bytes = arr_f16.tobytes()
        expected_nbytes = int(t_f32.numel()) * 2
        if len(raw_bytes) != expected_nbytes:
            raise RuntimeError(
                f"Byte length mismatch for {name}: {len(raw_bytes)} vs {expected_nbytes}"
            )

        rel_tensors.append(
            {
                "name": name,
                "dtype": "float16",
                "shape": [int(dim) for dim in t_f32.shape],
                "rel_offset": cursor,
                "nbytes": expected_nbytes,
            }
        )
        payload_parts.append(raw_bytes)
        cursor += expected_nbytes

    payload = b"".join(payload_parts)
    payload_sha = sha256_bytes(payload)

    # Fixed-point iteration for self-consistent payload_offset and file-relative offsets.
    payload_offset = ALIGNMENT
    json_bytes = b""
    for _ in range(16):
        header_obj = {
            "contract": EXPECTED_CONTRACT,
            "source_checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
            "source_step": EXPECTED_STEP,
            "source_key": "ema",
            "payload_offset": payload_offset,
            "payload_sha256": payload_sha,
            "tensors": [
                {
                    "name": entry["name"],
                    "dtype": entry["dtype"],
                    "shape": entry["shape"],
                    "offset": payload_offset + entry["rel_offset"],
                    "nbytes": entry["nbytes"],
                }
                for entry in rel_tensors
            ],
        }
        json_bytes = json.dumps(
            header_obj, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        needed = align_up(16 + len(json_bytes), ALIGNMENT)
        if needed == payload_offset:
            break
        payload_offset = needed
    else:
        raise RuntimeError("Failed to converge payload_offset fixed point")

    header_pad_len = payload_offset - (16 + len(json_bytes))
    assert header_pad_len >= 0 and payload_offset % ALIGNMENT == 0

    output_dir.mkdir(parents=True, exist_ok=True)
    bin_path = output_dir / "n7v5-m-ema-fp16.bin"
    tmp_bin_path = output_dir / ".n7v5-m-ema-fp16.bin.tmp"
    with tmp_bin_path.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<III", FORMAT_VERSION, len(json_bytes), 0))
        f.write(json_bytes)
        if header_pad_len:
            f.write(b"\x00" * header_pad_len)
        f.write(payload)
    tmp_bin_path.replace(bin_path)

    file_size = bin_path.stat().st_size
    file_sha = sha256_file(bin_path)

    # Verify the exported binary by parsing it completely from disk.
    verify_exported_binary(bin_path, ema)

    manifest = {
        "contract": EXPECTED_CONTRACT,
        "model": "N7-M v5",
        "format_version": FORMAT_VERSION,
        "weights_file": bin_path.name,
        "weights_bytes": file_size,
        "weights_sha256": file_sha,
        "header_json_bytes": len(json_bytes),
        "payload_offset": payload_offset,
        "payload_bytes": len(payload),
        "payload_sha256": payload_sha,
        "alignment_bytes": ALIGNMENT,
        "dtype": "float16",
        "endianness": "little",
        "tensor_count": len(ema_keys),
        "parameter_count": total_params,
        "frame_check_parameter_count": frame_check_params,
        "prior_parameter_count": prior_params,
        "source_checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "source_step": EXPECTED_STEP,
        "source_key": "ema",
        "model_config": state["model_config"],
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(
        f"[export] Wrote {bin_path} ({file_size:,} bytes, SHA-256={file_sha})\n"
        f"[export] payload_offset={payload_offset}, payload_bytes={len(payload):,}, "
        f"payload_sha256={payload_sha}\n"
        f"[export] max_abs_weight={max_abs_weight:.6g}, max_abs_fp16_err={max_abs_fp16_err:.6g}"
    )
    return manifest


def load_binary_state_dict(bin_path: Path) -> tuple[dict, dict[str, torch.Tensor]]:
    """Independent reader for N7V5 v1 FP16 binary files."""
    data = bin_path.read_bytes()
    if len(data) < 16:
        raise ValueError("File too short")
    magic = data[0:4]
    version, json_len, reserved = struct.unpack("<III", data[4:16])
    if magic != MAGIC:
        raise ValueError(f"Bad magic: {magic!r}")
    if version != FORMAT_VERSION:
        raise ValueError(f"Bad version: {version}")
    if reserved != 0:
        raise ValueError(f"Non-zero reserved field: {reserved}")
    if 16 + json_len > len(data):
        raise ValueError("json_len exceeds file size")

    header = json.loads(data[16 : 16 + json_len].decode("utf-8"))
    payload_offset = int(header["payload_offset"])
    expected_payload_offset = align_up(16 + json_len, ALIGNMENT)
    if payload_offset != expected_payload_offset or payload_offset % ALIGNMENT != 0:
        raise ValueError(
            f"Bad payload_offset {payload_offset} vs expected {expected_payload_offset}"
        )
    if any(b != 0 for b in data[16 + json_len : payload_offset]):
        raise ValueError("Non-zero padding byte between JSON header and payload_offset")

    actual_payload_sha = sha256_bytes(data[payload_offset:])
    if actual_payload_sha != header["payload_sha256"]:
        raise ValueError(
            f"payload_sha256 mismatch: {actual_payload_sha} != {header['payload_sha256']}"
        )

    tensors: dict[str, torch.Tensor] = {}
    prev_end = payload_offset
    for entry in header["tensors"]:
        name = entry["name"]
        dtype = entry["dtype"]
        shape = tuple(entry["shape"])
        offset = int(entry["offset"])
        nbytes = int(entry["nbytes"])
        if dtype != "float16":
            raise ValueError(f"Unsupported dtype {dtype!r} for {name}")
        if offset % ALIGNMENT != 0:
            raise ValueError(f"Unaligned tensor offset {offset} for {name}")
        if offset < prev_end or offset + nbytes > len(data):
            raise ValueError(f"Invalid tensor span [{offset}, {offset + nbytes}) for {name}")
        if any(b != 0 for b in data[prev_end:offset]):
            raise ValueError(f"Non-zero inter-tensor padding before {name}")
        expected_nbytes = int(np.prod(shape, dtype=np.int64)) * 2
        if nbytes != expected_nbytes:
            raise ValueError(f"nbytes mismatch for {name}: {nbytes} vs {expected_nbytes}")
        arr = np.frombuffer(data, dtype="<f2", count=nbytes // 2, offset=offset).reshape(shape)
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite value read back for {name}")
        tensors[name] = torch.from_numpy(arr.copy())
        prev_end = offset + nbytes

    if prev_end != len(data):
        raise ValueError(f"Unexpected trailing bytes after last tensor: {len(data) - prev_end}")
    return header, tensors


def verify_exported_binary(bin_path: Path, reference_ema: dict[str, torch.Tensor]) -> None:
    header, loaded = load_binary_state_dict(bin_path)
    if header["contract"] != EXPECTED_CONTRACT:
        raise RuntimeError(f"Header contract mismatch: {header['contract']!r}")
    if header["source_checkpoint_sha256"] != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError("Header source_checkpoint_sha256 mismatch")
    if header["source_step"] != EXPECTED_STEP:
        raise RuntimeError("Header source_step mismatch")
    if header["source_key"] != "ema":
        raise RuntimeError("Header source_key mismatch")
    if list(loaded.keys()) != list(reference_ema.keys()):
        raise RuntimeError("Loaded tensor names/order mismatch")
    for name, ref in reference_ema.items():
        ref_f16 = ref.detach().cpu().to(torch.float32).to(torch.float16).contiguous()
        got = loaded[name]
        if tuple(got.shape) != tuple(ref_f16.shape):
            raise RuntimeError(f"Shape mismatch for {name}")
        if not torch.equal(got.view(torch.uint16), ref_f16.view(torch.uint16)):
            raise RuntimeError(f"Bitwise FP16 mismatch for {name}")
    print(f"[verify] Verified all {len(loaded)} tensors bitwise against EMA FP16 reference.")


def _eval_scene_rgb(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytic multi-frequency RGB scene on native coordinates (x, y) in [0, 64)."""
    xn = x / 64.0
    yn = y / 64.0

    # Smooth radiometric background ramp + mid/high-frequency ripples + slanted edges.
    ramp = 0.08 + 0.34 * (0.65 * xn + 0.35 * yn)
    wave_mid = 0.09 * np.sin(2.0 * math.pi * (2.5 * xn + 1.5 * yn + 0.13))
    wave_hi = 0.06 * np.cos(2.0 * math.pi * (9.0 * xn - 7.0 * yn))
    slanted_edge = 0.16 * np.tanh(12.0 * ((xn - 0.48) + 0.45 * (yn - 0.50)))
    fine_grid = 0.05 * np.sin(math.pi * x * 0.75) * np.cos(math.pi * y * 0.65)
    ring = 0.12 * np.exp(-((xn - 0.35) ** 2 + (yn - 0.68) ** 2) / 0.015) * np.cos(
        2.0 * math.pi * 6.0 * np.hypot(xn - 0.35, yn - 0.68)
    )

    r = ramp * 1.12 + wave_mid * 0.90 + wave_hi * 1.15 + slanted_edge * 0.85 + fine_grid + ring * 1.2
    g = ramp * 1.00 + wave_mid * 1.05 - wave_hi * 0.70 + slanted_edge * 1.00 - 0.8 * fine_grid + ring
    b = ramp * 0.86 - wave_mid * 0.80 + wave_hi * 0.95 + slanted_edge * 1.20 + 0.7 * fine_grid - ring * 0.8

    # Ensure well-behaved midtone baseline before special regions.
    r = np.clip(r, 0.02, 0.78)
    g = np.clip(g, 0.02, 0.78)
    b = np.clip(b, 0.02, 0.78)

    # 1. Shadow region (top-left): near zero so signed read noise produces negatives.
    shadow_mask = (y >= 3.5) & (y < 16.5) & (x >= 3.5) & (x < 18.5)
    r = np.where(shadow_mask, 0.0006 + 0.0012 * xn, r)
    g = np.where(shadow_mask, 0.0005 + 0.0010 * yn, g)
    b = np.where(shadow_mask, 0.0004 + 0.0008 * xn, b)

    # 2. Mixed-censor bright highlight (top-right): ~0.88..0.95 (uncensored in ref, censored in some supports).
    mixed_hi_mask = (y >= 6.0) & (y < 18.0) & (x >= 42.0) & (x < 56.0)
    r = np.where(mixed_hi_mask, 0.91 + 0.04 * np.sin(0.6 * x), r)
    g = np.where(mixed_hi_mask, 0.89 + 0.04 * np.cos(0.6 * y), g)
    b = np.where(mixed_hi_mask, 0.86 + 0.04 * np.sin(0.5 * (x + y)), b)

    # 3. Near-white uncensored bright edge (mid-right): sharp step near 0.98.
    near_white_mask = (y >= 22.0) & (y < 36.0) & (x >= 44.0) & (x < 58.0)
    step = (x + 0.3 * y) > 58.0
    r = np.where(near_white_mask, np.where(step, 0.985, 0.14), r)
    g = np.where(near_white_mask, np.where(step, 0.975, 0.16), g)
    b = np.where(near_white_mask, np.where(step, 0.960, 0.18), b)

    # 4. Fully saturated highlight (bottom-right): clipped above 1.0 in ref + all supports.
    sat_mask = (y >= 44.0) & (y < 58.0) & (x >= 44.0) & (x < 58.0)
    r = np.where(sat_mask, 1.00, r)
    g = np.where(sat_mask, 1.00, g)
    b = np.where(sat_mask, 1.00, b)

    return r.astype(np.float64), g.astype(np.float64), b.astype(np.float64)


def build_synth64_evidence() -> dict[str, np.ndarray]:
    """Build deterministic 7-frame 64x64 RGGB burst exercising every N7V5 branch."""
    rng = np.random.default_rng(20261205)
    F, H, W = 7, 64, 64
    Hc, Wc = H // 2, W // 2
    GH, GW = (H + 15) // 16, (W + 15) // 16  # 4, 4
    cfa = np.array([0, 1, 1, 2], dtype=np.uint32)  # RGGB

    # Realistic per-frame, per-phase noise parameters (distinct across frames & phases).
    base_alpha = np.array([2.2e-4, 1.6e-4, 1.75e-4, 2.5e-4], dtype=np.float64)
    base_beta = np.array([2.6e-6, 1.8e-6, 2.0e-6, 3.1e-6], dtype=np.float64)
    rel_exp = np.array([1.0, 0.994, 1.005, 0.997, 1.008, 0.992, 1.003], dtype=np.float64)
    noise_alpha = (base_alpha[None, :] / rel_exp[:, None]).astype(np.float32)
    noise_beta = (base_beta[None, :] / (rel_exp[:, None] ** 2)).astype(np.float32)

    # Build 4x4 flow grid (node i at 16*i + 7.5): smooth 6-DOF affine + localized outliers.
    gy = (16.0 * np.arange(GH) + 7.5 - 0.5 * H) / 64.0
    gx = (16.0 * np.arange(GW) + 7.5 - 0.5 * W) / 64.0
    yy_g, xx_g = np.meshgrid(gy, gx, indexing="ij")

    flow = np.zeros((F, GH, GW, 2), dtype=np.float32)
    # Per-support-frame (k0, k1, k2) affine flow in native pixels.
    affine_params = [
        ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),            # frame 0: reference
        ((0.42, -0.31), (0.55, -0.28), (0.24, 0.48)),    # frame 1: subpixel + mild shear/rot
        ((-0.73, 0.58), (-0.40, 0.62), (-0.52, -0.30)),  # frame 2: + outlier node
        ((1.15, 0.64), (0.80, 0.35), (-0.45, 0.70)),     # frame 3: >1 px shift + outlier
        ((-1.28, -0.82), (-0.65, -0.40), (0.58, -0.55)), # frame 4: + outlier node
        ((0.35, 1.08), (0.30, -0.75), (0.65, 0.25)),     # frame 5: border outlier
        ((-0.54, -1.12), (0.48, 0.50), (-0.36, 0.60)),   # frame 6: + outlier node
    ]
    for f in range(1, F):
        (k0x, k0y), (k1x, k1y), (k2x, k2y) = affine_params[f]
        flow[f, :, :, 0] = (k0x + k1x * xx_g + k2x * yy_g).astype(np.float32)
        flow[f, :, :, 1] = (k0y + k1y * xx_g + k2y * yy_g).astype(np.float32)

    # Inject strong localized flow outliers on select grid nodes to exercise Cauchy IRLS & flow_outlier.
    flow[2, 1, 2, :] += np.array([4.6, -3.4], dtype=np.float32)
    flow[3, 2, 1, :] += np.array([-3.8, 4.1], dtype=np.float32)
    flow[4, 3, 2, :] += np.array([5.2, 3.7], dtype=np.float32)
    flow[5, 0, 3, :] += np.array([-6.0, -4.5], dtype=np.float32)
    flow[5, 3, 0, :] += np.array([5.5, -5.0], dtype=np.float32)
    flow[6, 1, 1, :] += np.array([-4.4, 3.9], dtype=np.float32)

    # Spatially varying non-uniform reliability on 32x32 packed cells (frame 0 = 1.0).
    yc, xc = np.meshgrid(np.linspace(0.0, 1.0, Hc), np.linspace(0.0, 1.0, Wc), indexing="ij")
    reliability = np.ones((F, Hc, Wc), dtype=np.float32)
    for f in range(1, F):
        rel = (
            0.86
            - 0.22 * np.sin(math.pi * (xc + 0.17 * f)) ** 2
            - 0.18 * np.cos(math.pi * (yc - 0.21 * f)) ** 2
        )
        # Drop reliability around a local moving-object patch.
        patch = np.exp(-(((xc - (0.2 + 0.1 * f)) ** 2 + (yc - (0.3 + 0.08 * f)) ** 2) / 0.012))
        rel = np.clip(rel - 0.55 * patch, 0.10, 0.99)
        reliability[f] = rel.astype(np.float32)

    # Evaluate exact bilinear flow at every native pixel (x, y) matching n7.unfold.flow_at.
    py_grid, px_grid = np.meshgrid(
        np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij"
    )
    phase_grid = ((py_grid.astype(np.int64) % 2) * 2 + (px_grid.astype(np.int64) % 2))
    color_grid = cfa[phase_grid]  # 0=R, 1=G, 2=B

    raw = np.zeros((F, H, W), dtype=np.float32)
    kinds = np.zeros((F, H, W), dtype=np.uint8)

    # Use torch flow_at to evaluate exact inverse/forward positions consistently.
    flow_t = torch.from_numpy(flow)
    xx_t = torch.from_numpy(px_grid.astype(np.float32))
    yy_t = torch.from_numpy(py_grid.astype(np.float32))

    from n7.unfold import flow_at

    # Since flow maps reference (x, y) -> source (x + dx, y + dy), a source pixel at (xs, ys)
    # observes the scene at roughly (xs - dx, ys - dy) so warping source by +flow aligns back to ref!
    for f in range(F):
        shift = flow_at(flow_t[f : f + 1], xx_t, yy_t)[0].numpy().astype(np.float64)
        scene_x = px_grid - shift[..., 0]
        scene_y = py_grid - shift[..., 1]
        r, g, b = _eval_scene_rgb(scene_x, scene_y)

        # Add a small localized photometric motion residual on frame 2 & 4 so FrameCheck
        # sees real moving-object appearance disagreement in addition to flow outliers.
        if f in (2, 4):
            obj = (py_grid >= 20) & (py_grid < 32) & (px_grid >= 20) & (px_grid < 32)
            delta = 0.25 if f == 2 else -0.18
            r = np.where(obj, np.clip(r + delta, 0.0, 1.0), r)
            g = np.where(obj, np.clip(g - 0.6 * delta, 0.0, 1.0), g)
            b = np.where(obj, np.clip(b + 0.8 * delta, 0.0, 1.0), b)

        signal = np.where(color_grid == 0, r, np.where(color_grid == 1, g, b))
        a_map = noise_alpha[f, phase_grid].astype(np.float64)
        b_map = noise_beta[f, phase_grid].astype(np.float64)
        sigma = np.sqrt(np.maximum(a_map * np.maximum(signal, 0.0) + b_map, 1e-16))
        noisy = signal + rng.normal(0.0, 1.0, size=(H, W)) * sigma
        raw[f] = noisy.astype(np.float32)

    # --- Inject all pixel kinds (0, 1, 2, 3, 7) ---
    # 1A. Upper censored (kind=1) on support frames 2, 4, 6 over mixed-highlight region
    #     where ref (f=0) and supports (1, 3, 5) remain uncensored (kind=0) -> triggers censor_decay!
    mixed_hi = (py_grid >= 6) & (py_grid < 18) & (px_grid >= 42) & (px_grid < 56)
    for f in (2, 4, 6):
        kinds[f, mixed_hi] = 1
        raw[f, mixed_hi] = 1.015  # clipped highlight value

    # 1B. Upper censored (kind=1) on BOTH reference and all supports in saturated highlight patch.
    sat_hi = (py_grid >= 44) & (py_grid < 58) & (px_grid >= 44) & (px_grid < 58)
    for f in range(F):
        kinds[f, sat_hi] = 1
        raw[f, sat_hi] = 1.000

    # 2. Lower censored (kind=2) inside shadow region on ref and several support frames.
    lower_patch = (py_grid >= 5) & (py_grid < 13) & (px_grid >= 5) & (px_grid < 13)
    for f in (0, 1, 3, 5):
        kinds[f, lower_patch] = 2
        raw[f, lower_patch] = np.minimum(raw[f, lower_patch], 0.0).astype(np.float32)

    # 3 & 7. Invalid / repaired defect pixels (kind=3 and kind=7) on ref AND supports,
    #        with extreme sentinel RAW values so any code failing to exclude kind > 2 explodes!
    defect3_coords = [
        (0, 0, 0), (0, 1, 63), (0, 19, 27), (0, 33, 14), (0, 41, 38), (0, 62, 62),
        (1, 10, 22), (1, 28, 40), (2, 15, 31), (2, 48, 12),
        (3, 6, 48), (3, 35, 35), (4, 24, 10), (4, 52, 29),
        (5, 18, 50), (5, 40, 18), (6, 9, 37), (6, 55, 6),
    ]
    defect7_coords = [
        (0, 0, 62), (0, 63, 1), (0, 21, 15), (0, 37, 29), (0, 49, 21), (0, 12, 45),
        (1, 14, 34), (1, 46, 20), (2, 8, 49), (2, 39, 8),
        (3, 27, 51), (3, 58, 25), (4, 11, 17), (4, 45, 41),
        (5, 30, 19), (5, 60, 40), (6, 17, 28), (6, 50, 35),
    ]
    for f, y, x in defect3_coords:
        kinds[f, y, x] = 3
        raw[f, y, x] = 77.0
    for f, y, x in defect7_coords:
        kinds[f, y, x] = 7
        raw[f, y, x] = -42.0

    # Also mark a 6x6 region on frame 1 as defective (kind=3/7) so at least one packed cell
    # has zero valid bilinear support taps (exercises has_paired == False in frame_inputs!).
    for dy in range(6):
        for dx in range(6):
            y, x = 34 + dy, 8 + dx
            kinds[1, y, x] = 3 if ((dy + dx) % 2 == 0) else 7
            raw[1, y, x] = 88.0 if ((dy + dx) % 2 == 0) else -55.0

    return {
        "raw": raw,
        "kinds": kinds,
        "flow": flow,
        "reliability": reliability,
        "noise_alpha": noise_alpha,
        "noise_beta": noise_beta,
        "cfa": cfa,
    }


def save_raw_array(path: Path, arr: np.ndarray, dtype_str: str) -> dict:
    arr_c = np.ascontiguousarray(arr, dtype=np.dtype(dtype_str))
    data = arr_c.tobytes()
    path.write_bytes(data)
    info = {
        "path": path.name,
        "dtype": dtype_str,
        "shape": [int(s) for s in arr_c.shape],
        "nbytes": len(data),
        "sha256": sha256_bytes(data),
    }
    if np.issubdtype(arr_c.dtype, np.floating):
        if not np.isfinite(arr_c).all():
            raise RuntimeError(f"Non-finite values in parity tensor {path.name}")
        info["min"] = float(arr_c.min())
        info["max"] = float(arr_c.max())
        info["mean"] = float(arr_c.mean())
    else:
        info["min"] = int(arr_c.min())
        info["max"] = int(arr_c.max())
    return info


@torch.no_grad()
def generate_synth64_parity(
    checkpoint_path: Path,
    bin_path: Path,
    parity_dir: Path,
) -> dict:
    """Generate stage-by-stage golden FP32 & FP16 parity fixtures for synth64."""
    parity_dir.mkdir(parents=True, exist_ok=True)
    arrays_np = build_synth64_evidence()

    # Load canonical FP32 EMA model on CPU.
    model_fp32, state = load_checkpoint(checkpoint_path, device="cpu", weights="ema")
    model_fp32.eval()

    # Build FP16-weights model strictly from our exported n7v5-m-ema-fp16.bin!
    device_fp16 = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    _, bin_tensors = load_binary_state_dict(bin_path)
    options = dict(state["model_config"])
    net_cfg = dict(options.pop("network"))
    for k in ("widths", "encoder", "decoder"):
        net_cfg[k] = tuple(net_cfg[k])
    from reference.network import N7Config

    model_fp16 = N7Pipeline(N7Config(**net_cfg), **options)
    model_fp16.load_state_dict(bin_tensors, strict=True)
    model_fp16 = model_fp16.to(device=device_fp16, dtype=torch.float16)
    model_fp16.eval()

    # Also prepare FP32-weights model on MPS for autocast comparison diagnostics.
    model_mps_fp32 = N7Pipeline(N7Config(**net_cfg), **options)
    model_mps_fp32.load_state_dict(state["ema"], strict=True)
    model_mps_fp32 = model_mps_fp32.to(device=device_fp16, dtype=torch.float32)
    model_mps_fp32.eval()

    # Construct PyTorch evidence dict [B=1, ...].
    ev_cpu = {
        "raw": torch.from_numpy(arrays_np["raw"])[None],
        "kinds": torch.from_numpy(arrays_np["kinds"])[None],
        "flow": torch.from_numpy(arrays_np["flow"])[None],
        "reliability": torch.from_numpy(arrays_np["reliability"])[None],
        "noise_alpha": torch.from_numpy(arrays_np["noise_alpha"])[None],
        "noise_beta": torch.from_numpy(arrays_np["noise_beta"])[None],
        "cfa": torch.from_numpy(arrays_np["cfa"].astype(np.int64))[None],
    }
    ev_fp16 = {k: v.to(device_fp16) for k, v in ev_cpu.items()}

    H, W = 64, 64

    # --- Stage 2a: fit_robust_flow_model (FP32) ---
    flow_model = fit_robust_flow_model(ev_cpu["flow"], (H, W))  # [1, 7, 3, 2]
    ev_cpu_with_fm = dict(ev_cpu, flow_model=flow_model)
    ev_fp16_with_fm = dict(ev_fp16, flow_model=flow_model.to(device_fp16))

    # --- Stage 2b: frame_inputs (FP32) ---
    obs_fp32 = frame_inputs(ev_cpu_with_fm, origin=(0, 0), size=(H, W), input_dtype=torch.float32)
    fi_support_fp32 = obs_fp32["inputs"][0, 1:]  # [6, 17, 32, 32]

    # --- Stage 2c: FrameCheck (FP32 and FP16) ---
    trust_fp32, delta_fp32 = model_fp32.frame_check(fi_support_fp32)
    conf_fp32 = torch.cat((torch.ones(1, 1, 3, 32, 32), trust_fp32[None]), dim=1)
    off_fp32 = torch.cat((torch.zeros(1, 1, 2, 32, 32), delta_fp32[None]), dim=1)

    obs_for_fp16 = frame_inputs(
        ev_fp16_with_fm, origin=(0, 0), size=(H, W), input_dtype=torch.float16
    )
    trust_fp16, delta_fp16 = model_fp16.frame_check(obs_for_fp16["inputs"][0, 1:])
    conf_fp16 = torch.cat(
        (torch.ones(1, 1, 3, 32, 32, device=device_fp16), trust_fp16[None]), dim=1
    ).cpu()
    off_fp16 = torch.cat(
        (torch.zeros(1, 1, 2, 32, 32, device=device_fp16), delta_fp16[None]), dim=1
    ).cpu()

    # --- Stage 3a: unfold (from FP32 confidence/offset) ---
    stats_fp32 = unfold(
        ev_cpu["raw"],
        ev_cpu["kinds"],
        ev_cpu["flow"],
        ev_cpu["cfa"],
        origin=(0, 0),
        size=(H, W),
        confidence=conf_fp32,
        offset=off_fp32,
        source_origin=(0, 0),
        map_origin=(0, 0),
        compute_c=True,
    )

    # --- Stage 3b: fill (6 levels, FP32) ---
    physical_fp32 = fill(
        stats_fp32["S"],
        stats_fp32["W"],
        levels=6,
        origin=(0, 0),
        full_size=(2 * H, 2 * W),
    )

    # --- Stage 3c: normalize (lowpass_radius=1, FP32) ---
    obs_no_in = {k: v for k, v in obs_fp32.items() if k != "inputs"}
    norm_fp32 = normalize(
        stats_fp32,
        physical_fp32,
        ev_cpu,
        obs_no_in,
        conf_fp32,
        lowpass_radius=1,
        feature_dtype=torch.float32,
    )
    statistics_fp32 = norm_fp32["statistics"]        # [1, 18, 128, 128]
    auxiliary_fp32 = norm_fp32["auxiliary"]          # [1, 24, 32, 32]
    base_fp32 = norm_fp32["lowpass"]                 # [1, 3, 32, 32]
    amplitude_fp32 = norm_fp32["amplitude"]          # [1, 1, 32, 32]
    sigma_fp32 = norm_fp32["sigma"]                  # [1, 3, 32, 32]
    sigma_read_fp32 = norm_fp32["sigma_read"]        # [1, 3, 1, 1]
    white_fp32 = norm_fp32["white"]                  # [1, 3, 1, 1]
    uncensored_cell = norm_fp32["uncensored_cell"]   # [1, 3, 32, 32] bool

    # --- Stage 4a: Prior (FP32 and FP16 on the same normalized statistics/auxiliary) ---
    # 32 packed cells is already a multiple of 16, so zero extra padding is needed.
    assert auxiliary_fp32.shape[-2:] == (32, 32)
    residual_fp32 = model_fp32.prior(statistics_fp32, auxiliary_fp32).float()

    stat_fp16_in = statistics_fp32.clamp(-1024.0, 1024.0).to(device=device_fp16, dtype=torch.float16)
    aux_fp16_in = auxiliary_fp32.clamp(-1024.0, 1024.0).to(device=device_fp16, dtype=torch.float16)
    residual_fp16 = model_fp16.prior(stat_fp16_in, aux_fp16_in).float().cpu()

    # --- Stage 4b: apply_residual (FP32) + full pipeline consistency checks ---
    out_fp32 = apply_residual(
        physical_fp32,
        amplitude_fp32,
        residual_fp32,
        sigma=sigma_fp32,
        sigma_read=sigma_read_fp32,
        white=white_fp32,
        uncensored_mask=uncensored_cell,
    )

    # Verify stage-by-stage FP32 matches N7Pipeline.forward() bitwise!
    full_fp32_res = model_fp32(ev_cpu)
    if not torch.equal(out_fp32, full_fp32_res["output"]):
        diff = float((out_fp32 - full_fp32_res["output"]).abs().max().item())
        raise RuntimeError(f"Stage-by-stage FP32 differs from model_fp32(ev): max_diff={diff}")
    if not torch.equal(physical_fp32, full_fp32_res["physical"]):
        raise RuntimeError("Stage-by-stage physical differs from model_fp32(ev)")

    # Full untiled FP16-weights/acts pipeline output (using exported n7v5-m-ema-fp16.bin
    # and the exact same CPU-fitted flow_model as predict_tiled).
    full_fp16_res = model_fp16(ev_fp16_with_fm)
    out_fp16 = full_fp16_res["output"].float().cpu()

    # Tiled FP16 output with tile=16, overlap=16 (exact=False, raised-cosine feathering).
    # Note: model_fp16 already holds pure FP16 weights so network_dtype == float16 with
    # sensor math strictly FP32 inside N7Pipeline.forward; precision="fp32" disables torch.autocast
    # so all Prior/FrameCheck ops execute natively in FP16 matching MPSGraph FP16!
    out_tiled_fp16 = predict_tiled(
        model_fp16,
        ev_cpu,
        tile=16,
        overlap=16,
        precision="fp32",
        exact=False,
        feather=True,
    ).float().cpu()

    # Diagnostic comparison: torch.autocast(mps, fp16) vs pure FP16-weights model on MPS.
    with torch.autocast(device_type=device_fp16.type, dtype=torch.float16):
        out_autocast_fp16 = model_mps_fp32(ev_fp16_with_fm)["output"].float().cpu()
    out_tiled_autocast = predict_tiled(
        model_mps_fp32,
        ev_cpu,
        tile=16,
        overlap=16,
        precision="fp16",
        exact=False,
        feather=True,
    ).float().cpu()

    # Diagnostic check: verify all code paths actually fired!
    diag = compute_coverage_diagnostics(
        arrays_np,
        ev_cpu,
        obs_fp32,
        flow_model[0].numpy(),
        conf_fp32[0].numpy(),
        off_fp32[0].numpy(),
        stats_fp32,
        physical_fp32,
        norm_fp32,
        residual_fp32,
        out_fp32,
        out_fp16,
        out_tiled_fp16,
        out_autocast_fp16,
        out_tiled_autocast,
        conf_fp16[0].numpy(),
        off_fp16[0].numpy(),
        residual_fp16,
    )

    # Save all input and stage output binary files.
    files_meta: dict[str, dict] = {}
    inputs_to_save = [
        ("raw.f32", arrays_np["raw"], "<f4"),
        ("kinds.u8", arrays_np["kinds"], "u1"),
        ("flow.f32", arrays_np["flow"], "<f4"),
        ("reliability.f32", arrays_np["reliability"], "<f4"),
        ("noise_alpha.f32", arrays_np["noise_alpha"], "<f4"),
        ("noise_beta.f32", arrays_np["noise_beta"], "<f4"),
        ("cfa.u32", arrays_np["cfa"], "<u4"),
    ]
    outputs_to_save = [
        ("flow_model.f32", flow_model[0].numpy(), "<f4"),
        ("frame_inputs.f32", fi_support_fp32.numpy(), "<f4"),
        ("confidence_fp32.f32", conf_fp32[0].numpy(), "<f4"),
        ("offset_fp32.f32", off_fp32[0].numpy(), "<f4"),
        ("confidence_fp16.f32", conf_fp16[0].numpy(), "<f4"),
        ("offset_fp16.f32", off_fp16[0].numpy(), "<f4"),
        ("W.f32", stats_fp32["W"][0].numpy(), "<f4"),
        ("S.f32", stats_fp32["S"][0].numpy(), "<f4"),
        ("MX.f32", stats_fp32["MX"][0].numpy(), "<f4"),
        ("MY.f32", stats_fp32["MY"][0].numpy(), "<f4"),
        ("C.f32", stats_fp32["C"][0].numpy(), "<f4"),
        ("physical.f32", physical_fp32[0].numpy(), "<f4"),
        ("statistics.f32", statistics_fp32[0].numpy(), "<f4"),
        ("auxiliary.f32", auxiliary_fp32[0].numpy(), "<f4"),
        ("base.f32", base_fp32[0].numpy(), "<f4"),
        ("amplitude.f32", amplitude_fp32[0].numpy(), "<f4"),
        ("sigma.f32", sigma_fp32[0].numpy(), "<f4"),
        ("sigma_read.f32", sigma_read_fp32[0].numpy(), "<f4"),
        ("uncensored_cell.u8", uncensored_cell[0].to(torch.uint8).numpy(), "u1"),
        ("residual_fp32.f32", residual_fp32[0].numpy(), "<f4"),
        ("residual_fp16.f32", residual_fp16[0].numpy(), "<f4"),
        ("out_fp32.f32", out_fp32[0].numpy(), "<f4"),
        ("out_fp16.f32", out_fp16[0].numpy(), "<f4"),
        ("out_tiled_fp16.f32", out_tiled_fp16[0].numpy(), "<f4"),
    ]

    for fname, arr, dt in inputs_to_save + outputs_to_save:
        files_meta[fname] = save_raw_array(parity_dir / fname, arr, dt)

    meta = {
        "schema": "glasscam-n7v5-parity-v1",
        "contract": CONTRACT,
        "source_checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "source_step": EXPECTED_STEP,
        "source_key": "ema",
        "exported_weights_sha256": sha256_file(bin_path),
        "dimensions": {
            "frames": 7,
            "height": H,
            "width": W,
            "packed_height": H // 2,
            "packed_width": W // 2,
            "flow_height": (H + 15) // 16,
            "flow_width": (W + 15) // 16,
            "output_height": 2 * H,
            "output_width": 2 * W,
        },
        "cfa": [0, 1, 1, 2],
        "white": 1.0,
        "fill_levels": 6,
        "lowpass_radius": 1,
        "tiled_spec": {
            "tile_cells": 16,
            "overlap_cells": 16,
            "exact": False,
            "feather": True,
            "blend_native": 16,
            "tiles": 4,
            "tiling_requirements": tiling_requirements(model_fp32.config, 6, 1),
        },
        "fp16_execution": {
            "device": str(device_fp16),
            "torch_version": str(torch.__version__),
            "weights_source": "n7v5-m-ema-fp16.bin (pure float16 FrameCheck & Prior weights/activations, float32 sensor math)",
            "notes": (
                "confidence_fp16/offset_fp16 and residual_fp16 run FP16 FrameCheck and FP16 Prior on the "
                "exact FP32 stage inputs (frame_inputs, statistics/auxiliary clamped [-1024,1024] -> fp16). "
                "out_fp16 and out_tiled_fp16 run the full end-to-end FP16-network / FP32-sensor pipeline."
            ),
        },
        "layout": {
            "order": "C",
            "endianness": "little",
            "dtype_codes": {"<f4": "IEEE-754 float32 LE", "u1": "uint8", "<u4": "uint32 LE"},
        },
        "files": files_meta,
        "diagnostics": diag,
    }
    meta_path = parity_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[parity] Wrote {len(files_meta)} binary fixtures + {meta_path}")
    print(json.dumps(diag, indent=2))
    return meta


def compute_coverage_diagnostics(
    arrays_np,
    ev_cpu,
    obs_fp32,
    flow_model_np,
    conf_fp32_np,
    off_fp32_np,
    stats_fp32,
    physical_fp32,
    norm_fp32,
    residual_fp32,
    out_fp32,
    out_fp16,
    out_tiled_fp16,
    out_autocast_fp16,
    out_tiled_autocast,
    conf_fp16_np,
    off_fp16_np,
    residual_fp16,
) -> dict:
    kinds = arrays_np["kinds"]
    kind_counts = {str(k): int((kinds == k).sum()) for k in (0, 1, 2, 3, 7)}

    # Check how many 2x sites hit censor_decay (flip ONLY support kind==1 -> kind==0 while preserving defects).
    kinds_no_upper_support = ev_cpu["kinds"].clone()
    kinds_no_upper_support[:, 1:][kinds_no_upper_support[:, 1:] == 1] = 0
    stats_no_decay = unfold(
        ev_cpu["raw"],
        kinds_no_upper_support,
        ev_cpu["flow"],
        ev_cpu["cfa"],
        origin=(0, 0),
        size=(64, 64),
        confidence=torch.from_numpy(conf_fp32_np)[None],
        offset=torch.from_numpy(off_fp32_np)[None],
        source_origin=(0, 0),
        map_origin=(0, 0),
        compute_c=True,
    )
    decay_w_diff = (stats_fp32["W"] - stats_no_decay["W"]).abs()
    censor_decay_sites = int((decay_w_diff > 1e-5).sum().item())
    censor_decay_w_max_diff = float(decay_w_diff.max().item())

    # Check unpaired support cells (has_paired == False in frame_inputs).
    mask_support = (obs_fp32["available"][:, 1:] * obs_fp32["reference_valid"][:, None]).mean(2)
    unpaired_support_cells = int((mask_support == 0).sum().item())

    # Check how many sites hit lower/upper soft clamp in apply_residual.
    raw_out = physical_fp32 + residual_fp32 * torch.nn.functional.interpolate(
        norm_fp32["amplitude"], size=physical_fp32.shape[-2:], mode="bilinear", align_corners=False
    )
    sigma_lo = norm_fp32["sigma_read"].clamp_min(1e-24)
    floor = torch.minimum(physical_fp32, -3.0 * sigma_lo)
    lower_clamped_sites = int((raw_out < floor).sum().item())

    sigma_2x = torch.nn.functional.interpolate(
        norm_fp32["sigma"], size=physical_fp32.shape[-2:], mode="bilinear", align_corners=False
    ).clamp_min(1e-24)
    gate = torch.nn.functional.interpolate(
        norm_fp32["uncensored_cell"].float(), size=physical_fp32.shape[-2:], mode="nearest"
    ) > 0.5
    ceil_val = torch.maximum(physical_fp32, norm_fp32["white"] + 2.0 * sigma_2x)
    upper_clamped_sites = int((gate & (raw_out > ceil_val)).sum().item())

    uncens = norm_fp32["uncensored_cell"]
    uncens_true = int(uncens.sum().item())
    uncens_false = int((~uncens).sum().item())

    c_nonzero_sites = int((stats_fp32["C"] > 0).sum().item())
    neg_raw_pixels = int((arrays_np["raw"][kinds <= 2] < 0).sum())

    def err_stats(a: torch.Tensor, b: torch.Tensor) -> dict:
        d = (a - b).abs()
        return {
            "max_abs": float(d.max().item()),
            "rms": float(d.square().mean().sqrt().item()),
        }

    return {
        "kind_pixel_counts": kind_counts,
        "negative_valid_raw_pixels": neg_raw_pixels,
        "unpaired_support_cells": unpaired_support_cells,
        "censor_decay_affected_2x_sites": censor_decay_sites,
        "censor_decay_w_max_diff": censor_decay_w_max_diff,
        "c_nonzero_2x_sites": c_nonzero_sites,
        "uncensored_cell_true": uncens_true,
        "uncensored_cell_false": uncens_false,
        "apply_residual_lower_clamped_sites": lower_clamped_sites,
        "apply_residual_upper_clamped_sites": upper_clamped_sites,
        "confidence_fp32_range": [float(conf_fp32_np[1:].min()), float(conf_fp32_np[1:].max())],
        "offset_fp32_range": [float(off_fp32_np[1:].min()), float(off_fp32_np[1:].max())],
        "fp16_vs_fp32": {
            "confidence": err_stats(torch.from_numpy(conf_fp16_np), torch.from_numpy(conf_fp32_np)),
            "offset": err_stats(torch.from_numpy(off_fp16_np), torch.from_numpy(off_fp32_np)),
            "residual": err_stats(residual_fp16, residual_fp32),
            "out_untiled": err_stats(out_fp16, out_fp32),
            "out_tiled_vs_untiled_fp16": err_stats(out_tiled_fp16, out_fp16),
            "out_pure_fp16_vs_autocast_fp16": err_stats(out_fp16, out_autocast_fp16),
            "out_tiled_pure_fp16_vs_tiled_autocast": err_stats(out_tiled_fp16, out_tiled_autocast),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--parity-dir", type=Path, default=DEFAULT_PARITY_DIR)
    parser.add_argument("--skip-weights", action="store_true")
    parser.add_argument("--skip-parity", action="store_true")
    args = parser.parse_args()

    bin_path = args.output_dir / "n7v5-m-ema-fp16.bin"
    if not args.skip_weights:
        export_weights(args.checkpoint, args.output_dir)
    if not args.skip_parity:
        generate_synth64_parity(args.checkpoint, bin_path, args.parity_dir)


if __name__ == "__main__":
    main()
