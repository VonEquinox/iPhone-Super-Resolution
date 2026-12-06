"""Bounded-memory N7 inference and the benchmark's camera.f32/run.json export.

Run with python -B -m n7.infer --input BUNDLE --checkpoint MODEL --protocol
PROTOCOL --scene night --output NEW_DIRECTORY --device mps --precision fp16 --tile 256.
Tile/overlap are in packed cells (two native pixels), not output pixels.
The default overlap is conservative and exact; a smaller explicitly requested
overlap requires --approximate, which uses normalized raised-cosine feathering.
The default core is 512 cells. Exact S/M/L halos have large working sets;
reduce the core on memory-limited devices while keeping the exact halo.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import resource
import threading
import time

import numpy as np
import torch

from .evidence import NativeEvidence, crop_evidence, sha256
from .normalize import FRAME_LOWPASS_RADIUS
from .pipeline import CONTRACT, fit_robust_flow_model, load_checkpoint

FLOW_CONTEXT_NATIVE = 16


def tiling_requirements(config, fill_levels=6, lowpass_radius=1):
    """Sufficient full/tile equivalence bounds, including stride phases and fill.

    Exact here means the same real-arithmetic operator, subject to backend
    floating point rounding (FP32 tests use 1e-5 relative tolerance). Backward
    interval propagation includes ALL 2x2 down-convolution footprints and
    pixel-shuffle phases, not just the sum of the 3x3 radii. Enumerating 64
    output phases covers the prior's period of 16 packed cells.

    Each fill upsample maps fine j to coarse (j+.5)*ceil(N/2)/N-.5, so its
    two contributing nodes obey |2*k-j|<=2, including odd global N. Pooling
    adds at most 2**L-1 sites. Therefore 3*(2**L-1) lattice sites bound fill's
    radius. Normalization adds r packed cells for the Gaussian lowpass, plus 1
    packed cell for bilinearly upsampling B and A to the 2x lattice, plus the
    4-site packing footprint. Origins align to lcm(32,2**L/2) native pixels:
    prior stride and fill pooling.

    This is the QUERY halo. The reader separately adds frame_layers+frame_gap
    and the frame radiometric lowpass, the actual maximum source displacement,
    Bayer interpolation taps and flow-grid context. Large flow never clips sources.
    Cropped fill must still use global sizes, and only true image boundaries
    may use the same padding as whole-image evaluation.
    """
    if fill_levels < 0 or lowpass_radius < 0:
        raise ValueError("Invalid fill/normalization extent")

    def encode(level, lo, hi):
        r = 2 * config.encoder[level]
        lo, hi = lo - r, hi + r
        if level == 0:
            return lo - 1, hi + 1                 # stem
        return encode(level - 1, 2 * lo, 2 * hi + 1)

    def decode(level, lo, hi):
        r = 2 * config.decoder[level]
        lo, hi = lo - r, hi + r
        a, b = encode(level, lo, hi)
        if level == 3:
            r = 2 * config.middle
            c, d = encode(3, 2 * (lo // 2 - r), 2 * (hi // 2 + r) + 1)
        else:
            c, d = decode(level + 1, lo // 2, hi // 2)
        return min(a, c), max(b, d)

    radius = 0
    for j in range(64):
        # 2-layer 2x refinement, output shuffle, head, 2-layer detail, gate, native shuffle, to_native.
        j_lo, j_hi = j - 2, j + 2
        n_lo, n_hi = j_lo // 2, j_hi // 2
        lo, hi = (n_lo - 4) // 2 - 1, (n_hi + 4) // 2 + 1
        lo, hi = decode(0, lo, hi)
        # Direct native evidence path (four native 3x3 layers) and direct 2x statistics into refine_2x.
        lo = min(lo, (2 * (n_lo - 4)) // 4, j_lo // 4)
        hi = max(hi, (2 * (n_hi + 4) + 1) // 4, j_hi // 4)
        radius = max(radius, j // 4 - lo, hi - j // 4)
    bilinear_halo_cells = 1
    fill_sites = 3 * (2 ** fill_levels - 1)
    alignment = math.lcm(32, max(1, 2 ** fill_levels // 2))
    needed = 2 * (radius + lowpass_radius + bilinear_halo_cells) + math.ceil((fill_sites + 3) / 2)
    halo = math.ceil(needed / alignment) * alignment
    return dict(halo_native=halo, halo_cells=halo // 2, alignment_native=alignment,
                alignment_cells=alignment // 2, prior_halo_cells=radius,
                fill_halo_sites=fill_sites, lowpass_radius_cells=lowpass_radius,
                bilinear_halo_cells=bilinear_halo_cells,
                frame_context_native=2 * (config.frame_layers + config.frame_gap + 1)
                + max(2 * FRAME_LOWPASS_RADIUS, FLOW_CONTEXT_NATIVE))


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def _blend_margin(halo, required, exact, feather=True):
    """Keep half of a short halo as context; never feather untrusted exact outputs."""
    if exact or not feather:
        return 0
    return min(halo // 2, halo - required) if halo >= required else halo // 2


def _feather_axis(start, end, length, margin):
    """Flat core, cosine ramps in the emitted overlap; coordinates are raster centres."""
    lo, hi = max(0, start - margin), min(length, end + margin)
    pos = torch.arange(2 * lo, 2 * hi, dtype=torch.float32, device="cpu") + .5
    if margin:
        left = ((pos - 2 * (start - margin)) / (2 * margin)).clamp(0, 1)
        right = ((2 * (end + margin) - pos) / (2 * margin)).clamp(0, 1)
        weight = (.5 - .5 * torch.cos(math.pi * left)) * (.5 - .5 * torch.cos(math.pi * right))
    else:
        weight = torch.ones_like(pos)
    return lo, hi, weight


def _axis_weight_sum(length, step, margin):
    total = np.zeros(2 * length, dtype=np.float32)
    for start in range(0, length, step):
        lo, hi, weight = _feather_axis(start, min(length, start + step), length, margin)
        total[2 * lo:2 * hi] += weight.numpy()
    return total


@torch.no_grad()
def iter_tiles(model, source, *, tile=512, overlap=None, precision="fp32", exact=True, feather=True):
    """Yield CPU RGB windows; exact mode crops cores, approximate mode feathers.

    source is a NativeEvidence memmap bundle or a complete CPU/GPU tensor batch.
    Only the requested source window is transferred to the model device.
    Each yielded dict contains origin (y,x), size (h,w), output [1,3,2h,2w],
    and a measured maximum difference from its physical image. Approximate
    windows additionally carry separable weight_y/weight_x for normalized
    accumulation. feather=False is the hard-stitch control for seam tests.

    Half of a short halo is retained as input context, half can be blended.
    When halo>=required, only the excess beyond required can be emitted;
    sufficient overlap therefore preserves whole-image equivalence. With
    halo==required there is no excess and both modes use the exact cores.
    """
    policy = tiling_requirements(model.config, model.fill_levels, model.lowpass_radius)
    overlap = policy["halo_cells"] if overlap is None else overlap
    alignment = policy["alignment_cells"]
    if tile < alignment or tile % alignment or overlap < 0 or overlap % alignment:
        raise ValueError(f"tile and overlap must align to {alignment} packed cells")
    if exact and overlap < policy["halo_cells"]:
        raise ValueError(f"Exact inference requires at least {policy['halo_cells']} packed halo cells")
    if precision not in ("fp16", "fp32"):
        raise ValueError("precision must be fp16 or fp32")
    if isinstance(source, NativeEvidence):
        h, w = source.shape
        displacement = source.max_displacement()
        full_flow = torch.from_numpy(np.array(source.arrays["flow"], copy=True))[None]
    else:
        if source["raw"].shape[0] != 1 or source.get("source_origin", (0, 0)) != (0, 0):
            raise ValueError("Inference needs one complete burst, rebased to origin zero")
        h, w = source["raw"].shape[-2:]
        displacement = float(source["flow"].abs().max())
        full_flow = source["flow"]
    flow_model = fit_robust_flow_model(full_flow, (h, w))
    device = next(model.parameters()).device
    flow_model_dev = flow_model.to(device)
    model.eval()
    context = policy["frame_context_native"] if model.frame_check_enabled else 0
    source_margin = max(16, math.ceil(displacement) + 3) + context
    step, halo, align = tile * 2, overlap * 2, policy["alignment_native"]
    blend = _blend_margin(halo, policy["halo_native"], exact, feather)
    for y in range(0, h, step):
        for x in range(0, w, step):
            bottom, right = min(h, y + step), min(w, x + step)
            qy, qx = max(0, y - halo), max(0, x - halo)
            qb, qr = min(h, bottom + halo), min(w, right + halo)
            # Source-only margins do not alter the query pyramid or prior phase.
            sy, sx = max(0, (qy - source_margin) // align * align), max(0, (qx - source_margin) // align * align)
            sb = min(h, math.ceil((qb + source_margin) / align) * align)
            sr = min(w, math.ceil((qr + source_margin) / align) * align)
            if isinstance(source, NativeEvidence):
                evidence = source.read_window((sy, sx), (sb - sy, sr - sx), device=device)
            else:
                evidence = crop_evidence(source, (sy, sx), (sb - sy, sr - sx), device=device)
                if "white" in source:
                    w_val = source["white"]
                    evidence["white"] = w_val.to(device) if isinstance(w_val, torch.Tensor) else w_val
            evidence["flow_model"] = flow_model_dev
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=precision == "fp16"):
                result = model(evidence, origin=(qy, qx), size=(qb - qy, qr - qx))
            ey, eb, wy = _feather_axis(y, bottom, h, blend)
            ex, er, wx = _feather_axis(x, right, w, blend)
            region = (slice(2 * (ey - qy), 2 * (eb - qy)), slice(2 * (ex - qx), 2 * (er - qx)))
            core = result["output"][..., region[0], region[1]]
            physical = result["physical"][..., region[0], region[1]]
            if not torch.isfinite(core).all():
                raise RuntimeError(f"Nonfinite N7 output at native ({y},{x})")
            difference = float((core - physical).abs().max())
            cpu = core.float().cpu().contiguous()
            del result, core, physical, evidence
            if device.type == "mps":
                # Variable edge shapes otherwise keep several large tile pools resident.
                torch.mps.empty_cache()
            item = dict(origin=(ey, ex), size=(eb - ey, er - ex), output=cpu,
                        max_physical_difference=difference)
            if blend:
                item.update(weight_y=wy, weight_x=wx)
            yield item


@torch.no_grad()
def predict_tiled(model, source, **options):
    """Small-image verification helper; the production writer never assembles RGB."""
    h, w = source.shape if isinstance(source, NativeEvidence) else source["raw"].shape[-2:]
    output = torch.zeros(1, 3, 2 * h, 2 * w)
    mass = torch.zeros(1, 1, 2 * h, 2 * w)
    for item in iter_tiles(model, source, **options):
        y, x = item["origin"]
        h, w = item["size"]
        area = (slice(2 * y, 2 * (y + h)), slice(2 * x, 2 * (x + w)))
        if "weight_y" in item:
            weight = item["weight_y"][:, None] * item["weight_x"][None]
            output[..., area[0], area[1]] += item["output"] * weight
            mass[..., area[0], area[1]] += weight
        else:
            output[..., area[0], area[1]] = item["output"]
            mass[..., area[0], area[1]] = 1
    return output / mass


def bind_protocol(metadata, protocol, scene):
    """Refuse a wrong CFA, colour/exposure identity, frame order or render contract."""
    entry = protocol["scenes"][scene]
    numeric = entry["numerical_spec"]
    if metadata["cfa"] != numeric["cfa"]:
        raise ValueError("Native CFA differs from the benchmark protocol")
    if [2 * metadata["width"], 2 * metadata["height"]] != numeric["output_dimensions"]:
        raise ValueError("Native dimensions differ from the benchmark protocol")
    matrix = np.asarray(metadata["render"]["camera_to_linear_srgb"], np.float32)
    if not np.array_equal(matrix, np.asarray(numeric["camera_to_linear_srgb_float32"], np.float32)):
        raise ValueError("Native colour/exposure interpretation differs from the protocol")
    comparison = metadata.get("comparison", {})
    for key, expected in (("scene", scene), ("frames_1based", entry["frames_1based"]),
                          ("reference_frame_1based", entry["reference_frame_1based"]),
                          ("spec_numerical_sha256", numeric["path_independent_sha256"]),
                          ("render_contract_sha256", entry["render_contract_sha256"])):
        if comparison.get(key) != expected:
            raise ValueError(f"Native {key} differs from the protocol")
    return entry


class _Memory:
    """MPS exposes no peak counter: sample both tensor and driver memory every 10 ms."""

    def __init__(self, device):
        self.device = device
        self.allocated = self.driver = 0
        self.stop = threading.Event()
        self.thread = None

    def sample(self):
        if self.device.type == "mps":
            self.allocated = max(self.allocated, torch.mps.current_allocated_memory())
            self.driver = max(self.driver, torch.mps.driver_allocated_memory())

    def poll(self):
        while not self.stop.wait(.01):
            self.sample()

    def __enter__(self):
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.sample()
        if self.device.type == "mps":
            self.thread = threading.Thread(target=self.poll, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *args):
        self.sample()
        self.stop.set()
        if self.thread is not None:
            self.thread.join()

    def report(self):
        result = {"process_maxrss_platform_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
        if self.device.type == "mps":
            result.update(mps_sampled_peak_allocated_bytes=self.allocated,
                          mps_sampled_peak_driver_bytes=self.driver, sampling_interval_seconds=.01,
                          peak_method="sampled; may miss shorter peaks; driver includes allocator cache")
        elif self.device.type == "cuda":
            result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device))
        return result


def run_inference(directory, checkpoint, protocol_path, scene, output, *, device="cpu",
                  tile=512, overlap=None, precision="fp32", exact=True,
                  verify_hashes=True, require_physical=False, weights=None):
    """Stream a candidate using the checkpoint selection or explicit weights.

    Approximate stitching accumulates into the file mapping. Its normalization
    is separable: sum(wx*wy)=sum(wx)*sum(wy), so only two 1-D weight arrays are
    resident. Final normalization/finite checks operate in 128-row strips.
    require_physical checks each emitted window; identical feathering defines
    the corresponding stitched physical image.
    """
    start = time.perf_counter()
    device = torch.device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source = NativeEvidence(directory, verify_hashes=verify_hashes)
    protocol = json.loads(Path(protocol_path).read_text(encoding="utf-8"))
    entry = bind_protocol(source.metadata, protocol, scene)
    model, state = load_checkpoint(checkpoint, device, weights=weights)
    if "evaluated_weights_sha256" in state:
        selected = state.get("selected_weights")
        if not isinstance(selected, str) or selected not in ("model", "ema"):
            raise ValueError("evaluated_weights_sha256 requires selected_weights to be model or ema")
        selected_state = state.get(selected)
        if not isinstance(selected_state, dict) or not selected_state or any(
            not isinstance(key, str) or not torch.is_tensor(value) for key, value in selected_state.items()
        ):
            raise ValueError(f"evaluated_weights_sha256 requires valid {selected} weights")
        expected = state["evaluated_weights_sha256"]
        if not isinstance(expected, str) or re.fullmatch(r"[0-9a-fA-F]{64}", expected) is None:
            raise ValueError("evaluated_weights_sha256 must be a 64-digit hexadecimal SHA-256 digest")

        # Import validation and simulation dependencies only for checkpoints with a digest.
        from .validate import weights_sha256

        actual = weights_sha256(selected_state)
        if actual != expected.lower():
            raise ValueError(f"evaluated_weights_sha256 mismatch for {selected} weights: expected {expected}, got {actual}")
    weights = state.get("selected_weights", "model") if weights is None else weights
    policy = tiling_requirements(model.config, model.fill_levels, model.lowpass_radius)
    overlap = policy["halo_cells"] if overlap is None else overlap
    # Validate scheduling before creating a partially written candidate directory.
    alignment = policy["alignment_cells"]
    if tile < alignment or tile % alignment or overlap < 0 or overlap % alignment:
        raise ValueError("Invalid tile/overlap alignment")
    if exact and overlap < policy["halo_cells"]:
        raise ValueError("Requested overlap is smaller than the exact halo")
    if precision not in ("fp16", "fp32"):
        raise ValueError("Invalid inference precision")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    h, w = source.shape
    shape = (2 * h, 2 * w, 3)
    path = output / "camera.f32"
    with path.open("xb") as stream:
        stream.truncate(int(np.prod(shape)) * 4)
    pixels = np.memmap(path, dtype="<f4", mode="r+", shape=shape)
    synchronize(device)
    loaded = time.perf_counter()
    count, minimum, maximum, physical_difference = 0, float("inf"), -float("inf"), 0.
    total_tiles = math.ceil(h / (2 * tile)) * math.ceil(w / (2 * tile))
    blend = _blend_margin(2 * overlap, policy["halo_native"], exact)
    sum_y = _axis_weight_sum(h, 2 * tile, blend) if blend else None
    sum_x = _axis_weight_sum(w, 2 * tile, blend) if blend else None
    with _Memory(device) as memory:
        for item in iter_tiles(model, source, tile=tile, overlap=overlap, precision=precision, exact=exact):
            y, x = item["origin"]
            nh, nw = item["size"]
            cpu = item["output"][0].permute(1, 2, 0).numpy()
            if "weight_y" in item:
                # One strip-sized product, no full-frame RGB or weight accumulator in RAM.
                wy, wx = item["weight_y"].numpy(), item["weight_x"].numpy()
                for row in range(0, 2 * nh, 128):
                    end = min(2 * nh, row + 128)
                    weight = wy[row:end, None] * wx[None]
                    pixels[2 * y + row:2 * y + end, 2 * x:2 * (x + nw)] += cpu[row:end] * weight[..., None]
            else:
                pixels[2 * y:2 * (y + nh), 2 * x:2 * (x + nw)] = cpu
            physical_difference = max(physical_difference, item["max_physical_difference"])
            if require_physical and physical_difference != 0:
                raise RuntimeError("Output is not bitwise equal to the physical image")
            count += 1
            print(json.dumps(dict(scene=scene, tiles=count, total_tiles=total_tiles,
                                  elapsed_seconds=time.perf_counter() - loaded)), flush=True)
        for row in range(0, 2 * h, 128):
            end = min(2 * h, row + 128)
            if blend:
                pixels[row:end] /= (sum_y[row:end, None] * sum_x[None])[..., None]
            part = pixels[row:end]
            if not np.isfinite(part).all():
                raise RuntimeError(f"Nonfinite stitched output at row {row}")
            minimum, maximum = min(minimum, float(part.min())), max(maximum, float(part.max()))
        pixels.flush()
        del pixels
        synchronize(device)
    written = time.perf_counter()
    result = dict(schema="glasscam-candidate-camera-v1", contract=CONTRACT, scene=scene,
                  frames_1based=entry["frames_1based"], reference_frame_1based=entry["reference_frame_1based"],
                  numerical_spec_sha256=entry["numerical_spec"]["path_independent_sha256"],
                  render_contract_sha256=entry["render_contract_sha256"],
                  camera=dict(path="camera.f32", shape=list(shape), dtype="<f4",
                              domain="camera-linear-pre-stage3", sha256=sha256(path)),
                  model=dict(name="N7" if weights == "model" else "N7 EMA", weights=weights,
                             checkpoint_sha256=sha256(checkpoint), config=model.model_config(),
                             selected_step=state.get("step"), parameters=sum(p.numel() for p in model.parameters()),
                             nonzero_head=bool(torch.count_nonzero(model.prior.head.weight)
                                               or torch.count_nonzero(model.prior.head.bias)
                                               or torch.count_nonzero(model.prior.refine_2x[-1].weight)
                                               or torch.count_nonzero(model.prior.refine_2x[-1].bias))),
                  native_metadata_sha256=sha256(Path(directory) / "metadata.json"),
                  protocol_sha256=sha256(protocol_path), input_hashes_verified=verify_hashes,
                  device=str(device), torch=str(torch.__version__), model_arithmetic=precision,
                  sensor_arithmetic="float32", tile_cells=tile, overlap_cells=overlap, tiles=count,
                  exact_tiling=overlap >= policy["halo_cells"], tiling_requirements=policy,
                  stitching=dict(mode="normalized-raised-cosine" if blend else "core-crop", blend_native=blend),
                  pixel_range=[minimum, maximum], all_pixels_finite=True,
                  max_physical_difference=physical_difference, output_equals_physical=physical_difference == 0,
                  timing_seconds=dict(load_and_verify=loaded - start, prepare_infer_write=written - loaded,
                                      total_to_output_before_final_hash=written - start),
                  memory=memory.report(), quality_acceptance=False)
    (output / "run.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, allow_nan=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", choices=("model", "ema"), help="override the checkpoint's selected weights")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--scene", choices=("night", "scene-1", "scene-2", "scene-3"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp32")
    parser.add_argument("--tile", type=int, default=512, help="core width in packed cells")
    parser.add_argument("--overlap", type=int, help="halo on each edge, in packed cells; default is exact")
    parser.add_argument("--approximate", action="store_true", help="use normalized feathering with a configurable halo")
    parser.add_argument("--skip-input-hashes", action="store_true")
    parser.add_argument("--require-physical", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run_inference(args.input, args.checkpoint, args.protocol, args.scene, args.output, device=args.device,
                  tile=args.tile, overlap=args.overlap, precision=args.precision, exact=not args.approximate,
                  verify_hashes=not args.skip_input_hashes, require_physical=args.require_physical, weights=args.weights)


if __name__ == "__main__":
    main()
