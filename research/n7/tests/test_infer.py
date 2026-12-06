"""Nonzero-weight tile equivalence, backend precision and streaming contracts."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from n7.evidence import NativeEvidence, sha256, to_device
from n7.infer import bind_protocol, predict_tiled, run_inference, tiling_requirements
from n7.normalize import apply_residual
from n7.pipeline import N7Pipeline
from reference.network import SIZES


@pytest.mark.parametrize("fill_levels,gap,lowpass_radius", ((2, 0, 0), (2, 0, 1), (6, 2, 1), (2, 0, 2)))
def test_nonzero_heads_tiled_equal_whole_including_odd_global_sizes(burst_factory, tiny_config, fill_levels, gap,
                                                                    lowpass_radius):
    torch.manual_seed(109)
    size = 208 if fill_levels == 2 else 400
    e = burst_factory(batch=1, frames=2, height=size, width=size + 16)
    cfg = replace(tiny_config, frame_gap=gap)
    model = N7Pipeline(cfg, fill_levels=fill_levels, lowpass_radius=lowpass_radius).eval()
    torch.nn.init.normal_(model.prior.head.weight, std=.08)
    torch.nn.init.normal_(model.prior.refine_2x[-1].weight, std=.04)
    torch.nn.init.normal_(model.frame_check.head.weight, std=.03)
    with torch.no_grad():
        whole = model(e)
    assert (whole["output"] - whole["physical"]).abs().max() > .001
    policy = tiling_requirements(cfg, fill_levels, lowpass_radius)
    tiled = predict_tiled(model, e, tile=64, overlap=policy["halo_cells"])
    difference = (tiled - whole["output"]).abs()
    relative = float(difference.max() / whole["output"].abs().max())
    print(json.dumps(dict(synthetic_native_size=[size, size + 16], fill_levels=fill_levels, gap=gap,
                          lowpass_radius=lowpass_radius, halo=policy, max_abs=float(difference.max()),
                          relative_linf=relative)))
    torch.testing.assert_close(tiled, whole["output"], atol=2e-7, rtol=1e-5)
    assert relative < 1e-5


def test_tiling_bound_accounts_for_stride_fill_and_lowpass(tiny_config):
    plain = replace(tiny_config, encoder=(0, 0, 0, 0), decoder=(0, 0, 0, 0), middle=0)
    minimum = tiling_requirements(plain, 0, 0)
    assert minimum["prior_halo_cells"] >= 16  # even block-free four-level downsampling sees an entire group
    sizes = [tiling_requirements(SIZES[k])["halo_native"] for k in ("S", "M", "L")]
    assert sizes[0] < sizes[1] < sizes[2]
    deeper_fill = tiling_requirements(plain, 8, 0)
    assert deeper_fill["alignment_native"] == 128
    assert deeper_fill["halo_native"] > minimum["halo_native"]
    wider_lowpass = tiling_requirements(plain, 0, 32)
    assert wider_lowpass["halo_native"] >= minimum["halo_native"] + 64


def test_wrong_alignment_and_insufficient_halo_are_rejected(burst_factory, tiny_config):
    model = N7Pipeline(tiny_config)
    e = burst_factory(batch=1)
    for options in (dict(tile=17), dict(overlap=1), dict(overlap=0)):
        with pytest.raises(ValueError):
            predict_tiled(model, e, **options)


def test_large_source_displacements_are_read_beyond_query_halo(burst_factory, tiny_config):
    torch.manual_seed(121)
    e = burst_factory(batch=1, frames=2, height=192, width=320)
    e["flow"][:, 1, ..., 0] += 90
    model = N7Pipeline(tiny_config, fill_levels=2, lowpass_radius=1).eval()
    torch.nn.init.normal_(model.prior.head.weight, std=.04)
    with torch.no_grad():
        whole = model(e)["output"]
    actual = predict_tiled(model, e, tile=64)
    torch.testing.assert_close(actual, whole, atol=2e-7, rtol=1e-5)


def test_short_overlap_feathering_reduces_seam_jumps_for_nonzero_weights(burst_factory, tiny_config):
    torch.manual_seed(109)
    e = burst_factory(batch=1, frames=2, height=192, width=256)
    cfg = replace(tiny_config, encoder=(1, 1, 1, 1), decoder=(1, 1, 1, 1), middle=1)
    model = N7Pipeline(cfg, fill_levels=2, lowpass_radius=2).eval()
    torch.nn.init.normal_(model.prior.head.weight, std=.1)
    torch.nn.init.normal_(model.frame_check.head.weight, std=.03)
    with torch.no_grad():
        whole = model(e)["output"]
    hard = predict_tiled(model, e, tile=64, overlap=16, exact=False, feather=False)
    soft = predict_tiled(model, e, tile=64, overlap=16, exact=False)

    def seam_jump(image):
        error = image - whole
        seams = [error[..., :, x] - error[..., :, x - 1] for x in range(256, error.shape[-1], 256)]
        seams += [error[..., y, :] - error[..., y - 1, :] for y in range(256, error.shape[-2], 256)]
        return float(torch.cat([part.flatten() for part in seams]).abs().mean())

    hard_jump, soft_jump = seam_jump(hard), seam_jump(soft)
    print(json.dumps(dict(seam_extra_jump_hard=hard_jump, seam_extra_jump_feathered=soft_jump,
                          hard_max_abs=float((hard - whole).abs().max()), feathered_max_abs=float((soft - whole).abs().max()))))
    assert hard_jump > 1e-7 and soft_jump < hard_jump


@pytest.mark.parametrize("extra_overlap", (0, 16))
def test_sufficient_overlap_preserves_whole_image_with_or_without_feathering(burst_factory, tiny_config, extra_overlap):
    torch.manual_seed(171)
    e = burst_factory(batch=1, frames=2, height=192, width=224)
    model = N7Pipeline(tiny_config, fill_levels=2, lowpass_radius=1).eval()
    torch.nn.init.normal_(model.prior.head.weight, std=.08)
    torch.nn.init.normal_(model.frame_check.head.weight, std=.03)
    with torch.no_grad():
        whole = model(e)["output"]
    halo = tiling_requirements(tiny_config, 2, 1)["halo_cells"] + extra_overlap
    for feather in (False, True):
        tiled = predict_tiled(model, e, tile=32, overlap=halo, exact=False, feather=feather)
        torch.testing.assert_close(tiled, whole, atol=2e-7, rtol=1e-5)


def test_feathering_preserves_a_constant_field_including_corners(burst_factory, tiny_config):
    e = burst_factory(batch=1, frames=2, height=96, width=160)
    e["raw"].fill_(.2)
    e["kinds"].zero_()
    e["flow"].zero_()
    model = N7Pipeline(tiny_config, fill_levels=2)
    actual = predict_tiled(model, e, tile=32, overlap=16, exact=False)
    torch.testing.assert_close(actual, torch.full_like(actual, .2), atol=1e-7, rtol=0)


@pytest.mark.parametrize("device", ("cpu", "mps", "cuda"))
def test_fp16_inference_keeps_sensor_arithmetic_and_zero_head_exact(burst_factory, tiny_config, device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    e = burst_factory(batch=1, frames=2, height=32, width=32)
    model = N7Pipeline(tiny_config).to(device)
    with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.float16):
        out = model(to_device(e, device))
    assert out["physical"].dtype == torch.float32 and out["output"].dtype == torch.float32
    assert torch.equal(out["physical"], out["output"])
    result = predict_tiled(model, e, tile=32, precision="fp16")
    assert torch.equal(result, out["output"].cpu())


@pytest.mark.parametrize("device", ("mps", "cuda"))
def test_nonzero_accelerator_pipeline_matches_cpu_and_trains(burst_factory, tiny_config, device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(223)
    e = burst_factory(batch=1, frames=3, height=64, width=64)
    model = N7Pipeline(replace(tiny_config, frame_gap=2))
    torch.nn.init.normal_(model.prior.head.weight, std=.03)
    torch.nn.init.normal_(model.prior.refine_2x[-1].weight, std=.03)
    torch.nn.init.normal_(model.frame_check.head.weight, std=.02)
    with torch.no_grad():
        expected = model(e)["output"]
    model.to(device)
    out = model(to_device(e, device))
    torch.testing.assert_close(out["output"].cpu(), expected, atol=2e-6, rtol=2e-5)
    out["output"].square().mean().backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name


def test_real_768_window_with_nonzero_prior_and_offset_heads(tiny_config):
    directory = Path("/tmp/n7-evidence/night")
    if not (directory / "metadata.json").exists():
        pytest.skip("Native night bundle has not been exported")
    torch.manual_seed(211)
    source = NativeEvidence(directory, verify_hashes=False)
    e = source.read_window((512, 1024), (768, 768), rebase=True)
    model = N7Pipeline(tiny_config).eval()
    torch.nn.init.normal_(model.prior.head.weight, std=.05)
    torch.nn.init.normal_(model.prior.refine_2x[-1].weight, std=.03)
    torch.nn.init.normal_(model.frame_check.head.weight, std=.02)
    with torch.no_grad():
        whole = model(e)["output"]
    policy = tiling_requirements(model.config, model.fill_levels, model.lowpass_radius)
    tiled = predict_tiled(model, e, tile=128)
    difference = (tiled - whole).abs()
    relative = float(difference.max() / whole.abs().max())
    print(json.dumps(dict(real_window="night", origin=[512, 1024], native_size=[768, 768], device="cpu",
                          halo=policy, max_abs=float(difference.max()), relative_linf=relative)))
    torch.testing.assert_close(tiled, whole, atol=2e-8, rtol=1e-5)
    assert relative < 1e-5


def _bundle(tmp_path, e):
    directory = tmp_path / "evidence"
    directory.mkdir()
    b, f, h, w = e["raw"].shape
    assert b == 1
    identity = "a" * 64
    render = "b" * 64
    matrix = np.eye(3).tolist()
    metadata = dict(schema="glasscam-route-b-evidence-v1", frames=f, height=h, width=w,
                    cfa=e["cfa"][0].tolist(), noise_alpha=e["noise_alpha"][0].tolist(),
                    noise_beta=e["noise_beta"][0].tolist(), arrays={},
                    render=dict(camera_to_linear_srgb=matrix),
                    comparison=dict(scene="night", frames_1based=list(range(1, f + 1)), reference_frame_1based=1,
                                    spec_numerical_sha256=identity, render_contract_sha256=render))
    for key in ("raw", "kinds", "flow", "reliability"):
        data = e[key][0].numpy().astype("u1" if key == "kinds" else "<f4")
        name = key + (".u8" if key == "kinds" else ".f32")
        path = directory / name
        data.tofile(path)
        metadata["arrays"][key] = dict(path=name, shape=list(data.shape), dtype=data.dtype.str,
                                       bytes=data.nbytes, sha256=sha256(path))
    (directory / "metadata.json").write_text(json.dumps(metadata))
    entry = dict(frames_1based=list(range(1, f + 1)), reference_frame_1based=1, render_contract_sha256=render,
                 numerical_spec=dict(cfa=e["cfa"][0].tolist(), output_dimensions=[2 * w, 2 * h],
                                     camera_to_linear_srgb_float32=matrix, path_independent_sha256=identity))
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps(dict(scenes=dict(night=entry))))
    return directory, metadata, protocol


def test_streamed_camera_contract_actual_pixels_hashes_and_no_overwrite(tmp_path, burst_factory, tiny_config):
    e = burst_factory(batch=1, frames=2, height=32, width=48)
    directory, metadata, protocol = _bundle(tmp_path, e)
    model = N7Pipeline(tiny_config)
    checkpoint = tmp_path / "untrained.pt"
    model.save_checkpoint(checkpoint)
    output = tmp_path / "candidate"
    result = run_inference(directory, checkpoint, protocol, "night", output, tile=32, require_physical=True)
    assert result["schema"] == "glasscam-candidate-camera-v1"
    assert result["camera"]["shape"] == [64, 96, 3] and result["camera"]["dtype"] == "<f4"
    assert result["model"]["checkpoint_sha256"] == sha256(checkpoint)
    assert result["camera"]["sha256"] == sha256(output / "camera.f32")
    assert result["all_pixels_finite"] and result["output_equals_physical"]
    assert result["input_hashes_verified"] and result["exact_tiling"]
    actual = np.fromfile(output / "camera.f32", dtype="<f4").reshape(64, 96, 3)
    with torch.no_grad():
        expected = model(e)["physical"][0].permute(1, 2, 0).numpy()
    np.testing.assert_array_equal(actual, expected)
    assert json.loads((output / "run.json").read_text())["camera"] == result["camera"]
    with pytest.raises(FileExistsError):
        run_inference(directory, checkpoint, protocol, "night", output, tile=32)
    bad = json.loads(protocol.read_text())
    bad["scenes"]["night"]["frames_1based"] = [2, 1]
    with pytest.raises(ValueError, match="frames_1based"):
        bind_protocol(metadata, bad, "night")


def test_streamed_feather_weights_normalize_the_actual_file(tmp_path, burst_factory, tiny_config):
    torch.manual_seed(177)
    e = burst_factory(batch=1, frames=2, height=128, width=160)
    directory, _, protocol = _bundle(tmp_path, e)
    model = N7Pipeline(tiny_config, fill_levels=2, lowpass_radius=1)
    torch.nn.init.normal_(model.prior.head.weight, std=.04)
    torch.nn.init.normal_(model.prior.refine_2x[-1].weight, std=.02)
    torch.nn.init.normal_(model.frame_check.head.weight, std=.02)
    checkpoint = tmp_path / "nonzero.pt"
    model.save_checkpoint(checkpoint)
    output = tmp_path / "feathered"
    result = run_inference(directory, checkpoint, protocol, "night", output, tile=32, overlap=16, exact=False)
    expected = predict_tiled(model, e, tile=32, overlap=16, exact=False)[0].permute(1, 2, 0).numpy()
    actual = np.fromfile(output / "camera.f32", dtype="<f4").reshape(256, 320, 3)
    np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=1e-6)
    assert result["stitching"] == {"mode": "normalized-raised-cosine", "blend_native": 16}
    assert not result["exact_tiling"] and not result["output_equals_physical"]
    assert result["pixel_range"] == [float(actual.min()), float(actual.max())]


@pytest.fixture
def ema_inference_case(tmp_path, burst_factory, tiny_config):
    e = burst_factory(batch=1, frames=2, height=32, width=32)
    directory, _, protocol = _bundle(tmp_path, e)
    model = N7Pipeline(tiny_config)
    ema = {k: v.clone() for k, v in model.state_dict().items()}
    # Opponent head: dG across 4 phases = +0.125 -> uniform +0.125 across R, G, B!
    ema["prior.head.bias"][:4].fill_(.125)
    return e, directory, protocol, model, ema


@pytest.mark.parametrize(("selected", "has_digest", "default_weights"), (
    pytest.param(None, False, "model", id="legacy"),
    pytest.param("ema", False, "ema", id="legacy-selected"),
    pytest.param("ema", True, "ema", id="evaluated-ema"),
    pytest.param("model", True, "model", id="evaluated-model"),
))
def test_inference_uses_selected_and_explicit_weights(tmp_path, ema_inference_case,
                                                      selected, has_digest, default_weights):
    e, directory, protocol, model, ema = ema_inference_case
    metadata = {"selected_weights": selected} if selected is not None else {}
    if has_digest:
        from n7.validate import weights_sha256

        evaluated = ema if selected == "ema" else model.state_dict()
        metadata["evaluated_weights_sha256"] = weights_sha256(evaluated)
    checkpoint = tmp_path / "ema.pt"
    model.save_checkpoint(checkpoint, ema=ema, step=15, **metadata)
    with torch.no_grad():
        original = model(e)
    # .125 residual at every site; packed amplitudes are bilinearly upsampled to the 2x grid.
    ema_pixels = apply_residual(original["physical"], original["amplitude"],
                                torch.full_like(original["physical"], .125))
    for weights, used in ((None, default_weights), ("model", "model"), ("ema", "ema")):
        output = tmp_path / (weights or "default")
        result = run_inference(directory, checkpoint, protocol, "night", output, weights=weights, tile=32)
        actual = torch.from_numpy(np.fromfile(output / "camera.f32", dtype="<f4").reshape(64, 64, 3)).permute(2, 0, 1)[None]
        assert torch.equal(actual, ema_pixels if used == "ema" else original["output"])
        assert result["model"]["weights"] == used and result["model"]["selected_step"] == 15
        assert result["model"]["nonzero_head"] == (used == "ema")


@pytest.mark.parametrize("weights", (None, "model"), ids=("selected", "override"))
def test_inference_rejects_changed_ema_before_writing(tmp_path, ema_inference_case, weights):
    from n7.validate import weights_sha256

    _, directory, protocol, model, ema = ema_inference_case
    evaluated = weights_sha256(ema)
    ema["prior.head.bias"][0] += .125
    checkpoint = tmp_path / "changed-ema.pt"
    model.save_checkpoint(checkpoint, ema=ema, selected_weights="ema", evaluated_weights_sha256=evaluated)
    output = tmp_path / "candidate"
    with pytest.raises(ValueError, match="evaluated_weights_sha256.*mismatch"):
        run_inference(directory, checkpoint, protocol, "night", output, weights=weights, tile=32)
    assert not output.exists()


@pytest.mark.parametrize(("field", "bad_value", "message"), (
    pytest.param("selected_weights", ..., "selected_weights", id="missing-selection"),
    pytest.param("selected_weights", "other", "selected_weights", id="invalid-selection"),
    pytest.param("ema", ..., "ema weights", id="missing-ema"),
    pytest.param("ema", {"prior.head.bias": None}, "ema weights", id="invalid-ema"),
    pytest.param("evaluated_weights_sha256", None, "evaluated_weights_sha256", id="null-digest"),
    pytest.param("evaluated_weights_sha256", "g" * 64, "evaluated_weights_sha256", id="nonhex-digest"),
    pytest.param("evaluated_weights_sha256", "a" * 63, "evaluated_weights_sha256", id="short-digest"),
))
def test_inference_rejects_invalid_digest_binding_before_writing(tmp_path, ema_inference_case,
                                                               field, bad_value, message):
    from n7.validate import weights_sha256

    _, directory, protocol, model, ema = ema_inference_case
    metadata = dict(ema=ema, selected_weights="ema", evaluated_weights_sha256=weights_sha256(ema))
    if bad_value is ...:
        del metadata[field]
    else:
        metadata[field] = bad_value
    checkpoint = tmp_path / "invalid.pt"
    model.save_checkpoint(checkpoint, **metadata)
    output = tmp_path / "candidate"
    with pytest.raises(ValueError, match=message):
        run_inference(directory, checkpoint, protocol, "night", output, weights="model", tile=32)
    assert not output.exists()


def test_inference_refuses_missing_explicit_ema_before_writing(tmp_path, ema_inference_case):
    _, directory, protocol, model, _ = ema_inference_case
    plain = tmp_path / "plain.pt"
    model.save_checkpoint(plain)
    missing = tmp_path / "missing-ema"
    with pytest.raises(ValueError, match="no ema"):
        run_inference(directory, plain, protocol, "night", missing, weights="ema", tile=32)
    assert not missing.exists()


def test_native_bundle_refuses_corruption_and_path_escape(tmp_path, burst_factory):
    directory, metadata, _ = _bundle(tmp_path, burst_factory(batch=1, height=32, width=32))
    with (directory / "raw.f32").open("r+b") as stream:
        stream.write(b"\x00\x00\x00\x00")
    with pytest.raises(ValueError, match="SHA"):
        NativeEvidence(directory)
    metadata["arrays"]["raw"]["path"] = "../outside.f32"
    (directory / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="escapes"):
        NativeEvidence(directory, verify_hashes=False)


def test_nonzero_refine_2x_and_flow_jump_tiled_equal_whole(tmp_path, burst_factory, tiny_config):
    torch.manual_seed(313)
    e = burst_factory(batch=1, frames=2, height=208, width=224)
    # Inject a strong 16-px block jump across interior tile boundaries to stress flow_grad/flow_lap/H_robust/z_taylor context.
    e["flow"][:, 1, :, 6:, 1] += 6.5
    e["flow"][:, 1, 5:, :, 0] -= 4.0
    model = N7Pipeline(replace(tiny_config, frame_gap=2), fill_levels=2, lowpass_radius=1).eval()
    # Perturb ALL new v5 modules (middle_film, detail_film, support_proj, refine_2x, frame_check) to stress exact tiling!
    torch.nn.init.normal_(model.prior.middle_film.weight, std=.05)
    torch.nn.init.normal_(model.prior.detail_film.weight, std=.05)
    for proj in model.prior.support_proj:
        torch.nn.init.normal_(proj.weight, std=.05)
    torch.nn.init.normal_(model.prior.refine_2x[-1].weight, std=.06)
    torch.nn.init.normal_(model.frame_check.head.weight, std=.05)
    with torch.no_grad():
        whole = model(e)
    assert (whole["output"] - whole["physical"]).abs().max() > 1e-4
    policy = tiling_requirements(model.config, model.fill_levels, model.lowpass_radius)
    tiled = predict_tiled(model, e, tile=64, overlap=policy["halo_cells"])
    torch.testing.assert_close(tiled, whole["output"], atol=2e-7, rtol=1e-5)
    directory, _, protocol = _bundle(tmp_path, e)
    checkpoint = tmp_path / "refine_only.pt"
    model.save_checkpoint(checkpoint)
    result = run_inference(directory, checkpoint, protocol, "night", tmp_path / "out", tile=64)
    assert result["model"]["nonzero_head"] is True
