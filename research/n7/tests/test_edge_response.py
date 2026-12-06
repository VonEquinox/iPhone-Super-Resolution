"""Analytic steps, controlled halos and failure cases for the Q3 estimator."""
import math
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from measurements.edge_response import (DEFAULT_EDGES, GROOVE_EXCLUDED_EDGES, InvalidEdge, candidate_identity,
                                        candidate_sources, compare_edge, consensus_curves, crop_bounds, diverse_edges,
                                        fixed_edges, groove_filtered_summary, load_display, measure_edge, protocol_at,
                                        select)


def synthetic(angle=7., sigma=1., noise=0., gradients=False, sag=0., halo=0., polarity=1, length=192, contrast=.4):
    """Sample a continuous Gaussian step; no raster blur or estimator helpers."""
    theta = math.radians(angle)
    tangent = np.array([math.cos(theta), math.sin(theta)])
    normal = polarity * np.array([-math.sin(theta), math.cos(theta)])
    centre = np.array([159.37, 159.19])
    yy, xx = np.indices((320, 320), dtype=np.float64)
    along = (xx - centre[0]) * tangent[0] + (yy - centre[1]) * tangent[1]
    across = (xx - centre[0]) * normal[0] + (yy - centre[1]) * normal[1]
    curvature = sag / (length / 2) ** 2
    if curvature:
        # Independent closed-form real root of the distance cubic, rather than Newton projection.
        p = (1 - 2 * curvature * across) / (2 * curvature ** 2)
        q = -along / (2 * curvature ** 2)
        foot = 2 * np.sqrt(p / 3) * np.sinh(np.arcsinh(-1.5 * q / p * np.sqrt(3 / p)) / 3)
        vertical = across - curvature * foot ** 2
        distance = np.copysign(np.hypot(along - foot, vertical), vertical)
    else:
        distance = across
    response = (1 + halo) * ndtr(distance / sigma) - halo * ndtr(distance / (2 * sigma))
    low, high = np.full_like(xx, .18), np.full_like(xx, .18 + contrast)
    if gradients:
        low += gradients * (.00015 * along + .0008 * across)
        high += gradients * (-.00012 * along + .0011 * across)
    image = low + (high - low) * response
    image += np.random.default_rng(7043).normal(0, noise, image.shape)
    edge = {"endpoints": [(centre - tangent * length / 2).tolist(),
                          (centre + tangent * length / 2).tolist()], "polarity": polarity}
    return image, edge


@pytest.mark.parametrize("angle", [5., 9., 19., 33., 39., 81., 109., 161.])
@pytest.mark.parametrize("sigma", [.65, 1., 1.6, 2.2, 2.5, 3.])
def test_gaussian_analytic_width(angle, sigma):
    image, edge = synthetic(angle=angle, sigma=sigma)
    result = measure_edge(image, edge)
    expected = 2 * 1.2815515655446004 * sigma
    assert abs(result["width_mean"] - expected) < (.08 if sigma <= 2.2 else .18)
    assert max(abs(part["width"] - expected) for part in result["segments"]) < (.12 if sigma <= 2.2 else .24)
    assert result["overshoot_mean"] < .003


@pytest.mark.parametrize("angle", [7., 21., 36., 83.])
@pytest.mark.parametrize("sigma", [.75, 1.4, 2., 3.])
def test_k7_scale_noise_gradient_and_curvature(angle, sigma):
    # Q1 gives K7 fine-band Y' sigma .13--.15 code values; .15/255 is the same order.
    image, edge = synthetic(angle=angle, sigma=sigma, noise=.15 / 255, gradients=True, sag=.55)
    result = measure_edge(image, edge)
    expected = 2 * 1.2815515655446004 * sigma
    assert abs(result["width_mean"] - expected) < (.10 if sigma <= 2.2 else .18)
    assert max(abs(part["width"] - expected) for part in result["segments"]) < (.16 if sigma <= 2.2 else .24)
    assert result["overshoot_mean"] < .006
    assert .35 < result["sag"] < .75


@pytest.mark.parametrize("sigma", [.8, 1.2])
@pytest.mark.parametrize("amount", [.2, .5, 1.])
def test_known_unsharp_halo(sigma, amount):
    image, edge = synthetic(angle=19., sigma=sigma, halo=amount, gradients=True, noise=.15 / 255)
    result = measure_edge(image, edge)
    peak = math.sqrt(2 * math.log(2 * (1 + amount) / amount) / .75)
    expected = (1 + amount) * ndtr(peak) - amount * ndtr(peak / 2) - 1
    assert abs(result["overshoot_mean"] - expected) < .009
    assert abs(result["bright_overshoot_mean"] - expected) < .009
    assert abs(result["dark_undershoot_mean"] - expected) < .009


@pytest.mark.parametrize("angle", [0., 1.5, 12.5, 14., 15.5, 25.1, 26.6, 28.1, 43.5, 45., 90., 104., 135.])
def test_forbidden_angles_are_rejected(angle):
    image, edge = synthetic(angle=angle)
    with pytest.raises(InvalidEdge, match="angle"):
        measure_edge(image, edge)


def test_polarity_and_crop_origin_preserve_response():
    image, edge = synthetic(angle=19., polarity=-1, gradients=True)
    full = measure_edge(image, edge)
    cropped = measure_edge(image[70:250, 50:270], edge, origin=(50, 70))
    assert abs(full["width_mean"] - 2.5631031310892007) < .08
    assert cropped["width_mean"] == pytest.approx(full["width_mean"], abs=1e-6)
    assert cropped["overshoot_mean"] == pytest.approx(full["overshoot_mean"], abs=1e-6)


def test_independent_side_gradients_are_removed():
    image, edge = synthetic(angle=33., sigma=1.3, gradients=4.)
    result = measure_edge(image, edge)
    assert abs(result["width_mean"] - 2.5631031310892007 * 1.3) < .08
    assert result["overshoot_mean"] < .003


@pytest.mark.parametrize("angle", [7., 19., 33.])
@pytest.mark.parametrize("sigma", [.8, 1.4])
def test_day_quantisation_and_weaker_contrast(angle, sigma):
    image, edge = synthetic(angle=angle, sigma=sigma, noise=.15 / 255, contrast=.12)
    rgb = np.repeat((np.rint(image * 255) / 255)[..., None], 3, axis=-1)
    result = measure_edge(rgb, edge, quantized=True)
    assert abs(result["width_mean"] - 2.5631031310892007 * sigma) < .15
    # A plateau on an 8-bit rounding boundary can fluctuate by a code despite weak input noise.
    assert result["overshoot_mean"] * .12 * 255 < .8
    assert result["overshoot_mean"] < result["overshoot_floor"]


def test_four_sections_report_actual_width_scatter():
    _, edge = synthetic(angle=19.)
    theta = math.radians(19)
    yy, xx = np.indices((320, 320), dtype=np.float64)
    along = (xx - 159.37) * math.cos(theta) + (yy - 159.19) * math.sin(theta)
    distance = -(xx - 159.37) * math.sin(theta) + (yy - 159.19) * math.cos(theta)
    sigma = np.array([.8, 1., 1.2, 1.4])
    section = np.clip(np.floor((along + 96) / 48).astype(int), 0, 3)
    image = .18 + .4 * ndtr(distance / sigma[section])
    result = measure_edge(image, edge)
    widths = 2.5631031310892007 * sigma
    assert result["width_mean"] == pytest.approx(widths.mean(), abs=.08)
    assert result["width_sd"] == pytest.approx(widths.std(ddof=1), abs=.08)
    assert np.array([part["width"] for part in result["segments"]]) == pytest.approx(widths, abs=.12)


def test_minimum_length_and_inadequate_phase_support():
    image, edge = synthetic(angle=33., length=40)
    assert measure_edge(image, edge)["width_mean"] == pytest.approx(2.5631031310892007, abs=.15)
    image, edge = synthetic(angle=2., length=40)
    with pytest.raises(InvalidEdge, match="phase_coverage"):
        measure_edge(image, edge)


@pytest.mark.parametrize("angle", [21., 33., 69.])
@pytest.mark.parametrize("sigma", [.8, 1.4])
def test_short_noisy_edge(angle, sigma):
    image, edge = synthetic(angle=angle, sigma=sigma, length=44, noise=.15 / 255)
    result = measure_edge(image, edge)
    assert result["width_mean"] == pytest.approx(2.5631031310892007 * sigma, abs=.12)
    assert result["overshoot_mean"] < .006


@pytest.mark.parametrize("angle", [19., 71.])
def test_short_edge_with_empty_phase_bins_is_rejected(angle):
    image, edge = synthetic(angle=angle, sigma=1.4, length=44, noise=.15 / 255)
    with pytest.raises(InvalidEdge, match="phase_coverage"):
        measure_edge(image, edge)


def test_selection_does_not_count_collinear_windows_twice():
    theta = math.radians(7)
    tangent = np.array([math.cos(theta), math.sin(theta)])
    eligible = []
    for i, centre in enumerate((np.array([500., 500.]), np.array([500., 500.]) + 500 * tangent,
                                np.array([3500., 3000.]))):
        edge = {"endpoints": [(centre - 48 * tangent).tolist(), (centre + 48 * tangent).tolist()], "polarity": 1}
        eligible.append({"edge": edge, "detector_line": i,
                         "quality": {"flat_fraction_max": .01 + i * .01, "contrast_min": .2}})
    result = diverse_edges(eligible, 3)
    assert {item["detector_line"] for item in result} == {0, 2}


def test_invalid_inputs_do_not_produce_favourable_values():
    image, edge = synthetic(length=39)
    with pytest.raises(InvalidEdge, match="length"):
        measure_edge(image, edge)
    image, edge = synthetic()
    with pytest.raises(InvalidEdge, match="contrast"):
        measure_edge(np.full_like(image, .3), edge)
    with pytest.raises(InvalidEdge, match="bright"):
        measure_edge(image + .31, edge)
    image[100, 100] = np.nan
    with pytest.raises(InvalidEdge, match="nonfinite"):
        measure_edge(image, edge)
    image, edge = synthetic(sigma=4.)
    with pytest.raises(InvalidEdge, match="transition_support"):
        measure_edge(image, edge)


def test_spatial_dispersion_and_strict_candidate_gate():
    reference = {"segments": [{"width": 2., "overshoot": .02} for _ in range(4)]}
    candidate = {"segments": [{"width": w, "overshoot": .025} for w in (1.9, 2.1, 2.2, 2.2)]}
    comparison = compare_edge(candidate, reference)
    assert not comparison["strict_pass"]
    assert comparison["width"]["delta"] == pytest.approx(.1)
    assert comparison["width"]["difference"] == "unresolved"
    assert comparison["overshoot"]["difference"] == "unresolved"
    sharp = {"segments": [{"width": 1.5, "overshoot": .02} for _ in range(4)]}
    assert compare_edge(sharp, reference)["strict_pass"]
    assert compare_edge(sharp, reference)["width"]["difference"] == "better"
    halo = {"segments": [{"width": 1.5, "overshoot": .07} for _ in range(4)]}
    assert not compare_edge(halo, reference)["strict_pass"]
    assert compare_edge(halo, reference)["overshoot"]["difference"] == "worse"
    quantized = dict(halo, width_floor=.7, overshoot_floor=.08)
    comparison = compare_edge(quantized, reference)
    assert not comparison["strict_pass"]
    assert comparison["width"]["difference"] == comparison["overshoot"]["difference"] == "unresolved"


def test_tiff_can_match_png_rounding_without_resampling(monkeypatch):
    import tifffile
    pixel = np.array([.5, 1.5, 2.5], np.float32) / 255
    source = np.broadcast_to(pixel, (4242, 5656, 3))
    def readonly(_path, mode):
        assert mode == "r"
        return source

    monkeypatch.setattr(tifffile, "memmap", readonly)
    display = lambda linear, _ev: linear * 255
    unrounded = load_display(Path("controlled.tiff"), display, (10, 20, 12, 22))
    quantized = load_display(Path("controlled.tiff"), display, (10, 20, 12, 22), quantize=True)
    assert unrounded[0, 0] * 255 == pytest.approx([.5, 1.5, 2.5])
    assert quantized.shape == (2, 2, 3)
    assert quantized[0, 0] * 255 == pytest.approx([0., 2., 2.])


@pytest.fixture
def scratch():
    root = Path("/tmp/n7-codex/work/edges")
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="test-", dir=root) as directory:
        yield Path(directory)


def test_candidate_receipts_bind_one_checkpoint(scratch):
    paths, protocol = {}, {"scenes": {}}
    for scene in ("night", "scene-1"):
        directory = scratch / scene
        directory.mkdir()
        path = directory / "full.png"
        path.write_bytes(b"controlled identity fixture")
        paths[scene] = path
        protocol["scenes"][scene] = {"render_contract_sha256": "b" * 64}
        receipt = {"schema": "glasscam-candidate-full-export-v1", "scene": scene,
                   "dimensions": [5656, 4242], "render_contract_sha256": "b" * 64,
                   "model": {"name": "N7-control", "checkpoint_sha256": "a" * 64},
                   "files": {"full.png": {"bytes": 27, "sha256": hashlib.sha256(b"controlled identity fixture").hexdigest()}}}
        (directory / "full-assets.json").write_text(json.dumps(receipt))
    records, bound = candidate_identity(paths, protocol)
    assert bound
    assert records["night"]["checkpoint_sha256"] == "a" * 64
    receipt["model"]["checkpoint_sha256"] = "c" * 64
    paths["scene-1"].with_name("full-assets.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="one checkpoint"):
        candidate_identity(paths, protocol)
    paths["night"].write_bytes(b"changed")
    with pytest.raises(ValueError, match="identity mismatch"):
        candidate_identity(paths, protocol)


def test_bare_candidate_is_measurable_but_not_bound(scratch):
    path = scratch / "linear.tiff"
    path.write_bytes(b"bare input")
    name, paths = candidate_sources(f"N7={path}", ["night", "scene-1", "scene-2", "scene-3"])
    assert name == "N7" and paths == {"night": path.resolve()}
    _, bound = candidate_identity(paths, {"scenes": {}})
    assert not bound
    with pytest.raises(ValueError, match="distinct"):
        candidate_sources(f"K7={path}", ["night"])
    with pytest.raises(ValueError, match="day comparisons"):
        candidate_sources(f"N7={path}", ["scene-1"])


def test_select_cannot_overwrite_frozen_file(scratch):
    output = scratch / "edges.json"
    output.write_text("frozen definition")
    with pytest.raises(ValueError, match="cannot be overwritten"):
        select(SimpleNamespace(output=output, review=scratch / "review", audit=scratch / "audit.json"))
    assert output.read_text() == "frozen definition"
    assert not (scratch / "review").exists()


def test_frozen_edges_cover_four_scenes_with_valid_support():
    _, identity = protocol_at()
    frozen = fixed_edges(DEFAULT_EDGES, identity)
    counts = {scene: sum(edge["scene"] == scene for edge in frozen["edges"])
              for scene in ("night", "scene-1", "scene-2", "scene-3")}
    assert 12 <= sum(counts.values()) <= 20
    assert counts["night"] > max(counts[scene] for scene in ("scene-1", "scene-2", "scene-3"))
    assert min(counts.values()) >= 2
    for edge in frozen["edges"]:
        x0, y0, x1, y1 = crop_bounds(edge, (4242, 5656))
        assert 0 <= x0 < x1 <= 5656 and 0 <= y0 < y1 <= 4242
        assert np.linalg.norm(np.diff(np.asarray(edge["endpoints"]), axis=0)) >= 40
        assert edge["qualification"]["bright_max"] < .85
        assert edge["qualification"]["position_spread_px"] <= 1.5


def test_fixed_curve_measurement_recovers_analytic_width_and_rejects_bad_curve():
    image, edge = synthetic(angle=19., sigma=1.2, noise=.15 / 255, gradients=True, sag=.55)
    length = float(np.linalg.norm(np.diff(np.asarray(edge["endpoints"]), axis=0)))
    true_curve = [0., 0., .55 / (length / 2) ** 2]
    measured = measure_edge(image, edge, fixed_curve=true_curve)
    expected_width = 2 * 1.2815515655446004 * 1.2
    assert abs(measured["width_mean"] - expected_width) < .10
    assert measured["overshoot_mean"] < .006
    assert measured["curve"] == pytest.approx(true_curve)
    assert measured["sag"] == pytest.approx(.55, abs=1e-6)
    for bad in ([0., 0.], [0., float("nan"), 0.]):
        with pytest.raises(InvalidEdge, match="curve"):
            measure_edge(image, edge, fixed_curve=bad)


def test_groove_filtered_13_companion_excludes_only_three_grooves_and_preserves_frozen_16():
    assert GROOVE_EXCLUDED_EDGES == ("night-07", "scene-1-01", "scene-2-03")
    edges = ([{"id": f"night-{i:02d}", "scene": "night"} for i in range(1, 8)]
             + [{"id": f"scene-1-{i:02d}", "scene": "scene-1"} for i in range(1, 4)]
             + [{"id": f"scene-2-{i:02d}", "scene": "scene-2"} for i in range(1, 4)]
             + [{"id": f"scene-3-{i:02d}", "scene": "scene-3"} for i in range(1, 4)])
    assert len(edges) == 16

    def segs(width, over):
        return {"segments": [{"width": width, "overshoot": over} for _ in range(4)]}

    results = {name: {} for name in ("V13", "Shadow-r15", "K7", "N7")}
    consensus_results = {name: {} for name in ("V13", "Shadow-r15", "K7", "N7")}
    comparisons = {"N7": {"edges": {}, "complete": True, "strict_numeric_pass": False}}
    for idx, edge in enumerate(edges):
        eid = edge["id"]
        groove = eid in GROOVE_EXCLUDED_EDGES
        results["V13"][eid] = dict(segs(2.0, .02), curve=[.1 * idx, .001, 0.])
        results["Shadow-r15"][eid] = dict(segs(2.4, .02), curve=[.1 * idx + .3, .002, 0.])
        results["K7"][eid] = dict(segs(2.2, .02), curve=[.1 * idx + .6, .003, 0.])
        results["N7"][eid] = dict(segs(2.6 if groove else 1.8, .90 if groove else .015), curve=[.1 * idx, .002, 0.])
        comparisons["N7"]["edges"][eid] = compare_edge(results["N7"][eid], results["K7"][eid])
        if not groove:
            for name in ("V13", "Shadow-r15", "K7", "N7"):
                consensus_results[name][eid] = segs(1.7 if name == "N7" else 2.2, .01 if name == "N7" else .02)

    # Frozen 16-edge comparison keeps all 16 edges (3 groove edges fail).
    assert len(comparisons["N7"]["edges"]) == 16
    assert sum(row["strict_pass"] for row in comparisons["N7"]["edges"].values()) == 13

    summary = groove_filtered_summary(
        edges, results, comparisons, consensus_results=consensus_results,
        expected_total=13, checkpoint_verified={"N7": True})
    assert summary["excluded_edges"] == ["night-07", "scene-1-01", "scene-2-03"]
    assert summary["edge_count"] == 13
    assert len(summary["included_edges"]) == 13
    assert set(GROOVE_EXCLUDED_EDGES).isdisjoint(summary["included_edges"])
    assert set(summary["consensus_curves"]) == set(summary["included_edges"])
    for idx, edge in enumerate(edges):
        eid = edge["id"]
        if eid not in GROOVE_EXCLUDED_EDGES:
            assert summary["consensus_curves"][eid] == pytest.approx([.1 * idx + .3, .002, 0.])

    frozen_13 = summary["comparisons"]["N7"]
    assert frozen_13["strict_passed"] == 13 and frozen_13["valid_count"] == 13
    assert frozen_13["complete"] and frozen_13["strict_numeric_pass"] and frozen_13["strict_q3_pass"]
    assert frozen_13["mean_width_delta_vs_k7"] == pytest.approx(-.4)
    assert frozen_13["mean_overshoot_delta_vs_k7"] == pytest.approx(-.005)
    assert set(frozen_13["by_scene"]) == {"night", "scene-1", "scene-2", "scene-3"}
    assert frozen_13["by_scene"]["night"]["valid_count"] == 6
    assert frozen_13["by_scene"]["scene-1"]["valid_count"] == 2
    assert frozen_13["by_scene"]["scene-2"]["valid_count"] == 2
    assert frozen_13["by_scene"]["scene-3"]["valid_count"] == 3

    cons_13 = summary["consensus_comparisons"]["N7"]
    assert cons_13["strict_passed"] == 13 and cons_13["strict_numeric_pass"]
    assert cons_13["mean_width_delta_vs_k7"] == pytest.approx(-.5)
    assert cons_13["mean_overshoot_delta_vs_k7"] == pytest.approx(-.01)
    # Original 16-edge comparisons dict was never mutated.
    assert len(comparisons["N7"]["edges"]) == 16
