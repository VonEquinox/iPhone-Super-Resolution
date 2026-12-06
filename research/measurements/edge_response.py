"""Fixed natural slanted edges on the unrotated 5656x4242 benchmark grid.

Measurements use Y' = .2126 R' + .7152 G' + .0722 B' at common-display 0 EV, white = 1.
Night TIFFs keep the unrounded frozen display; day PNGs retain their stored quantisation.
If any night candidate is a PNG, all night methods use PNG-equivalent rounding in that run.
This is a display edge response, not an optical MTF or a scene-linear PSF estimate.

Only localisation uses interpolated profiles. All ESF samples are original pixel centres,
projected normally onto a quadratic. Independent side planes, fitted 8--12 px away (always
beyond 4 px), define a spatially varying black and white level. Quarter-pixel bins contain
the median intensity and median actual distance, with no subsequent ESF smoothing.
Width is the central rising 10--90 transition. Overshoot is the larger of bright overshoot
and dark undershoot, as a fraction of the local step, measured within +/-8 px.
Widths above 8 px are invalid: the fixed side bands no longer provide independent plateaus.

The four equal along-edge sections share the fitted geometry but have independent planes
and ESFs. Their sample SD describes spatial variation, not independent repeated captures.
Candidate strict pass requires both means <= K7 on every frozen edge. A separate descriptive
significance flag uses max(.25 px or .01 step, t(3,.975)*SD(paired differences)/sqrt(4));
spatial correlation prevents interpreting this as a calibrated confidence interval.
For quantised inputs a one-code-value propagation floor is also applied to width and overshoot.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
if __package__:
    from .flat_noise import frozen_display, LUMA
    from .frozen import frozen_file
else:
    from flat_noise import frozen_display, LUMA
    from frozen import frozen_file


BIN = .25
GUARD = 8.
BAND = 12.
ESF_RADIUS = 8.
MAX_WIDTH = 8.
BRIGHT_LIMIT = .85
MIN_CONTRAST = .04
MIN_DETECTED_LENGTH = 48.
FORBIDDEN = np.array([0., 14., 26.6, 45.])
METHODS = ("V13", "Shadow-r15", "K7")
SCENES = ("night", "scene-1", "scene-2", "scene-3")
QUOTAS = {"night": 7, "scene-1": 3, "scene-2": 3, "scene-3": 3}
GROOVE_EXCLUDED_EDGES = ("night-07", "scene-1-01", "scene-2-03")
DEFAULT_EDGES = Path(__file__).with_name("edges.json")


class InvalidEdge(ValueError):
    """An edge cannot support this measurement; never substitute a favourable zero."""

    def __init__(self, reason, detail=""):
        self.reason = reason
        super().__init__(reason + (": " + detail if detail else ""))


def folded_angle(direction):
    angle = np.degrees(np.arctan2(direction[..., 1], direction[..., 0])) % 90
    return np.minimum(angle, 90 - angle)


def allowed_angle(direction):
    angle = np.asarray(folded_angle(np.asarray(direction)))
    return bool(np.all(np.min(np.abs(angle[..., None] - FORBIDDEN), axis=-1) > 1.5 + 1e-10))


def geometry(edge):
    points = np.asarray(edge["endpoints"], np.float64)
    if points.shape != (2, 2) or not np.isfinite(points).all():
        raise InvalidEdge("geometry", "two finite (x,y) endpoints required")
    length = float(np.linalg.norm(points[1] - points[0]))
    if length < 40 - 1e-8:
        raise InvalidEdge("length", f"{length:.2f} < 40 px")
    tangent = (points[1] - points[0]) / length
    if not allowed_angle(tangent):
        raise InvalidEdge("angle", f"folded angle {folded_angle(tangent):.3f} deg")
    if edge.get("polarity") not in (-1, 1):
        raise InvalidEdge("polarity", "expected -1 or +1 relative to (-ty,tx)")
    normal = edge["polarity"] * np.array([-tangent[1], tangent[0]])
    return points.mean(0), tangent, normal, length


def crop_bounds(edge, shape, margin=BAND + 5):
    centre, tangent, normal, length = geometry(edge)
    corners = np.array([centre + s * tangent * length / 2 + d * normal * margin
                        for s in (-1, 1) for d in (-1, 1)])
    lo = np.floor(corners.min(0) - 3).astype(int)
    hi = np.ceil(corners.max(0) + 4).astype(int)
    if np.any(lo < 0) or hi[0] > shape[1] or hi[1] > shape[0]:
        raise InvalidEdge("boundary", "sampling band leaves image")
    return int(lo[0]), int(lo[1]), int(hi[0]), int(hi[1])


def robust_fit(matrix, values):
    fit = np.linalg.lstsq(matrix, values, rcond=None)[0]
    for _ in range(5):
        residual = values - matrix @ fit
        scale = max(1.4826 * np.median(np.abs(residual - np.median(residual))), 1e-7)
        weight = np.minimum(1., 1.5 * scale / np.maximum(np.abs(residual), 1e-12))
        root = np.sqrt(weight)
        fit = np.linalg.lstsq(matrix * root[:, None], values * root, rcond=None)[0]
    return fit


def project(u, v, curve):
    """Signed closest-point distance to v = c0 + c1*u + c2*u**2."""
    foot = u.copy()
    for _ in range(5):
        q = np.polynomial.polynomial.polyval(foot, curve)
        slope = curve[1] + 2 * curve[2] * foot
        foot -= ((foot - u) + (q - v) * slope) / (1 + slope * slope + (q - v) * 2 * curve[2])
    q = np.polynomial.polynomial.polyval(foot, curve)
    distance = (v - q) * np.sqrt(1 + (curve[1] + 2 * curve[2] * foot) ** 2)
    return foot, distance


def side_planes(values, u, v, distance, mask):
    matrix = np.column_stack((np.ones(values.size), u, v))
    planes, residuals = [], []
    for sign in (-1, 1):
        take = mask & (sign * distance >= GUARD) & (sign * distance <= BAND)
        if np.count_nonzero(take) < 24 or np.linalg.matrix_rank(matrix[take]) < 3:
            raise InvalidEdge("support", "insufficient pixels for a side plane")
        plane = robust_fit(matrix[take], values[take])
        planes.append(plane)
        residuals.append(float(np.sqrt(np.mean((values[take] - matrix[take] @ plane) ** 2))))
    low, high = (matrix @ plane for plane in planes)
    contrast = high - low
    if float(np.min(contrast[mask])) < MIN_CONTRAST:
        raise InvalidEdge("contrast", f"minimum step {np.min(contrast[mask]):.4f}")
    bright = max(float(np.quantile(values[mask & (distance >= GUARD)], .99)),
                 float(np.max(high[mask & (np.abs(distance) <= BAND)])))
    if bright >= BRIGHT_LIMIT:
        raise InvalidEdge("bright", f"bright plateau {bright:.4f} >= .85 display white")
    return (values - low) / contrast, np.asarray(planes), residuals, float(np.median(contrast[mask])), bright


def locate(values, u, v, shape, edge, origin):
    centre, tangent, normal, length = geometry(edge)
    curve = np.zeros(3)
    along = np.arange(-length / 2 + 2, length / 2 - 1, 1.)
    across = np.arange(-4., 4.001, .125)
    for _ in range(3):
        foot, distance = project(u, v, curve)
        mask = (np.abs(foot) <= length / 2) & (np.abs(distance) <= BAND)
        normalised, _, _, _, _ = side_planes(values, u, v, distance, mask)
        image = gaussian_filter(normalised.reshape(shape), .6)
        predicted = np.polynomial.polynomial.polyval(along, curve)
        coordinates = (centre + along[:, None, None] * tangent +
                       (predicted[:, None] + across)[..., None] * normal - np.asarray(origin))
        profiles = cv2.remap(image.astype(np.float32), coordinates[..., 0].astype(np.float32),
                             coordinates[..., 1].astype(np.float32), cv2.INTER_LINEAR)
        found, positions = [], []
        for row, profile in enumerate(profiles):
            crossing = np.flatnonzero((profile[:-1] <= .5) & (profile[1:] > .5))
            if not len(crossing):
                continue
            i = crossing[np.argmin(np.abs(across[crossing] + .0625))]
            position = across[i] + .125 * (.5 - profile[i]) / (profile[i + 1] - profile[i])
            if abs(position) <= 3.5:
                found.append(along[row])
                positions.append(predicted[row] + position)
        if len(found) < .9 * len(along):
            raise InvalidEdge("localisation", "missing central half-height crossings")
        found, positions = np.asarray(found), np.asarray(positions)
        matrix = np.column_stack((np.ones(len(found)), found, found * found))
        curve = robust_fit(matrix, positions)
    residual = positions - matrix @ curve
    residual_p90 = float(np.quantile(np.abs(residual), .9))
    if residual_p90 > .45:
        raise InvalidEdge("straightness", f"90% localisation residual {residual_p90:.3f} px")
    checked = np.linspace(-length / 2, length / 2, 65)
    if np.max(np.abs(np.polynomial.polynomial.polyval(checked, curve))) > 3.5:
        raise InvalidEdge("localisation", "edge moved more than 3.5 px from fixed line")
    sag = float(abs(curve[2]) * (length / 2) ** 2)
    if sag > 1.5:
        raise InvalidEdge("curvature", f"sag {sag:.3f} > 1.5 px")
    slopes = curve[1] + 2 * curve[2] * checked
    if not allowed_angle(tangent + slopes[:, None] * normal):
        raise InvalidEdge("angle", "fitted local tangent enters a forbidden interval")
    return curve, residual_p90, sag


def esf(distance, normalised):
    """Median ESF at the actual median sample abscissae in fixed .25 px bins."""
    index = np.floor((distance + ESF_RADIUS) / BIN).astype(int)
    count = int(2 * ESF_RADIUS / BIN)
    x, y, samples = [], [], []
    for k in range(count):
        take = index == k
        samples.append(int(np.count_nonzero(take)))
        if not samples[-1]:
            raise InvalidEdge("phase_coverage", f"empty quarter-pixel bin {k}")
        x.append(float(np.median(distance[take])))
        y.append(float(np.median(normalised[take])))
    x, y = np.asarray(x), np.asarray(y)

    def crossings(level):
        i = np.flatnonzero((y[:-1] <= level) & (y[1:] > level))
        return x[i] + (level - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i])

    middle = crossings(.5)
    if not len(middle):
        raise InvalidEdge("transition", "no central half-height crossing")
    middle = middle[np.argmin(np.abs(middle))]
    left, right = crossings(.1), crossings(.9)
    left, right = left[left < middle], right[right > middle]
    if not len(left) or not len(right):
        raise InvalidEdge("transition", "10--90 transition not bracketed")
    lo, hi = float(left[-1]), float(right[0])
    if hi - lo > MAX_WIDTH:
        raise InvalidEdge("transition_support", f"width {hi - lo:.3f} > {MAX_WIDTH:g} px; plateaus outside supported range")
    bright = max(0., float(y.max()) - 1)
    dark = max(0., -float(y.min()))
    return {"width": hi - lo, "overshoot": max(bright, dark), "bright_overshoot": bright,
            "dark_undershoot": dark, "x10": lo, "x90": hi, "x": x.tolist(),
            "y": y.tolist(), "counts": samples}


def measure_edge(image, edge, *, origin=(0, 0), quantized=False, fixed_curve=None):
    """Measure one fixed edge in display RGB or Y', both normalised to white=1."""
    image = np.asarray(image)
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3):
        raise InvalidEdge("image", "expected HxW Y' or HxWx3 display RGB")
    if not np.isfinite(image).all():
        raise InvalidEdge("image", "nonfinite pixels")
    centre, tangent, normal, length = geometry(edge)
    yy, xx = np.indices(image.shape[:2], dtype=np.float64)
    xx, yy = xx.ravel() + origin[0] - centre[0], yy.ravel() + origin[1] - centre[1]
    u, v = xx * tangent[0] + yy * tangent[1], xx * normal[0] + yy * normal[1]
    values = np.asarray(image @ LUMA if image.ndim == 3 else image, np.float64).ravel()
    if fixed_curve is None:
        curve, residual, sag = locate(values, u, v, image.shape[:2], edge, origin)
    else:
        curve = np.asarray(fixed_curve, dtype=np.float64)
        if curve.shape != (3,) or not np.isfinite(curve).all():
            raise InvalidEdge("curve", "fixed curve requires three finite quadratic coefficients")
        residual = 0.0
        sag = float(abs(curve[2]) * (length / 2) ** 2)
    along, distance = project(u, v, curve)
    mask = (np.abs(along) <= length / 2) & (np.abs(distance) <= BAND)
    _, planes, flat_rms, contrast, bright = side_planes(values, u, v, distance, mask)
    if image.ndim == 3:
        bright_rgb = image.reshape(-1, 3)[mask & (distance >= GUARD)]
        if float(np.quantile(bright_rgb, .99, axis=0).max()) >= BRIGHT_LIMIT:
            raise InvalidEdge("bright", "bright-side RGB 99th percentile >= .85")
    segments = []
    for i in range(4):
        section = mask & (along >= -length / 2 + i * length / 4) & (along < -length / 2 + (i + 1) * length / 4)
        norm, fitted, rms, step, level = side_planes(values, u, v, distance, section)
        take = section & (np.abs(distance) < ESF_RADIUS)
        response = esf(distance[take], norm[take])
        response.update(planes=fitted.tolist(), flat_rms=rms, contrast=step, bright=level)
        segments.append(response)
    result = {"segments": segments, "curve": curve.tolist(), "length": length,
              "angle": float(folded_angle(tangent)), "localisation_p90": residual, "sag": sag,
              "contrast": contrast, "bright": bright, "planes": planes.tolist(), "flat_rms": flat_rms}
    for field in ("width", "overshoot", "bright_overshoot", "dark_undershoot"):
        entries = np.array([segment[field] for segment in segments])
        result[field + "_mean"] = float(entries.mean())
        result[field + "_sd"] = float(entries.std(ddof=1))
    width_floor, overshoot_floor = .25, .01
    if quantized:
        width_bounds, over_bounds = [], []
        for part in segments:
            one_code = 1 / (255 * part["contrast"])
            slopes = [max(.001, np.interp(part[key] + .5, part["x"], part["y"]) -
                          np.interp(part[key] - .5, part["x"], part["y"])) for key in ("x10", "x90")]
            width_bounds.append(one_code * sum(1 / slope for slope in slopes))
            over_bounds.append(one_code)
        width_floor = max(width_floor, float(np.mean(width_bounds)))
        overshoot_floor = max(overshoot_floor, float(np.mean(over_bounds)))
    result.update(quantized=quantized, width_floor=width_floor, overshoot_floor=overshoot_floor)
    return result


def compare_edge(candidate, reference):
    """Strict Q3 inequalities and separate, dispersion-aware descriptive flags."""
    out = {}
    for field, floor in (("width", .25), ("overshoot", .01)):
        differences = np.array([s[field] for s in candidate["segments"]]) - np.array([s[field] for s in reference["segments"]])
        if differences.shape != (4,) or not np.isfinite(differences).all():
            raise ValueError("four finite, corresponding segments required")
        delta = float(differences.mean())
        floor = max(floor, candidate.get(field + "_floor", floor), reference.get(field + "_floor", floor))
        threshold = max(floor, 3.182446305284263 * float(differences.std(ddof=1)) / 2)
        out[field] = {"delta": delta, "threshold": threshold, "resolution_floor": floor, "strict_pass": delta <= 0,
                      "difference": "worse" if delta > threshold else "better" if delta < -threshold else "unresolved"}
    out["strict_pass"] = all(out[field]["strict_pass"] for field in ("width", "overshoot"))
    return out


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def protocol_at():
    path = frozen_file("benchmark/protocol.json")
    return json.loads(path.read_text()), sha256(path)


def verify_record(context, record):
    path = context / record["path"]
    if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
        raise ValueError(f"baseline identity mismatch: {path}")


def load_display(path, display, rect=None, quantize=False):
    """Read stored landscape axes without EXIF rotation or method-specific adjustment."""
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile

        source = tifffile.memmap(path, mode="r")
        if source.shape != (4242, 5656, 3) or source.dtype != np.dtype("float32"):
            raise ValueError(f"expected 5656x4242 Float32 RGB TIFF: {path}")
        if rect is not None:
            x0, y0, x1, y1 = rect
            source = source[y0:y1, x0:x1]
        encoded = display(source, 0)
        return (np.rint(encoded) if quantize else encoded) / 255.
    source = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if source is None or source.shape != (4242, 5656, 3) or source.dtype != np.uint8:
        raise ValueError(f"expected 5656x4242 uint8 RGB full.png: {path}")
    if rect is not None:
        x0, y0, x1, y1 = rect
        source = source[y0:y1, x0:x1]
    return source[..., ::-1].astype(np.float32) / 255.


def baseline_sources(context, protocol, scene):
    return {name: protocol["scenes"][scene]["baselines"][name]["linear" if scene == "night" else "full"]
            for name in METHODS}


def measure_source(path, display, edges, *, quantize=False, fixed_curves=None):
    results = {}
    image = None if path.suffix.lower() in (".tif", ".tiff") else load_display(path, display)
    for edge in edges:
        rect = crop_bounds(edge, (4242, 5656))
        x0, y0, x1, y1 = rect
        crop = load_display(path, display, rect, quantize=quantize) if image is None else image[y0:y1, x0:x1]
        curve = fixed_curves.get(edge["id"]) if fixed_curves is not None else None
        try:
            results[edge["id"]] = measure_edge(
                crop, edge, origin=(x0, y0), quantized=quantize or image is not None, fixed_curve=curve)
        except InvalidEdge as error:
            results[edge["id"]] = {"invalid": str(error)}
    return results


def consensus_curves(edges, results, *, excluded=GROOVE_EXCLUDED_EDGES):
    """Mean three-baseline quadratic curve for each non-excluded edge."""
    excluded_set = set(excluded)
    curves = {}
    for edge in edges:
        eid = edge["id"]
        if eid in excluded_set:
            continue
        if all(name in results and eid in results[name] and "curve" in results[name][eid] for name in METHODS):
            curves[eid] = np.mean([np.asarray(results[name][eid]["curve"], dtype=np.float64) for name in METHODS],
                                  axis=0).tolist()
    return curves


def _summarize_edge_comparisons(clean_edges, rows_by_method, *, expected_total=None, checkpoint_verified=None):
    summaries = {}
    scenes = list(dict.fromkeys(edge["scene"] for edge in clean_edges))
    total_expected = len(clean_edges) if expected_total is None else expected_total
    for name, rows in rows_by_method.items():
        valid = [row for row in rows.values() if not row.get("invalid")]
        complete = len(clean_edges) == total_expected and len(valid) == len(clean_edges)
        numeric = complete and all(row["strict_pass"] for row in rows.values())
        verified = bool(checkpoint_verified.get(name, False)) if checkpoint_verified is not None else False
        by_scene = {}
        for scene in scenes:
            subset = [rows[edge["id"]] for edge in clean_edges if edge["scene"] == scene and not rows[edge["id"]].get("invalid")]
            by_scene[scene] = {
                "valid_count": len(subset),
                "mean_width_delta_vs_k7": float(np.mean([row["width"]["delta"] for row in subset])) if subset else None,
                "mean_overshoot_delta_vs_k7": float(np.mean([row["overshoot"]["delta"] for row in subset])) if subset else None,
                "k7_significantly_narrower": sum(row["width"]["difference"] == "worse" for row in subset),
                "k7_significantly_wider": sum(row["width"]["difference"] == "better" for row in subset),
            }
        summaries[name] = {
            "edges": rows,
            "edge_count": len(clean_edges),
            "valid_count": len(valid),
            "strict_passed": sum(bool(row["strict_pass"]) for row in rows.values()),
            "complete": complete,
            "strict_numeric_pass": numeric,
            "checkpoint_verified": verified,
            "strict_q3_pass": numeric and verified,
            "mean_width_delta_vs_k7": float(np.mean([row["width"]["delta"] for row in valid])) if valid else None,
            "mean_overshoot_delta_vs_k7": float(np.mean([row["overshoot"]["delta"] for row in valid])) if valid else None,
            "k7_narrower_count": sum(row["width"]["delta"] > 0 for row in valid),
            "k7_significantly_narrower_count": sum(row["width"]["difference"] == "worse" for row in valid),
            "by_scene": by_scene,
        }
    return summaries


def groove_filtered_summary(edges, results, comparisons, *, excluded=GROOVE_EXCLUDED_EDGES,
                            consensus_results=None, expected_total=None, checkpoint_verified=None):
    """Companion summary excluding physical narrow-groove edges (and optionally using fixed consensus curves)."""
    excluded_set = set(excluded)
    clean_edges = [edge for edge in edges if edge["id"] not in excluded_set]
    clean_ids = [edge["id"] for edge in clean_edges]
    frozen_rows = {
        name: {eid: comp["edges"][eid] for eid in clean_ids if eid in comp["edges"]}
        for name, comp in comparisons.items()
    }
    filtered_comparisons = _summarize_edge_comparisons(
        clean_edges, frozen_rows, expected_total=expected_total, checkpoint_verified=checkpoint_verified)
    curves = consensus_curves(edges, results, excluded=excluded)
    consensus_comparisons = None
    if consensus_results is not None:
        cons_rows = {}
        for name in consensus_results:
            if name == "K7":
                continue
            rows = {}
            for edge in clean_edges:
                eid = edge["id"]
                candidate = consensus_results[name].get(eid)
                reference = consensus_results.get("K7", {}).get(eid)
                rows[eid] = (compare_edge(candidate, reference)
                             if candidate and reference and "invalid" not in candidate and "invalid" not in reference
                             else {"strict_pass": False, "invalid": True})
            cons_rows[name] = rows
        consensus_comparisons = _summarize_edge_comparisons(
            clean_edges, cons_rows, expected_total=expected_total, checkpoint_verified=checkpoint_verified)
    return {
        "excluded_edges": list(excluded),
        "included_edges": clean_ids,
        "edge_count": len(clean_ids),
        "comparisons": filtered_comparisons,
        "consensus_curves": curves,
        "consensus_results": consensus_results,
        "consensus_comparisons": consensus_comparisons,
    }


def review_edge(path, edge, images, measurements):
    """Three columns, annotated and untouched rows, each at exactly one image pixel per pixel."""
    rect = crop_bounds(edge, (4242, 5656), margin=BAND + 12)
    x0, y0, x1, y1 = rect
    width, height = x1 - x0, y1 - y0
    panel = max(width, 220)
    canvas = np.full((2 * height + 92, 3 * panel, 3), 28, np.uint8)
    centre, tangent, normal, length = geometry(edge)
    along = np.linspace(-length / 2, length / 2, max(2, int(length * 2)))
    for column, name in enumerate(METHODS):
        crop = np.rint(np.clip(images[name][y0:y1, x0:x1], 0, 1) * 255).astype(np.uint8)[..., ::-1].copy()
        marked = crop.copy()
        curve = np.asarray(measurements[name]["curve"])
        distance = np.polynomial.polynomial.polyval(along, curve)
        for offset, colour in ((-BAND, (255, 200, 0)), (BAND, (255, 200, 0)),
                               (-GUARD, (40, 190, 40)), (GUARD, (40, 190, 40))):
            points = centre + along[:, None] * tangent + (distance + offset)[:, None] * normal - (x0, y0)
            cv2.polylines(marked, [np.rint(points).astype(np.int32)], False, colour, 1, cv2.LINE_8)
        points = centre + along[:, None] * tangent + distance[:, None] * normal - (x0, y0)
        for start in range(0, len(points), 24):
            cv2.polylines(marked, [np.rint(points[start:start + 7]).astype(np.int32)], False, (0, 220, 255), 1, cv2.LINE_8)
        for u in np.linspace(-length / 2, length / 2, 5):
            mid = centre + u * tangent + np.polynomial.polynomial.polyval(u, curve) * normal - (x0, y0)
            cv2.line(marked, tuple(np.rint(mid - BAND * normal).astype(int)),
                     tuple(np.rint(mid + BAND * normal).astype(int)), (0, 150, 240), 1, cv2.LINE_8)
        left = column * panel + (panel - width) // 2
        canvas[50:50 + height, left:left + width] = marked
        canvas[72 + height:72 + 2 * height, left:left + width] = crop
        cv2.putText(canvas, name + "  100% / 0 EV", (column * panel + 5, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, .42, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"x={x0}:{x1} y={y0}:{y1}", (column * panel + 5, 39),
                    cv2.FONT_HERSHEY_SIMPLEX, .35, (210, 210, 210), 1, cv2.LINE_AA)
    cv2.putText(canvas, edge["id"] + f"  yellow: edge; cyan: +/-{BAND:g}px; green: +/-{GUARD:g}px; lower: unmarked",
                (5, canvas.shape[0] - 5), cv2.FONT_HERSHEY_SIMPLEX, .35, (225, 225, 225), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"could not write {path}")


def diverse_edges(eligible, count):
    """Spread location, orientation and contrast without using width or overshoot scores."""
    if not eligible:
        return []
    features = []
    for item in eligible:
        edge, quality = item["edge"], item["quality"]
        centre, tangent, _, _ = geometry(edge)
        theta = np.arctan2(tangent[1], tangent[0])
        features.append([2 * centre[0] / 5656, 2 * centre[1] / 4242,
                         .45 * np.cos(2 * theta), .45 * np.sin(2 * theta),
                         .35 * np.log(quality["contrast_min"] / MIN_CONTRAST)])
    features = np.asarray(features)
    first = min(range(len(eligible)), key=lambda i: eligible[i]["quality"]["flat_fraction_max"])
    chosen = [first]
    while len(chosen) < min(count, len(eligible)):
        distance = np.min(np.linalg.norm(features[:, None] - features[chosen][None], axis=-1), axis=1)
        distance[chosen] = -1
        # Almost coincident detections of the same physical segment cannot fill the quota.
        for i, item in enumerate(eligible):
            centre, tangent, normal, _ = geometry(item["edge"])
            for j in chosen:
                other, direction, perpendicular, _ = geometry(eligible[j]["edge"])
                offset = centre - other
                collinear = (abs(tangent @ direction) > np.cos(np.deg2rad(2)) and
                             abs(offset @ normal) < 8 and abs(offset @ perpendicular) < 8)
                if item["detector_line"] == eligible[j]["detector_line"] or np.linalg.norm(offset) < 180 or collinear:
                    distance[i] = -1
        best = int(np.argmax(distance))
        if distance[best] < 0:
            break
        chosen.append(best)
    return [eligible[i] for i in chosen]


def select_scene(context, protocol, display, scene, review):
    images, sources = {}, baseline_sources(context, protocol, scene)
    for name, record in sources.items():
        verify_record(context, record)
        images[name] = load_display(context / record["path"], display)
    detection = sum(image @ LUMA for image in images.values()) / len(images)
    grey = np.rint(np.clip(detection, 0, 1) * 255).astype(np.uint8)
    grey = cv2.GaussianBlur(grey, (0, 0), .7)
    detected = []
    for scale in (1., .5):
        search = grey if scale == 1 else cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(search)[0]
        if lines is not None:
            detected.append(lines.reshape(-1, 4).astype(np.float64) / scale + .5 / scale - .5)
    lines = np.concatenate(detected) if detected else np.empty((0, 4))
    rejected_lines, rejected_windows, audit, eligible = Counter(), Counter(), [], []
    tested = 0
    for index, line in enumerate(lines):
        points = line.reshape(2, 2).astype(np.float64)
        if tuple(points[1]) < tuple(points[0]):
            points = points[::-1].copy()
        length = float(np.linalg.norm(points[1] - points[0]))
        if length < MIN_DETECTED_LENGTH:
            rejected_lines["length"] += 1
            continue
        tangent = (points[1] - points[0]) / length
        if not allowed_angle(tangent):
            rejected_lines["angle"] += 1
            continue
        usable = length - 8
        sample_length = min(192., usable)
        number = min(3, max(1, int(np.ceil(usable / 192))))
        centres = np.linspace(4 + sample_length / 2, length - 4 - sample_length / 2, number)
        for part, position in enumerate(centres):
            tested += 1
            mid = points[0] + position * tangent
            endpoints = np.array([mid - sample_length / 2 * tangent, mid + sample_length / 2 * tangent])
            edge = {"scene": scene, "endpoints": endpoints.tolist(), "polarity": 1}
            entry = {"detector_line": index, "part": part, "edge": edge}
            try:
                rect = crop_bounds(edge, (4242, 5656))
                x0, y0, x1, y1 = rect
                yy, xx = np.indices((y1 - y0, x1 - x0))
                u = (xx + x0 - mid[0]) * tangent[0] + (yy + y0 - mid[1]) * tangent[1]
                v = -(xx + x0 - mid[0]) * tangent[1] + (yy + y0 - mid[1]) * tangent[0]
                core = np.abs(u) < sample_length / 2
                crop = detection[y0:y1, x0:x1]
                edge["polarity"] = 1 if np.median(crop[core & (v > GUARD) & (v < BAND)]) > np.median(crop[core & (v < -GUARD) & (v > -BAND)]) else -1
                measured = {}
                for name in METHODS:
                    measured[name] = measure_edge(images[name][y0:y1, x0:x1], edge, origin=(x0, y0))
                    fractions = [rms / section["contrast"] for section in measured[name]["segments"] for rms in section["flat_rms"]]
                    if max(fractions) > .08:
                        raise InvalidEdge("flatness", f"{name}: side RMS/step {max(fractions):.3f} > .08")
                curves = np.array([measured[name]["curve"] for name in METHODS])
                positions = np.array([np.polynomial.polynomial.polyval(np.linspace(-sample_length / 2, sample_length / 2, 9), curve) for curve in curves])
                spread = float(np.max(np.ptp(positions, axis=0)))
                if spread > 1.5:
                    raise InvalidEdge("correspondence", f"three-baseline position spread {spread:.3f} > 1.5 px")
                quality = {"length_px": sample_length, "angle_deg": float(folded_angle(tangent)),
                           "contrast_min": min(row["contrast"] for row in measured.values()),
                           "contrast_max": max(row["contrast"] for row in measured.values()),
                           "flat_fraction_max": max(rms / section["contrast"] for row in measured.values() for section in row["segments"] for rms in section["flat_rms"]),
                           "bright_max": max(row["bright"] for row in measured.values()),
                           "position_spread_px": spread,
                           "localisation_p90_max_px": max(row["localisation_p90"] for row in measured.values())}
                entry["quality"] = quality
                eligible.append({"edge": edge, "quality": quality, "measured": measured,
                                 "detector_line": index, "part": part})
                entry["status"] = "eligible"
            except InvalidEdge as error:
                rejected_windows[error.reason] += 1
                entry.update(status="rejected", reason=error.reason, detail=str(error))
            audit.append(entry)
    selected = diverse_edges(eligible, QUOTAS[scene])
    selected.sort(key=lambda item: tuple(np.asarray(item["edge"]["endpoints"]).mean(0)[::-1]))
    edges = []
    overview = cv2.resize(np.rint(images["V13"][..., ::-1] * 255).astype(np.uint8), (1131, 848), interpolation=cv2.INTER_AREA)
    for i, item in enumerate(selected, 1):
        edge = dict(item["edge"], id=f"{scene}-{i:02d}", qualification=item["quality"],
                    detector={"line": item["detector_line"], "part": item["part"]})
        review_edge(review / (edge["id"] + ".png"), edge, images, item["measured"])
        centre = np.asarray(edge["endpoints"]).mean(0) * np.array([1131 / 5656, 848 / 4242])
        cv2.circle(overview, tuple(np.rint(centre).astype(int)), 9, (0, 220, 255), 1)
        cv2.putText(overview, str(i), tuple(np.rint(centre + (12, 4)).astype(int)), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, (0, 220, 255), 1, cv2.LINE_AA)
        edges.append(edge)
    cv2.imwrite(str(review / (scene + "-overview.png")), overview)
    statistics = {"detected_lines": len(lines), "rejected_lines": dict(sorted(rejected_lines.items())),
                  "tested_windows": tested, "rejected_windows": dict(sorted(rejected_windows.items())),
                  "eligible_windows": len(eligible), "selected": len(selected),
                  "eligible_not_selected_for_diversity": len(eligible) - len(selected)}
    return edges, statistics, audit, sources


def select(args):
    if args.output.exists() or args.review.exists() or args.audit.exists():
        raise ValueError("selection only writes new files/directories; frozen definitions cannot be overwritten")
    context = args.context.resolve()
    protocol, identity = protocol_at()
    display = frozen_display(protocol)
    args.review.mkdir(parents=True)
    all_edges, statistics, audit, sources = [], {}, {}, {}
    for scene in SCENES:
        print(f"正在筛选 {scene}（只读三个基线）...", flush=True)
        edges, statistics[scene], audit[scene], sources[scene] = select_scene(context, protocol, display, scene, args.review)
        all_edges.extend(edges)
        print(scene + " " + json.dumps(statistics[scene], ensure_ascii=False), flush=True)
    with args.audit.open("x") as stream:
        json.dump({"statistics": statistics, "windows": audit}, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    if any(statistics[scene]["selected"] != QUOTAS[scene] for scene in SCENES):
        raise ValueError(f"insufficient qualifying edges; review selection audit at {args.audit}")
    frozen = {
        "schema": "n7-fixed-slanted-edges-v1", "frozen": True,
        "reason": "在首个 N7 候选之前，仅用三个冻结基线固定 Q3 的自然直边。",
        "iteration_value": "未来候选与 K7 使用完全相同的场景、采样位置、极性和统计判据。",
        "consumers": ["measurements/edge_response.py", "n7/tests/test_edge_response.py"],
        "protocol_sha256": identity, "selection_script_sha256": sha256(Path(__file__)),
        "coordinates": {"dimensions": [5656, 4242], "axes": "左上原点，x 向右、y 向下，整数为像素中心，不按 EXIF 旋转",
                        "polarity": "+1 表示端点方向 (-ty,tx) 一侧较亮，-1 反之"},
        "measurement": {
            "domain": "共同显示 0 EV 的编码亮度 Y'，白位为 1；Y'=.2126R'+.7152G'+.0722B'",
            "reason": "日景只有三方全幅 PNG；采用显示域使四景同口径，测可见边缘而非线性光 MTF。夜景 TIFF 经冻结显示，保留未取整值。",
            "night_precision": "默认 Float32 TIFF 经共同显示、未取整；任何夜景候选为 PNG 或指定 --night-png 时，夜景所有方法统一 round-to-even 至8bit并声明，避免混合精度",
            "day_precision": "保留的 8bit full.png；候选同样使用 full.png",
            "minimum_length_px": 40, "forbidden_folded_angles_deg": FORBIDDEN.tolist(), "angle_margin_deg": 1.5,
            "bright_limit": BRIGHT_LIMIT, "bright_check": "拟合亮平台最大值与亮侧 Y'/RGB 的第99百分位均低于 .85",
            "plane_distance_px": [GUARD, BAND], "normalisation": "(Y'-暗侧平面)/(亮侧平面-暗侧平面)",
            "curve": "沿边方向上的二次多项式；原像素投影到曲线最近点，不重采样 ESF",
            "bin_px": BIN, "bin_statistic": "每箱亮度中位数及实际距离中位数；没有额外 ESF 平滑",
            "esf_distance_px": [-ESF_RADIUS, ESF_RADIUS], "sections": 4, "dispersion": "四段的样本标准差，ddof=1",
            "maximum_width_px": MAX_WIDTH,
            "width_support": "任何一段的10–90宽度超过8px即无效：固定侧带不能可靠独立估计更宽过渡的平台。无效候选逐边不通过，不报告被低估的宽度。",
            "overshoot": "max(亮侧超过1, 暗侧低于0, 0)，除以当地阶跃幅度；报告百分比",
            "strict_pass": "每条边的四段平均宽度与平均过冲都不大于 K7；缺失/无效边不通过，四景不全不得称 Q3 通过",
            "significance": "分别取 max(0.25px 或 1个过冲百分点, 双方量化传播下限, 3.1824463*四段配对差的样本SD/2)；绝对差大于该值才标显著方向。空间相关使其不是校准置信区间，未显著不等于通过。",
            "quantisation_floor": "PNG取每段一个码值除以当地阶跃作为过冲下限；宽度下限将该误差除以10%和90%处的ESF斜率后相加，再取四段均值。斜率取交点±0.5px差分，最小0.001/px。这是保守的工程误差传播，不是额外平滑或去噪。"},
        "selection": {"inputs": "仅三基线，没有候选输入", "detector": "三方显示亮度均值，0.7px 高斯后在原尺寸和1/2尺寸运行 OpenCV LSD_REFINE_STD；1/2图仅用于提议直边，测量始终用原像素；固定确定性顺序",
                      "versions": {"numpy": np.__version__, "opencv": cv2.__version__},
                      "minimum_detected_length_px": MIN_DETECTED_LENGTH, "end_trim_px": 4, "maximum_window_length_px": 192,
                      "minimum_step": MIN_CONTRAST, "max_side_rms_over_step": .08,
                      "max_baseline_position_spread_px": 1.5, "max_localisation_p90_px": .45,
                      "diversity": "位置、方向和对比度的贪心最远点；中心间距至少180px，同一检测线只选一个窗口，另排除相差小于2度且相互法向距离都小于8px的共线重复；不按宽度或过冲排名",
                      "quotas": QUOTAS, "statistics": statistics,
                      "manual_review": "裁图已生成，供 Claude 目视复核；脚本不会宣称人工验收通过"},
        "sources": sources, "edges": all_edges}
    with args.output.open("x") as stream:
        json.dump(frozen, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"已冻结 {len(all_edges)} 条直边：{args.output}")
    print(f"100% 三方裁图：{args.review}；完整筛选记录：{args.audit}")


def candidate_sources(item, scenes):
    name, separator, raw_path = item.partition("=")
    if not separator or not name.strip() or name in METHODS:
        raise ValueError("candidate must be NAME=path with a distinct, nonempty name")
    path = Path(raw_path).resolve()
    if path.is_dir():
        sources = {}
        for scene in scenes:
            preferred = path / scene / ("linear.tiff" if scene == "night" else "full.png")
            sources[scene] = preferred if preferred.exists() else path / scene / "full.png"
    elif len(scenes) == 1:
        sources = {scenes[0]: path}
    elif path.suffix.lower() in (".tif", ".tiff") and "night" in scenes:
        sources = {"night": path}
    else:
        raise ValueError("a single full.png needs --scene; a directory must contain SCENE/full.png")
    if any(scene != "night" and source.suffix.lower() in (".tif", ".tiff") for scene, source in sources.items()):
        raise ValueError("day comparisons require full.png to match baseline quantisation")
    if any(not source.is_file() for source in sources.values()):
        raise ValueError(f"missing candidate files: {sources}")
    return name, sources


def candidate_identity(paths, protocol):
    """Use benchmark full-export receipts when present; a bare image remains measurable."""
    records, checkpoints, names = {}, set(), set()
    verified = True
    for scene, path in paths.items():
        record = {"path": str(path), "sha256": sha256(path)}
        receipt = path.with_name("full-assets.json")
        if receipt.exists():
            info = json.loads(receipt.read_text())
            asset = info.get("files", {}).get(path.name, {})
            checkpoint = info.get("model", {}).get("checkpoint_sha256", "")
            if (info.get("schema") != "glasscam-candidate-full-export-v1" or info.get("scene") != scene or
                    info.get("dimensions") != [5656, 4242] or
                    info.get("render_contract_sha256") != protocol["scenes"][scene]["render_contract_sha256"] or
                    asset.get("sha256") != record["sha256"] or asset.get("bytes") != path.stat().st_size or
                    len(checkpoint) != 64 or any(c not in "0123456789abcdef" for c in checkpoint)):
                raise ValueError(f"candidate full-export identity mismatch: {receipt}")
            checkpoints.add(checkpoint)
            names.add(info.get("model", {}).get("name"))
            record.update(receipt=str(receipt), receipt_sha256=sha256(receipt), checkpoint_sha256=checkpoint)
        else:
            verified = False
        records[scene] = record
    if len(checkpoints) > 1 or len(names) > 1:
        raise ValueError("candidate scenes must come from one checkpoint and one model name")
    return records, verified and len(checkpoints) == 1


def fixed_edges(path, protocol_identity):
    frozen = json.loads(path.read_text())
    edges = frozen.get("edges", [])
    if (frozen.get("schema") != "n7-fixed-slanted-edges-v1" or not frozen.get("frozen") or
            frozen.get("protocol_sha256") != protocol_identity or not 12 <= len(edges) <= 20 or
            len({edge["id"] for edge in edges}) != len(edges) or
            {edge["scene"] for edge in edges} != set(SCENES)):
        raise ValueError("invalid frozen edges or different benchmark protocol")
    for key, expected in (("plane_distance_px", [GUARD, BAND]), ("bin_px", BIN),
                          ("esf_distance_px", [-ESF_RADIUS, ESF_RADIUS]), ("bright_limit", BRIGHT_LIMIT),
                          ("sections", 4), ("maximum_width_px", MAX_WIDTH)):
        if frozen["measurement"].get(key) != expected:
            raise ValueError(f"measurement contract changed since edges were frozen: {key}")
    for edge in edges:
        geometry(edge)
    return frozen


def print_measurements(edges, results):
    names = list(results)
    print("域：共同显示 0 EV，Y'=.2126R'+.7152G'+.0722B'；宽度=24MP 像素，过冲=阶跃百分比。")
    print("各项为四段均值±样本标准差；过冲取亮侧过冲和暗侧欠冲的较大值。")
    print(f"{'edge':<13} " + " | ".join(f"{name:^31}" for name in names))
    print(f"{'':13} " + " | ".join(f"{'width px':^15} {'overshoot %':^15}" for _ in names))
    for edge in edges:
        cells = []
        for name in names:
            row = results[name].get(edge["id"], {"invalid": "未提供"})
            if "invalid" in row:
                cells.append(f"{'INVALID: ' + row['invalid']:<31}")
            else:
                width = f"{row['width_mean']:.3f}±{row['width_sd']:.3f}"
                over = f"{100*row['overshoot_mean']:.2f}±{100*row['overshoot_sd']:.2f}"
                cells.append(f"{width:>15} {over:>15}")
        print(f"{edge['id']:<13} " + " | ".join(cells))


def baselines(args):
    context = args.context.resolve()
    protocol, identity = protocol_at()
    frozen = fixed_edges(args.edges, identity)
    scenes = args.scene or list(SCENES)
    if len(scenes) != len(set(scenes)):
        raise ValueError("duplicate --scene")
    candidates = [candidate_sources(item, scenes) for item in args.candidate]
    night_quantized = args.night_png or any("night" in paths and paths["night"].suffix.lower() not in (".tif", ".tiff") for _, paths in candidates)
    edges = [edge for edge in frozen["edges"] if edge["scene"] in scenes]
    display = frozen_display(protocol)
    results = {name: {} for name in METHODS}
    sources, checked, checkpoint_verified = {}, 1, {name: True for name in METHODS}
    for scene in scenes:
        subset = [edge for edge in edges if edge["scene"] == scene]
        for name, record in baseline_sources(context, protocol, scene).items():
            verify_record(context, record)
            checked += 1
            sources.setdefault(name, {})[scene] = record
            results[name].update(measure_source(context / record["path"], display, subset, quantize=scene == "night" and night_quantized))
    for name, paths in candidates:
        if name in results:
            raise ValueError(f"duplicate candidate name: {name}")
        sources[name], checkpoint_verified[name] = candidate_identity(paths, protocol)
        results[name] = {}
        for scene, path in paths.items():
            subset = [edge for edge in edges if edge["scene"] == scene]
            results[name].update(measure_source(path, display, subset, quantize=scene == "night" and night_quantized))
    print(f"SHA-256 核对：{checked} 个基线/显示函数文件；固定直边 {len(edges)} 条。")
    if "night" in scenes:
        print("夜景精度：" + ("所有方法统一为 PNG 等效8bit（round-to-even）。" if night_quantized else "所有方法使用未取整的共同显示 TIFF。"))
    print_measurements(edges, results)
    print("差异门槛：max(0.25 px 或 1.00 个过冲百分点, 双方PNG的一码值传播下限, 3.182×四段配对差的SD/2)。")
    print("此门槛描述空间散布，不是独立重复观测的置信区间；差异不显著不等于严格通过。")
    comparisons = {}
    for name in results:
        if name == "K7":
            continue
        rows = {}
        for edge in edges:
            eid = edge["id"]
            candidate = results[name].get(eid)
            reference = results["K7"].get(eid)
            rows[eid] = compare_edge(candidate, reference) if candidate and reference and "invalid" not in candidate and "invalid" not in reference else {"strict_pass": False, "invalid": True}
        complete = len(edges) == len(frozen["edges"]) and all(not row.get("invalid") for row in rows.values())
        numeric = complete and all(row["strict_pass"] for row in rows.values())
        comparisons[name] = {"edges": rows, "complete": complete, "strict_numeric_pass": numeric,
                             "checkpoint_verified": checkpoint_verified[name],
                             "strict_q3_pass": numeric and checkpoint_verified[name]}
        valid = [row for row in rows.values() if not row.get("invalid")]
        narrower = sum(row["width"]["delta"] > 0 for row in valid)
        significant = sum(row["width"]["difference"] == "worse" for row in valid)
        if valid:
            mean_delta = np.mean([row["width"]["delta"] for row in valid])
            print(f"K7 对 {name}：更窄 {narrower}/{len(valid)} 条，其中超过散布门槛 {significant} 条；平均宽度差 K7−{name}={-mean_delta:+.3f} px。")
            for scene in scenes:
                subset = [rows[edge["id"]] for edge in edges if edge["scene"] == scene and not rows[edge["id"]].get("invalid")]
                if subset:
                    delta = np.mean([row["width"]["delta"] for row in subset])
                    better = sum(row["width"]["difference"] == "worse" for row in subset)
                    worse = sum(row["width"]["difference"] == "better" for row in subset)
                    print(f"  {scene}: K7−{name}={-delta:+.3f} px；K7显著更窄/更宽={better}/{worse}，共{len(subset)}条。")
        passed = sum(row["strict_pass"] for row in rows.values())
        print(f"{name} 对 K7 严格逐边通过 {passed}/{len(edges)}；四景完整={complete}；来源身份已绑定={checkpoint_verified[name]}；Q3={comparisons[name]['strict_q3_pass']}。")
        if name not in METHODS:
            for eid, row in rows.items():
                if row.get("invalid"):
                    print(f"  {eid}: INVALID/未提供，严格不通过")
                else:
                    w, o = row["width"], row["overshoot"]
                    print(f"  {eid}: ΔW={w['delta']:+.3f} 阈值={w['threshold']:.3f} {w['difference']}; ΔO={100*o['delta']:+.2f}pp 阈值={100*o['threshold']:.2f}pp {o['difference']}; pass={row['strict_pass']}")
    excluded_set = set(GROOVE_EXCLUDED_EDGES)
    clean_edges = [edge for edge in edges if edge["id"] not in excluded_set]
    curves = consensus_curves(edges, results)
    consensus_results = {name: {} for name in results}
    for scene in scenes:
        subset = [edge for edge in clean_edges if edge["scene"] == scene and edge["id"] in curves]
        if not subset:
            continue
        for name, record in baseline_sources(context, protocol, scene).items():
            consensus_results[name].update(
                measure_source(context / record["path"], display, subset,
                               quantize=scene == "night" and night_quantized, fixed_curves=curves))
        for name, paths in candidates:
            if scene in paths:
                consensus_results[name].update(
                    measure_source(paths[scene], display, subset,
                                   quantize=scene == "night" and night_quantized, fixed_curves=curves))
    expected_clean_total = sum(1 for edge in frozen["edges"] if edge["id"] not in excluded_set)
    groove_filtered = groove_filtered_summary(
        edges, results, comparisons, consensus_results=consensus_results,
        expected_total=expected_clean_total, checkpoint_verified=checkpoint_verified)
    print(f"\n伴随诊断 groove_filtered_13（剔除 {', '.join(GROOVE_EXCLUDED_EDGES)}，保留 {len(clean_edges)} 条净直边；不替代冻结 16 边 Q3）：")
    for label, summary_map in (("独立拟合曲线", groove_filtered["comparisons"]),
                               ("固定三基线共识曲线", groove_filtered["consensus_comparisons"])):
        if not summary_map:
            continue
        for name, row in summary_map.items():
            mean_dw = row["mean_width_delta_vs_k7"]
            mean_do = row["mean_overshoot_delta_vs_k7"]
            dw_text = f"{-mean_dw:+.3f} px" if mean_dw is not None else "N/A"
            do_text = f"{-100 * mean_do:+.2f}pp" if mean_do is not None else "N/A"
            print(f"  [{label}] {name} vs K7: 严格通过 {row['strict_passed']}/{row['edge_count']} "
                  f"(有效 {row['valid_count']}/{row['edge_count']}); K7−{name} 宽度={dw_text}, 过冲={do_text}。")
    output = {"edges_sha256": sha256(args.edges), "night_quantized": night_quantized,
              "sources": sources, "results": results, "comparisons": comparisons,
              "groove_filtered_13": groove_filtered}
    if args.json:
        with args.json.open("x") as stream:
            json.dump(output, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    if any("invalid" in row for name in METHODS for row in results[name].values()):
        raise ValueError("one or more frozen baseline edges could not be measured")


def main():
    parser = argparse.ArgumentParser(description="固定直边 Q3：选边、四段斜边测量和 K7 判据。")
    commands = parser.add_subparsers(dest="command", required=True)
    measure = commands.add_parser("baselines", help="打印固定直边的三基线与可选候选结果")
    measure.add_argument("context", type=Path)
    measure.add_argument("--edges", type=Path, default=DEFAULT_EDGES)
    measure.add_argument("--scene", action="append", choices=SCENES)
    measure.add_argument("--candidate", action="append", default=[], help="NAME=夜景 linear.tiff、单景 full.png（指定 --scene）或包含四景的目录")
    measure.add_argument("--night-png", action="store_true", help="夜景所有方法统一量化到8bit；夜景PNG候选自动启用")
    measure.add_argument("--json", type=Path, help="将逐段 ESF、拟合与判据写到一个新 JSON")
    choose = commands.add_parser("select", help="只在基线上自动找边并生成一个新的冻结定义，拒绝覆盖")
    choose.add_argument("context", type=Path)
    choose.add_argument("--output", type=Path, default=DEFAULT_EDGES)
    choose.add_argument("--review", type=Path, default=Path("/tmp/n7-codex/work/edges/review"))
    choose.add_argument("--audit", type=Path, default=Path("/tmp/n7-codex/work/edges/selection.json"))
    args = parser.parse_args()
    try:
        (select if args.command == "select" else baselines)(args)
    except (ValueError, OSError) as error:
        parser.exit(2, f"错误：{error}\n")


if __name__ == "__main__":
    main()
