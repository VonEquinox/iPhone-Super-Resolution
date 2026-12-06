"""Observed-only N7 evidence, preserving the frozen front end's physical phases.

The tensor contract is raw/kinds [B,F,H,W] (kinds uint8), flow
[B,F,ceil(H/16),ceil(W/16),2], reliability [B,F,H/2,W/2], noise_alpha and
noise_beta [B,F,4], cfa [B,4]. CFA codes are R=0,G=1,B=2, in row-major
physical phase order. Negative RAW and censored values are retained.

NativeEvidence keeps read-only memmaps on the host. read_window copies only a
window before transferring it; source_origin/full_size locate such a window
for tiled evaluation. crop_evidence(..., rebase=True) defines a standalone
test image instead. N7Simulator emits this contract directly; KEYS selects only
observed tensors from a dictionary that also carries training supervision.
Keep source_origin/full_size as well when selecting a physical-frame crop.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

KEYS = ("raw", "kinds", "flow", "reliability", "noise_alpha", "noise_beta", "cfa")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate(evidence):
    """Validate shapes/types without scanning a GPU tensor on every forward call."""
    raw = evidence["raw"]
    if raw.ndim != 4 or not raw.is_floating_point():
        raise ValueError("raw must be floating B,F,H,W")
    b, f, h, w = raw.shape
    if min(b, f, h, w) <= 0 or h % 2 or w % 2:
        raise ValueError("Evidence needs a nonempty batch and even native dimensions")
    shapes = {"kinds": (b, f, h, w), "flow": (b, f, (h + 15) // 16, (w + 15) // 16, 2),
              "reliability": (b, f, h // 2, w // 2), "noise_alpha": (b, f, 4),
              "noise_beta": (b, f, 4), "cfa": (b, 4)}
    for name, shape in shapes.items():
        if tuple(evidence[name].shape) != shape or evidence[name].device != raw.device:
            raise ValueError(f"Invalid shape/device for {name}: expected {shape}")
    if evidence["kinds"].dtype != torch.uint8:
        raise ValueError("kinds must be uint8")
    if evidence["cfa"].dtype not in (torch.int64, torch.int32, torch.uint8):
        raise ValueError("cfa must contain integer colour codes")
    if any(v % 16 for v in evidence.get("source_origin", (0, 0))):
        raise ValueError("Cropped evidence must start on a 16-native-pixel grid")
    return evidence


def to_device(evidence, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in evidence.items()}


def _slices(origin, size):
    y, x = origin
    h, w = size
    return {"raw": (slice(None), slice(y, y + h), slice(x, x + w)),
            "kinds": (slice(None), slice(y, y + h), slice(x, x + w)),
            "flow": (slice(None), slice(y // 16, (y + h + 15) // 16),
                     slice(x // 16, (x + w + 15) // 16), slice(None)),
            "reliability": (slice(None), slice(y // 2, (y + h) // 2), slice(x // 2, (x + w) // 2))}


def _check_window(origin, size, shape):
    if any(p < 0 or p % 16 for p in origin):
        raise ValueError("Window origin must be nonnegative and aligned to 16 native pixels")
    if any(n <= 0 or n % 2 for n in size) or any(p + n > s for p, n, s in zip(origin, size, shape)):
        raise ValueError("Window must have positive even size and lie inside the evidence")


def crop_evidence(evidence, origin, size, *, device=None, rebase=False):
    """Crop an in-memory batch. Origins are relative to this batch's source window."""
    _check_window(origin, size, evidence["raw"].shape[-2:])
    slices = _slices(origin, size)
    result = {k: evidence[k][(slice(None), *slices[k])].contiguous() if k in slices else evidence[k]
              for k in KEYS}
    previous = evidence.get("source_origin", (0, 0))
    result["source_origin"] = (0, 0) if rebase else tuple(a + b for a, b in zip(previous, origin))
    result["full_size"] = tuple(size) if rebase else evidence.get("full_size", evidence["raw"].shape[-2:])
    return to_device(result, device) if device is not None else result


class NativeEvidence:
    """A validated native bundle whose four large arrays remain read-only memmaps."""

    def __init__(self, directory, *, verify_hashes=True):
        self.directory = Path(directory).resolve()
        self.metadata = json.loads((self.directory / "metadata.json").read_text(encoding="utf-8"))
        meta = self.metadata
        if meta.get("schema") != "glasscam-route-b-evidence-v1":
            raise ValueError("Unsupported native evidence schema")
        f, h, w = (int(meta[k]) for k in ("frames", "height", "width"))
        if f < 1 or h % 2 or w % 2 or min(h, w) <= 0:
            raise ValueError("Invalid native evidence dimensions")
        self.shape = (h, w)
        shapes = {"raw": (f, h, w), "kinds": (f, h, w),
                  "flow": (f, (h + 15) // 16, (w + 15) // 16, 2),
                  "reliability": (f, h // 2, w // 2)}
        self.arrays = {}
        for name, shape in shapes.items():
            item = meta["arrays"][name]
            path = (self.directory / item["path"]).resolve()
            dtype = np.dtype("u1" if name == "kinds" else "<f4")
            expected = int(np.prod(shape)) * dtype.itemsize
            if not path.is_relative_to(self.directory):
                raise ValueError(f"Evidence path escapes its bundle: {name}")
            if (tuple(item["shape"]) != shape or np.dtype(item["dtype"]) != dtype
                    or item["bytes"] != expected or path.stat().st_size != expected):
                raise ValueError(f"Invalid native array: {name}")
            if verify_hashes and sha256(path) != item["sha256"]:
                raise ValueError(f"Native evidence SHA mismatch: {name}")
            self.arrays[name] = np.memmap(path, dtype=dtype, mode="r", shape=shape)
        self.constants = {k: torch.tensor(meta[k], dtype=torch.float32)[None]
                          for k in ("noise_alpha", "noise_beta")}
        for value in self.constants.values():
            if value.shape != (1, f, 4) or not torch.isfinite(value).all() or (value < 0).any():
                raise ValueError("Invalid per-frame physical-phase noise")
        cfa = torch.tensor(meta["cfa"], dtype=torch.long)[None]
        if cfa.shape != (1, 4) or sorted(cfa[0].tolist()) != [0, 1, 1, 2]:
            raise ValueError("Invalid Bayer CFA")
        self.constants["cfa"] = cfa
        self.hashes_verified = verify_hashes

    def read_window(self, origin, size, *, device="cpu", rebase=False):
        _check_window(origin, size, self.shape)
        result = {k: torch.from_numpy(np.array(self.arrays[k][s], copy=True))[None]
                  for k, s in _slices(origin, size).items()}
        for name in ("raw", "flow", "reliability"):
            if not torch.isfinite(result[name]).all():
                raise ValueError(f"Nonfinite native evidence in {name}")
        result.update({k: v.clone() for k, v in self.constants.items()})
        result.update(source_origin=(0, 0) if rebase else tuple(origin),
                      full_size=tuple(size) if rebase else self.shape)
        return validate(to_device(result, device))

    def max_displacement(self):
        """Scan only the small flow grid; source margins must not assume small motion."""
        field = self.arrays["flow"]
        if not np.isfinite(field).all():
            raise ValueError("Nonfinite flow")
        return float(np.abs(field).max())


