"""Resolve the two byte-pinned benchmark dependencies."""

import hashlib
from pathlib import Path


FROZEN_SHA256 = {
    "benchmark/protocol.json": "aacce6353d42744573807826bdf8e766ec3e20a692eb482e885cb4f404e6e89e",
    "shadow_quality.py": "a4900e1ede51592f2aa1ae26639f12e7c8eb04fa993988769c06449e2ba4a17b",
}


def frozen_file(relative: str) -> Path:
    """Find a frozen member and fail on missing or mismatched bytes."""
    return _resolve_frozen(Path(__file__).resolve().parents[1], relative, FROZEN_SHA256)


def _resolve_frozen(root, relative, hashes):
    if relative not in hashes:
        raise ValueError(f"Unknown frozen file: {relative}")
    expected = hashes[relative]
    path = root / "tools" / relative
    marker = root / "source-snapshot.json"
    if marker.is_symlink() or (marker.exists() and not marker.is_file()):
        raise ValueError(f"Invalid snapshot marker {marker} for {path}: "
                         f"expected SHA-256 {expected}, actual SHA-256 unavailable")
    if not (marker.is_file() or path.is_symlink() or path.exists()):
        root = root.parent / "GlassCam-SR-Context"
        path = root / "tools" / relative
    for member in (root, *(parent for parent in reversed(path.parents) if root in parent.parents), path):
        if member.is_symlink():
            raise ValueError(f"Frozen file {path} uses symlink {member}: "
                             f"expected SHA-256 {expected}, actual SHA-256 unavailable")
    try:
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as error:
        raise ValueError(f"Frozen file {path}: expected SHA-256 {expected}, actual SHA-256 unavailable") from error
    if actual != expected:
        raise ValueError(f"Frozen file {path}: expected SHA-256 {expected}, actual SHA-256 {actual}")
    return path
