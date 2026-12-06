import hashlib

import pytest

from measurements import frozen


RELATIVE = "benchmark/protocol.json"
EXPECTED = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
CHANGED = "d67e2e944994496c8d8ec76eed0cf9f09679448d584b532bebf941852a37f5ed"


@pytest.fixture
def layouts(tmp_path):
    root = tmp_path / "source"
    local = tmp_path / "GlassCam-SR-Context/tools" / RELATIVE
    local.parent.mkdir(parents=True)
    local.write_bytes(b"abc")
    (root / "tools").mkdir(parents=True)
    return root, local


def test_frozen_local_and_snapshot_layouts(layouts):
    root, local = layouts
    assert frozen._resolve_frozen(root, RELATIVE, {RELATIVE: EXPECTED}) == local
    snapshot = root / "tools" / RELATIVE
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(b"abc")
    assert frozen._resolve_frozen(root, RELATIVE, {RELATIVE: EXPECTED}) == snapshot
    (root / "source-snapshot.json").write_text("{}")
    assert frozen._resolve_frozen(root, RELATIVE, {RELATIVE: EXPECTED}) == snapshot


def test_frozen_mismatch_does_not_fall_back(layouts):
    root, _ = layouts
    target = root / "tools" / RELATIVE
    target.parent.mkdir(parents=True)
    target.write_bytes(b"changed")
    with pytest.raises(ValueError) as error:
        frozen._resolve_frozen(root, RELATIVE, {RELATIVE: EXPECTED})
    for value in (str(target), EXPECTED, CHANGED):
        assert value in str(error.value)


def test_snapshot_missing_frozen_dependency_does_not_fall_back(layouts):
    root, _ = layouts
    (root / "source-snapshot.json").write_text("{}")
    with pytest.raises(ValueError, match="actual SHA-256 unavailable"):
        frozen._resolve_frozen(root, RELATIVE, {RELATIVE: EXPECTED})


def test_dangling_snapshot_marker_does_not_fall_back(layouts):
    root, _ = layouts
    marker = root / "source-snapshot.json"
    marker.symlink_to(root / "missing")
    with pytest.raises(ValueError, match="Invalid snapshot marker") as error:
        frozen._resolve_frozen(root, RELATIVE, {RELATIVE: EXPECTED})
    assert str(marker) in str(error.value)


@pytest.mark.parametrize("component", ["file", "ancestor", "local-root"])
def test_frozen_rejects_link_even_with_correct_bytes(layouts, component):
    root, local = layouts
    snapshot = root / "tools" / RELATIVE
    if component == "local-root":
        context = local.parents[2]
        backing = context.with_name("backing")
        context.rename(backing)
        context.symlink_to(backing, target_is_directory=True)
        linked = context
    elif component == "ancestor":
        (root / "source-snapshot.json").write_text("{}")
        linked = snapshot.parent
        linked.symlink_to(local.parent, target_is_directory=True)
    else:
        snapshot.parent.mkdir()
        linked = snapshot
        linked.symlink_to(local)
    with pytest.raises(ValueError, match="uses symlink") as error:
        frozen._resolve_frozen(root, RELATIVE, {RELATIVE: EXPECTED})
    assert str(linked) in str(error.value)
    assert EXPECTED in str(error.value)


def test_actual_frozen_files_in_current_layout():
    for relative, expected in (
        ("benchmark/protocol.json", "aacce6353d42744573807826bdf8e766ec3e20a692eb482e885cb4f404e6e89e"),
        ("shadow_quality.py", "a4900e1ede51592f2aa1ae26639f12e7c8eb04fa993988769c06449e2ba4a17b"),
    ):
        path = frozen.frozen_file(relative)
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected


@pytest.mark.parametrize("relative", ["../shadow_quality.py", "missing.json"])
def test_unknown_frozen_name_is_rejected(relative):
    with pytest.raises(ValueError, match="Unknown frozen file"):
        frozen.frozen_file(relative)
