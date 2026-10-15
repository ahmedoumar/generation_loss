from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from genloss.artifacts import prepare_output_dir, sha256_tree
from genloss.manifest import build_manifest


def test_tree_hash_tracks_paths_and_contents(tmp_path: Path):
    root = tmp_path / "tree"
    root.mkdir()
    (root / "a.txt").write_text("one", encoding="utf-8")
    first = sha256_tree(root)
    (root / "a.txt").write_text("two", encoding="utf-8")
    assert sha256_tree(root) != first


def test_manifest_persists_extra_provenance_without_reserved_key_overwrite(tmp_path: Path):
    fingerprint = {"version": "test", "images_sha256": "abc"}
    manifest = build_manifest(
        args={}, repo_root=tmp_path, extra={"dataset_fingerprint": fingerprint}
    )
    assert manifest["dataset_fingerprint"] == fingerprint
    with pytest.raises(ValueError, match="reserved keys"):
        build_manifest(args={}, repo_root=tmp_path, extra={"inputs": {}})


def test_prepare_output_dir_fails_closed_on_stale_files(tmp_path: Path):
    output = tmp_path / "output"
    output.mkdir()
    (output / "stale.csv").write_text("old", encoding="utf-8")
    with pytest.raises(FileExistsError):
        prepare_output_dir(output)
    prepare_output_dir(output, overwrite=True)
    assert list(output.iterdir()) == []
