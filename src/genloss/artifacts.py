"""Artifact provenance and stale-output safeguards.

Experiment scripts in this repository write large, expensive result trees. A
file-existence cache is unsafe because it can silently mix outputs from
different datasets or configurations. These helpers provide deterministic tree
fingerprints and an explicit fresh-output policy shared by the grid pipeline.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Iterable


FINGERPRINT_VERSION = "tree-sha256-v1"


def sha256_file(path: str | Path) -> str:
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_tree(path: str | Path, *, exclude_names: Iterable[str] = ()) -> str:
    """Hash file contents and relative paths under path deterministically."""

    root = Path(path)
    excluded = set(exclude_names)
    if root.is_file():
        return sha256_file(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    digest = hashlib.sha256()
    for file_path in sorted(p for p in root.rglob("*") if p.is_file() and p.name not in excluded):
        relative = file_path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(bytes.fromhex(sha256_file(file_path)))
    return digest.hexdigest()


def dataset_fingerprint(data_dir: str | Path) -> dict[str, Any]:
    """Return the identity used to validate cached traces and downstream runs."""

    data_dir = Path(data_dir).resolve()
    metadata = data_dir / "metadata.jsonl"
    images = data_dir / "images"
    if not metadata.is_file():
        raise FileNotFoundError(metadata)
    if not images.is_dir():
        raise FileNotFoundError(images)
    payload: dict[str, Any] = {
        "version": FINGERPRINT_VERSION,
        "metadata_sha256": sha256_file(metadata),
        "images_sha256": sha256_tree(images),
        "n_images": sum(1 for path in images.iterdir() if path.is_file()),
    }
    manifest = data_dir / "run_manifest.json"
    if manifest.is_file():
        payload["dataset_manifest_sha256"] = sha256_file(manifest)
    return payload


def fingerprint_id(fingerprint: dict[str, Any]) -> str:
    encoded = json.dumps(fingerprint, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def prepare_output_dir(path: str | Path, *, overwrite: bool = False) -> Path:
    """Create an empty output directory, refusing stale contents by default."""

    output_dir = Path(path)
    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Refusing to mix stale artifacts in non-empty output directory {output_dir}. "
                "Move it aside or rerun with --overwrite."
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def require_matching_fingerprint(
    actual: dict[str, Any] | None,
    expected: dict[str, Any],
    *,
    context: str,
) -> None:
    if actual != expected:
        raise ValueError(
            f"Stale or incompatible {context}: dataset fingerprint mismatch. "
            f"expected={fingerprint_id(expected)}, actual={fingerprint_id(actual or {})}"
        )
