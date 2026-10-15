"""Run-manifest helpers for reproducible analysis scripts."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from genloss.artifacts import sha256_tree


def file_sha256(path: str | Path) -> str:
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_state(repo_root: str | Path) -> dict[str, Any]:
    repo_root = Path(repo_root)

    def run_git(args: list[str]) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=str(repo_root),
                check=True,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            return None
        return result.stdout.strip()

    commit = run_git(["rev-parse", "HEAD"])
    status = run_git(["status", "--short"])
    if commit is None:
        return {"available": False}
    return {"available": True, "commit": commit, "status_short": status or ""}


def args_to_dict(args: argparse.Namespace | dict[str, Any]) -> dict[str, Any]:
    if isinstance(args, argparse.Namespace):
        values = vars(args)
    else:
        values = dict(args)
    out: dict[str, Any] = {}
    for key, value in values.items():
        if isinstance(value, Path):
            out[key] = str(value)
        elif isinstance(value, (str, int, float, bool)) or value is None:
            out[key] = value
        elif isinstance(value, (list, tuple)):
            out[key] = [str(item) if isinstance(item, Path) else item for item in value]
        else:
            out[key] = str(value)
    return out


def build_manifest(
    *,
    args: argparse.Namespace | dict[str, Any],
    repo_root: str | Path,
    inputs: dict[str, str | Path] | None = None,
    outputs: dict[str, str | Path] | None = None,
    notes: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    def hash_paths(values: dict[str, str | Path] | None) -> dict[str, dict[str, str]]:
        hashes: dict[str, dict[str, str]] = {}
        for name, path_value in (values or {}).items():
            path = Path(path_value)
            digest = sha256_tree(path) if path.exists() else ""
            hashes[name] = {"path": str(path), "sha256": digest}
        return hashes

    input_hashes = hash_paths(inputs)
    output_hashes = hash_paths(outputs)
    manifest: dict[str, Any] = {
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "args": args_to_dict(args),
        "git": git_state(repo_root),
        "inputs": input_hashes,
    }
    if output_hashes:
        manifest["outputs"] = output_hashes
    if notes:
        manifest["notes"] = notes
    if extra:
        conflicts = sorted(set(extra) & set(manifest))
        if conflicts:
            raise ValueError(f"Manifest extra fields conflict with reserved keys: {conflicts}")
        manifest.update(extra)
    return manifest


def write_manifest(
    path: str | Path,
    *,
    args: argparse.Namespace | dict[str, Any],
    repo_root: str | Path,
    inputs: dict[str, str | Path] | None = None,
    outputs: dict[str, str | Path] | None = None,
    notes: str | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(
            build_manifest(
                args=args,
                repo_root=repo_root,
                inputs=inputs,
                outputs=outputs,
                notes=notes,
                extra=extra,
            ),
            handle,
            indent=2,
        )
