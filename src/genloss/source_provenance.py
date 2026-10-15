"""Fail-closed authentication of immutable historical source snapshots.

The manifest is a caller-pinned registry.  A source identity is accepted only
when its normalized repository-relative logical path, SHA-256, and *exact*
recorded raw path form are registered together.  Resolution prefers identical
live bytes and otherwise authenticates the registered immutable snapshot.

This module is deliberately read-only.  Snapshot creation belongs to a
separate, explicitly mutating workflow.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal


SNAPSHOT_MANIFEST_SCHEMA = "immutable-source-snapshot-manifest"
PINNED_SNAPSHOT_MANIFEST_PATH = (
    "archive/canonical_evidence_source_snapshot/manifest.json"
)
PINNED_SNAPSHOT_MANIFEST_SHA256 = (
    "39f9b21b6d6f4700247cce3c2fec950e965cfb2c0e7dce394c3a57d509d8f815"
)
_TOP_LEVEL_FIELDS = frozenset(
    {"schema", "hash_algorithm", "snapshot_root", "entries"}
)
_ENTRY_FIELDS = frozenset(
    {
        "logical_path",
        "archive_path",
        "sha256",
        "size_bytes",
        "accepted_records",
    }
)
_HEX_DIGITS = frozenset("0123456789abcdef")


class SourceProvenanceError(RuntimeError):
    """Raised when source provenance cannot be authenticated exactly."""


@dataclass(frozen=True)
class SourcePathRecord:
    """Exact raw source-path fields as serialized in an evidence record."""

    path: str
    resolved_path: str | None = None


@dataclass(frozen=True)
class SnapshotEntry:
    """One immutable source identity registered by a snapshot manifest."""

    logical_path: PurePosixPath
    archive_path: PurePosixPath
    sha256: str
    size_bytes: int
    accepted_records: tuple[SourcePathRecord, ...]


@dataclass(frozen=True)
class SnapshotManifest:
    """Schema-checked and byte-pinned immutable snapshot manifest."""

    manifest_path: Path
    manifest_sha256: str
    repo_root: Path
    snapshot_root: PurePosixPath
    entries: tuple[SnapshotEntry, ...]


@dataclass(frozen=True)
class AuthenticatedSource:
    """One registered source identity and its immutable authenticated bytes.

    ``authenticated_path`` is diagnostic provenance only.  Consumers must use
    ``content_bytes`` rather than reopening that pathname after authentication.
    """

    route: Literal["live", "immutable_snapshot"]
    logical_path: str
    authenticated_path: Path
    content_bytes: bytes
    sha256: str
    size_bytes: int
    manifest_sha256: str


def _parse_sha256(raw: Any, *, field: str) -> str:
    if (
        not isinstance(raw, str)
        or len(raw) != 64
        or any(character not in _HEX_DIGITS for character in raw)
    ):
        raise SourceProvenanceError(
            f"{field} must be a lowercase 64-character SHA-256"
        )
    return raw


def _parse_relative_posix_path(raw: Any, *, field: str) -> PurePosixPath:
    if not isinstance(raw, str) or not raw:
        raise SourceProvenanceError(
            f"{field} must be a non-empty repository-relative POSIX path"
        )
    if "\\" in raw:
        raise SourceProvenanceError(f"{field} must use POSIX separators: {raw!r}")
    path = PurePosixPath(raw)
    if path.is_absolute() or path.as_posix() != raw:
        raise SourceProvenanceError(
            f"{field} must be normalized and repository-relative: {raw!r}"
        )
    if any(part in {"", ".", ".."} for part in path.parts):
        raise SourceProvenanceError(
            f"{field} contains an unsafe path component: {raw!r}"
        )
    return path


def _parse_source_path_record(raw: Any, *, field: str) -> SourcePathRecord:
    """Parse an exact ``path`` or ``path``/``resolved_path`` record."""

    if not isinstance(raw, dict):
        raise SourceProvenanceError(f"{field} must be a JSON object")
    keys = frozenset(raw)
    if keys not in (frozenset({"path"}), frozenset({"path", "resolved_path"})):
        raise SourceProvenanceError(
            f"{field} must contain exactly path, optionally resolved_path; "
            f"observed_fields={sorted(str(key) for key in keys)}"
        )

    path = raw["path"]
    if not isinstance(path, str) or not path or "\x00" in path:
        raise SourceProvenanceError(
            f"{field}.path must be a non-empty NUL-free exact string"
        )
    resolved_path: str | None = None
    if "resolved_path" in raw:
        candidate = raw["resolved_path"]
        if (
            not isinstance(candidate, str)
            or not candidate
            or "\x00" in candidate
        ):
            raise SourceProvenanceError(
                f"{field}.resolved_path must be a non-empty NUL-free exact string"
            )
        resolved_path = candidate
    return SourcePathRecord(path=path, resolved_path=resolved_path)


def _require_exact_fields(
    payload: dict[str, Any],
    *,
    expected: frozenset[str],
    field: str,
) -> None:
    observed = frozenset(payload)
    if observed != expected:
        missing = sorted(expected - observed)
        unknown = sorted(observed - expected)
        raise SourceProvenanceError(
            f"{field} fields do not match the schema; "
            f"missing={missing}, unknown={unknown}"
        )


def _reject_duplicate_json_keys(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, value in pairs:
        if key in payload:
            raise SourceProvenanceError(
                f"Manifest contains duplicate JSON field: {key!r}"
            )
        payload[key] = value
    return payload


def _reject_nonstandard_json_constant(value: str) -> None:
    raise SourceProvenanceError(
        f"Manifest contains a non-standard JSON constant: {value}"
    )


def _path_identity(metadata: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def _inspect_components_without_symlinks(
    path: Path,
    *,
    label: str,
    missing_ok: bool,
) -> bool:
    """Return whether ``path`` exists while rejecting every symlink component."""

    if not path.is_absolute():
        raise SourceProvenanceError(f"{label} must be absolute after containment")
    current = Path(path.anchor)
    components = path.parts[1:]
    for index, component in enumerate(components):
        current /= component
        try:
            metadata = os.lstat(current)
        except FileNotFoundError:
            if missing_ok:
                return False
            raise SourceProvenanceError(f"{label} does not exist: {path}") from None
        except NotADirectoryError:
            raise SourceProvenanceError(
                f"{label} has a non-directory parent component: {current}"
            ) from None
        except OSError as exc:
            raise SourceProvenanceError(
                f"Could not inspect {label} component {current}: {exc}"
            ) from exc
        if stat.S_ISLNK(metadata.st_mode):
            raise SourceProvenanceError(
                f"{label} contains a symlink component: {current}"
            )
        if index < len(components) - 1 and not stat.S_ISDIR(metadata.st_mode):
            raise SourceProvenanceError(
                f"{label} has a non-directory parent component: {current}"
            )
    return True


def _validate_repo_root(repo_root: str | Path) -> Path:
    try:
        root = Path(os.fspath(repo_root))
    except TypeError as exc:
        raise SourceProvenanceError("repo_root must be a filesystem path") from exc
    if not root.is_absolute() or ".." in root.parts:
        raise SourceProvenanceError(
            "repo_root must be an absolute path without traversal"
        )
    _inspect_components_without_symlinks(
        root,
        label="repo_root",
        missing_ok=False,
    )
    try:
        metadata = os.lstat(root)
    except OSError as exc:  # pragma: no cover - component inspection handles this
        raise SourceProvenanceError(f"Could not inspect repo_root: {exc}") from exc
    if not stat.S_ISDIR(metadata.st_mode):
        raise SourceProvenanceError(f"repo_root is not a directory: {root}")
    return root


def _contained_repo_path(
    raw_path: str | Path,
    *,
    repo_root: Path,
    field: str,
) -> Path:
    try:
        raw = os.fspath(raw_path)
    except TypeError as exc:
        raise SourceProvenanceError(f"{field} must be a filesystem path") from exc
    if not isinstance(raw, str) or not raw:
        raise SourceProvenanceError(f"{field} must be a non-empty filesystem path")
    if "\\" in raw:
        raise SourceProvenanceError(f"{field} must use POSIX separators")
    candidate = Path(raw)
    if candidate.is_absolute():
        if ".." in candidate.parts:
            raise SourceProvenanceError(f"{field} may not contain traversal")
    else:
        relative = _parse_relative_posix_path(raw, field=field)
        candidate = repo_root.joinpath(*relative.parts)
    try:
        candidate.relative_to(repo_root)
    except ValueError:
        raise SourceProvenanceError(
            f"{field} escapes the repository: {candidate}"
        ) from None
    return candidate


def _read_regular_file(
    path: Path,
    *,
    label: str,
    missing_ok: bool,
    collect_bytes: bool,
) -> tuple[str, int, bytes | None] | None:
    if not _inspect_components_without_symlinks(
        path,
        label=label,
        missing_ok=missing_ok,
    ):
        return None

    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except FileNotFoundError:
        if missing_ok:
            return None
        raise SourceProvenanceError(f"{label} does not exist: {path}") from None
    except NotADirectoryError:
        raise SourceProvenanceError(
            f"{label} acquired a non-directory parent while opening: {path}"
        ) from None
    except OSError as exc:
        raise SourceProvenanceError(f"Could not open {label} {path}: {exc}") from exc

    digest = hashlib.sha256()
    chunks: list[bytes] | None = [] if collect_bytes else None
    bytes_read = 0
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise SourceProvenanceError(
                f"{label} is not a regular file: {path}"
            )
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            bytes_read += len(chunk)
            if chunks is not None:
                chunks.append(chunk)
        after = os.fstat(descriptor)
    except OSError as exc:
        raise SourceProvenanceError(f"Could not read {label} {path}: {exc}") from exc
    finally:
        os.close(descriptor)

    _inspect_components_without_symlinks(
        path,
        label=label,
        missing_ok=False,
    )
    try:
        current = os.lstat(path)
    except OSError as exc:
        raise SourceProvenanceError(
            f"{label} changed while it was authenticated: {path}"
        ) from exc
    if (
        not stat.S_ISREG(current.st_mode)
        or _path_identity(before) != _path_identity(after)
        or _path_identity(after) != _path_identity(current)
        or bytes_read != before.st_size
    ):
        raise SourceProvenanceError(
            f"{label} changed while it was authenticated: {path}"
        )
    content = b"".join(chunks) if chunks is not None else None
    return digest.hexdigest(), bytes_read, content


def _parse_manifest_payload(
    manifest_bytes: bytes,
    *,
    manifest_path: Path,
    manifest_sha256: str,
    repo_root: Path,
) -> SnapshotManifest:
    try:
        payload = json.loads(
            manifest_bytes.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_nonstandard_json_constant,
        )
    except SourceProvenanceError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SourceProvenanceError(
            f"Snapshot manifest is not strict UTF-8 JSON: {manifest_path}"
        ) from exc
    if not isinstance(payload, dict):
        raise SourceProvenanceError("Snapshot manifest must be a JSON object")
    _require_exact_fields(
        payload,
        expected=_TOP_LEVEL_FIELDS,
        field="manifest",
    )
    if payload["schema"] != SNAPSHOT_MANIFEST_SCHEMA:
        raise SourceProvenanceError(
            f"Unsupported snapshot manifest schema: {payload['schema']!r}"
        )
    if payload["hash_algorithm"] != "sha256":
        raise SourceProvenanceError(
            "Snapshot manifest hash_algorithm must be exactly 'sha256'"
        )

    snapshot_root = _parse_relative_posix_path(
        payload["snapshot_root"],
        field="snapshot_root",
    )
    if len(snapshot_root.parts) < 2 or snapshot_root.parts[0] != "archive":
        raise SourceProvenanceError(
            "snapshot_root must be a scoped directory contained by archive/"
        )

    raw_entries = payload["entries"]
    if not isinstance(raw_entries, list) or not raw_entries:
        raise SourceProvenanceError("entries must be a non-empty list")

    entries: list[SnapshotEntry] = []
    identity_keys: set[tuple[str, str]] = set()
    logical_casefolds: dict[str, str] = {}
    archive_casefolds: set[str] = set()
    for index, raw_entry in enumerate(raw_entries):
        field = f"entries[{index}]"
        if not isinstance(raw_entry, dict):
            raise SourceProvenanceError(f"{field} must be a JSON object")
        _require_exact_fields(raw_entry, expected=_ENTRY_FIELDS, field=field)

        logical_path = _parse_relative_posix_path(
            raw_entry["logical_path"],
            field=f"{field}.logical_path",
        )
        archive_path = _parse_relative_posix_path(
            raw_entry["archive_path"],
            field=f"{field}.archive_path",
        )
        try:
            archive_relative = archive_path.relative_to(snapshot_root)
        except ValueError:
            raise SourceProvenanceError(
                f"{field}.archive_path is outside snapshot_root"
            ) from None
        if archive_relative == PurePosixPath("."):
            raise SourceProvenanceError(
                f"{field}.archive_path must name a file below snapshot_root"
            )

        content_sha256 = _parse_sha256(
            raw_entry["sha256"],
            field=f"{field}.sha256",
        )
        raw_size = raw_entry["size_bytes"]
        if (
            not isinstance(raw_size, int)
            or isinstance(raw_size, bool)
            or raw_size < 0
        ):
            raise SourceProvenanceError(
                f"{field}.size_bytes must be a non-negative integer"
            )

        raw_records = raw_entry["accepted_records"]
        if not isinstance(raw_records, list) or not raw_records:
            raise SourceProvenanceError(
                f"{field}.accepted_records must be a non-empty list"
            )
        parsed_records = [
            _parse_source_path_record(
                raw_record,
                field=f"{field}.accepted_records[{record_index}]",
            )
            for record_index, raw_record in enumerate(raw_records)
        ]
        if len(set(parsed_records)) != len(parsed_records):
            raise SourceProvenanceError(
                f"{field}.accepted_records contains a duplicate exact record"
            )

        logical_text = logical_path.as_posix()
        archive_text = archive_path.as_posix()
        identity_key = (logical_text, content_sha256)
        if identity_key in identity_keys:
            raise SourceProvenanceError(
                "Duplicate logical-path/SHA-256 snapshot identity: "
                f"{logical_text} @ {content_sha256}"
            )
        identity_keys.add(identity_key)

        folded_logical = logical_text.casefold()
        previous_logical = logical_casefolds.get(folded_logical)
        if previous_logical is not None and previous_logical != logical_text:
            raise SourceProvenanceError(
                "Case-colliding logical paths are not portable: "
                f"{previous_logical!r}, {logical_text!r}"
            )
        logical_casefolds[folded_logical] = logical_text

        folded_archive = archive_text.casefold()
        if folded_archive in archive_casefolds:
            raise SourceProvenanceError(
                f"Duplicate or case-colliding archive path: {archive_text}"
            )
        archive_casefolds.add(folded_archive)

        entries.append(
            SnapshotEntry(
                logical_path=logical_path,
                archive_path=archive_path,
                sha256=content_sha256,
                size_bytes=raw_size,
                accepted_records=tuple(parsed_records),
            )
        )

    return SnapshotManifest(
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha256,
        repo_root=repo_root,
        snapshot_root=snapshot_root,
        entries=tuple(entries),
    )


def load_snapshot_manifest(
    manifest_path: str | Path,
    *,
    repo_root: str | Path,
    expected_manifest_sha256: str,
) -> SnapshotManifest:
    """Load a strict snapshot manifest pinned to its caller-supplied SHA-256.

    ``manifest_path`` may be an exact repository-relative path or an absolute
    path contained by ``repo_root``.  The function performs no writes.
    """

    expected_digest = _parse_sha256(
        expected_manifest_sha256,
        field="expected_manifest_sha256",
    )
    root = _validate_repo_root(repo_root)
    contained_manifest_path = _contained_repo_path(
        manifest_path,
        repo_root=root,
        field="manifest_path",
    )
    result = _read_regular_file(
        contained_manifest_path,
        label="snapshot manifest",
        missing_ok=False,
        collect_bytes=True,
    )
    assert result is not None  # required file; narrows the static type
    observed_digest, _, manifest_bytes = result
    assert manifest_bytes is not None
    if observed_digest != expected_digest:
        raise SourceProvenanceError(
            "Snapshot manifest SHA-256 does not match the caller-supplied "
            f"content lock: expected={expected_digest}, observed={observed_digest}"
        )
    return _parse_manifest_payload(
        manifest_bytes,
        manifest_path=contained_manifest_path,
        manifest_sha256=observed_digest,
        repo_root=root,
    )


def resolve_authenticated_source(
    manifest: SnapshotManifest,
    *,
    logical_path: str,
    expected_sha256: str,
    source_record: dict[str, Any],
) -> AuthenticatedSource:
    """Resolve an exactly registered source through live or snapshot bytes.

    No normalization, suffix matching, basename matching, or historical-root
    translation is applied to the raw fields in ``source_record``.
    """

    if not isinstance(manifest, SnapshotManifest):
        raise SourceProvenanceError(
            "manifest must be returned by load_snapshot_manifest"
        )
    requested_logical = _parse_relative_posix_path(
        logical_path,
        field="logical_path",
    )
    requested_digest = _parse_sha256(
        expected_sha256,
        field="expected_sha256",
    )
    requested_record = _parse_source_path_record(
        source_record,
        field="source_record",
    )

    matching_identity = [
        entry
        for entry in manifest.entries
        if entry.logical_path == requested_logical
        and entry.sha256 == requested_digest
    ]
    if len(matching_identity) != 1:
        raise SourceProvenanceError(
            "Unregistered logical-path/SHA-256 source identity: "
            f"{requested_logical.as_posix()} @ {requested_digest}"
        )
    entry = matching_identity[0]
    if requested_record not in entry.accepted_records:
        raise SourceProvenanceError(
            "Unregistered exact source path record for source identity: "
            f"{source_record!r}"
        )

    live_path = manifest.repo_root.joinpath(*entry.logical_path.parts)
    live_result = _read_regular_file(
        live_path,
        label="live source",
        missing_ok=True,
        collect_bytes=True,
    )
    if live_result is not None:
        live_digest, live_size, live_bytes = live_result
        assert live_bytes is not None
        if live_digest == entry.sha256 and live_size == entry.size_bytes:
            return AuthenticatedSource(
                route="live",
                logical_path=entry.logical_path.as_posix(),
                authenticated_path=live_path,
                content_bytes=live_bytes,
                sha256=live_digest,
                size_bytes=live_size,
                manifest_sha256=manifest.manifest_sha256,
            )

    snapshot_path = manifest.repo_root.joinpath(*entry.archive_path.parts)
    snapshot_result = _read_regular_file(
        snapshot_path,
        label="immutable snapshot source",
        missing_ok=False,
        collect_bytes=True,
    )
    assert snapshot_result is not None
    snapshot_digest, snapshot_size, snapshot_bytes = snapshot_result
    assert snapshot_bytes is not None
    if snapshot_digest != entry.sha256 or snapshot_size != entry.size_bytes:
        raise SourceProvenanceError(
            "Immutable snapshot content lock failed for "
            f"{entry.logical_path.as_posix()}: "
            f"expected_sha256={entry.sha256}, observed_sha256={snapshot_digest}, "
            f"expected_size={entry.size_bytes}, observed_size={snapshot_size}"
        )
    return AuthenticatedSource(
        route="immutable_snapshot",
        logical_path=entry.logical_path.as_posix(),
        authenticated_path=snapshot_path,
        content_bytes=snapshot_bytes,
        sha256=snapshot_digest,
        size_bytes=snapshot_size,
        manifest_sha256=manifest.manifest_sha256,
    )


def resolve_pinned_source(
    *,
    repo_root: str | Path,
    logical_path: str,
    expected_sha256: str,
    source_record: dict[str, Any],
) -> AuthenticatedSource:
    """Resolve one source through the canonical pinned snapshot manifest.

    The manifest is reloaded and authenticated for every call so a prior
    successful lookup cannot cache trust across a later filesystem change.
    ``source_record`` remains the exact historical ``path`` or
    ``path``/``resolved_path`` object; callers must not normalize it.
    """

    manifest = load_snapshot_manifest(
        PINNED_SNAPSHOT_MANIFEST_PATH,
        repo_root=repo_root,
        expected_manifest_sha256=PINNED_SNAPSHOT_MANIFEST_SHA256,
    )
    return resolve_authenticated_source(
        manifest,
        logical_path=logical_path,
        expected_sha256=expected_sha256,
        source_record=source_record,
    )
