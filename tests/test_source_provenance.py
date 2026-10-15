from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from genloss import source_provenance as provenance


LOGICAL_PATH = "src/genloss/prompts.py"
SNAPSHOT_ROOT = "archive/provenance-test/source_snapshot"
ARCHIVE_PATH = f"{SNAPSHOT_ROOT}/{LOGICAL_PATH}"
SOURCE_BYTES = b"def canonical_prompt() -> str:\n    return 'count'\n"
RELATIVE_RAW_PATH = LOGICAL_PATH
ABSOLUTE_RAW_PATH = f"/historical/checkout/generation_loss/{LOGICAL_PATH}"


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def _entry(
    *,
    logical_path: str = LOGICAL_PATH,
    archive_path: str = ARCHIVE_PATH,
    content: bytes = SOURCE_BYTES,
    sha256: str | None = None,
    size_bytes: int | None = None,
    accepted_records: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    return {
        "logical_path": logical_path,
        "archive_path": archive_path,
        "sha256": _sha256(content) if sha256 is None else sha256,
        "size_bytes": len(content) if size_bytes is None else size_bytes,
        "accepted_records": (
            [
                {"path": RELATIVE_RAW_PATH},
                {"path": ABSOLUTE_RAW_PATH},
                {
                    "path": RELATIVE_RAW_PATH,
                    "resolved_path": ABSOLUTE_RAW_PATH,
                },
            ]
            if accepted_records is None
            else accepted_records
        ),
    }


def _payload(*, entries: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "schema": provenance.SNAPSHOT_MANIFEST_SCHEMA,
        "hash_algorithm": "sha256",
        "snapshot_root": SNAPSHOT_ROOT,
        "entries": [_entry()] if entries is None else entries,
    }


def _write_manifest(
    repo_root: Path,
    payload: dict[str, Any],
) -> tuple[Path, str]:
    manifest_path = repo_root / SNAPSHOT_ROOT / "manifest.json"
    manifest_bytes = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    _write(manifest_path, manifest_bytes)
    return manifest_path, _sha256(manifest_bytes)


def _fixture(
    tmp_path: Path,
    *,
    live_content: bytes | None = SOURCE_BYTES,
    snapshot_content: bytes = SOURCE_BYTES,
    payload: dict[str, Any] | None = None,
) -> tuple[Path, Path, str]:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _write(repo_root / ARCHIVE_PATH, snapshot_content)
    if live_content is not None:
        _write(repo_root / LOGICAL_PATH, live_content)
    manifest_path, manifest_sha256 = _write_manifest(
        repo_root,
        _payload() if payload is None else payload,
    )
    return repo_root, manifest_path, manifest_sha256


def _load(
    repo_root: Path,
    manifest_path: Path | str,
    manifest_sha256: str,
) -> provenance.SnapshotManifest:
    return provenance.load_snapshot_manifest(
        manifest_path,
        repo_root=repo_root,
        expected_manifest_sha256=manifest_sha256,
    )


@pytest.mark.parametrize(
    "source_record",
    [
        {"path": RELATIVE_RAW_PATH},
        {"path": ABSOLUTE_RAW_PATH},
        {
            "path": RELATIVE_RAW_PATH,
            "resolved_path": ABSOLUTE_RAW_PATH,
        },
    ],
    ids=[
        "exact-relative-path",
        "exact-absolute-path",
        "exact-path-resolved-path-pair",
    ],
)
def test_live_route_authenticates_exact_registered_raw_forms(
    tmp_path: Path,
    source_record: dict[str, str],
) -> None:
    repo_root, manifest_path, manifest_sha256 = _fixture(tmp_path)
    manifest = _load(repo_root, manifest_path, manifest_sha256)

    resolved = provenance.resolve_authenticated_source(
        manifest,
        logical_path=LOGICAL_PATH,
        expected_sha256=_sha256(SOURCE_BYTES),
        source_record=source_record,
    )

    assert resolved == provenance.AuthenticatedSource(
        route="live",
        logical_path=LOGICAL_PATH,
        authenticated_path=repo_root / LOGICAL_PATH,
        content_bytes=SOURCE_BYTES,
        sha256=_sha256(SOURCE_BYTES),
        size_bytes=len(SOURCE_BYTES),
        manifest_sha256=manifest_sha256,
    )


def test_loader_accepts_exact_repo_relative_manifest_path(tmp_path: Path) -> None:
    repo_root, manifest_path, manifest_sha256 = _fixture(tmp_path)

    manifest = _load(
        repo_root,
        manifest_path.relative_to(repo_root).as_posix(),
        manifest_sha256,
    )

    assert manifest.manifest_path == manifest_path
    assert manifest.manifest_sha256 == manifest_sha256
    assert manifest.repo_root == repo_root
    assert manifest.snapshot_root.as_posix() == SNAPSHOT_ROOT


def test_missing_live_source_routes_to_exact_immutable_snapshot(
    tmp_path: Path,
) -> None:
    repo_root, manifest_path, manifest_sha256 = _fixture(
        tmp_path,
        live_content=None,
    )
    manifest = _load(repo_root, manifest_path, manifest_sha256)

    resolved = provenance.resolve_authenticated_source(
        manifest,
        logical_path=LOGICAL_PATH,
        expected_sha256=_sha256(SOURCE_BYTES),
        source_record={"path": RELATIVE_RAW_PATH},
    )

    assert resolved.route == "immutable_snapshot"
    assert resolved.authenticated_path == repo_root / ARCHIVE_PATH
    assert resolved.content_bytes == SOURCE_BYTES
    assert resolved.sha256 == _sha256(SOURCE_BYTES)
    assert resolved.size_bytes == len(SOURCE_BYTES)


@pytest.mark.parametrize(
    ("live_content", "expected_route"),
    [
        (SOURCE_BYTES, "live"),
        (None, "immutable_snapshot"),
    ],
)
def test_resolved_bytes_remain_authenticated_after_path_mutation(
    tmp_path: Path,
    live_content: bytes | None,
    expected_route: str,
) -> None:
    repo_root, manifest_path, manifest_sha256 = _fixture(
        tmp_path,
        live_content=live_content,
    )
    manifest = _load(repo_root, manifest_path, manifest_sha256)

    resolved = provenance.resolve_authenticated_source(
        manifest,
        logical_path=LOGICAL_PATH,
        expected_sha256=_sha256(SOURCE_BYTES),
        source_record={"path": RELATIVE_RAW_PATH},
    )
    resolved.authenticated_path.write_bytes(b"mutated after authentication\n")

    assert resolved.route == expected_route
    assert resolved.content_bytes == SOURCE_BYTES
    assert _sha256(resolved.content_bytes) == resolved.sha256
    assert resolved.authenticated_path.read_bytes() != resolved.content_bytes


def test_changed_live_source_routes_to_exact_immutable_snapshot(
    tmp_path: Path,
) -> None:
    repo_root, manifest_path, manifest_sha256 = _fixture(
        tmp_path,
        live_content=b"changed live implementation\n",
    )
    manifest = _load(repo_root, manifest_path, manifest_sha256)

    resolved = provenance.resolve_authenticated_source(
        manifest,
        logical_path=LOGICAL_PATH,
        expected_sha256=_sha256(SOURCE_BYTES),
        source_record={"path": ABSOLUTE_RAW_PATH},
    )

    assert resolved.route == "immutable_snapshot"
    assert resolved.authenticated_path == repo_root / ARCHIVE_PATH


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("logical_path", "/src/genloss/prompts.py"),
        ("logical_path", "../src/genloss/prompts.py"),
        ("logical_path", "src/../src/genloss/prompts.py"),
        ("archive_path", "/archive/provenance-test/prompts.py"),
        ("archive_path", "../archive/provenance-test/prompts.py"),
        (
            "archive_path",
            f"{SNAPSHOT_ROOT}/../outside/prompts.py",
        ),
    ],
)
def test_absolute_or_traversing_logical_and_archive_paths_are_rejected(
    tmp_path: Path,
    field: str,
    value: str,
) -> None:
    entry = _entry()
    entry[field] = value
    repo_root, manifest_path, manifest_sha256 = _fixture(
        tmp_path,
        payload=_payload(entries=[entry]),
    )

    with pytest.raises(provenance.SourceProvenanceError, match="relative|unsafe"):
        _load(repo_root, manifest_path, manifest_sha256)


@pytest.mark.parametrize(
    "snapshot_root",
    [
        "/archive/provenance-test/source_snapshot",
        "../archive/provenance-test/source_snapshot",
        "outside/source_snapshot",
        "archive",
    ],
)
def test_snapshot_root_must_be_scoped_and_archive_contained(
    tmp_path: Path,
    snapshot_root: str,
) -> None:
    payload = _payload()
    payload["snapshot_root"] = snapshot_root
    repo_root, manifest_path, manifest_sha256 = _fixture(
        tmp_path,
        payload=payload,
    )

    with pytest.raises(provenance.SourceProvenanceError):
        _load(repo_root, manifest_path, manifest_sha256)


def test_archive_path_must_be_below_declared_snapshot_root(
    tmp_path: Path,
) -> None:
    entry = _entry(archive_path="archive/another-snapshot/prompts.py")
    repo_root, manifest_path, manifest_sha256 = _fixture(
        tmp_path,
        payload=_payload(entries=[entry]),
    )

    with pytest.raises(provenance.SourceProvenanceError, match="outside"):
        _load(repo_root, manifest_path, manifest_sha256)


def test_duplicate_logical_path_and_sha_identity_is_rejected(
    tmp_path: Path,
) -> None:
    duplicate = _entry(
        archive_path=f"{SNAPSHOT_ROOT}/duplicate/prompts.py",
        accepted_records=[{"path": "another exact raw form"}],
    )
    repo_root, manifest_path, manifest_sha256 = _fixture(
        tmp_path,
        payload=_payload(entries=[_entry(), duplicate]),
    )

    with pytest.raises(provenance.SourceProvenanceError, match="Duplicate"):
        _load(repo_root, manifest_path, manifest_sha256)


def test_duplicate_raw_form_within_entry_is_rejected(tmp_path: Path) -> None:
    entry = _entry(
        accepted_records=[
            {"path": RELATIVE_RAW_PATH},
            {"path": RELATIVE_RAW_PATH},
        ]
    )
    repo_root, manifest_path, manifest_sha256 = _fixture(
        tmp_path,
        payload=_payload(entries=[entry]),
    )

    with pytest.raises(provenance.SourceProvenanceError, match="duplicate"):
        _load(repo_root, manifest_path, manifest_sha256)


def test_duplicate_or_case_colliding_archive_paths_are_rejected(
    tmp_path: Path,
) -> None:
    second_bytes = b"second historical revision\n"
    second = _entry(
        archive_path=f"{SNAPSHOT_ROOT}/{LOGICAL_PATH.upper()}",
        content=second_bytes,
        accepted_records=[{"path": RELATIVE_RAW_PATH}],
    )
    repo_root, manifest_path, manifest_sha256 = _fixture(
        tmp_path,
        payload=_payload(entries=[_entry(), second]),
    )

    with pytest.raises(provenance.SourceProvenanceError, match="archive path"):
        _load(repo_root, manifest_path, manifest_sha256)


@pytest.mark.parametrize("scope", ["manifest", "entry"])
def test_unknown_schema_fields_are_rejected(
    tmp_path: Path,
    scope: str,
) -> None:
    payload = _payload()
    if scope == "manifest":
        payload["unexpected"] = True
    else:
        payload["entries"][0]["unexpected"] = True
    repo_root, manifest_path, manifest_sha256 = _fixture(
        tmp_path,
        payload=payload,
    )

    with pytest.raises(provenance.SourceProvenanceError, match="unknown"):
        _load(repo_root, manifest_path, manifest_sha256)


def test_duplicate_json_field_is_rejected(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    manifest_path = repo_root / "manifest.json"
    manifest_bytes = (
        b'{"schema":"immutable-source-snapshot-manifest",'
        b'"schema":"immutable-source-snapshot-manifest",'
        b'"snapshot_root":"archive/provenance-test/source_snapshot",'
        b'"entries":[]}'
    )
    _write(manifest_path, manifest_bytes)

    with pytest.raises(provenance.SourceProvenanceError, match="duplicate JSON"):
        _load(repo_root, manifest_path, _sha256(manifest_bytes))


def test_changed_manifest_fails_caller_supplied_content_lock(
    tmp_path: Path,
) -> None:
    repo_root, manifest_path, original_sha256 = _fixture(tmp_path)
    manifest_path.write_bytes(manifest_path.read_bytes() + b"\n")

    with pytest.raises(
        provenance.SourceProvenanceError,
        match="caller-supplied content lock",
    ):
        _load(repo_root, manifest_path, original_sha256)


def test_manifest_outside_repository_is_rejected(tmp_path: Path) -> None:
    repo_root, _, _ = _fixture(tmp_path)
    outside = tmp_path / "outside.json"
    outside_bytes = json.dumps(_payload()).encode("utf-8")
    _write(outside, outside_bytes)

    with pytest.raises(provenance.SourceProvenanceError, match="escapes"):
        _load(repo_root, outside, _sha256(outside_bytes))


@pytest.mark.parametrize(
    ("entry_change", "match"),
    [
        ({"sha256": _sha256(b"different bytes")}, "content lock failed"),
        ({"size_bytes": len(SOURCE_BYTES) + 1}, "content lock failed"),
    ],
)
def test_wrong_snapshot_hash_or_size_fails_closed(
    tmp_path: Path,
    entry_change: dict[str, Any],
    match: str,
) -> None:
    entry = _entry()
    entry.update(entry_change)
    repo_root, manifest_path, manifest_sha256 = _fixture(
        tmp_path,
        live_content=None,
        payload=_payload(entries=[entry]),
    )
    manifest = _load(repo_root, manifest_path, manifest_sha256)

    with pytest.raises(provenance.SourceProvenanceError, match=match):
        provenance.resolve_authenticated_source(
            manifest,
            logical_path=LOGICAL_PATH,
            expected_sha256=entry["sha256"],
            source_record={"path": RELATIVE_RAW_PATH},
        )


def test_missing_registered_snapshot_fails_closed(tmp_path: Path) -> None:
    repo_root, manifest_path, manifest_sha256 = _fixture(
        tmp_path,
        live_content=None,
    )
    (repo_root / ARCHIVE_PATH).unlink()
    manifest = _load(repo_root, manifest_path, manifest_sha256)

    with pytest.raises(provenance.SourceProvenanceError, match="does not exist"):
        provenance.resolve_authenticated_source(
            manifest,
            logical_path=LOGICAL_PATH,
            expected_sha256=_sha256(SOURCE_BYTES),
            source_record={"path": RELATIVE_RAW_PATH},
        )


@pytest.mark.parametrize(
    ("logical_path", "expected_sha256", "recorded_raw_path", "match"),
    [
        (
            "src/genloss/unknown.py",
            _sha256(SOURCE_BYTES),
            RELATIVE_RAW_PATH,
            "Unregistered logical-path",
        ),
        (
            LOGICAL_PATH,
            _sha256(b"unregistered revision"),
            RELATIVE_RAW_PATH,
            "Unregistered logical-path",
        ),
        (
            LOGICAL_PATH,
            _sha256(SOURCE_BYTES),
            "./src/genloss/prompts.py",
            "Unregistered exact source",
        ),
    ],
    ids=["unknown-path", "unknown-hash", "unknown-raw-form"],
)
def test_unregistered_path_hash_or_raw_form_never_falls_back(
    tmp_path: Path,
    logical_path: str,
    expected_sha256: str,
    recorded_raw_path: str,
    match: str,
) -> None:
    repo_root, manifest_path, manifest_sha256 = _fixture(tmp_path)
    manifest = _load(repo_root, manifest_path, manifest_sha256)

    with pytest.raises(provenance.SourceProvenanceError, match=match):
        provenance.resolve_authenticated_source(
            manifest,
            logical_path=logical_path,
            expected_sha256=expected_sha256,
            source_record={"path": recorded_raw_path},
        )


@pytest.mark.parametrize(
    ("logical_path", "recorded_raw_path"),
    [
        ("other/src/genloss/prompts.py", RELATIVE_RAW_PATH),
        (LOGICAL_PATH, "prompts.py"),
        (LOGICAL_PATH, "/different/root/src/genloss/prompts.py"),
    ],
)
def test_suffix_or_basename_collisions_are_not_translated(
    tmp_path: Path,
    logical_path: str,
    recorded_raw_path: str,
) -> None:
    repo_root, manifest_path, manifest_sha256 = _fixture(tmp_path)
    manifest = _load(repo_root, manifest_path, manifest_sha256)

    with pytest.raises(provenance.SourceProvenanceError, match="Unregistered"):
        provenance.resolve_authenticated_source(
            manifest,
            logical_path=logical_path,
            expected_sha256=_sha256(SOURCE_BYTES),
            source_record={"path": recorded_raw_path},
        )


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlinks unavailable")
def test_manifest_symlink_is_rejected(tmp_path: Path) -> None:
    repo_root, manifest_path, manifest_sha256 = _fixture(tmp_path)
    link = repo_root / "manifest-link.json"
    link.symlink_to(manifest_path)

    with pytest.raises(provenance.SourceProvenanceError, match="symlink"):
        _load(repo_root, link, manifest_sha256)


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlinks unavailable")
def test_live_source_symlink_is_rejected_without_snapshot_fallback(
    tmp_path: Path,
) -> None:
    repo_root, manifest_path, manifest_sha256 = _fixture(
        tmp_path,
        live_content=None,
    )
    outside = tmp_path / "outside-live.py"
    _write(outside, SOURCE_BYTES)
    live_path = repo_root / LOGICAL_PATH
    live_path.parent.mkdir(parents=True, exist_ok=True)
    live_path.symlink_to(outside)
    manifest = _load(repo_root, manifest_path, manifest_sha256)

    with pytest.raises(provenance.SourceProvenanceError, match="symlink"):
        provenance.resolve_authenticated_source(
            manifest,
            logical_path=LOGICAL_PATH,
            expected_sha256=_sha256(SOURCE_BYTES),
            source_record={"path": RELATIVE_RAW_PATH},
        )


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlinks unavailable")
def test_snapshot_source_symlink_is_rejected(tmp_path: Path) -> None:
    repo_root, manifest_path, manifest_sha256 = _fixture(
        tmp_path,
        live_content=None,
    )
    snapshot_path = repo_root / ARCHIVE_PATH
    outside = tmp_path / "outside-snapshot.py"
    _write(outside, SOURCE_BYTES)
    snapshot_path.unlink()
    snapshot_path.symlink_to(outside)
    manifest = _load(repo_root, manifest_path, manifest_sha256)

    with pytest.raises(provenance.SourceProvenanceError, match="symlink"):
        provenance.resolve_authenticated_source(
            manifest,
            logical_path=LOGICAL_PATH,
            expected_sha256=_sha256(SOURCE_BYTES),
            source_record={"path": RELATIVE_RAW_PATH},
        )


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlinks unavailable")
def test_intermediate_live_path_symlink_is_rejected(tmp_path: Path) -> None:
    repo_root, manifest_path, manifest_sha256 = _fixture(
        tmp_path,
        live_content=None,
    )
    real_src = repo_root / "real-src"
    _write(real_src / "genloss/prompts.py", SOURCE_BYTES)
    (repo_root / "src").symlink_to(real_src, target_is_directory=True)
    manifest = _load(repo_root, manifest_path, manifest_sha256)

    with pytest.raises(provenance.SourceProvenanceError, match="symlink"):
        provenance.resolve_authenticated_source(
            manifest,
            logical_path=LOGICAL_PATH,
            expected_sha256=_sha256(SOURCE_BYTES),
            source_record={"path": RELATIVE_RAW_PATH},
        )


def test_two_registered_hashes_for_one_logical_path_resolve_exactly(
    tmp_path: Path,
) -> None:
    old_bytes = b"older source revision\n"
    old_archive_path = f"{SNAPSHOT_ROOT}/revisions/older-prompts.py"
    entries = [
        _entry(),
        _entry(
            archive_path=old_archive_path,
            content=old_bytes,
            accepted_records=[{"path": ABSOLUTE_RAW_PATH}],
        ),
    ]
    repo_root, manifest_path, manifest_sha256 = _fixture(
        tmp_path,
        live_content=SOURCE_BYTES,
        payload=_payload(entries=entries),
    )
    _write(repo_root / old_archive_path, old_bytes)
    manifest = _load(repo_root, manifest_path, manifest_sha256)

    resolved = provenance.resolve_authenticated_source(
        manifest,
        logical_path=LOGICAL_PATH,
        expected_sha256=_sha256(old_bytes),
        source_record={"path": ABSOLUTE_RAW_PATH},
    )

    assert resolved.route == "immutable_snapshot"
    assert resolved.authenticated_path == repo_root / old_archive_path
    assert resolved.sha256 == _sha256(old_bytes)


@pytest.mark.parametrize(
    "bad_hash",
    [
        "",
        "0" * 63,
        "0" * 65,
        "A" * 64,
        "g" * 64,
    ],
)
def test_malformed_caller_hash_is_rejected(
    tmp_path: Path,
    bad_hash: str,
) -> None:
    repo_root, manifest_path, _ = _fixture(tmp_path)

    with pytest.raises(provenance.SourceProvenanceError, match="SHA-256"):
        _load(repo_root, manifest_path, bad_hash)


@pytest.mark.parametrize(
    "source_record",
    [
        {"path": RELATIVE_RAW_PATH},
        {"path": RELATIVE_RAW_PATH, "resolved_path": None},
        {
            "path": RELATIVE_RAW_PATH,
            "resolved_path": f"{ABSOLUTE_RAW_PATH}-wrong",
        },
        {"path": RELATIVE_RAW_PATH, "unexpected": "field"},
    ],
    ids=[
        "missing-resolved-path",
        "null-resolved-path",
        "wrong-resolved-path",
        "unknown-record-field",
    ],
)
def test_resolved_path_presence_and_value_are_exact(
    tmp_path: Path,
    source_record: dict[str, Any],
) -> None:
    accepted_record = {
        "path": RELATIVE_RAW_PATH,
        "resolved_path": ABSOLUTE_RAW_PATH,
    }
    repo_root, manifest_path, manifest_sha256 = _fixture(
        tmp_path,
        payload=_payload(
            entries=[_entry(accepted_records=[accepted_record])],
        ),
    )
    manifest = _load(repo_root, manifest_path, manifest_sha256)

    with pytest.raises(
        provenance.SourceProvenanceError, match="source_record|Unregistered"
    ):
        provenance.resolve_authenticated_source(
            manifest,
            logical_path=LOGICAL_PATH,
            expected_sha256=_sha256(SOURCE_BYTES),
            source_record=source_record,
        )


def test_non_directory_live_ancestor_is_not_masked_by_snapshot(
    tmp_path: Path,
) -> None:
    repo_root, manifest_path, manifest_sha256 = _fixture(
        tmp_path,
        live_content=None,
    )
    (repo_root / "src").write_bytes(b"not a directory")
    manifest = _load(repo_root, manifest_path, manifest_sha256)

    with pytest.raises(provenance.SourceProvenanceError, match="non-directory"):
        provenance.resolve_authenticated_source(
            manifest,
            logical_path=LOGICAL_PATH,
            expected_sha256=_sha256(SOURCE_BYTES),
            source_record={"path": RELATIVE_RAW_PATH},
        )


def test_pinned_helper_resolves_live_then_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root, manifest_path, manifest_sha256 = _fixture(
        tmp_path,
        live_content=SOURCE_BYTES,
    )
    monkeypatch.setattr(
        provenance,
        "PINNED_SNAPSHOT_MANIFEST_PATH",
        manifest_path.relative_to(repo_root).as_posix(),
    )
    monkeypatch.setattr(
        provenance,
        "PINNED_SNAPSHOT_MANIFEST_SHA256",
        manifest_sha256,
    )

    live = provenance.resolve_pinned_source(
        repo_root=repo_root,
        logical_path=LOGICAL_PATH,
        expected_sha256=_sha256(SOURCE_BYTES),
        source_record={"path": RELATIVE_RAW_PATH},
    )
    assert (live.route, live.content_bytes) == ("live", SOURCE_BYTES)

    _write(repo_root / LOGICAL_PATH, b"changed live source\n")
    snapshot = provenance.resolve_pinned_source(
        repo_root=repo_root,
        logical_path=LOGICAL_PATH,
        expected_sha256=_sha256(SOURCE_BYTES),
        source_record={"path": RELATIVE_RAW_PATH},
    )
    assert (snapshot.route, snapshot.content_bytes) == ("immutable_snapshot", SOURCE_BYTES)


def test_pinned_helper_reloads_manifest_after_prior_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root, manifest_path, manifest_sha256 = _fixture(tmp_path)
    monkeypatch.setattr(
        provenance,
        "PINNED_SNAPSHOT_MANIFEST_PATH",
        manifest_path.relative_to(repo_root).as_posix(),
    )
    monkeypatch.setattr(
        provenance,
        "PINNED_SNAPSHOT_MANIFEST_SHA256",
        manifest_sha256,
    )

    provenance.resolve_pinned_source(
        repo_root=repo_root,
        logical_path=LOGICAL_PATH,
        expected_sha256=_sha256(SOURCE_BYTES),
        source_record={"path": RELATIVE_RAW_PATH},
    )
    _write(manifest_path, manifest_path.read_bytes() + b"\n")
    with pytest.raises(provenance.SourceProvenanceError, match="manifest SHA-256"):
        provenance.resolve_pinned_source(
            repo_root=repo_root,
            logical_path=LOGICAL_PATH,
            expected_sha256=_sha256(SOURCE_BYTES),
            source_record={"path": RELATIVE_RAW_PATH},
        )
