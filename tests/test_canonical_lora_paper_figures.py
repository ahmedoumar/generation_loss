from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper/main.tex"
MANIFEST = (
    ROOT
    / "results/canonical_lora_extension_v1/analysis/paper_figure_manifest.json"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


ADDITIONAL = ROOT / "paper/additional_figure_sources.json"


def manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def additional() -> dict:
    return json.loads(ADDITIONAL.read_text(encoding="utf-8"))


def test_additional_paper_figures_are_byte_identical_to_bound_sources() -> None:
    payload = additional()
    assert payload["schema_version"] == "paper-additional-figures-v1"
    for row in payload["figures"]:
        path, source = ROOT / row["path"], ROOT / row["source"]
        source_manifest = ROOT / row["source_manifest"]
        assert path.read_bytes()[:5] == b"%PDF-"
        assert sha256_file(path) == row["sha256"] == sha256_file(source)
        assert row["sha256"] in source_manifest.read_text(encoding="utf-8")


def test_canonical_lora_paper_figure_manifest_is_complete_and_authentic() -> None:
    payload = manifest()
    assert payload["schema_version"] == "canonical-lora-paper-figures-v1"
    outputs = {ROOT / path: digest for path, digest in payload["outputs"].items()}
    pdfs = {path for path in outputs if path.suffix == ".pdf"}
    pngs = {path for path in outputs if path.suffix == ".png"}
    assert len(pdfs) == 6
    assert len(pngs) == 6
    assert all(path.is_file() and sha256_file(path) == digest for path, digest in outputs.items())
    assert all(path.stat().st_size > 1_000 and path.read_bytes()[:5] == b"%PDF-" for path in pdfs)
    assert all(path.stat().st_size > 1_000 and path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" for path in pngs)

    scoped = set(payload["canonical_scope"]) | set(payload["post_hoc_exploratory_scope"])
    assert payload["canonical_scope"] == ["canonical_full_lora_transfer.pdf"]
    assert scoped == {path.name for path in pdfs}
    assert set(payload["canonical_scope"]).isdisjoint(payload["post_hoc_exploratory_scope"])


def test_manuscript_uses_exactly_the_registered_canonical_lora_pdfs() -> None:
    payload = manifest()
    source = PAPER.read_text(encoding="utf-8")
    included = set(
        re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", source)
    )
    registered = {
        str(Path(path).relative_to("paper"))
        for path in payload["outputs"]
        if path.startswith("paper/") and path.endswith(".pdf")
    }
    added = {
        str(Path(row["path"]).relative_to("paper")) for row in additional()["figures"]
    }
    assert len(registered) == 6 and len(added) == 4
    assert registered.isdisjoint(added)
    assert included == registered | added
    assert {
        path.relative_to(ROOT / "paper").as_posix()
        for path in (ROOT / "paper/figures").rglob("*.pdf")
    } == registered | added

    # The two representation-similarity PDFs share one figure environment.
    labels = set(re.findall(r"\\label\{(fig:[^}]+)\}", source))
    references = set(re.findall(r"\\ref\{(fig:[^}]+)\}", source))
    assert len(labels) == 9
    assert references == labels



def test_paper_tables_match_their_manifest_and_are_all_used() -> None:
    payload = json.loads((ROOT / "paper/tables/manifest.json").read_text(encoding="utf-8"))
    assert payload["schema_version"] == "paper-tables-v1"
    for path, digest in {**payload["inputs"], **payload["outputs"]}.items():
        assert sha256_file(ROOT / path) == digest, path
    source = PAPER.read_text(encoding="utf-8")
    inputs = set(re.findall(r"\\input\{(tables/[^}]+)\}", source))
    assert inputs == {str(Path(p).relative_to("paper")) for p in payload["outputs"]}
