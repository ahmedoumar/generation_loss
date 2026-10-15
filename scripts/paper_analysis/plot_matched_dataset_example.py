#!/usr/bin/env python3
"""Plot one matched test example across the d0/d1/d2 counting domains.

Each panel is framed so the 10-by-10 grid extent and the boundary between
domains are explicit. Images are read from the active datasets and checked
against the SHA-256 recorded in each dataset's metadata. The PDF, a PNG
preview, and a manifest binding inputs and outputs are written to the output
directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[2]
DOMAINS = (
    ("d_0", 0, "data/color_count_0distractor_1800"),
    ("d_1", 1, "data/color_count_1distractor_1800"),
    ("d_2", 2, "data/three_color_reference_1800"),
)
FIGURE_NAME = "matched_dataset_example"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_record(data_dir: Path, example_id: str) -> dict:
    with (data_dir / "metadata.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record["id"] == example_id:
                return record
    raise SystemExit(f"{example_id} not found in {data_dir}/metadata.jsonl")


def configure_plotting() -> None:
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example-id", default="001019.png")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/paper_setup_figures")
    )
    args = parser.parse_args()

    output_dir = REPO_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    records, inputs = [], {}
    for _name, _groups, data_dir in DOMAINS:
        metadata = REPO_ROOT / data_dir / "metadata.jsonl"
        record = load_record(metadata.parent, args.example_id)
        image = metadata.parent / "images" / record["id"]
        if sha256_file(image) != record["image_sha256"]:
            raise SystemExit(f"Image hash does not match metadata: {image}")
        records.append((record, image))
        inputs[str(metadata.relative_to(REPO_ROOT))] = sha256_file(metadata)
        inputs[str(image.relative_to(REPO_ROOT))] = record["image_sha256"]

    targets = {(r["target_color"], r["target_count"]) for r, _ in records}
    if len(targets) != 1:
        raise SystemExit(f"Example is not matched across domains: {targets}")
    target_color, target_count = targets.pop()

    configure_plotting()
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.1))
    for axis, (name, groups, _), (_record, image) in zip(axes, DOMAINS, records):
        with Image.open(image) as handle:
            axis.imshow(handle.convert("RGB"))
        suffix = "group" if groups == 1 else "groups"
        axis.set_title(f"${name}$: {groups} non-target {suffix}", loc="left")
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color("#333333")
            spine.set_linewidth(1.2)
    fig.subplots_adjust(wspace=0.08)

    metadata = {"Creator": "plot_matched_dataset_example.py", "CreationDate": None}
    pdf = output_dir / f"{FIGURE_NAME}.pdf"
    png = output_dir / f"{FIGURE_NAME}.png"
    fig.savefig(pdf, bbox_inches="tight", metadata={**metadata, "ModDate": None})
    fig.savefig(png, bbox_inches="tight", dpi=200, metadata={"Software": None})
    plt.close(fig)

    manifest = {
        "schema_version": "matched-dataset-example-figure-v1",
        "producer": "scripts/paper_analysis/plot_matched_dataset_example.py",
        "producer_sha256": sha256_file(Path(__file__).resolve()),
        "example_id": args.example_id,
        "target_color": target_color,
        "target_count": target_count,
        "inputs": inputs,
        "outputs": {
            str(path.relative_to(REPO_ROOT)): sha256_file(path) for path in (pdf, png)
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest["outputs"], indent=2))


if __name__ == "__main__":
    main()
