#!/usr/bin/env python3
"""Dataset figure: four test ids (columns) in their Clean, Load and Fixed-total versions (rows).

The three versions of an id share the same target squares pixel for pixel and differ only in distractors.
Writes analysis/figures/fig2_stimuli.pdf in the style of plot_figures.py.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from plot_figures import DOUBLE, INK, INK2, OUT, ROOT  # noqa: E402

DATA = ROOT / "data/distractor_load_v1"
VARIANTS = (("clean", "Clean (k = 0)"), ("load", "Load (k = 1–40, independent of t)"),
            ("fixed_total", "Fixed-total (t + k = 25 or 35)"))
TARGETS = (3, 8, 14, 19)


def pick(meta, split_test):
    """First test id per chosen target count, cycling target colours so all three appear."""
    ids, colours = [], ["red", "blue", "black", "red"]
    for t, colour in zip(TARGETS, colours):
        ids.append(next(i for i in split_test if meta["clean"][i]["target_count"] == t
                        and meta["clean"][i]["target_color"] == colour))
    return ids


def main():
    meta = {v: {json.loads(l)["id"]: json.loads(l) for l in open(DATA / v / "metadata.jsonl")} for v, _ in VARIANTS}
    split = json.loads((ROOT / "data/splits/distractor_load_v1_seed42.json").read_text())
    ids = pick(meta, split["test"])
    fig, axes = plt.subplots(len(VARIANTS), len(ids), figsize=(DOUBLE, 5.5))
    for j, i in enumerate(ids):
        for r, (variant, row_label) in enumerate(VARIANTS):
            m = meta[variant][i]
            ax = axes[r, j]
            ax.imshow(Image.open(m["image_path"]), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#c3c2b7")
                spine.set_linewidth(0.6)
            k = m["distractor_count"]
            ax.set_xlabel(f"t = {m['target_count']}, k = {k}, total = {m['total_objects']}", color=INK2, fontsize=6.5,
                          labelpad=2)
            if r == 0:
                ax.set_title(f"“How many {m['target_color']} squares?”", color=INK, fontsize=7)
            if j == 0:
                ax.set_ylabel(row_label, color=INK, fontsize=7)
    fig.text(0.5, -0.01, "Columns are single test ids; the three rows of a column share every target square "
             "(position and pixels) and differ only in distractors. Answer = t.", ha="center", fontsize=6, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_stimuli.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
