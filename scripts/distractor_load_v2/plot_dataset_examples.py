#!/usr/bin/env python3
"""Dataset figure (fig2_stimuli): four test ids (columns) in their d0, d1, d2 and fixed-total versions (rows).

The versions of an id share every target square pixel for pixel; d2 is the d1 image with some distractors recoloured.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from style import DOUBLE, INK, INK2, ROOT, save  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
from genloss.distractor_load_v2 import DATA, SPLIT_PATH, load_meta  # noqa: E402

VARIANTS = (("d0", "d0: targets only"), ("d1", "d1: + one distractor colour\n(k = 2–30, independent of t)"),
            ("d2", "d2: d1 with some distractors\nrecoloured (same k)"), ("fixed_total", "fixed total\n(t + k = 20 or 30)"))
PICKS = ((0, "red"), (3, "blue"), (6, "black"), (9, "red"))


def main():
    meta = {v: load_meta(v) for v, _ in VARIANTS}
    test = json.loads(SPLIT_PATH.read_text())["test"]
    ids = [next(i for i in test if meta["d0"][i]["target_count"] == t and meta["d0"][i]["target_color"] == c
                and 8 <= meta["d1"][i]["distractor_count"] <= 22) for t, c in PICKS]
    fig, axes = plt.subplots(len(VARIANTS), len(ids), figsize=(DOUBLE, 7.0))
    for j, i in enumerate(ids):
        for r, (variant, row_label) in enumerate(VARIANTS):
            m = meta[variant][i]
            ax = axes[r, j]
            ax.imshow(Image.open(DATA / variant / "images" / i), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#c3c2b7")
                spine.set_linewidth(0.6)
            k, k2 = m["distractor_count"], m["distractor_count_2"]
            sub = f", k = {k}" + (f" ({k - k2} + {k2})" if k2 else "") + (f", total = {m['total_objects']}" if k else "")
            ax.set_xlabel(f"t = {m['target_count']}{sub}", color=INK2, fontsize=6.3, labelpad=2)
            if r == 0:
                ax.set_title(f"“How many {m['target_color']} squares?”", color=INK, fontsize=7)
            if j == 0:
                ax.set_ylabel(row_label, color=INK, fontsize=6.8)
    fig.text(0.5, -0.005, "Columns are single test ids; the rows of a column share every target square (position and "
             "pixels). Answer = t (0–9, one token).", ha="center", fontsize=6, color=INK2)
    fig.tight_layout()
    save(fig, "fig2_stimuli")


if __name__ == "__main__":
    main()
