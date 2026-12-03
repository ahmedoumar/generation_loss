"""Constants, paths and cache loading for the distractor-load study (contract: configs/finetuning/distractor_load_v1.json).

Result layout under results/distractor_load_v1/<model_tag>/:
  lora/<dose>/seed_<seed>/                    adapters and training logs
  states/<condition>/<domain>.npz             prompt-final states, canonical prompt (image -> question)
  states_order/<order>/<condition>/           prompt-order control (collect_states.py --order):
      image_first     <domain>_image.npz      image-token means (prompt-final states are the canonical states/)
      question_first  <domain>.npz, <domain>_image.npz
      sandwich        <domain>.npz            (its image tokens equal question_first's: same prefix)
  interventions/                              RQ4 edits
Every cache directory also holds <domain>_predictions.csv (greedy answers) and a JSON sidecar per cache.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from genloss.geometry import bin_index  # noqa: F401  (re-exported for the study scripts)
from genloss.representation_cache import load_states

ROOT = Path(__file__).resolve().parents[2]
CONTRACT_PATH = ROOT / "configs/finetuning/distractor_load_v1.json"
CONTRACT = json.loads(CONTRACT_PATH.read_text())
RESULTS = ROOT / "results/distractor_load_v1"
ANALYSIS = RESULTS / "analysis"
CONDITIONS = ["raw", "p000", "p025", "p050", "p100"]
DOMAINS = ["clean", "load", "fixed_total"]
T_BINS = [(1, 4), (5, 8), (9, 12), (13, 16), (17, 20)]
K_BINS = [(1, 8), (9, 16), (17, 24), (25, 32), (33, 40)]


def model_spec(key: str) -> dict:
    return next(m for m in CONTRACT["models"] if m["key"] == key)


def adapter_path(model_tag: str, dose: str) -> Path:
    return RESULTS / model_tag / "lora" / dose / f"seed_{CONTRACT['training_seed']}" / "selected_checkpoint/lora_adapter.pt"


def states_dir(model_tag: str, order: str | None = None) -> Path:
    """Canonical states/, or states_order/<order>/ for the prompt-order control."""
    return RESULTS / model_tag / ("states" if order is None else f"states_order/{order}")


def load_cell(tag, cond, domain, states="states", site=""):
    """States (float64, colour not yet partialled), labels and parsed answers for one model x condition x domain.

    states: folder under the model's results ("states" or "states_order/<order>"); site: "" = prompt-final token,
    "_image" = mean over image tokens. Answers come from the predictions written next to the cache.
    """
    base = RESULTS / tag / states / cond
    info = json.loads((base / f"{domain}{site}.json").read_text())
    H = {k: v.astype(np.float64) for k, v in load_states(base / f"{domain}{site}.npz").items() if k != "input"}
    meta = {json.loads(line)["id"]: json.loads(line)
            for line in open(ROOT / CONTRACT["data_root"] / domain / "metadata.jsonl")}
    ids = info["ids"]
    pred = {r["id"]: r for r in csv.DictReader(open(base / f"{domain}_predictions.csv"))}
    t = np.array([meta[i]["target_count"] for i in ids], float)
    k = np.array([meta[i]["distractor_count"] for i in ids], float)
    colour = np.array([meta[i]["target_color"] for i in ids])
    ans = np.array([float(pred[i]["predicted_answer"]) if pred[i]["predicted_answer"] not in ("", "None") else np.nan
                    for i in ids])
    return dict(H=H, t=t, k=k, colour=colour, ans=ans, keys=[k_ for k_ in info["keys"] if k_ != "input"])


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
