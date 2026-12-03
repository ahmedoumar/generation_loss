"""Constants, paths and cache loading for the v2 distractor-load study (contract: configs/finetuning/distractor_load_v2.json).

Result layout under results/distractor_load_v2/<model_tag>/:
  lora/<condition>/seed_<s>/                 adapters and training logs
  states/raw/<domain>.npz                    raw model (seed-independent)
  states/seed_<s>/<condition>/<domain>.npz   adapters; prompt-final token, canonical prompt (image -> question)
  interventions/seed_<s>/                    RQ4 edits
  swaps/seed_<s>/, svd_truncation/seed_<s>/  mechanism follow-ups
  head_localisation/                         Stage A/B (seed 42) and C (seeds 42, 43)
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
CONTRACT_PATH = ROOT / "configs/finetuning/distractor_load_v2.json"
CONTRACT = json.loads(CONTRACT_PATH.read_text())
DATA = ROOT / CONTRACT["data"]["data_root"]
SPLIT_PATH = ROOT / CONTRACT["data"]["split"]["path"]
CONFIRM_DATA = ROOT / CONTRACT["data"]["confirmation_set"]["data_root"]
CONFIRM_SPLIT = ROOT / CONTRACT["data"]["confirmation_set"]["split"]
RESULTS = ROOT / "results/distractor_load_v2"
ANALYSIS = RESULTS / "analysis"
SEEDS = list(CONTRACT["training_seeds"])
DOSES = list(CONTRACT["training_doses"])            # p000, d1_p005 ... d2_p100
CONDITIONS = ["raw", *DOSES]
DOMAINS = list(CONTRACT["test_domains"])            # d0, d1, d2, fixed_total
MODELS = [m["key"] for m in CONTRACT["models"]]
T_BINS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
K_BINS = [(2, 7), (8, 13), (14, 19), (20, 25), (26, 30)]
LOCAL = [(0, 3), (4, 6), (7, 9)]
ANSWER_MIN = CONTRACT["response_contract"]["answer_min"]
ANSWER_MAX = CONTRACT["response_contract"]["answer_max"]


def model_spec(key: str) -> dict:
    return next(m for m in CONTRACT["models"] if m["key"] == key)


def dose_of(cond: str) -> float:
    """Training fraction of distractor images (raw -> nan)."""
    return float("nan") if cond == "raw" else int(cond[-3:]) / 100


def source_of(cond: str) -> str:
    """'raw', 'none' (p000), 'd1' or 'd2'."""
    return cond if cond == "raw" else "none" if cond == "p000" else cond.split("_")[0]


def lora_dir(model_tag: str, cond: str, seed: int) -> Path:
    return RESULTS / model_tag / "lora" / cond / f"seed_{seed}"


def adapter_path(model_tag: str, cond: str, seed: int) -> Path:
    return lora_dir(model_tag, cond, seed) / "selected_checkpoint/lora_adapter.pt"


def states_dir(model_tag: str, cond: str, seed: int | None) -> Path:
    """The raw model's caches are seed-independent; adapters' live under seed_<s>."""
    if cond == "raw":
        return RESULTS / model_tag / "states" / "raw"
    return RESULTS / model_tag / "states" / f"seed_{seed}" / cond


def thirds(n_layers: int) -> dict[str, list[int]]:
    """0-based early / middle / late windows (28 -> 0-8 / 9-17 / 18-27; 36 -> 0-11 / 12-23 / 24-35) and all."""
    a, b = round(n_layers / 3), round(2 * n_layers / 3)
    if n_layers == 28:  # the v1 windows (blocks 1-9 / 10-18 / 19-28)
        a, b = 9, 18
    return {"early": list(range(0, a)), "middle": list(range(a, b)), "late": list(range(b, n_layers)),
            "all": list(range(n_layers))}


def edit_layers(n_layers: int, depths) -> list[int]:
    """0-based block index for each relative depth (block = round(depth x n_layers))."""
    return [int(round(d * n_layers)) - 1 for d in depths]


def load_meta(domain: str, root: Path = DATA) -> dict[str, dict]:
    return {json.loads(line)["id"]: json.loads(line) for line in open(root / domain / "metadata.jsonl")}


def labels(meta: dict, ids) -> dict[str, np.ndarray]:
    return dict(t=np.array([meta[i]["target_count"] for i in ids], float),
                k=np.array([meta[i]["distractor_count"] for i in ids], float),
                k1=np.array([meta[i]["distractor_count_1"] for i in ids], float),
                k2=np.array([meta[i]["distractor_count_2"] for i in ids], float),
                colour=np.array([meta[i]["target_color"] for i in ids]))


def read_predictions(path: Path) -> dict[str, float]:
    out = {}
    for r in csv.DictReader(open(path)):
        v = r["predicted_answer"]
        out[r["id"]] = float(v) if v not in ("", "None", "nan") else np.nan
    return out


def load_cell(tag: str, cond: str, domain: str, seed: int | None, states: bool = True) -> dict:
    """States (float64, colour not yet partialled), labels and parsed answers for one model x condition x seed x domain."""
    base = states_dir(tag, cond, seed)
    info = json.loads((base / f"{domain}.json").read_text())
    ids = info["ids"]
    meta = load_meta(domain)
    pred = read_predictions(base / f"{domain}_predictions.csv")
    out = dict(ids=ids, ans=np.array([pred[i] for i in ids]), keys=[k for k in info["keys"] if k != "input"],
               **labels(meta, ids))
    if states:
        out["H"] = {k: v.astype(np.float64) for k, v in load_states(base / f"{domain}.npz").items() if k != "input"}
    return out


def load_answers(tag: str, cond: str, domain: str, seed: int | None) -> dict:
    """Answers and labels only (no states)."""
    return load_cell(tag, cond, domain, seed, states=False)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
