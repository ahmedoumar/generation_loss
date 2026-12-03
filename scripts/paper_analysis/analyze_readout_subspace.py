#!/usr/bin/env python3
"""Where does the frozen output head read the count? Readout-subspace decoding of target and distractor counts.

LoRA leaves the final norm and lm_head frozen, so the first answer token is a fixed linear readout of the cached
final-norm state. This script projects that state onto the span of the ten digit-token rows of lm_head (the exact
first-token digit logits) and onto its orthogonal complement, and asks how well each carries the target count and
how much the best target estimate from each leaks the distractor count. Controls: ten random non-digit vocabulary
rows. Behaviour: generated answers regressed on target and distractor counts.

Usage: python scripts/paper_analysis/analyze_readout_subspace.py [output.csv]
"""
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).parent))
from analyze_count_probes import OUT_DIR, ROOT, SIM, TAGS, cv_predict, labels, load, r2  # noqa: E402

DIGIT_IDS = list(range(15, 25))  # "0".."9" in the Qwen3 tokenizer; checked against the tokenizer
N_RANDOM = 5
RNG = np.random.default_rng(1729)
CONDITIONS = (
    ["raw"]
    + [f"canonical/{d}/{m}" for d in ("d0", "d1", "d2") for m in (
        "full_r16", "attention_r16", "mlp_r16", "attention_parameter_matched",
        "full_r16_attention_off", "full_r16_mlp_off")]
    + [f"extension/{s}" for s in ("balanced_mixed", "curriculum_easy_to_hard", "curriculum_hard_to_easy")]
)
KNOCKOUT_VARIANT = {"full_r16_attention_off": "full_lora_no_attention", "full_r16_mlp_off": "full_lora_no_mlp"}


def unembedding(model):
    snap = glob.glob(str(ROOT / f".hf_cache/hub/models--Qwen--{TAGS[model]}/snapshots/*"))[0]
    index = Path(snap) / "model.safetensors.index.json"
    if index.exists():
        wmap = json.load(open(index))["weight_map"]
        key = "lm_head.weight" if "lm_head.weight" in wmap else "model.language_model.embed_tokens.weight"
        path = Path(snap) / wmap[key]
    else:
        path = Path(snap) / "model.safetensors"
        with safe_open(str(path), framework="pt") as f:
            key = "lm_head.weight" if "lm_head.weight" in f.keys() else next(k for k in f.keys() if k.endswith("embed_tokens.weight"))
    with safe_open(str(path), framework="pt") as f:
        return f.get_tensor(key)  # [vocab, width], bf16


def answers(model, condition):
    """Generated test answers keyed by (domain, id)."""
    base = ROOT / "results/canonical_lora_v1" / TAGS[model]
    variant = None
    if condition == "raw":
        p = base / "raw/seed_42/predictions.csv"
    elif condition.startswith("extension/"):
        p = ROOT / "results/canonical_lora_extension_v1/training" / TAGS[model] / condition.split("/")[1] / "seed_42/predictions.csv"
    else:
        _, src, method = condition.split("/")
        if method in KNOCKOUT_VARIANT:
            p, variant = base / src / "full_r16_knockouts/seed_42/predictions.csv", KNOCKOUT_VARIANT[method]
        else:
            p = base / src / method / "seed_42/predictions.csv"
    out = {}
    for r in csv.DictReader(open(p)):
        if r.get("split", "test") != "test" or (variant and r["variant"] != variant):
            continue
        dom = r.get("domain") or {"0": "d0", "1": "d1", "2": "d2"}[r["test_distractor_groups"]]
        out[(dom, r["id"])] = float(r["predicted_answer"])
    return out


def leakage(pred, tgt, dis):
    """Coefficients of an estimate regressed on true target and distractor counts."""
    if dis.std() == 0:
        return np.nan, np.nan
    b = np.linalg.lstsq(np.c_[np.ones_like(tgt), tgt, dis], pred, rcond=None)[0]
    return b[1], b[2]


def decode(X, tgt, dis, prefix):
    P = cv_predict(X, np.c_[tgt, dis] if dis.std() > 0 else tgt, tgt.astype(int))
    rec = {f"{prefix}_r2_target": r2(tgt, P[:, 0])}
    if dis.std() > 0:
        rec[f"{prefix}_r2_distractor"] = r2(dis, P[:, 1])
    rec[f"{prefix}_leak_target"], rec[f"{prefix}_leak_distractor"] = leakage(P[:, 0], tgt, dis)
    return rec


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT_DIR / "readout_subspace.csv"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for model in ("2B", "8B"):
        W = unembedding(model)
        W_gpu = W.to(dev)
        Wd = W[DIGIT_IDS].double().numpy()  # [10, width]
        Q = np.linalg.qr(Wd.T)[0]  # orthonormal basis of the digit readout subspace
        non_digit = np.setdiff1d(np.arange(W.shape[0]), DIGIT_IDS)
        random_rows = [W[RNG.choice(non_digit, 10, replace=False)].double().numpy() for _ in range(N_RANDOM)]
        for cond in CONDITIONS:
            A = answers(model, cond)
            for dom in ("d0", "d1", "d2"):
                base = SIM / TAGS[model] / cond / dom
                info = json.load(open(str(base) + ".json"))
                ids, H = load(model, cond, dom, ["final_norm"])
                h = H["final_norm"]
                L = labels(dom)
                tgt = np.array([L[i]["target"] for i in ids], float)
                dis = np.array([L[i]["distractor"] for i in ids], float)
                ans = np.array([A[(dom, i)] for i in ids])
                # Validation: cached final-norm state through the full frozen head reproduces the first answer token.
                with torch.no_grad():
                    top = (torch.tensor(h, device=dev, dtype=torch.bfloat16) @ W_gpu.T).float().argmax(1).cpu().numpy()
                rec = dict(model=model, condition=cond, test_domain=dom, n=len(ids),
                           first_token_match=float(np.mean(top == np.array(info["first_answer_token_ids"]))),
                           answer_accuracy=float(np.mean(ans == tgt)))
                rec["answer_leak_target"], rec["answer_leak_distractor"] = leakage(ans, tgt, dis)
                rec.update(decode(h, tgt, dis, "full"))
                rec.update(decode(h @ Wd.T, tgt, dis, "readout"))
                rec.update(decode(h - (h @ Q) @ Q.T, tgt, dis, "complement"))
                ctrl = [decode(h @ Wr.T, tgt, dis, "random") for Wr in random_rows]
                for k in ctrl[0]:
                    rec[k] = float(np.nanmean([c[k] for c in ctrl]))
                rows.append(rec)
                print(model, cond, dom, f"match {rec['first_token_match']:.3f}", flush=True)
        del W_gpu
        torch.cuda.empty_cache()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
