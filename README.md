# LoRA adaptation and transfer in controlled visual counting

This repository studies how decoder adaptation changes visual counting in
Qwen3-VL-2B-Instruct and Qwen3-VL-8B-Instruct, and how well that adaptation
transfers across distractor loads. Each example is a synthetic 10-by-10 grid of
fixed-size colored squares; the model is asked for the number of squares of one
color and must answer with a bare integer (range 1--20).

Three domains differ only in the number of non-target color groups:

| Domain | Non-target groups | Data |
|---|---:|---|
| `d0` | 0 | `data/color_count_0distractor_1800` |
| `d1` | 1 | `data/color_count_1distractor_1800` |
| `d2` | 2 | `data/three_color_reference_1800` |

Every cell uses the same immutable 1,080/360/360 split
(`data/splits/matched_counting_seed42.json`), training seed 42, pinned model
revisions, greedy decoding, and source-validation-only checkpoint selection.

The manuscript is [paper/main.tex](paper/main.tex); its figure and table map is
in [paper/README.md](paper/README.md).

## Studies in the active tree

1. **Canonical LoRA matrix** — contract
   `configs/finetuning/canonical_lora_counting_v1.json`, results
   `results/canonical_lora_v1/`. For each model and source domain: raw
   baseline, output-head fine-tuning (readout-only comparator, not
   parameter- or compute-matched), Full LoRA (rank 16 on all decoder attention
   and MLP projections), attention-only and MLP-only LoRA at rank 16, and a
   parameter-matched attention LoRA. Each selected Full-LoRA checkpoint is also
   evaluated with attention or MLP LoRA residuals disabled, without retraining.
2. **Locked exploratory extension** — contract
   `configs/finetuning/canonical_lora_extension_v1.json`, results
   `results/canonical_lora_extension_v1/`. Locked after inspection of the
   canonical results: component-only contrasts, the `d0` error signature,
   fixed-budget mixed and curriculum schedules, and family-scale and
   decoder-third interventions on the `d2`-trained Full-LoRA checkpoints.
3. **Representation similarity** (post hoc, descriptive; manuscript
   Section 6.2) — protocol `configs/analysis/canonical_representation_similarity_v1.json`,
   results `results/canonical_representation_similarity_v1/`, guide
   [docs/analysis/canonical_representation_similarity.md](docs/analysis/canonical_representation_similarity.md).
   Layer-wise linear CKA and rank-capped SVCCA between each adapted condition
   and its raw model on the prompt-final token, for 22 conditions × 3 test
   domains × 2 model sizes.

## Main results

Generated-answer accuracy (%) on 360 held-out examples per target domain:

| Model | Train → test | Raw | Output head | Full LoRA |
|---|---|---:|---:|---:|
| 2B | `d0 → d0` | 29.4 | 47.8 | 91.4 |
| 2B | `d0 → d2` | 18.3 | 20.6 | 2.2 |
| 2B | `d2 → d0` | 29.4 | 30.0 | 53.6 |
| 2B | `d2 → d2` | 18.3 | 22.5 | 63.1 |
| 8B | `d0 → d0` | 40.3 | 61.1 | 95.8 |
| 8B | `d0 → d2` | 25.8 | 20.3 | 8.9 |
| 8B | `d2 → d0` | 40.3 | 36.4 | 73.3 |
| 8B | `d2 → d2` | 25.8 | 32.8 | 84.7 |

- **Asymmetric transfer.** `d2` training improves every target domain;
  `d0` training reaches the highest in-domain accuracy but falls below the raw
  model on harder domains.
- **Structured `d0` failure.** After `d0` training the model overcounts
  70.8--97.8% of off-domain examples, and signed error grows with the number
  of distractor objects — compatible with a distractor-inclusive counting
  shortcut, but descriptive rather than causal.
- **No single dominant LoRA family.** Both families are necessary inside
  every in-domain Full-LoRA checkpoint. Separately trained attention-only and
  MLP-only adapters differ significantly in only 7 of 36 contrasts (all 2B),
  with signs that reverse across domains.
- **Mixing trades specialization for robustness.** At a fixed budget,
  balanced mixing gives the highest mean accuracy (2B 66.4%, 8B 82.6%) by
  improving `d0` at a cost on `d2`; neither curriculum order helps.
- **Depth.** Early-MLP and middle-attention LoRA blocks carry the largest
  effects in the `d2`-trained checkpoints; late-MLP blocks have little effect.
- **Representation change appears on distractor images, from mid-depth.**
  Final-norm CKA between Full LoRA and the raw model stays at .89--.96 on `d0`
  test images for every training domain, but drops to .59--.72 (2B) and
  .74--.91 (8B) on `d1`/`d2`. Early blocks are nearly unchanged; divergence
  begins around blocks 11--14. In 8B, `d0` training barely changes the
  representation (.90--.91 on distractor images), whereas `d1`/`d2` training
  produces a sharp mid-depth dip (CKA .34 at block 13 for `d2 → d2`).
  Descriptive, single-seed.

## Scope and inference limits

- All optimization uses one seed. Exact McNemar tests with Holm correction
  quantify held-out example-level uncertainty conditional on the selected
  checkpoints, not training-run variance.
- The extension was specified after inspection of canonical results and is
  exploratory.
- Knockouts, scaling, and block interventions are within-checkpoint
  necessity/conditional-recovery tests, not component sufficiency or unique
  circuit localization.
- Representation similarity is descriptive; lower similarity does not
  establish lost task information or forgetting.
- Synthetic grids only; requested-color pixel area is proportional to count,
  and distractor load co-varies with total object count and image complexity.

## Reproduction

Run from the repository root with the pinned CPython 3.11 environment:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
export HF_HOME="$PWD/.hf_cache" PYTHONPATH=src:.

.venv/bin/hf download Qwen/Qwen3-VL-2B-Instruct \
  --revision 89644892e4d85e24eaac8bacfd4f463576704203
.venv/bin/hf download Qwen/Qwen3-VL-8B-Instruct \
  --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
```

Canonical matrix (the default invocation is a non-mutating preflight):

```bash
.venv/bin/python scripts/finetuning/run_canonical_lora_matrix.py --show_commands
.venv/bin/python scripts/finetuning/run_canonical_lora_matrix.py --execute
.venv/bin/python scripts/visualization/plot_canonical_lora_matrix.py
```

Locked extension and manuscript figures:

```bash
.venv/bin/python scripts/paper_analysis/analyze_canonical_lora_extension.py
.venv/bin/python scripts/finetuning/run_canonical_lora_extension.py
.venv/bin/python scripts/finetuning/run_canonical_lora_interventions.py
.venv/bin/python scripts/paper_analysis/synthesize_canonical_lora_extension.py
.venv/bin/python scripts/paper_analysis/plot_canonical_lora_paper_figures.py
```

Representation similarity:

```bash
.venv/bin/python scripts/finetuning/run_representation_similarity.py --preflight
.venv/bin/python scripts/finetuning/run_representation_similarity.py
.venv/bin/python scripts/paper_analysis/analyze_representation_similarity.py
```

Execution, resume behavior, artifact contracts, and the training recipes are
documented in [scripts/finetuning/README.md](scripts/finetuning/README.md).
Tests: `.venv/bin/python -m pytest tests -q`.

## Repository map

- `configs/finetuning/`: locked canonical and extension contracts.
- `configs/analysis/`: representation-similarity protocol.
- `data/`: the three matched domains and the shared split.
- `src/genloss/`: prompts, parsing, LoRA, artifact/manifest, statistics, and
  representation utilities.
- `scripts/finetuning/`: training, evaluation, and execution runners.
- `scripts/paper_analysis/`: extension analyses, synthesis, representation
  analysis, and manuscript figures.
- `scripts/visualization/`: canonical-matrix tables and figures.
- `results/canonical_lora_v1/`, `results/canonical_lora_extension_v1/`,
  `results/canonical_representation_similarity_v1/`: the active evidence.
- `paper/`: manuscript, figures, and figure/table map.
- `archive/`: recoverable material excluded from active claims.

## Archived probing study

The earlier study of generation versus label-assisted recoverability
(supervised logistic/MLP probes, reference-conditioned prompts, complete-answer
scoring, native and affine lenses, subspace geometry, and visual controls) was
moved out of the active tree on 2026-10-14. Its code, configs, tests, protocol
amendments, and superseded documentation are in
`archive/2026-10-14_probing_study/` (with `MOVE_LOG.tsv` listing every moved
path); its result tree is under
`archive/pre_robustification_2026-08-25/results/counting_bias/` and
`archive/2026-08-30_noncanonical_results/results/counting_bias/`.
