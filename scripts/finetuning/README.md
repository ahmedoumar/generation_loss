# Canonical LoRA counting experiments

The active experiment contract is
`configs/finetuning/canonical_lora_counting_v1.json`. It fixes model
revisions, data identities, the shared split, seed 42, training recipes,
decoding, checkpoint selection, and output locations. The runner validates
those identities before loading a model.

The canonical matrix contains 30 trained cells:

- two pinned Qwen3-VL model sizes;
- three source domains (`d0`, `d1`, and `d2`);
- output-head readout, full LoRA at rank 16, attention LoRA at rank 16,
  MLP LoRA at rank 16, and closest parameter-matched attention LoRA.

Raw generation is evaluated once per model across all three test domains.
Each selected full-LoRA checkpoint is also evaluated with the attention or MLP
LoRA residual family disabled, without retraining. Probes are not part of
this canonical rerun; the probe code and historical probe artifacts are
archived under `archive/2026-10-14_probing_study/`.

## Comparison contract

The attention-vs-MLP comparison is reported in two ways:

- same rank: attention `r=16` versus MLP `r=16`;
- closest integer trainable-parameter match: attention `r=27` for 2B and
  `r=30` for 8B versus MLP `r=16` (1.5625% mismatch in each model).

Full LoRA at `r=16` is a broader adaptation reference. The output head is a
readout-only generation comparator and is not claimed to be parameter- or
compute-matched to LoRA. There is no new hyperparameter search: LoRA uses the
fixed recipe in the protocol, and the output head uses the predeclared
learning rate `1e-3`.

All cells use the same immutable 1,080/360/360 split. The split identity is
independent of the training seed and is checked by SHA-256. LoRA checkpoints
are selected only by source-validation generated accuracy, with the earliest
epoch winning ties. Target-domain test results never select a checkpoint.
Output-head training uses the fixed final epoch and predeclared learning rate.

This is a one-seed fixed-protocol study. It does not estimate variation across
training runs or each method's best achievable performance.

## Preflight and execution

Run from the repository root:

The runner defaults to `.hf_cache`, verifies the exact pinned snapshots and
all declared weight shards, and forces child processes into Hugging Face and
Transformers offline mode. Download both revisions first using the commands in
the root `README.md`, with `HF_HOME="$PWD/.hf_cache"`. A different complete
cache can be supplied with `--hf_home`.

```bash
.venv/bin/python scripts/finetuning/run_canonical_lora_matrix.py \
  --show_commands

.venv/bin/python scripts/finetuning/run_canonical_lora_matrix.py \
  --execute
```

The default invocation is non-mutating. `--execute` runs the selected cells
sequentially and records progress in
`results/canonical_lora_v1/execution_state.json`. After interruption, use
`--execute --resume`: only artifacts that pass the full schema/domain checks
are skipped. Invalid existing outputs fail closed. `--overwrite` is explicit
and cannot be combined with `--resume`.

Filters (`--model`, `--source_domain`, `--method`, and `--max_runs`) are
for staged execution and smoke checks. `--skip_raw` and `--skip_knockouts`
must be explicit.

## Canonical artifacts

Every trained cell writes:

- `manifest.json`: hashed inputs, arguments, code inputs, and outputs;
- `metrics.jsonl`: every optimizer-step loss plus validation/run events;
- `predictions.csv`: source validation and matched `d0/d1/d2` test rows;
- `summary.json`: provenance, parameter audits, selection rule, and metrics;
- `selected_checkpoint/`: the selected adapter or output head.

The validators require unique `domain/split/id` prediction keys, exactly 360
test examples in every domain, exactly 360 source-validation examples for
trained cells, the pinned revisions, and a nonempty selected checkpoint.

After the complete matrix finishes, build comparison tables and figures:

```bash
.venv/bin/python scripts/visualization/plot_canonical_lora_matrix.py
```

The plotter fails on an incomplete matrix by default. It saves raw per-step
loss tables, separate LoRA and output-head loss figures (their objectives are
not directly comparable), transfer-accuracy plots, knockout plots, and a
manifest under `results/canonical_lora_v1/analysis/`.

## Locked exploratory extension

The separate post-hoc contract is
\`configs/finetuning/canonical_lora_extension_v1.json\`. It was locked after
inspection of the canonical results and before extension execution. It
explicitly excludes multi-seed training, so all new optimization comparisons
remain single-seed and exploratory.

The extension contains:

- post-hoc component-only and \(d_0\) error-signature analyses of existing
  canonical predictions;
- balanced, easy-to-hard, and hard-to-easy Full-LoRA schedules with a common
  selected-example multiset and fixed presentation/update budget;
- attention/MLP family scaling and decoder-third knockout/restoration
  interventions on the selected \(d_2\)-trained Full-LoRA checkpoints.

Run the deterministic analyses and the two execution matrices from the
repository root:

\`\`\`bash
.venv/bin/python scripts/paper_analysis/analyze_canonical_lora_extension.py
.venv/bin/python scripts/finetuning/run_canonical_lora_extension.py
.venv/bin/python scripts/finetuning/run_canonical_lora_interventions.py
.venv/bin/python scripts/paper_analysis/synthesize_canonical_lora_extension.py
.venv/bin/python scripts/paper_analysis/plot_canonical_lora_paper_figures.py
\`\`\`

The runners fail closed if outputs already exist. Their completed state files
are under \`results/canonical_lora_extension_v1/{training,interventions}/\`.
Run-local manifests bind protocols, source code, inputs, and outputs by
SHA-256. The two analysis manifests under
\`results/canonical_lora_extension_v1/analysis/\` bind the derived CSV/PDF
artifacts. Intermediate family-scale curves are descriptive; exact paired
McNemar tests with within-analysis Holm correction are stored for the
predeclared component, schedule, and layer-block contrasts.

## Preserved historical workflow

The material below documents the previous 0-distractor workflow and its
legacy result paths. It is retained for reproducibility, but it is not the
canonical rerun contract described above. Its `results/counting_bias/` outputs
and the probe arms it compares against are now archived (see
`archive/2026-10-14_probing_study/MOVE_LOG.tsv`), so these commands no longer
run against the active tree.

Two supervised interventions on the 0-distractor counting dataset
(`data/color_count_0distractor_1800`), evaluated against the raw model and the
existing probes on the canonical held-out split
(`data/splits/matched_counting_seed42.json`: 1,080 train / 360 validation /
360 test, disjoint by construction).

## Arms

| Arm | What is trained | What is scored |
|---|---|---|
| `raw` | nothing | free greedy generation |
| `probe_logistic`, `probe_mlp` | a readout on a frozen prompt-final hidden state | label-supervised readout, **not** generation |
| `output_layer` | the output layer only | free greedy generation |
| `lora` | LoRA adapters in the frozen decoder | free greedy generation |

The probe arms are a different estimand from the other three. They consume task
labels and validation feedback to fit a readout that the model itself never
uses; the fine-tuned arms change the model and are then decoded normally. Every
plot and table in this directory keeps that distinction explicit.

## Supervision

All fine-tuning uses the canonical protocol from the probing-study trace
collector (archived at
`archive/2026-10-14_probing_study/scripts/probing/collect_traces.py`)
unchanged: the same bare-integer system instruction, the same rendered user
message, and the same greedy decoding call. The target is the assistant's
bare-integer answer plus one `<|im_end|>`, teacher forced. Counts run to 20 and
the Qwen tokenizer emits one token per digit, so supervision spans the
prompt-final position plus every non-final answer token; single-token
classification would conflate `2` with `20`.

Responses are parsed with the versioned canonical parser
(`genloss.parsing.parse_count_result`, range 1-20), so accuracy here is directly
comparable with the repository's registered generated accuracy.

## Output-layer fine-tuning

Follows Alghisi et al., *[De|Re]constructing VLMs' Reasoning in Counting*
(arXiv:2510.19555), which attributes counting failure to an incorrect mapping of
the last-layer representation into the output space:

- every parameter frozen except the output layer;
- the output layer detached from the tied embedding layer (2B is tied, 8B is
  already untied — the run manifest records which);
- final-layer hidden representations precomputed, since the rest is fixed;
- AdamW, 50 epochs, batch size 32, learning rate selected from {1e-3, 1e-2} —
  the paper's synthetic-data search range — on validation accuracy.

The head is optimized and evaluated in float32, so evaluation reproduces training
numerics exactly.

## LoRA fine-tuning

`src/genloss/lora.py` implements the standard formulation (Hu et al., 2021)
directly, so the pinned `requirements.lock` environment gains no dependency.
Rank 16, alpha 32, dropout 0.05, injected into `q/k/v/o_proj` and
`gate/up/down_proj` of the language decoder; the vision tower, the embeddings,
and the output layer stay frozen. `B` is zero-initialised, so a freshly injected
adapter is an exact identity with respect to the base model. Epoch selection is
greedy validation accuracy only.

## Running

```bash
scripts/finetuning/run_counting_finetuning.sh          # both arms, both models

PYTHONPATH=src:. python scripts/finetuning/build_method_comparison.py
PYTHONPATH=src:. python scripts/visualization/plot_method_comparison.py
```

`evaluate_raw_baseline.py` is an optional cross-check: it re-decodes the
pretrained model under the fine-tuning evaluation settings and reports agreement
with the canonical trace. bfloat16 kernels are batch-shape sensitive, so a
re-decode at a different batch size flips a handful of borderline greedy
decisions; the comparison table uses the repository's registered raw predictions
and reports the re-decode separately when it is present.

## Outputs

- `results/counting_bias/finetuning/{lora,output_layer}/<model-tag>/` — per-arm
  summaries, training logs, held-out predictions, and the trained artifact.
- `results/counting_bias/finetuning/method_comparison/` — the paired comparison
  tables (accuracy, MAE, per-count accuracy, bootstrap deltas against raw with
  exact McNemar tests and Benjamini--Hochberg adjustment over the eight-test
  family) and the comparison figure.

These outputs are additions to the canonical evidence root, not part of the
frozen `studies/counting_bias/evidence_index.json` claim set (now archived
under `archive/2026-10-14_probing_study/studies/`).

## Final-prompt representation similarity

The paired CKA/SVCCA collector compares the selected 2B and 8B LoRA conditions
with actual raw-model forwards. It saves only native BF16 final-prompt-token
representations and generates PDF figures. See the
[measurement and reproduction guide](../../docs/analysis/canonical_representation_similarity.md)
for the fixed protocol, cache format, commands, and interpretation limits.
