# Scripts

Run every entry point from the repository root with `PYTHONPATH=src:.`.

## Active pipeline

- `finetuning/run_canonical_lora_matrix.py`: canonical LoRA/output-head matrix
  runner (non-mutating preflight by default; `--execute` to run).
- `finetuning/run_canonical_lora_extension.py`,
  `finetuning/run_canonical_lora_interventions.py`: locked extension schedule
  training and family-scale/decoder-third interventions.
- `finetuning/run_representation_similarity.py`: final-prompt-token cache
  collection for the CKA/SVCCA analysis.
- `finetuning/train_lora_counting.py`, `train_lora_schedule.py`,
  `train_output_layer_counting.py`, `evaluate_raw_baseline.py`,
  `evaluate_full_lora_family_interventions.py`,
  `evaluate_lora_scaling_layers.py`: per-cell workers launched by the runners.
- `paper_analysis/`: extension analysis and synthesis, representation
  similarity analysis, and the manuscript figure producer
  (`plot_canonical_lora_paper_figures.py`).
- `visualization/plot_canonical_lora_matrix.py`: canonical-matrix tables and
  figures.
- `generate_response_and_activation/get_activation_counting.py` and
  `counting_vlm_backend.py`: shared Qwen3-VL prompt rendering, padding, and
  model-tag helpers used by every worker.
- `generate_three_color_reference_data.py`: generates the `d2` source dataset;
  `derive_distractor_count_datasets.py` derives the matched `d0` and `d1`
  datasets from it by removing non-target colors (target pixels, IDs, labels,
  and split strata are preserved).

See `finetuning/README.md` for the execution contract.

## Historical scripts

The remaining scripts in `finetuning/` and `visualization/` belong to the
pre-canonical LoRA workflow and default to `results/counting_bias/...` paths
that are now archived. They are kept for reference and are not part of the
manuscript pipeline. The probing-study scripts were moved to
`archive/2026-10-14_probing_study/scripts/`.
