# Completed CKA/SVCCA comparison

Both Qwen3-VL model sizes completed: 22 conditions × 3 test domains × 2 sizes.
Each adapted condition is paired with its corresponding actual raw model on the same
360 held-out example IDs per domain. Only the final prompt token is measured.

**132 BF16 Safetensors caches, 9.608 GiB total; 126 adapted/raw comparisons; 4,284 adapted layer/readout measurements.**

## Figures (PDF only)

- 2B: [CKA](analysis/figures/2B_linear_cka_canonical.pdf), [SVCCA](analysis/figures/2B_svcca_mean_canonical.pdf), [extension CKA](analysis/figures/2B_linear_cka_extension.pdf), [extension SVCCA](analysis/figures/2B_svcca_mean_extension.pdf).
- 8B: [CKA](analysis/figures/8B_linear_cka_canonical.pdf), [SVCCA](analysis/figures/8B_svcca_mean_canonical.pdf), [extension CKA](analysis/figures/8B_linear_cka_extension.pdf), [extension SVCCA](analysis/figures/8B_svcca_mean_extension.pdf).

## Full LoRA: final normalized representation on its source domain

This table is one subset of the complete comparison grid. SVCCA uses a 99% variance
target with a rank cap of 64; actual retained variance is included below.

| Model | Train/test domain | CKA | SVCCA (cap 64) | Raw variance retained | Adapted variance retained |
|---|---|---:|---:|---:|---:|
| 2B | d0 | 0.9021 | 0.7825 | 97.99% | 99.03% |
| 2B | d1 | 0.7176 | 0.7129 | 97.81% | 99.01% |
| 2B | d2 | 0.6179 | 0.6936 | 98.21% | 99.03% |
| 8B | d0 | 0.9623 | 0.8677 | 98.50% | 99.04% |
| 8B | d1 | 0.7518 | 0.7157 | 97.36% | 99.02% |
| 8B | d2 | 0.7961 | 0.7228 | 97.65% | 99.04% |

## Data and verification

- [All primary measurements](analysis/layerwise.csv) and [final readout subset](analysis/final_norm_summary.csv).
- Rank sensitivity: [2B](analysis/2B/svcca_rank_sensitivity.csv), [8B](analysis/8B/svcca_rank_sensitivity.csv).
- [Analysis manifest](analysis/manifest.json), [verification](verification.json), and [test evidence](validation_tests.xml).
- [Protocol, cache reader, and reproduction commands](../../docs/analysis/canonical_representation_similarity.md).

All 12 tests passed. Both models passed exact raw/zero-adapter equivalence and hook
checks. All 198 nonconstant raw self-controls equal one within numerical tolerance.
The 132 constant input measurements are correctly undefined. Eight PDFs passed
page/text checks, with no PNG files or embedded raster images.

These are descriptive, single-seed representation comparisons. Neither similarity
nor its change establishes a causal reasoning mechanism or catastrophic forgetting.
The rank cap and actual retained variance must accompany SVCCA results; shuffle
reference intervals are not uncertainty estimates across training runs.
