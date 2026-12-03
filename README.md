# The geometry of counting under distractors

How fine-tuning data reshapes VLM counting representations. Each image is a 10 × 10 grid of fixed-size coloured
squares; the model answers "How many {colour} squares are in this image?" with a bare integer. Distractor load is
the only manipulated stimulus variable; the fraction of distractor images in the LoRA training data is the only
manipulated training variable.

- **Models:** Qwen3-VL-2B-Instruct, InternVL3.5-1B-HF (pinned revisions in the contract).
- **Contract (locked before training):** [configs/finetuning/distractor_load_v1.json](configs/finetuning/distractor_load_v1.json)
- **Results, figures and write-up:** [results/distractor_load_v1/README.md](results/distractor_load_v1/README.md)
- **Manuscript draft (ACL):** [paper/](paper/)

## Data (`data/distractor_load_v1/`, split `data/splits/distractor_load_v1_seed42.json`)

| Set | Content | Split |
|---|---|---|
| `clean` | targets only, t = 1–20 | 1,080 / 500 / 500 |
| `load` | same target squares + k = 1–40 one-colour distractors, k independent of t | 1,080 / 500 / 500 |
| `fixed_total` | same target squares, t + k = 25 or 35 | test only |
| `mix_p000` … `mix_p100` | training mixtures with 0 / 25 / 50 / 100% Load images (nested, target-balanced) | 1,080 / 500 |

## Layout

| Path | Role |
|---|---|
| `src/genloss/` | library, unit-tested: `models` (loading, prompt orders), `finetuning` (batches, decoding, scoring), `lora`, `parsing`, `prompts`, `representation_cache` (state capture and caches), `geometry` (all estimators), `distractor_load` (study constants, paths, cache loading), provenance helpers (`artifacts`, `manifest`, `run_artifacts`, `splits`) |
| `scripts/generate_distractor_load_data.py` | builds all sets, the split, audits and manifest |
| `scripts/finetuning/train_lora_counting.py` | LoRA trainer (path kept: the adapters' run manifests record it) |
| `scripts/distractor_load/` | study pipeline: `run_dose_training`, `collect_states`, `intervene`, `analyze_dose_geometry`, `analyze_lattice`, `analyze_prompt_order`, `plot_figures`, `plot_dataset_examples`; `reproduce.sh` runs them in order |
| `tests/` | unit tests, including planted-ground-truth tests of the geometry estimators |
| `results/distractor_load_v1/` | adapters, state caches, analysis tables, figures, write-up (caches and `.npz` are not versioned) |
| `paper/`, `reports/`, `research_notes/` | manuscript, literature reviews and notes |
| `archive/` | earlier studies and superseded code, each folder with a `MANIFEST.md`; nothing there is cited |

State caches are BF16 tensors stored as byte planes in compressed `.npz` (lossless, ~0.62 of raw BF16; see
`genloss/representation_cache.py`). Load them with `genloss.representation_cache.load_states`.

## Environment and reproduction

```bash
export PYTHONPATH=$PWD/.venv/lib/python3.11/site-packages:$PWD/src:$PWD HF_HOME=$PWD/.hf_cache HF_HUB_OFFLINE=1
python3.11 -m pytest -q tests                  # ~15 s, CPU only
scripts/distractor_load/reproduce.sh           # full pipeline; finished stages are skipped
```

Use `python3.11` directly: the `.venv/bin/python` symlink is broken on this machine.
