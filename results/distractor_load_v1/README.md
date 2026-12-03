# The geometry of counting under distractors: how fine-tuning data reshapes VLM representations

Study contract (locked before training): [configs/finetuning/distractor_load_v1.json](../../configs/finetuning/distractor_load_v1.json).
Every number below is on the new matched datasets in `data/distractor_load_v1/` (1,080 / 500 / 500); nothing is
carried over from the earlier d0/d1/d2 study. Single training seed (42); greedy decoding; checkpoint selected on the
training mixture's own validation split only.

## Design

| Factor | Levels |
|---|---|
| Models | Qwen3-VL-2B-Instruct (rev `8964489`), InternVL3.5-1B-HF (rev `9191dbc`) |
| Training data (dose) | 1,080 images; 0 / 25 / 50 / 100% drawn from **Load**, the rest from **Clean** (nested, target-stratified) |
| Adapter | LoRA r = 16 on all decoder attention + MLP projections; vision tower, embeddings, final norm and lm_head frozen; canonical recipe, no search |
| Test sets (500 each, same ids and target squares) | **Clean** k = 0 · **Load** one distractor colour, k = 1–40 sampled independently of t (r = −0.001) · **Fixed-total** t + k = 25 or 35 (r(t, total) = 0) |

Target counts 1–20, target colour balanced over red/blue/black and partialled out of every measurement. Clean, Load
and Fixed-total share each image's target squares pixel for pixel (verified), so test sets differ only in distractors.
Generator: [scripts/generate_distractor_load_data.py](../../scripts/generate_distractor_load_data.py).

## Measures

Prompt-final token state at every decoder block and the final norm (cache validated: frozen lm_head on the cached
final-norm state reproduces the first generated token for 100% of images in all 30 caches).

- **S (shortcut index)** — encoding model h = b_t·t + b_k·k; S = (b_k·b_t)/|b_t|²: how far one distractor moves the
  state along the target axis, in target units (0 ignored, 1 counted as a target). Cross-fitted on disjoint image
  halves; 95% bootstrap CI over images; permuted-k null ≈ 0 at every layer.
- **S_rsa** — axis-free S from cross-validated (crossnobis) squared distances between 5 × 5 (t, k) bins:
  d² = a·Δt² + b·Δk² + 2c·ΔtΔk, S_rsa = c/a. Split-half reliability 0.96–0.99. A linear two-variable code explains
  96–100% of distance variance at every layer (at the noise ceiling); `r2_total` is the fit of a code that carries
  total count only.
- **S_beh** — the same ratio for generated answers (answer ~ t + k + colour). **S_beh_fixed** estimates it from the
  fixed-total set without relying on t ⊥ k; it agrees with S_beh (e.g. raw 0.21 vs 0.17, p000 0.62 vs 0.57 for Qwen).
- **Target SNR** — noise-whitened length of b_t per count (top 64 PCs, Ledoit–Wolf).
- S_ruler / S_fixed (along the clean-image target axis) are reported in the CSV but **not used for conclusions**: for
  the 0%-dose adapters the clean axis carries almost no target signal under clutter (gain 0.08 Qwen, 0.23 InternVL at
  the final norm), which makes both ratios unstable (e.g. S_ruler = −1.55).

Code: [scripts/distractor_load/](../../scripts/distractor_load/) (`analyze_dose_geometry.py`, `intervene.py`,
`plot_figures.py`). Tables: [analysis/geometry_layers.csv](analysis/geometry_layers.csv),
[analysis/behaviour.csv](analysis/behaviour.csv), `*/interventions/load.csv`.

## Results

### Behaviour (Fig. 1)

Accuracy on Clean / Load / Fixed-total (n = 500 each); S_beh on Load with 95% CI.

| Model | Training data | Clean | Load | Fixed-total | Signed error, Load | S_beh |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-VL-2B | raw | .268 | .192 | .174 | −1.23 | .17 [.15, .21] |
| | 0% | .888 | .032 | .012 | **+13.70** | **.57 [.53, .62]** |
| | 25% | .878 | .420 | .402 | −0.11 | .01 [.00, .02] |
| | 50% | .844 | .468 | .464 | −0.02 | .01 [.00, .02] |
| | 100% | .298 | .632 | .638 | −0.08 | .01 [.01, .02] |
| InternVL3.5-1B | raw | .248 | .238 | .262 | −0.92 | .13 [.11, .15] |
| | 0% | .836 | .064 | .044 | **+7.84** | **.26 [.24, .29]** |
| | 25% | .814 | .570 | .546 | +0.00 | .01 [.00, .02] |
| | 50% | .818 | .594 | .574 | −0.06 | .00 [−.00, .01] |
| | 100% | .344 | .612 | .630 | −0.11 | −.00 [−.01, .00] |

- Distractor-free fine-tuning makes both models count distractors as targets and fall far below the untrained model
  under clutter. A quarter of distractor images removes the behavioural shortcut entirely (S_beh ≈ 0.01); the
  dose–response is a step, not a slope.
- The 100% adapters, which never saw a clean image, **under-count clean images**, increasingly with target count
  (−3.0 Qwen, −2.7 InternVL at t = 20; a third of answers are exactly t − 1). Mixed data (25–50%) is the only regime
  that is good on both. We describe but do not analyse this mirror-image failure.

### RQ1 — the raw model under clutter (Fig. 2, dotted)

- In early and middle blocks the prompt-final state codes **total numerosity**: S ≈ 0.8–1.0 up to ~40% depth in both
  families, and a total-count-only distance model fits almost perfectly (r2_total ≈ 0.98).
- Both raw models **separate target from distractors abruptly** between 45 and 55% depth: S first falls below 0.2 at
  block 16 of 28 in both, reaches ~0 at block 17, and stays at 0.05–0.09 to the final norm (final norm S = 0.06
  [0.03, 0.08] Qwen, 0.05 [0.03, 0.08] InternVL).
- Clutter also weakens the target code itself: along the clean-image target axis the target gain under clutter is
  0.2–0.3 in early layers and 0.6–0.8 late.
- Caveat: the noise-whitened, axis-free S_rsa agrees in InternVL (0.08) but is higher in Qwen's late layers (0.32), so
  the size of residual late mixing in the raw Qwen model depends on the metric; the depth of the transition does not.
- The total-count stage is not a consequence of the image preceding the question: it is unchanged when the question
  comes first, and selection then gets later and weaker, not earlier (control below, Fig. 7).

### RQ2 — how the training data reshapes the geometry (Figs. 2, 3, 4, 5)

- **Early layers are untouched by fine-tuning**: S ≈ 0.8–1.0 before ~40% depth in every condition, both models.
- **0% distractor data keeps distractors on the target axis in late layers**, by two routes:
  Qwen's adapter never completes the separation (minimum S = 0.26; final norm 0.36 [0.28, 0.43]; S_rsa 0.77;
  total-only distance model r2 = 0.98), while InternVL's separates at block 17 like the raw model (S = −0.02) and then
  **re-mixes** distractors in the last third (final norm 0.24 [0.20, 0.27]; S_rsa 0.20).
- **Any distractor data (25–100%) removes the late mixing below the raw model's level**: final-norm S between −0.04 and
  0.00 in all six adapters, separation one block earlier (block 15) with a brief negative S (−0.06 to −0.10 at
  blocks 17–18; the sign is metric-dependent, see Plane accounting), and a weaker total-count fit (r2_total +0.25 for Qwen 25%, −0.08 to −0.40 for the other five).
- **The representation keeps improving after behaviour saturates**: target SNR at the final norm rises monotonically
  with dose — Qwen 0.51 (raw), 0.60, 0.90, 1.10, 1.57; InternVL 0.76, 0.86, 1.32, 1.43, 1.61 — although S_beh is
  already ~0 at 25%. The axis-free distance geometry shows the same grading (Fig. 5): at the final norm the fit of a
  total-count-only model falls from 0.98 (0%) to 0.25, −0.08 and −0.29 (Qwen, 25/50/100%) and from 0.59 to −0.37,
  −0.40, −0.38 (InternVL), with Qwen's late layers ordered by dose throughout.
- The cross-fitted target/distractor plane (Fig. 4) shows the same thing directly: at block 17 lines of constant target
  count run orthogonal to the target axis in the raw and 100% models and tilt along it in the 0% model.

### Plane accounting (Figs. 2b, 4, 4b, 4c; `analysis/lattice_stats.csv`)

- **S = cos(b_t, b_k) × |b_k|/|b_t|.** Fine-tuning changes both factors, in opposite directions by data:
  - 0% adapters *re-aim and strengthen* the distractor code. At the final norm, cos .66 / .65 (raw .23 / .19) and
    gain .54 / .37 (raw .25 / .29), for Qwen / InternVL.
  - Distractor-trained adapters (25–100%) *shrink it relative to the target code*. At the final norm the gain falls to
    .04–.17. **This is mostly target amplification, not discarding.** The noise-whitened distractor signal (snr_k) is
    unchanged in Qwen (.29–.36 vs raw .32) and only modestly lower in InternVL (.22–.31 vs .38), while target SNR grows
    2–3× (Qwen .90–1.57 vs .51). Claim relative compression only.
  - At block 17 their z-scored cosine is negative (−.21 to −.44, CIs excluding 0), which is the source of the negative
    S. **This sign is not robust to the metric.** The noise-whitened cosine is positive (Qwen .41 / .29 / .15, InternVL
    .09 / .01 / .03 for 25 / 50 / 100%) and S_rsa ≥ 0. Only the dose ordering survives (Qwen whitened: 0% .80 > raw
    .56 > 25% > 50% > 100%). Do not claim "anti-alignment" or "over-correction"; subtractive coding
    (target = total − distractors) is an equally open reading.
- **How much the plane holds.** Held-out between-bin signal variance captured by the t/k plane (unbiased split-quarter
  estimate):
  - Up to ~0.8 depth: .82–.90 in every condition, at the best-2-D ceiling (top-2 PCs, .84–.93).
  - At the final norm: raw .76 / .73, 0% .63 / .61, distractor-trained .50–.53. The ceiling stays at ≈ .8.
  - So late adapter layers carry count structure that a flat two-variable plane misses (curvature or t × k; not yet
    decomposed). The plane's S is still the right *linear-readout* quantity, but the 2-D picture shows only half of the
    late signal.
- **Null.** Planes fitted on permuted (t, k) labels capture 37–41% on average (95th percentile ≤ .70), not ~0%:
  - Shuffled-label regression weights are random image mixtures, so they lean toward the high-variance,
    count-dominated directions. A single shuffled plane gives a disordered lattice (Fig. 4c).
  - The real plane clearly beats the null up to ~0.8 depth. At the final norm it beats the null only for both raw
    models (.76 vs .58; .73 vs .56) and Qwen 0% (.63 vs .54). It does not for InternVL 0% (.61 vs .63) or for any of
    the six 25–100% adapters (.50–.53 vs .57–.63).
- **Shared raw frame (Fig. 4b).** Fine-tuning rotates the late axes far beyond noise. At the final norm the adapter b_t
  is 54–86° from the raw model's, against a raw split-half baseline of 9–10° (b_k: 73–82° vs 13–17°). At depth 0.28 the
  rotation is 33–45° vs 26–27°.
  - Per-panel planes (Fig. 4) therefore measure each model's own code. They should not be read as the raw states moving
    within one fixed plane.
- **Lattice = reported estimator.** Fig. 4 now plots centroids averaged over the same 20 cross-fitted splits as S. The
  axes have no sign ambiguity, so averaging is valid.
  - The shuffled lattice is a single split, because shuffled orientations are arbitrary and averaging would cancel them.
  - n per (t, k) bin: median 20, min 17 (load test set).

### RQ3 — geometry and behaviour

Across the ten model × condition cells, final-norm S orders the conditions the same way as S_beh (Fig. 3): the two
0% adapters have the largest S and S_beh, raw models are intermediate, and all distractor-trained adapters are ~0. With
one seed and ten cells this is a consistency check, not the predictive test planned for RQ3 (held-out fine-tunes).

### Post-hoc low-dose extension: 2, 5 and 10% (2026-10-28)

Added after the results above, to tell a step from a steep slope between 0 and 25%
([configs/finetuning/distractor_load_v1_dose_extension.json](../../configs/finetuning/distractor_load_v1_dose_extension.json),
which also records the predictions written before training and their outcome). Same recipe, seed, selection and test
sets. The distractor images of each new mixture (22 / 54 / 108 of 1,080) are a nested, target-stratified subset of the
25% mixture's (`make_low_dose_mixtures.py`), not cut from the generator's original ranking, which was not saved.
Analysis: `analyze_low_dose.py`, which runs the new doses on their own random stream, checks that the raw-model rows
reproduce the published tables exactly (they do), and appends the rows to `analysis/geometry_layers.csv` and
`behaviour.csv` (originals kept as `*_locked.csv`). Lattice/plane statistics were not computed for these doses.

| Model | dose | clean acc | load acc | S_beh [95% CI] | final S | S_rsa | target SNR |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-2B | 0% | 88.8 | 3.2 | .57 [.53, .62] | .36 | .77 | .60 |
| | **2%** | 89.2 | 26.2 | **.09 [.07, .10]** | .02 | .26 | .61 |
| | **5%** | 89.4 | 30.6 | **.04 [.03, .05]** | −.03 | .23 | .69 |
| | **10%** | 89.6 | 32.2 | **.02 [.01, .03]** | −.04 | .18 | .72 |
| | 25% | 87.8 | 42.0 | .01 [.00, .02] | −.04 | .12 | .90 |
| InternVL3.5-1B | 0% | 83.6 | 6.4 | .26 [.24, .29] | .24 | .20 | .86 |
| | **2%** | 82.4 | 44.8 | **.02 [.01, .03]** | −.00 | .02 | .96 |
| | **5%** | 84.2 | 50.0 | **.01 [.00, .02]** | −.01 | .01 | 1.08 |
| | **10%** | 82.6 | 55.8 | **.01 [.00, .01]** | −.01 | .01 | 1.23 |
| | 25% | 81.4 | 57.0 | .01 [.00, .02] | −.01 | .00 | 1.32 |

- **The answer shortcut is mostly removed by 22 distractor images.** 2% gives 87% (Qwen) and 97% (InternVL) of the
  0→25% drop in S_beh, already below each raw model's level. InternVL is flat from there (near-step; the
  pre-registered step prediction holds); Qwen keeps declining (graded; the step prediction fails at .086 > .05).
- **Load accuracy and the representation keep improving with dose.** Load accuracy rises steadily through 25%;
  clean accuracy stays within 1.2 points of the 0% adapter. Target SNR, S_rsa and r2_total change monotonically
  from 2 to 100%, so the behaviour/representation dissociation now spans two decades of dose.
- Qwen's z-scored final S is slightly negative at 5 and 10% (CIs exclude 0), but its whitened cosine is positive:
  metric-dependent, not interpreted (same as the block-17 sign).
- Caveats: post hoc; one seed (the model difference at 2% may be seed noise); nothing below 2% tested.

### RQ4 — causal test (Fig. 6)

Edit: at one block, at the prompt-final position of the prefill pass only, add or remove each image's own distractor
component along the target axis (axes fit on the other half of the test images, raw residual units). Controls: a
random direction of the same per-image norm orthogonal to the target axis, and the same edit with k shuffled across
images. Effects are edited − unedited on the same 500 images, paired bootstrap 95% CI (1,000 resamples). Interventions
decode in batches of 32 (state caches used 8); unedited baselines differ by ≤ 0.04 in signed error between the two.

Peak effects (block 20 of 28, relative depth 0.72):

| Model | Edit | Unedited S_beh | Δ S_beh, edit | Δ S_beh, shuffled k | Δ S_beh, random | Δ signed error, edit |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-VL-2B | remove (0% adapter) | .57 | **−.44 [−.48, −.41]** | −.08 [−.13, −.03] | +.04 [+.03, +.05] | −9.7 [−10.7, −8.7] |
| InternVL3.5-1B | remove (0% adapter) | .26 | **−.15 [−.17, −.13]** | −.03 [−.05, −.02] | −.00 [−.01, .00] | −3.9 [−4.4, −3.4] |
| Qwen3-VL-2B | add (100% adapter) | .01 | **+.24 [+.22, +.26]** | +.02 [−.01, +.05] | +.01 [.00, +.01] | +4.5 [+4.2, +4.9] |
| InternVL3.5-1B | add (100% adapter) | .00 | **+.09 [+.08, +.09]** | +.01 [−.00, +.02] | −.01 [−.01, −.01] | +1.8 [+1.6, +1.9] |

- **Bidirectional and specific.** Removing the component cuts the distractor dependence of the answers by 77% (Qwen)
  and 57% (InternVL); adding it to a distractor-trained adapter induces over-counting that grows with each image's
  distractor count. Random directions of the same norm do nothing comparable.
- **The shuffled-k control separates two effects.** Shuffled edits shift the *mean* answer almost as much as true ones
  (e.g. Qwen remove −8.0 vs −9.7), because both subtract a similar average amount; but only the true edits change how
  answers depend on each image's own distractor count (S_beh). The direction carries per-image distractor information
  that the model reads out.
- **Depth.** No effect at ≤ 0.38 depth (where every model codes total numerosity), growing from 0.48, peaking at 0.72
  in both models. At 0.86 the removal no longer works in either model, while Qwen's add still does (+.23). InternVL
  shows a small sign reversal at 0.59 (remove +.03, add −.01), which we do not interpret.
- **Partial repair only.** Accuracy barely recovers (Qwen .032 → .084, InternVL .064 → .104): the 0% adapters also
  have an inflated answer gain on the target count (1.40 / 1.44 per target under clutter), which a single-direction
  edit at one position does not fix.

### Control — is the total-then-select stage an artefact of prompt order? (Fig. 7; `analysis/prompt_order/`)

In every prompt above the image precedes the question, so under causal attention the image tokens cannot know which
colour will be asked; the early total-count stage could simply reflect that. Test-time only, the user turn was rebuilt
in three orders, all ending in "Answer: " so the prompt-final token and its local context are shared:
image → question (canonical), question → image, and question → image → question ("sandwich": readout context
identical to canonical, question also visible to the image tokens). States were recollected at the prompt-final token
and as the mean over image-token positions, and analysed with the unchanged `analyze_dose_geometry.cell`.

Sanity checks: the recollected canonical states equal the original caches bit for bit (all 5 conditions × 3 test sets
× 2 models; checked again at collection time, so they are not stored twice). Sandwich image tokens share the whole
prefix with question-first but are not bit-identical: longer prompts change batch padding, and ~0.5% of values differ
(worst image ≤ 2% of the mean state norm); only question-first's image tokens are analysed and stored. On 8 images, canonical image-token states are bit-identical when the queried
colour is swapped (they cannot see it); with the question first the swap changes them by 0.5% of their norm after
block 1, rising to 4.5% (Qwen) and 10% (InternVL) at the final norm, so the question does reach them.

Raw models, S at the prompt-final token (95% CI) and axis-free S_rsa:

| Model | Order | early S (depth ≤ .4) | S at depth .48 | S at depth .55 | S final norm | S_rsa final | S < .5 from depth |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-2B | image → question | .86 | .46 [.42, .50] | .02 [−.01, .05] | .06 [.03, .08] | .32 | .46 |
| | question → image | .89 | .82 [.75, .92] | .49 [.44, .55] | .21 [.16, .26] | .51 | .55 |
| | sandwich | .88 | .69 [.63, .78] | .11 [.08, .15] | .11 [.07, .14] | .33 | .51 |
| InternVL3.5-1B | image → question | .96 | .57 [.52, .63] | .03 [.00, .05] | .05 [.03, .08] | .08 | .49 |
| | question → image | .99 | .93 [.81, 1.08] | .58 [.52, .66] | .12 [.08, .16] | .45 | .57 |
| | sandwich | .98 | .57 [.53, .63] | .02 [−.01, .05] | .04 [.02, .07] | .08 | .49 |

Image tokens (mean over positions), raw models: S ≈ 0.8 at every depth in both orders (final norm Qwen .81 vs .81,
InternVL .85 vs .82). The only CI-separated difference is a transient dip in InternVL around block 16 (.70 [.63, .78]
canonical vs .55 [.50, .61] question-first).

Behaviour on the load test (S_beh with 95% CI; accuracy clean / load):

| Model | Condition | image → question | question → image | sandwich |
|---|---|---|---|---|
| Qwen3-VL-2B | raw | .17 [.15, .21]; .27 / .19 | .26 [.21, .31]; .17 / .13 | .17 [.15, .20]; .18 / .17 |
| | 0% | .57 [.53, .62]; .89 / .03 | .75 [.70, .80]; .25 / .05 | .51 [.47, .56]; .34 / .05 |
| | 25% | .01 [.00, .02]; .88 / .42 | .39 [.36, .43]; .24 / .10 | .05 [.04, .06]; .30 / .29 |
| | 100% | .01 [.01, .02]; .30 / .63 | .25 [.22, .29]; .25 / .14 | .04 [.03, .05]; .26 / .35 |
| InternVL3.5-1B | raw | .13 [.11, .15]; .25 / .24 | .22 [.18, .28]; .20 / .12 | .09 [.08, .11]; .31 / .23 |
| | 0% | .26 [.24, .29]; .84 / .06 | .63 [.59, .68]; .19 / .07 | .19 [.16, .21]; .71 / .07 |
| | 25% | .01 [.00, .02]; .81 / .57 | .33 [.28, .37]; .20 / .13 | −.00 [−.01, .00]; .54 / .37 |
| | 100% | −.00 [−.01, .00]; .34 / .61 | .31 [.27, .36]; .16 / .10 | −.00 [−.01, .00]; .28 / .50 |

(50% behaves like 25%; full table in `prompt_order/behaviour.csv`.)

- **The total-count stage is not an ordering artefact.** It is present, at the same height, in all three orders
  (early S .86–.99), including when the image tokens can see the question.
- **Seeing the question does not make the image tokens target-selective.** Their pooled code stays total-like
  (S ≈ 0.8) in both orders; the question changes them, but not along the target-vs-distractor contrast that a linear
  readout of the mean can see. Selection happens downstream, at text positions after the image.
- **Selection depends on the question text after the image.** With the question only before the image, separation at
  the readout comes later (S < .5 from depth .55–.57 instead of .46–.49) and stays incomplete (final S .21 / .12 vs
  .06 / .05; S_rsa agrees, .51 / .45 vs .32 / .08), and the answers count more distractors (S_beh .26 / .22 vs
  .17 / .13). Repeating the question after the image (sandwich) restores the canonical profile: identical in
  InternVL, slightly later in Qwen (.51) with the same S_beh. Putting the question first is therefore not a cheap fix;
  it makes selection worse.
- **Adapters (secondary; all trained image-first).** The dose effect survives the sandwich prompt (0%: S_beh .51 /
  .19; ≥ 25%: ≤ .05) even though accuracy drops a lot (Qwen 0% clean .89 → .34). With the question first,
  the distractor robustness learned from ≥ 25% distractor data does not transfer (S_beh .25–.39 vs ≤ .01) and the
  training gain in accuracy is largely lost. This is a prompt-format generalisation failure of the fine-tuning, not
  evidence about mechanism.
- Caveats: the image-token site is a mean, so per-token, nonlinear or attention-only selection would not show; the
  question-first format also lowers raw accuracy (.27 → .17 Qwen, .25 → .20 InternVL), so its later selection is
  entangled with lower competence in an unfamiliar format; one prompt wording, one seed.

## Mechanism follow-ups (2026-10-25; Figs. 8–11)

The designs and predictions were written down before any run, in
[configs/finetuning/distractor_load_v1_mechanism.json](../../configs/finetuning/distractor_load_v1_mechanism.json).
They use the same seed-42 adapters, split and test sets as above. Every effect is measured against a baseline
recomputed in the same script at the same batch size (32). The p000 answers on Load sit near decision boundaries, so a
batch-size or attention-kernel change alone flips about 10–15% of them (55/64 and 57/64 agreement with the batch-8
caches in a smoke test). Absolute numbers can therefore differ by about .01–.02 from the tables above.

A pre-registered concept-ablation fine-tuning arm was also run. It was removed from the study on 2026-10-28 as out
of scope; its spec, results and code are in `archive/caft/`.

### Information fates: is distractor information erased, rerouted or rescaled? (Fig. 8; `analysis/fates/`)

The question follows Li et al. 2026 (arXiv 2610.05292), with three separate measurements on the Load test cache
(prompt-final token):
- **Decodable:** held-out ridge R² of t and of k, using the probe ceiling's 5 folds.
- **Used:** the answer's slope on t and on k. Because the images are matched, the k-slope is the causal effect of adding
  one distractor.
- **Variance share:** the cross-fitted share of the state's variance carried by the linear t-code and k-code.

Final norm (95% CI):

| Model | Training data | R²_t | R²_k | slope_t | slope_k (per distractor) | k-code share of variance |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-VL-2B | raw | .85 | .90 | .72 | .13 [.10, .16] | .045 |
| | 0% | .83 | .92 | 1.40 | **.80 [.75, .84]** | **.189** |
| | 25% | .96 | .94 | .96 | .01 [.00, .02] | .048 |
| | 100% | .99 | .94 | .98 | .01 [.01, .02] | **.004** |
| InternVL3.5-1B | raw | .95 | .94 | .78 | .10 [.09, .12] | .076 |
| | 0% | .96 | .95 | 1.44 | **.38 [.35, .42]** | .097 |
| | 25% | .98 | .95 | .99 | .01 [.00, .01] | **.010** |
| | 100% | .99 | .93 | .98 | −.00 [−.01, .00] | **.001** |

- **Nothing is erased.** The distractor count stays linearly decodable at R² .90–.96 in every condition and at every
  layer from depth ~.45 on. The target count is never clearly less decodable than in the raw model (largest drop: Qwen
  0% at the final norm, .83 [.81, .86] vs .85 [.83, .87]).
- **Distractor-free fine-tuning recruits distractor information into the answer.** It does this without making that
  information more decodable. In Qwen, the k-code's share of variance quadruples (.045 → .19 at the final norm, .058 →
  .25 at block 20). In InternVL it barely changes (.076 → .097), so there the shortcut lies in how the code is used,
  not in its size. Li et al. do not name this direction of change; we call it "recruited".
- **Distractor data reroutes the information away from the answer and, with dose, rescales it.** At every dose the
  answer ignores k (slope ≈ 0) while k stays decodable (R² ≥ .93). The k-code's variance share then falls with dose:
  Qwen .048 / .024 / .004 for 25 / 50 / 100%, InternVL .010 / .004 / .001 (raw .045 and .076). This sharpens the plane
  accounting above: the distractor code is not discarded but squeezed into a small, still-decodable subspace.
  z-scored units give the same ordering at every cell.
- The 0% adapters' t-code share at the final norm halves (Qwen .30 → .12, InternVL .33 → .19), while their answers
  over-weight t (1.40 / 1.44 per target). The readout amplifies a smaller target code.
- Caveats:
  - "Used" is behavioural (total effect). Representation-level causal use exists only from the RQ4 edits (p000
    remove, p100 add).
  - Ridge R² near ceiling hides graded differences. The labels follow the contract's descriptive rules; they are not
    tests.

### Where is the shortcut implemented? Attention-pattern vs LoRA-weight swaps (Fig. 10; `<model>/swaps/`)

Each swap gives a recipient adapter something from a donor in one window of blocks:
- **Attention swap:** the donor's attention probabilities replace the recipient's, during the prefill pass only. The
  recipient keeps its own values, output projections and MLPs.
- **Weight swap:** the donor's LoRA weights replace the recipient's.

Effects are ΔS_beh on Load against the recipient's own baseline, as a fraction of the gap between the 0% and 25%
adapters' S_beh (Qwen .56, InternVL .25), with the change in Clean accuracy:

| Swap (recipient ← donor) | window | Qwen ΔS_beh (gap share) | InternVL ΔS_beh (gap share) | Δ clean accuracy |
|---|---|---:|---:|---:|
| attention, 0% ← 25% | early 1–9 | −.13 (22%) | −.05 (18%) | −.06 / −.06 |
| | **middle 10–18** | **−.47 [−.52, −.43] (84%)** | **−.22 [−.25, −.20] (89%)** | −.06 / −.06 |
| | late 19–28 | −.05 (9%) | −.02 (7%) | −.01 / −.01 |
| attention, 25% ← 0% | **middle 10–18** | **+.42 [+.38, +.47] (75%)** | **+.18 [+.16, +.20] (73%)** | −.10 / −.04 |
| | late 19–28 | +.01 (2%) | +.01 (4%) | −.02 / .00 |
| weights, 0% ← 25% | early / middle / late | −.32 / −.44 / −.02 (58 / 78 / 3%) | −.14 / −.19 / −.01 (55 / 77 / 4%) | ≤ .04 |
| weights, 25% ← 0% | early / middle / late | +.11 / +.23 / .00 (20 / 41 / 0%) | +.05 / +.10 / .00 (21 / 39 / 0%) | ≤ .02 |
| attention, all blocks | 0% ← 25% / 25% ← 0% | −.48 (87%) / +.44 (79%) | −.23 (92%) / +.21 (84%) | ≤ .10 |

- **The shortcut runs through where middle-layer attention looks.** That window is blocks 10–18, depth .36–.66, and it
  contains the raw model's separation at blocks 15–17.
  - Giving the 0% adapter the 25% adapter's middle-window attention patterns removes 84% / 89% of the shortcut. The
    0% adapter keeps its own values, MLPs and readout, and loses at most .06 clean accuracy.
  - The reverse swap installs 75% / 73% of the shortcut in the 25% adapter.
  - Swapping attention in all 28 blocks adds little over the middle window alone.
- **Both pre-registered hypotheses are rejected.**
  - *Late attention* re-reading the image tokens predicted that late swaps would move the shortcut. They move ≤ 9% of
    the gap in either direction, in both models.
  - *Weights, not patterns* predicted that the shortcut would sit in what is written rather than where attention
    looks. Patterns alone carry most of it.
  - The late layers, where the 0% adapter's distractor code grows (fates) and where the RQ4 edit works best (.72),
    carry the shortcut but do not create it.
- **Weight swaps place the cause in early-and-middle LoRA updates.**
  - Late LoRA weights do nothing (0–4%).
  - Early weights matter (55–58% when removing the shortcut, 20% when installing it), although early attention
    patterns alone barely do (18–22%). Early updates most likely act by changing the middle-window patterns
    downstream; we did not test this.
  - The asymmetry (removal 77–78% vs installation 39–41% for middle weights) suggests p000's middle weights need p000's
    early-layer inputs to recreate its patterns.
- **The raw-model donor does not identify anything.**
  - Raw middle-window attention lowers the 0% adapter's S_beh (Qwen −.37) but destroys its clean counting (.90 →
    .20), because the raw patterns do not fit the adapted values and MLPs.
  - Only the 25%-adapter donor, which keeps clean accuracy, gives a specific result.
- **Sanity check:** swapping all weights moves exactly 100% of the gap.
- Caveats:
  - Patterns are swapped for every query position in the window: image tokens attending to each other, question
    tokens and the prompt-final token. Rows and heads are resolved in the head-localisation section below.
  - Donor patterns are computed on the donor's own residual stream.
  - Prefill only; one seed.

### Is the shortcut a separable part of the LoRA update? SVD truncation (Fig. 11; `<model>/svd_truncation/`)

Each adapted matrix's update ΔW = (α/r)·BA (rank 16) was cut to its top-k singular directions (k = 1, 2, 4, 8), or,
as a control, to k random ones.

| Model | Adapter | k (top) | share of ΔW energy | S_beh [95% CI] | clean acc | load acc |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-VL-2B | raw | 0 | 0 | .17 [.14, .21] | .26 | .19 |
| | 0% | 1 / 2 / 4 / 8 | .40 / .55 / .70 / .86 | .38 / .44 / .51 / .54 | .45 / .72 / .84 / .91 | .06 / .05 / .05 / .04 |
| | 0% | 16 (full) | 1 | .57 [.53, .63] | .90 | .03 |
| | 25% | 1 / 4 | .43 / .72 | .05 / .02 | .52 / .85 | .36 / .40 |
| InternVL3.5-1B | raw | 0 | 0 | .13 [.11, .15] | .25 | .24 |
| | 0% | 1 / 2 / 4 / 8 | .30 / .45 / .64 / .84 | .15 / .16 / .20 / .24 | .52 / .62 / .75 / .84 | .19 / .13 / .11 / .08 |
| | 0% | 16 (full) | 1 | .26 [.24, .29] | .84 | .06 |
| | 25% | 1 / 4 | .30 / .63 | .06 / .02 | .48 / .72 | .35 / .47 |

- **The shortcut is not in the tail.**
  - Keeping the top 8 of 16 directions (84–86% of the energy) keeps both the full clean skill and nearly the full
    shortcut (S_beh .54 / .24).
  - No k leaves the 0% adapter with high clean accuracy and S_beh near the raw model's. The pre-registered
    "inseparable" outcome holds. The shortcut-in-the-tail account (Sun & Troitskii 2026) does not apply here: in 0%
    data, target count and total count coincide, so the update has no separate shortcut component to drop.
  - In Qwen the single top direction already carries half of the shortcut gap (S_beh .38 vs raw .17 and full .57)
    but only 30% of the clean-accuracy gain.
- **Selectivity is equally concentrated.** The 25% adapter's top direction alone pushes S_beh below the raw model's
  (.05 / .06 vs .17 / .13) and raises Load accuracy above it.
- **Control:** random-k truncation removes skill and shortcut roughly in proportion to the energy kept (e.g. Qwen 0%,
  k = 8 random: 51% of the energy, clean .37, S_beh .34).

### Which rows, blocks and heads? Head localisation inside blocks 10–18 (Fig. A13; `analysis/head_localisation/`)

Locked contract: `configs/finetuning/distractor_load_v1_head_localisation.json` (locked 2026-10-28 15:55 UTC, before any
run). Same swap as above (donor's prefill attention probabilities replace the recipient's), now restricted to some
query rows, one block, or some query heads. Shares are of the p000–p025 S_beh gap; *relative* shares divide by the
full middle-window swap on the same images (100%). Both directions: remove = 0% ← 25%, install = 25% ← 0%.

- **Stages.**
  - A (exploration: the original 500 Load + 500 Clean test images): rows and single blocks.
  - B (exploration, Load only): every query head of the 3 best blocks, swapped alone (96 runs per model). The ranking
    was frozen in `selection.json` (sha256 `cd993a46…`) before the confirmation images existed.
  - C (confirmation): fresh images from generator seed 7331 (`data/distractor_load_v1_confirm`; 1,000 Load from its
    val + test ids, 500 Clean; 0 raster duplicates of the original data; r(t, k) = .001). Only the pre-registered
    runs and criteria were computed on them.
- **Stage A (exploration).** The full-window swap reproduces the 2026-10-25 answers exactly (4,000 / 4,000 per model).
  - Rows: the text positions after the last image token carry almost everything (relative share remove / install:
    Qwen .93 / .89, InternVL .97 / .90). Image-token rows carry little (.12 / .04, .27 / .13). The prompt-final row
    alone carries part (.42 / .24, .80 / .57). Qwen's text-row swap costs 18 pp of clean accuracy (flagged).
  - Blocks: one block dominates in each model (Qwen block 12: .49 / .19; InternVL block 18: .62 / .50); the rest are
    ≤ .34. Install effects are spread more thinly than remove effects. Selected blocks: Qwen 12, 18, 15; InternVL
    18, 13, 17.
- **Stage B (exploration).** One head per model stands out: Qwen block 12 head 12 (18% of the gap, mean of directions)
  and InternVL block 18 head 11 (25%). The next heads give ≤ 11%.

| Stage C, fresh images: relative share [95% CI], remove / install | Qwen3-VL-2B | InternVL3.5-1B |
|---|---|---|
| window: gap share (C1) | .84 [.83, .85] / .76 [.74, .78] | .89 [.88, .91] / .70 [.66, .74] |
| text rows | .93 / .87 † | .98 / .89 |
| best single block (12 / 18) | .50 / .18 | .66 / .51 |
| top 1 head | .33 / .10 | .37 / .25 |
| top 4 heads | .49 / .21 | .66 / .49 |
| top 8 heads (C2) | .61 [.59, .63] / .34 [.32, .36] | .78 [.76, .81] / .60 [.56, .64] |
| random 8 heads, max of 5 draws | .46 / .14 | .38 / .23 |
| top 16 heads | .71 / .49 [.47, .51] | .85 / .66 |
| random 16 heads, max of 5 draws | .51 / .20 | .67 / .55 |
| window minus top 8 (C3) | .76 [.74, .78] / .63 [.60, .65] † | .71 [.68, .74] / .50 [.47, .54] |
| window minus top 16 | .63 / .49 † | .56 / .29 |

† changes clean accuracy by more than 10 pp (Qwen window-minus runs −12 to −22 pp; Qwen's full-window remove swap is
also −10.2 pp on these images, vs −6 on the exploration set).

- **Pre-registered criteria (C1–C3), per model.**
  - C1, the window replicates on fresh images: **pass** in both models.
  - C2, top 8 heads are sufficient (relative share ≥ .5 and above all 5 random-8 draws, both directions):
    **InternVL pass** (.78 / .60 vs random ≤ .38 / .23). **Qwen fail** at K = 8 (install .34) and at K = 16 (install
    .49, CI [.47, .51]); by the contract Qwen's shortcut is reported as *distributed across heads*. The top heads
    still beat every random draw in both directions at both K.
  - C3, top 8 heads are necessary (window minus them ≤ .5): **fail** in both models (Qwen .76 / .63, InternVL .71 /
    .50).
- **Reading.**
  - The shortcut runs through the text-position rows (question, template, prompt-final) of middle-window attention,
    not through image tokens attending to each other.
  - In InternVL a few heads, led by block 18 head 11, are *sufficient* for most of it. They are not *necessary*: the
    rest of the window can do much of the same job (top-8 and window-minus-top-8 shares sum to > 1 in both models, so
    the head effects overlap or saturate rather than add). The same holds more weakly for Qwen, whose install direction is spread over many heads.
  - Removal is more concentrated than installation in both models: a few p025 heads are enough to break the 0%
    adapter's shortcut, but installing it in the 25% adapter needs more of p000's patterns.
- Caveats: one training seed, so these are heads of these adapters; whole pattern rows are swapped, so this says
  where attention looks, not what the heads write; Stage A/B ranks were chosen on the exploration images, and only
  Stage C is confirmatory.

### What the follow-ups add up to

1. **Fine-tuning recruits, reroutes or rescales the distractor information, and never erases it.** Distractor-free
   data recruits it into the answer; distractor data reroutes it away and compresses it with dose.
2. **The 0% shortcut is installed early and in the middle of the network and expressed through where blocks 10–18
   attend.** It is not in late layers and not in a separable low-energy part of the update.
3. **The window coincides with the raw model's own separation depth.** This is the strongest mechanistic support so
   far for "distractor-free fine-tuning undoes a selection the base model performs". Within the window it runs
   through the text-position rows; a few heads are sufficient in InternVL (confirmed on fresh images) but not
   necessary in either model, and Qwen's install direction is distributed across heads.
4. **Next steps that follow directly:**
   - Test whether early LoRA updates act only by changing the middle-window patterns.
   - Ask what the top heads attend to (target vs distractor squares) and what they write.
   - Seeds for every claim above.

## Figures (`analysis/figures/`, vector PDF, embedded TrueType, 6.75 in double-column width)

File names follow the paper: `fig1`–`fig6` are the main-text figures in order, and `appendix_fig01`–`appendix_fig13`
are the appendix figures (A1–A13) in order. Earlier sections of this README cite the pre-paper numbering (Fig. 1–11).
Captions live in `paper/sections/*.tex`, not inside the figures.

| File | Content |
|---|---|
| `fig1_headline.pdf` | **paper Fig. 1**: final-norm S_beh, S and target SNR (snr_t) vs training data, both models on shared axes |
| `fig2_stimuli.pdf` | four test ids in their Clean, Load and Fixed-total versions (shared target squares) |
| `fig3_shortcut_depth.pdf` | S (95% CI, top) and axis-free S_rsa (bottom) vs relative depth for raw and each dose, both models (RQ1, RQ2) |
| `fig4_lattice_qwen.pdf` | main text: Qwen lattice (raw / 0% / 100% × block 8 / 17 / final norm), S [95% CI] only per panel |
| `fig5_edits.pdf` | Δ S_beh (paired 95% CI) for remove/add edits vs depth, with random and shuffled-k controls (RQ4) |
| `fig6_swaps.pdf` | main text: share of the 0%–25% S_beh gap moved by attention-pattern and weight swaps, per window, both directions |
| `appendix_fig01_behaviour.pdf` | accuracy (clean / load / fixed-total), over-counting, S_beh with CI vs training dose, raw model set apart |
| `appendix_fig02_s_decomposition.pdf` | appendix: cos(b_t, b_k) (95% CI) and gain ‖b_k‖/‖b_t‖ vs depth, the two factors of S |
| `appendix_fig03_lattice_qwen_full.pdf`, `appendix_fig04_lattice_internvl_full.pdf` | appendix: cross-fitted target/distractor plane at depth .28, .59 and the final norm for raw, 0% and 100%; shared equal-unit frame per column, arrows = adding distractors, split-averaged centroids; per panel S [95% CI], cos(b_t, b_k) [CI], gain, plane variance vs best-2-D ceiling |
| `appendix_fig05_raw_frame_qwen.pdf`, `appendix_fig06_raw_frame_internvl.pdf` | appendix: every condition projected into the raw model's plane (raw lattice underneath), axis angles vs raw split-half baseline |
| `appendix_fig07_plane_accounting.pdf` | appendix: real vs shuffled-label plane at the final norm (Qwen); plane variance vs depth with best-2-D ceiling and shuffled null |
| `appendix_fig08_total_count_fit.pdf` | appendix: fit of a total-count-only distance model vs depth (S_rsa is in fig3_shortcut_depth) |
| `appendix_fig09_prompt_order.pdf` | control: raw-model S (95% CI) vs depth at the prompt-final token (three prompt orders) and over image tokens (two; sandwich shares question-first's image tokens), and S_beh per condition and order |
| `appendix_fig10_fates.pdf` | information fates: held-out probe R² of t and k, variance share of the t- and k-codes vs depth, and answer slopes per target / per distractor, per condition |
| `appendix_fig11_swaps_full.pdf` | appendix: attention-pattern vs LoRA-weight swaps by window (early / middle / late / all): S_beh on load and accuracy on clean, with recipient and donor baselines |
| `appendix_fig12_svd_truncation.pdf` | top-k vs random-k SVD truncation of the LoRA update for the 0% and 25% adapters: S_beh, clean and load accuracy vs k |
| `appendix_fig13_head_localisation.pdf` | head localisation inside blocks 10–18: relative share of the window swap for query rows and single blocks (exploration), single-head screen heatmap with the frozen top 8 boxed (exploration), and the pre-registered runs on fresh images (confirmation) |

## Limitations

- One training seed per cell; CIs are over test images, not training runs.
- Synthetic fixed-size squares: per-colour pixel area equals count. Distractors differ from targets in hue only
  (far hues); number of colour groups and hue similarity are not varied here.
- Two small models (1–2B) from two families; recipe fixed to the canonical one without tuning for InternVL.
- Representations are measured at the prompt-final token (plus pooled image tokens in the prompt-order control);
  interventions edit that position at one layer.
- S depends on the inner product (z-scored vs noise-whitened); the transition depth and condition ordering are robust
  to it, the size of residual late mixing in raw Qwen is not.
- Training may be short: six of the eight adapters selected their last epoch (8 of 8) and the other two epoch 7, so
  validation accuracy was still rising when training stopped. Adapters are compared at a fixed budget, not at
  convergence.
- The noise-whitening used for cos_tk_white, snr and S_rsa is estimated on all test images rather than inside each
  split (unsupervised top-64 PCs plus a residual covariance after removing the count effects); with 500 images and 64
  dimensions the leak is small, and the planted-geometry tests recover the true values with it.

## Reproduction

`scripts/distractor_load/reproduce.sh` runs every stage in order (data, training, state collection in all prompt
orders, interventions, analyses, figures) and skips stages whose outputs exist. Per stage:

```bash
export PYTHONPATH=$PWD/.venv/lib/python3.11/site-packages:$PWD/src:$PWD HF_HOME=$PWD/.hf_cache HF_HUB_OFFLINE=1
python3.11 scripts/generate_distractor_load_data.py
python3.11 scripts/distractor_load/run_dose_training.py --model qwen2b      # and --model internvl1b
python3.11 scripts/distractor_load/collect_states.py --model qwen2b         # raw + four adapters
for o in image_first question_first sandwich; do                           # prompt-order control
  python3.11 scripts/distractor_load/collect_states.py --model qwen2b --order $o; done
python3.11 scripts/distractor_load/intervene.py --model qwen2b
python3.11 scripts/distractor_load/analyze_dose_geometry.py 200
python3.11 scripts/distractor_load/analyze_lattice.py 200
python3.11 scripts/distractor_load/analyze_prompt_order.py 200
python3.11 scripts/distractor_load/plot_figures.py
python3.11 scripts/distractor_load/plot_dataset_examples.py
```

Artefacts (`<model>/`, 4.7 GB in total): `lora/` adapters (fp32, 39–70 MB each); `states/` and `states_order/` state
caches, BF16 as lossless byte-plane `.npz` with JSON sidecars carrying sha256 checksums of the file and of the decoded
tensor (layout in `src/genloss/distractor_load.py`). Caches written before 2026-10-24 were converted from safetensors
with every decoded tensor checked bit-identical (`archive/2026-10-24_cache_migration/`).
