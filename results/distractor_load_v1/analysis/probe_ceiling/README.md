# Probe ceiling (step 1 before representation fine-tuning in the selection band)

Script: [scripts/distractor_load/analyze_probe_ceiling.py](../../../../scripts/distractor_load/analyze_probe_ceiling.py)
(run 2026-10-24, 200 bootstraps). Table: `probe_layers.csv` (2 models x 5 conditions x 29 layers);
`generated_reference.csv` = the models' own greedy accuracy.

Question: does the prompt-final state in the selection band (blocks 14-21 of 28, depth .5-.75) linearly hold enough
target-count information for a band-confined edit to reach the LoRA adapters' Load accuracy?

Probes are cross-validated on the 500 test images (5 folds by image id, shared across Clean/Load/Fixed-total).
Ridge = RidgeCV + recalibration on inner held-out predictions; answers rounded and clipped to 1-20. Shuffled-label null
accuracy .041 on average (max .062), i.e. chance.

Load accuracy, ridge probe (95% bootstrap CI over images); "band" = best block in 14-21:

| Model | Condition | Generated | Probe, band | Probe, final norm | Clean-trained probe on Load, final norm (S) |
|---|---|---:|---:|---:|---:|
| Qwen3-VL-2B | raw | .19 | .23 [.20, .27] | .21 | .09 (.16) |
| | 0% | .03 | .24 [.21, .28] | .18 | .07 (.16) |
| | 25% | .42 | .39 [.35, .44] | .41 | .27 (−.03) |
| | 50% | .47 | .45 [.41, .50] | .46 | .31 (−.01) |
| | 100% | .63 | .60 [.56, .65] | .59 | .12 (.02) |
| InternVL3.5-1B | raw | .24 | .38 [.33, .42] | .32 | .07 (.19) |
| | 0% | .06 | .42 [.38, .47] | .37 | .04 (.12) |
| | 25% | .57 | .55 [.51, .60] | .58 | .42 (.00) |
| | 50% | .59 | .58 [.55, .62] | .60 | .46 (−.01) |
| | 100% | .61 | .61 [.56, .65] | .62 | .24 (−.00) |

Findings

1. **The raw band state holds less target information than LoRA reaches.** Raw band probes .23 (Qwen) / .38 (InternVL)
   vs LoRA-25% generated .42 / .57. A band edit that only re-reads the raw state cannot match LoRA. It could still do
   better through later layers re-attending to the image tokens, so this bound is soft, not proven.
2. **The 0% adapters' failure is a readout failure, not lost information.** Their band states decode the target count
   under clutter as well as the raw model's (.24 / .42) while their answers get .03 / .06. The one-direction causal
   edit recovered only .08 / .10, so there is headroom a learned edit could plausibly claim.
3. **Distractor-trained adapters read out what they encode.** Generated accuracy is within the probe CI at every dose
   (e.g. .42 vs .41 Qwen 25%): their gains are in the representation, not in a better readout.
4. **Raw models under-read their own state,** especially on clean images (final-norm clean probe .50 / .58 vs
   generated .27 / .25).
5. **A clean-trained readout counts distractors** in the raw and 0% states (S .12-.19, accuracy .04-.09), and is close
   to clutter-invariant in distractor-trained adapters (S ≈ 0). The 100% adapters' low transfer comes with their
   clean-image under-count.

Caveats

- Probes train on 400 images per fold (LoRA saw 1,080 for 8 epochs), so these are lower bounds on linear
  decodability. No learning curve yet: if accuracy still rises at 400, the ceiling is higher.
- "Band" takes the best of 8 layers on the same test images, a small upward selection bias (CIs are about ±.04).
- The logistic probe is worse than ridge everywhere (20 classes from 400 images), so only ridge is used above.
- Single training seed; linear probes only; prompt-final token only.

Implication for step 2: the better-founded experiment is ReFT on top of the 0% adapter (repair: information present,
readout wrong), with ReFT on the raw model (replace LoRA) as the riskier second arm.
