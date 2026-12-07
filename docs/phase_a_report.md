# Phase A — HR CNN reproducibility across training seeds

Scope: Earring site, 20 participants, 5-fold subject-wise CV (split_seed 0). Only the training seed changed (seeds 1, 2 added to the original seed 0). Data, splits, preprocessing, architectures and hyperparameters unchanged. Participant is the unit of inference; CIs are participant-level bootstrap (10,000).

## A1 Audit of seed 0 (phase_a_audit.json)
All 10 seed-0 runs (2 models x 5 folds): checkpoints and predictions present; splits match registry; test participants match; recomputed MAE equals reported MAE (max |diff| 3.3e-7 bpm). Seed-0 results reproduce exactly from stored predictions. Originals were not modified.

## A2-A4 Seed results (participant-mean MAE, bpm)
| Model | seed 0 (orig.) | seed 1 | seed 2 | across-seed mean ± SD |
|---|---|---|---|---|
| PPG-only CNN | 2.634 | 2.402 | 2.548 | 2.528 ± 0.117 |
| PPG+ACC CNN | 2.371 | 2.380 | 2.299 | 2.350 ± 0.044 |

The seed-0 PPG-only run was the worst of the three seeds, so the original gap partly reflected an unlucky PPG-only seed.

## A5 Paired participant-level improvement (PPG-only − PPG+ACC; positive = ACC helps)
| Seed | mean (bpm) | 95% CI | improved/worsened | Wilcoxon p (Holm over seeds) |
|---|---|---|---|---|
| 0 | 0.263 | 0.123, 0.448 | 19/1 | 6e-5 (1.9e-4) |
| 1 | 0.022 | −0.038, 0.086 | 10/10 | 0.52 (0.52) |
| 2 | 0.248 | 0.070, 0.492 | 17/3 | 0.0017 (0.0034) |
| seed-mean | 0.178 (≈7%) | 0.069, 0.328 | 14/6 | 0.0012 |

## A6 Motion (original training-participant dynamic-ACC terciles)
Seed-mean improvement: low 0.27 (CI 0.07–0.55), medium 0.12 (0.05–0.21), high 0.15 (0.02–0.30). High−low difference −0.12 (CI −0.39, 0.13): the ACC benefit is NOT larger under high motion; no evidence of motion-dependence either way.

## Conclusions
- Reproduced: seed-0 numbers exactly; PPG+ACC ≤ PPG-only on average.
- Changed: PPG-only seed-0 was pessimistic; the seed-averaged benefit is 0.18 bpm (~7%), smaller than the seed-0 0.26 bpm (~10%).
- Not robust per seed: seed 1 shows essentially no benefit. The benefit is supported on seed-averaged data (n=20 participants, 3 seeds) but seed-to-seed variance of PPG-only is of similar size to the effect. Seeds are not independent samples of participants, so the CI on the seed-mean understates uncertainty from only 3 seeds.
- The "ACC helps most under high motion" idea is not supported.
Figures: figures_a/.
