# Phase C: Phase B selective-prediction analysis for PPG+ACC CNN seeds 1 and 2

Date: 2026-12-06. Compute: Colab CPU runtime, 1.7 min wall clock (no GPU, no training).

## What was run
- **HR model:** two-branch PPG+ACC CNN, stored window-level predictions of training seeds 1 and 2 from Phase A. Seed 0 was recomputed with the same script as a consistency check.
- **Unchanged inputs:** no model was retrained, and splits, model configurations and hypotheses are unchanged. The window summary and fold registry are cached Phase B inputs.
- **Quality estimators:** composite SQI, peak–FFT agreement, HSNR (**exploratory, added post hoc in Phase B**) and random rejection (mean of 50 permutations). All are label-free. The composite SQI is standardized with each fold's training-participant statistics, exactly as in Phase B.
- **Windows:** the same Phase B common window set, 691,929 earring windows and 20 unseen participants. Seeds 1 and 2 had finite predictions for every window, so no window was dropped.
- **Method:** unchanged from Phase B. Each participant's windows are ranked by confidence, and the top 100/90/80/75/70/60/50% are retained, so realized coverage is identical across estimators (within 0.0001). AURC is the trapezoid area of the participant's risk-coverage curve.
- **Statistics:** paired participant-level differences with 10,000-resample participant bootstrap 95% CIs and Wilcoxon signed-rank tests, with Holm correction within each comparison family (AURC plus 6 coverages) for each seed.
- **Seed-mean result:** descriptive only, computed per participant as the mean over seeds 0–2 (n = 20). Seeds are not independent participant samples, so its CI reflects participant variability only.

**Seed-0 consistency check:** the recomputed seed-0 retained MAE and AURC match Phase B exactly for composite, peak–FFT and HSNR. Random rejection differs by at most 0.001 bpm because of its random permutations. The Phase B seed-0 files remain the reference.

**Independent verification:** `../verify_c.py` recomputes the AURC ranks, key differences and CIs from the participant-level CSVs with a separate bootstrap, and agrees to about 0.005 bpm.

## AURC (participant mean, bpm; lower is better)
| Estimator | seed 0 | seed 1 | seed 2 | rank (all seeds) |
|---|---|---|---|---|
| HSNR (exploratory) | 1.72 | 1.71 | 1.67 | 1 |
| peak–FFT | 2.01 | 2.02 | 1.96 | 2 |
| composite SQI | 2.13 | 2.11 | 2.04 | 3 |
| random | 2.36 | 2.37 | 2.29 | 4 |

The median AURC follows the same order for HSNR (lowest) and random (highest), but places composite (1.31–1.40) ahead of peak–FFT (1.46–1.51). Per participant, HSNR had the lowest AURC for 17, 18 and 19 of 20 participants in seeds 0, 1 and 2.

## Retained MAE at matched coverage (participant mean, bpm)
| Coverage | composite s0/s1/s2 | peak–FFT s0/s1/s2 | HSNR s0/s1/s2 | random s0/s1/s2 |
|---|---|---|---|---|
| 100% | 2.36 / 2.37 / 2.29 | same | same | same |
| 90% | 2.03 / 2.03 / 1.98 | 2.09 / 2.09 / 2.03 | 2.01 / 2.01 / 1.95 | 2.36 / 2.37 / 2.29 |
| 80% | 1.92 / 1.92 / 1.88 | 2.03 / 2.03 / 1.98 | 1.88 / 1.88 / 1.82 | 2.36 / 2.37 / 2.29 |
| 70% | 1.89 / 1.88 / 1.83 | 2.01 / 2.01 / 1.96 | 1.80 / 1.80 / 1.75 | 2.36 / 2.37 / 2.29 |
| 50% | 1.90 / 1.90 / 1.85 | 1.99 / 1.99 / 1.94 | 1.69 / 1.68 / 1.64 | 2.36 / 2.37 / 2.29 |

Full tables for every coverage: `phase_c_cnn_seed1.csv`, `phase_c_cnn_seed2.csv` and `phase_c_estimator_summary_all_seeds.csv`. They include rejected MAE and the number of participants improved against full coverage and against random.

## Key paired differences (first − second; negative means the first estimator is better)
**Peak–FFT − composite** (primary comparison carried over from Phase B):

| | seed 0 | seed 1 | seed 2 | seed mean (descriptive) |
|---|---|---|---|---|
| AURC | −0.12 [−0.51, 0.18] | −0.09 [−0.47, 0.21] | −0.08 [−0.45, 0.21] | −0.10 [−0.47, 0.20] |
| 90% | +0.06 [0.01, 0.13] | +0.06 [0.00, 0.12] | +0.06 [−0.00, 0.13] | +0.06 |
| 80% | +0.11 [0.03, 0.23] | +0.11 [0.03, 0.23] | +0.10 [0.02, 0.23] | +0.11 |
| 70% | +0.12 [0.03, 0.26] | +0.13 [0.04, 0.26] | +0.12 [0.03, 0.26] | +0.12 |
| 50% | +0.09 [−0.07, 0.26] | +0.10 [−0.06, 0.28] | +0.09 [−0.07, 0.28] | +0.09 |

At every coverage from 50% to 90%, composite had the lower retained MAE for 17–19 of 20 participants. Holm p ≤ 0.03 at 70–90% coverage in every seed.

**HSNR − composite** (exploratory):

| | seed 0 | seed 1 | seed 2 | seed mean (descriptive) |
|---|---|---|---|---|
| AURC | −0.41 [−0.95, −0.07] | −0.40 [−0.93, −0.08] | −0.37 [−0.87, −0.07] | −0.39 [−0.91, −0.07] |
| 90% | −0.02 [−0.05, 0.01] | −0.02 [−0.05, 0.01] | −0.02 [−0.05, 0.00] | −0.02 |
| 80% | −0.05 [−0.11, −0.00] | −0.05 [−0.11, 0.01] | −0.05 [−0.12, −0.01] | −0.05 |
| 70% | −0.08 [−0.20, −0.01] | −0.08 [−0.20, −0.01] | −0.09 [−0.20, −0.01] | −0.08 |
| 50% | −0.21 [−0.47, −0.06] | −0.22 [−0.47, −0.07] | −0.20 [−0.46, −0.06] | −0.21 |

HSNR had the lower AURC for 18, 19 and 20 of 20 participants. However, **P2 and P14 contribute 77–79% of the mean AURC advantage**:
- The median AURC difference is only −0.05 to −0.06 bpm.
- Excluding P2 and P14, the mean is −0.09 bpm.
- At 70% coverage excluding P2 and P14, the mean is −0.04 bpm, with 14–16 of 18 participants better.

**Every estimator − random:**
- **Composite:** retained MAE is 0.32–0.50 bpm lower at 90–50% coverage, all CIs exclude 0, and 18–20 of 20 participants improve. The mean AURC difference (−0.23 to −0.26) has a CI spanning 0 because a few participants have heavy-tailed errors; 17–18 of 20 participants still have a lower AURC.
- **Peak–FFT:** AURC is 0.33–0.36 lower (CI excludes 0).
- **HSNR:** AURC is 0.62–0.66 lower (CI excludes 0), and all 20 participants improve at every coverage.

## Answers
- **Does the HSNR ranking persist across seeds?** Yes. HSNR has the lowest mean AURC and the lowest retained MAE at every coverage from 90% to 50% in all three seeds, and the estimator ranking is identical in every seed.
- **Is the HSNR advantage seed-dependent?** No. Across seeds its size varies by at most 0.044 bpm (AURC) and 0.012 bpm (retained MAE), far less than the participant-level uncertainty. However, it is concentrated in two participants (P2, P14) and is small for the typical participant. It also remains exploratory: HSNR was chosen after seeing the seed-0 data, and the same 20 participants are reused, so this is not independent confirmation.
- **Does composite SQI remain stronger than peak–FFT at matched coverage?** Yes, in every seed at 70–90% coverage (+0.06 to +0.13 bpm, CIs exclude 0, Holm-significant), and directionally at 50–60%. On mean AURC, peak–FFT looks better because of P2 and P14, but the difference is not significant in any seed.
- **Do the selective-prediction conclusions remain unchanged?** Yes. Label-free rejection lowers retained error relative to random in every seed (H3 retained-error criterion), and the composite-vs-random AURC result is unchanged from Phase B (directionally better, CI spans 0). The CNN training seed barely changes any selective-prediction result; seed-to-seed differences are 0.003–0.04 bpm.

## Limitations (20-participant sample)
- **Small sample:** only 20 participants. The bootstrap CIs are wide, and mean AURC is driven by 2–3 high-error participants (P2, P14, P5), so medians and matched-coverage results are more representative of a typical participant.
- **Seed replicates are not independent evidence:** seeds 1 and 2 reuse the same participants, windows and quality features; only the CNN predictions change. Agreement across seeds shows robustness to CNN training randomness, not generalization to new people, so no independent participant-level confirmation is claimed.
- **HSNR is exploratory:** it was selected post hoc on these same participants, so a held-out cohort or a different dataset is needed to confirm it.
- **Oracle coverage:** matched coverage uses per-participant quantiles. A deployable fixed threshold under-covers on unseen participants (Phase B).
- **Multiple comparisons:** Holm correction is applied within each comparison family per seed, not across all families and seeds.

## Files (this folder)
- **Requested deliverables:**
  - `phase_c_cnn_seed1.csv`, `phase_c_cnn_seed2.csv`
  - `phase_c_paired_comparisons.csv` (seeds 0, 1, 2 and the descriptive seed mean)
  - `phase_c_risk_coverage_curves.csv` (participant level)
  - `phase_c_figures/`
  - `phase_c_report.md`
- **Supporting files:**
  - `phase_c_aurc_participant.csv`
  - `phase_c_seed_consistency.csv`
  - `phase_c_participant_rank_summary.csv`
  - `phase_c_estimator_summary_all_seeds.csv`
  - `intermediate/` (per-seed checkpoints and the seed-0 check)
  - `phase_c_experiment_log.md`, `log_phase_c.txt`
- **Large file kept on Drive only:** the window-set parquet, at `quality_aware_ppg/phase_a_b_results/phase_c/intermediate/`.
- **Code:** `src/experiments/phase_c.py` (sha1 d1ca992e).
- **Reproduce:** `python -m src.experiments.phase_c --batch2 results/batch2 --cnn-runs phase_a_b_results/cnn_runs --window-summary results/batch1/window_summary.parquet --out phase_a_b_results/phase_c`
