# Statistical analysis

- **Unit of inference:** the participant (n = 20). Window errors are aggregated to a per-participant MAE first, so the 692,577 windows are never treated as independent observations.
- **Confidence intervals:** participant bootstrap, 10,000 resamples of participants with replacement. These are CIs of the **mean** over participants, and medians are reported separately.
  - Note: an earlier summary paired the H1 median (−0.24) with this CI (−0.30 to −0.22); the CI belongs to the mean (−0.26).
- **Tests:** Wilcoxon signed-rank on per-participant values, either one-sample (H1 ρ) or paired (H1 terciles, H2, H3, H4).
- **Sign convention:**
  - H2 ΔMAE = MAE(PPG+ACC) − MAE(PPG), so negative values mean ACC helps; the CI −0.45 to −0.12 is on this scale.
  - The robustness tables report the improvement PPG − (PPG+ACC), which is positive when ACC helps.
- **Multiplicity:** Holm correction. The archived p-values in `results/source/hypothesis_tests.json` were adjusted over five tests from the original analysis run, so they are slightly conservative for H1–H4 alone; re-running `analyze_hr.py` adjusts over the four hypotheses.

  | Test | Holm-adjusted p |
  |---|---|
  | H1 | 9.5 × 10⁻⁶ |
  | H4 | 1.5 × 10⁻⁵ |
  | H2 | 1.9 × 10⁻⁴ |
  | H3 | 5.2 × 10⁻⁴ |

  The H2 and H3 p-values refer to their first criterion.
- **H4 understatement:** (3.03 − 1.94) / 3.03 = 36 % of the participant-disjoint error. Equivalently, the participant-disjoint error is 57 % higher than the random-window figure.
- **Robustness:**
  - **Training seeds:** three CNN training seeds, 0–2 (`results/robustness/phase_a_*`). These test robustness to training randomness only, not new participants.
  - **Quality estimators:** a quality-estimator comparison for selective prediction (`phase_b_*`, `phase_c_*`). It is secondary and uncorrected across estimators.
