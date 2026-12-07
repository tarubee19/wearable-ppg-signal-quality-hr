> **Provenance note (2026-12-07):** this is the original, unedited registry of the full project. Rows H5/H6 and the PulseDB-related amendments belong to a separate blood-pressure extension that is **not** part of this repository.

# Hypothesis Registry (pre-registered)

**Registration date:** 2026-12-04, before any model was evaluated on real data.
**Status of evaluation:** no hypothesis has been tested yet — Batch 1 contains no model results.
**Change rule:** any later change to a hypothesis, its test, or its decision threshold is appended to the *Amendments* table below with date and reason; the original text is never edited.

All tests use the subject (participant) as the unit of analysis. Window-level errors are first aggregated to a per-subject MAE; inference is then over subjects. 95% CIs come from participant-level bootstrap (10,000 resamples of subjects with replacement). With ~20 Multi-site PPG participants, power is low: a non-significant result is reported as "not supported / inconclusive", never as "no effect".

| ID | Hypothesis | Operational test | Supported if | Type |
|----|-----------|------------------|--------------|------|
| H1 | Lower PPG signal quality is associated with higher HR error. | Within each test subject, Spearman ρ between a label-free composite SQI and absolute HR error (window level), then one-sample Wilcoxon over subjects' ρ; also MAE by SQI tercile (tercile edges fit on training subjects only). | Median per-subject ρ < 0 with bootstrap 95% CI excluding 0, **and** low-SQI tercile MAE > high-SQI tercile MAE with CI on the paired difference excluding 0. | Confirmatory |
| H2 | Adding accelerometer input improves HR estimation vs PPG-only, especially under higher motion. | Same architecture, same folds and seeds; paired per-subject ΔMAE = MAE(PPG+ACC) − MAE(PPG). Motion bins defined from training-subject quantiles of dynamic acceleration RMS. | Overall: mean ΔMAE < 0 with CI excluding 0. "Especially at higher motion": ΔMAE in high-motion bin more negative than in low-motion bin (paired CI on difference excludes 0). | Confirmatory (prior evidence from the dataset paper for the earring suggests a small or null effect — a null result is plausible and will be reported). |
| H3 | Rejecting low-quality windows lowers error among retained windows at reduced coverage. | Rank test windows by a confidence score computed without labels (SQI and/or predictive uncertainty), thresholds set on validation subjects; report retained MAE at 100/90/80/70/60 % coverage and AURC. Compared against a random-rejection baseline. | Retained MAE at 80 % coverage < MAE at 100 % with paired subject-level CI excluding 0, **and** AURC lower than random rejection. | Confirmatory |
| H4 | Subject-independent evaluation gives worse error than evaluation with subject overlap. | Same model trained (a) with subject-wise grouped CV and (b) with a random window split (clearly labelled leakage-sensitivity experiment). | MAE(a) > MAE(b). | Confirmatory, expected (positive control for leakage) |
| H5 | Limited, properly separated calibration from an unseen subject can improve BP estimation for that subject. | Bias correction using k ∈ {1,5,10} temporally earlier windows; evaluated on strictly later windows of the same test subject. | Per-subject ΔMAE (after − before) < 0 for SBP with CI excluding 0 at k = 5; report counts of subjects improved / worsened / unchanged (|Δ| < 0.5 mmHg). | Confirmatory |
| H6 | A model trained on BP change may generalize differently from an absolute-BP model. | Compare ΔSBP/ΔDBP MAE and directional accuracy of change models vs (i) zero-change baseline and (ii) differencing the absolute model's predictions. | Exploratory — no decision threshold; results described only. | Exploratory |

## Pre-specified analysis choices (fixed now)

- HR primary metric: MAE (bpm). MAPE is not used as a primary metric.
- BP primary metric: MAE (mmHg), reported with ME ± SD for comparability with the literature.
- Directional-change threshold for H6: |ΔSBP| ≥ 5 mmHg and |ΔDBP| ≥ 3 mmHg, chosen a priori from typical cuff measurement resolution — **not** tuned on any data.
- Random seeds: 3 seeds (0, 1, 2) per deep model where compute allows; seed 0 only otherwise (documented).
- Multiple comparisons: H1–H5 are five primary tests; Holm correction is reported alongside raw p-values.

## Amendments

| Date | Hypothesis | Change | Reason | Made before/after seeing results |
|------|-----------|--------|--------|----------------------------------|
| 2026-12-04 | H2 | Primary deep comparison = CNN1D vs TwoBranchCNN (same folds, seed 0); classical hist_gbr_resid HR-1 vs HR-2 reported as secondary. Motion bins: training-subject terciles of dynamic ACC RMS. | Deep pair was the first H2 comparison run; fixing it as primary avoids choosing post hoc among classical models. | Before analysis script was run on real data (CNN overall ΔMAE already seen; motion-stratified result not seen). |
| 2026-12-04 | H3 | Validation-set SQI quantiles give the cut-offs for 90/80/70/60 % target coverage; realized test coverage is reported. Random-rejection and estimator-agreement (|HR_peaks − HR_FFT|) baselines added. Primary model: hist_gbr_resid (HR-4 features). | Spec requires thresholds from training/validation data only. | Before seeing any H3 result. |
| 2026-12-04 | H5 | Calibration pool = ranks 0–9 (temporal order within subject); evaluation = fixed set of segments with rank ≥ 40 (≥ 30-segment gap) so every k is scored on identical segments; subjects with < 50 segments excluded. Primary model BP-2 ppg hist_gbr. Supplementary: same analysis on 5-fold subject-wise CV (all 50 subjects tested), because the 70/15/15 split leaves only ~7 test subjects. | Make "strictly later windows" concrete; the primary split alone is under-powered. | Before any BP model was run. |
| 2026-12-04 | H6 | Reference segment = rank 0; change targets for ranks ≥ 40; change models trained on random within-subject (r < t) pairs of training subjects with inputs [f_t − f_r, f_r]. | Operationalise the exploratory comparison. | Before any BP model was run. |
| 2026-12-04 | Site comparison | The spec's "HR-5 wearable-site comparison" is reported as an exploratory RQ, not as H4. H4 keeps its registered meaning (subject-wise vs subject-overlap evaluation). | Avoid redefining a pre-registered hypothesis. | Before results. |

## Outcomes (recorded 2026-12-05, after all analyses; criteria unchanged)

| ID | Outcome | Evidence (see `results/tables/hypothesis_tests.json`, `BP_calibration_summary.csv`, `Trend_summary.csv`) |
|----|---------|-----|
| H1 | Supported | median per-subject ρ = −0.24 (CI −0.30 to −0.22), 20/20 negative; low − high SQI tercile MAE +1.78 bpm (CI 0.72–2.96); Holm p = 9.5e-6 |
| H2 | Partly supported | CNN ΔMAE −0.26 bpm (CI −0.45 to −0.12), 19/20; high − low motion ΔΔ +0.16 (CI −0.15 to 0.53) → motion part not supported; classical ACC features no gain |
| H3 | Partly supported | 80% target (realised 75%) ΔMAE −0.64 bpm (CI −1.05 to −0.29); ΔAURC vs random −0.33 (CI −0.85 to 0.24) → second criterion not met |
| H4 | Supported | subject-wise 3.03 vs random-window 1.94 bpm; Δ +1.10 (CI 0.42–1.93) |
| H5 | Not supported | GBR SBP k=5, 70/15/15: ΔMAE −2.0 mmHg (CI −17.3 to 10.4), p = 0.81; 5-fold +0.5 (CI −4.2 to 5.1) |
| H6 | Exploratory, inconclusive | 5-fold change model 17.3 vs zero-change 19.6 mmHg (ΔSBP); primary split no difference |
