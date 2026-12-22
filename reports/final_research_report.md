# Reliability-Aware Heart-Rate Estimation from Wearable Earlobe PPG: Signal Quality, Sensor Fusion, Selective Prediction and Participant-Independent Evaluation

*Computational research study; software only; not a medical device. Every number comes from `results/source/hypothesis_tests.json` or the robustness tables in `results/robustness/`, and `tests/test_results_integrity.py` checks the headline values against them.*

## Abstract

PPG sensors in jewellery-like wearables, such as an earring, make continuous monitoring unobtrusive, but their usefulness depends on knowing when an estimate can be trusted. We used the public Multi-site PPG dataset: 20 participants and 692,577 eight-second earring windows, with an ECG-derived reference heart rate. On it we tested four pre-registered hypotheses with participant-disjoint 5-fold cross-validation and participant-level inference.

- **H1 (supported).** A label-free composite signal-quality index (SQI) ranked HR error in every participant: mean per-participant Spearman ρ = −0.26 (95 % CI −0.30 to −0.22), 20/20 negative, Holm p = 9.5 × 10⁻⁶. Low-quality windows had 1.78 bpm higher error than high-quality ones (CI 0.72–2.96).
- **H2 (overall improvement supported).** Fusing accelerometer data with PPG in a two-branch CNN lowered participant error from 2.63 to 2.37 bpm (−10 %; CI −0.45 to −0.12; 19/20 participants improved; Holm p = 1.9 × 10⁻⁴). The gain was present at all motion levels but was not concentrated at high motion. Across three training seeds the mean gain was 0.18 bpm (CI 0.07–0.33).
- **H3 (retained-error criterion supported).** Withholding the lowest-quality windows, with thresholds learned only on validation participants, reduced the error of the reported estimates at 75 % coverage:
  - classical model: 3.03 → 2.39 bpm;
  - PPG CNN: 2.63 → 2.12 bpm;
  - fused CNN: 2.37 → 1.92 bpm.

  The AURC-versus-random criterion was not met.
- **H4 (supported).** Random-window evaluation reported 1.94 bpm, while the same model on unseen participants had 3.03 bpm. Random-window evaluation therefore understated error by 36 %.

Together, these results show a reliability-aware estimation strategy: estimate, score the signal quality, and report only when quality supports it. They also show that this strategy must be validated on unseen people.

## 1. Introduction and motivation

Real-world PPG is corrupted by motion, poor contact and ambient light. A useful wearable therefore needs more than an estimator. It needs to know when its estimate is reliable, to use complementary sensors to stay accurate during motion, and to be evaluated in a way that predicts performance for a new user.

This study asks these questions for heart rate on an earring PPG device. Heart rate has a dense, objective reference (chest ECG) in public earlobe data. **This study estimates heart rate only**.

**Related work (sources opened):**
- **Multi-site PPG** (Shao et al., 2026, arXiv:2605.17859): the in-the-wild dataset used here, with earring, ring, watch and necklace PPG plus an ECG reference. It reports earring HR MAE of about 2.3–2.4 bpm for deep models.
- **PPG Earring** (Xue et al., CHI 2025): a wireless smart earring. Its SNR and validity metrics inspired two of our SQIs.
- **Selective prediction and signal quality:** standard PPG SQI families (spectral concentration, template correlation, inter-beat-interval plausibility) and the known optimism of window-level splits caused by within-person temporal autocorrelation.

## 2. Data and preprocessing

| | |
|---|---|
| Dataset | Multi-site PPG, official windowed release (CC BY-NC 4.0; not redistributed) |
| Participants | 20 (P1–P20), in the wild |
| Earring windows | 692,577 valid 8-s windows, 1-s stride (192 h); per participant 9,689–110,045 |
| Signals | Green PPG, 3-axis ACC, 100 Hz (800 samples per window) |
| Reference | Window HR from chest ECG (130 Hz; 60 / median RR, Pan–Tompkins), supplied by the dataset authors; 83.1 ± 15.8 bpm (40–179) |
| Other sites (exploratory) | Ring 774,046 · Watch 904,541 · Necklace 904,550 windows |

All counts matched the dataset paper exactly. Preprocessing ran per window: linear detrend, then a 0.7–3.5 Hz zero-phase Butterworth band-pass.

## 3. Experimental design

- **Estimators:** FFT and systolic-peak counting (no training); classical regressors on PPG / PPG+ACC / PPG+SQI / PPG+ACC+SQI features (primary: gradient boosting correcting the FFT estimate, all features); a 1-D CNN on PPG; and a two-branch CNN on PPG and 3-axis ACC.
- **SQIs (label-free):**
  - SNR;
  - harmonic SNR;
  - spectral concentration;
  - beat-template correlation;
  - IBI plausibility.

  The **composite SQI** is the equal-weight mean of the z-scores of SNR, template correlation, IBI plausibility and spectral concentration. Its z-statistics are learned from training participants in each fold.
- **Validation:** participant-disjoint 5-fold CV (seed 0), with 3 validation participants inside each training pool. Every participant is tested once and never trained on.
- **Statistics:** per-participant MAE; 10,000-resample participant bootstrap CIs (of the mean); Wilcoxon signed-rank; Holm correction over the registered confirmatory tests.
- **Pre-registration:** hypotheses were registered on 2026-11-02, before any model was evaluated on real data. Amendments (H2 primary pair; H3 validation thresholds) are listed in the registry. The H3 amendment was recorded before any H3 result. The H2 amendment was recorded after the overall CNN ΔMAE had been seen and before the motion-stratified result, as stated in the amendment table. The registration is a dated record in this repository, not an independent registry entry.

## 4. Results

### Overall HR accuracy (earring, 20 unseen participants)

| Estimator | Mean participant MAE (bpm) | 95 % CI |
|---|---|---|
| Two-branch CNN (PPG + ACC) | **2.37** | 1.88–2.96 |
| CNN (PPG) | 2.63 | 2.07–3.28 |
| Peak counting (no training) | 2.60 | 2.08–3.22 |
| FFT (no training) | 2.67 | 2.16–3.26 |
| Random forest, PPG features | 2.68 | 2.05–3.40 |
| Gradient boosting (residual), PPG + ACC + SQI (primary classical) | 3.03 | 2.23–3.96 |

Pooled over windows, 92.6 % of the fused CNN's estimates were within 5 bpm of ECG. Overall accuracy (participant-mean MAE 2.63 bpm for the PPG-only CNN and 2.37 bpm for the fused CNN) is of the same order as the earring MAE of about 2.3–2.4 bpm that the dataset paper reports for deep models. The comparison is approximate, because the evaluation protocol and window set were not verified to match the paper's, and no improvement over the paper is claimed. The contributions are H1–H4.

### H1 — Signal quality predicts HR error: **SUPPORTED**

| Estimator | Mean ρ (95 % CI) | Median ρ | Participants with ρ < 0 | MAE low / medium / high SQI tercile (bpm) |
|---|---|---|---|---|
| Primary classical | −0.26 (−0.30, −0.22) | −0.24 | 20/20 | 4.21 / 2.30 / 2.43 |
| FFT | −0.27 (−0.30, −0.24) | −0.29 | 20/20 | 4.24 / 1.90 / 1.84 |
| CNN, PPG | −0.21 (−0.26, −0.17) | −0.22 | 19/20 | 3.63 / 2.05 / 2.14 |
| CNN, PPG + ACC | −0.24 (−0.27, −0.21) | −0.22 | 20/20 | 3.32 / 1.85 / 1.94 |

- **Primary test:** Wilcoxon p = 1.9 × 10⁻⁶ (Holm 9.5 × 10⁻⁶).
- **Low − high tercile:** +1.78 bpm (CI 0.72–2.96; 17/20; p = 7.1 × 10⁻⁴).

The relationship held for every estimator, including both deep models, so quality information is not made redundant by a stronger model. Most of the gain comes from identifying the worst third of windows; the medium and high terciles have similar error. *Interpretation:* label-free quality is a reliable, participant-consistent indicator of when an estimate should be trusted (Figure `figures/h1/h1_sqi_vs_hr_error.png`).

### H2 — Accelerometer fusion improves HR: **overall improvement SUPPORTED; motion-specific part not supported**

- **Primary comparison:** CNN versus two-branch CNN, same folds, seed 0. MAE fell from 2.63 to 2.37 bpm. Paired Δ = −0.26 bpm (−10.0 %; CI −0.45 to −0.12), with 19/20 participants improved; Wilcoxon p = 6.3 × 10⁻⁵ (Holm 1.9 × 10⁻⁴).
- **By motion tercile** (training-participant thresholds):

  | Motion tercile | Improvement (bpm) | 95 % CI | Participants improved |
  |---|---|---|---|
  | Low | 0.41 | 0.13–0.78 | 17/20 |
  | Medium | 0.21 | 0.10–0.36 | 16/20 |
  | High | 0.25 | 0.09–0.45 | 16/20 |

  High − low ΔΔ = +0.16 bpm (CI −0.15 to 0.53), so the gain was not larger under high motion.
- **Seed robustness:**

  | Seed | Improvement (bpm) | 95 % CI | Improved / worsened |
  |---|---|---|---|
  | 0 | 0.26 | 0.12–0.45 | 19/1 |
  | 1 | 0.02 | −0.04 to 0.09 | 10/10 |
  | 2 | 0.25 | 0.07–0.49 | 17/3 |
  | Mean of 3 | 0.18 (≈7 %) | 0.07–0.33 | p = 0.001 |

- **Classical models:** hand-crafted ACC features did not help them on the earring (gradient boosting 2.92 → 3.11 bpm).

*Interpretation:* learned multimodal fusion produced a measurable, participant-consistent reduction in person-level HR error. Its size depends on training randomness (one of three seeds showed no gain), and on this relatively low-motion site it is a general improvement rather than a motion-specific one (Figure `figures/h2/h2_accelerometer_fusion.png`).

### H3 — Quality-aware rejection improves retained-window accuracy: **retained-error criterion SUPPORTED; AURC criterion not met**

Cut-offs on the composite SQI were set from validation participants for target coverages of 90/80/70/60 %. At the 80 % target, realised test coverage was 75.3 %.

| Estimator | All windows | Retained at 75 % coverage | Paired Δ (95 % CI) | Improved | p | ΔAURC vs random (95 % CI) |
|---|---|---|---|---|---|---|
| Primary classical | 3.03 | **2.39** | −0.64 (−1.05, −0.29) | 19/20 | 2.6 × 10⁻⁴ (Holm 5.2 × 10⁻⁴) | −0.33 (−0.85, 0.24) |
| CNN, PPG | 2.63 | **2.12** | −0.51 (−0.73, −0.32) | 20/20 | 1.9 × 10⁻⁶ | −0.31 (−0.62, 0.14) |
| CNN, PPG + ACC | 2.37 | **1.92** | −0.45 (−0.66, −0.27) | 19/20 | 8.2 × 10⁻⁵ | −0.23 (−0.54, 0.22) |

Random rejection at the same coverage left error unchanged (3.03 / 2.63 / 2.37 bpm). That shows the gain comes from *which* windows are withheld, not from withholding windows as such. Over the whole curve, the AURC advantage over random rejection did not reach significance (CIs include 0), so the second registered criterion is not met.

**The trade-off is explicit:** at 75 % coverage, one in four windows produces no estimate. For continuous monitoring that is often acceptable, because consecutive windows overlap by 7 s, but it is a usability cost.

Robustness (Phases B/C):
- Composite SQI beat peak–FFT agreement at 70–90 % matched coverage in every CNN training seed.
- Harmonic SNR ranked best overall, but it was added post hoc and needs held-out confirmation.

*Interpretation:* quality-aware rejection lets the system avoid confidently reporting unreliable physiological estimates. Every estimator, including the best fused CNN, reached sub-2 bpm error on the windows it reported (Figure `figures/h3/h3_risk_coverage.png`).

### H4 — Participant-independent evaluation is more demanding: **SUPPORTED**

- **Setup:** the same primary classical model, trained and tested two ways.
- **Random-window split:** windows of each person end up in both train and test, often seconds apart and overlapping. Error was 1.94 bpm (CI 1.61–2.37).
- **Participant-disjoint CV:** 3.03 bpm (CI 2.23–3.94).
- **Difference:** +1.10 bpm (CI 0.42–1.93); 19/20 participants had higher error under participant-independent evaluation; p = 3.8 × 10⁻⁶ (Holm 1.5 × 10⁻⁵).
- **Size of the gap:** random-window evaluation understated error by 36 % of the true unseen-person error. The gap is concentrated in a few participants whose signals differ from everyone else's (P16 1.79 → 7.06 bpm; P18 1.43 → 5.83; P2 2.16 → 5.08).

*Interpretation:* participant-specific signal characteristics leak across a random split. Only participant-disjoint evaluation measures generalisation to a new wearer. This is a split comparison for one dataset and one model, not a universal leakage constant (Figure `figures/h4/h4_evaluation_protocol.png`).

### Exploratory: wearable sites

On the same protocol, the earring had the highest median SNR (12.6 dB) and by far the lowest error (FFT 2.67 bpm), compared with ring 11.94, watch 19.21 and necklace 22.35 bpm. Devices differ in hardware, contact and wear time, so these differences are not attributed to anatomy.

## 5. Discussion

The results support a reliability-aware view of wearable physiological estimation:
1. **Quality as a trust signal (H1).** Label-free signal quality tracks error within every person, so a device can attach a trust score to each estimate.
2. **Quality-aware rejection (H3).** Gating on that score reduces the error of what is reported by about 20 % at 75 % coverage. This is the error among the reported windows only (retained-window error was 0.45–0.64 bpm lower than full-coverage error across the three models); it is not directly comparable with full-coverage differences between models, such as the fusion gain of 0.26 bpm in seed 0.
3. **Fusion (H2).** Multimodal fusion adds a further, smaller and seed-dependent improvement.
4. **Participant-independent evaluation (H4).** All of this must be validated on unseen people, because random-window evaluation would have reported 36 % less error.

In this study, three practices follow from the results: a quality layer alongside the estimator, abstention as part of the output, and evaluation on participants the model has never seen.

## 6. Limitations

- **Participants:** only 20, so CIs are wide.
- **H2 depends on the seed:** the fusion gain varies by training seed.
- **Motion scale:** accelerometer units are undocumented, so motion terciles are relative.
- **AURC:** the H3 AURC advantage was not significant.
- **Scope of H4:** H4 compares two splits of one dataset and one model.
- **Site comparison:** confounded by hardware differences.
- **Reference:** a window median from ECG, adequate for HR but not for pulse timing.
- **Heart rate only:** no blood-pressure claims.

See `docs/limitations.md`.

## 7. Conclusion

On 692,577 earring PPG windows from 20 people, evaluated strictly on unseen participants:
- label-free signal quality predicted heart-rate error in every participant;
- quality-aware rejection improved the accuracy of reported estimates for every model, at 25 % reduced coverage;
- accelerometer fusion reduced person-level error for 19 of 20 participants;
- random-window evaluation understated error by 36 %.

## 8. Reproducibility statement

- **Code and pre-registration:** code, the pre-registration with amendments, the participant-disjoint split files and all result tables are in this repository.
- **Checks without the raw data:** `python -m pytest -q` runs 44 tests, covering signal processing, SQIs, splits, metrics, checkpointing, and an integrity check of every headline number. `python scripts/make_figures.py` regenerates all H1–H4 figures and summary tables from the verified results.
- **Full re-run:** requires the Multi-site PPG release (CC BY-NC 4.0), as described in `docs/reproducibility.md`.

## References

1. Shao J., Ye J., Liu S., Englhardt Z., Narayanswamy G., Iyer V., Xue Q. *Multi-site PPG: An In-the-Wild Physiological Dataset from Emerging Multi-site Wearables.* arXiv:2605.17859, 2026.
2. Xue Q., Nissanka D., Yan J.T., Wang R., Patel S., Iyer V. *PPG Earring: Wireless Smart Earring for Heart Health Monitoring.* CHI 2025.
