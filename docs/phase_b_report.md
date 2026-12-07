# Phase B — Label-free quality estimators for selective prediction

Estimators: composite SQI (mean z-score of SNR, template corr., plausible-IBI fraction, spectral concentration; training-fold z-stats), peak–FFT agreement, SNR, harmonic SNR (HSNR), template correlation, motion-only, random. HR models: classical hist-GBR residual (HR4), PPG+ACC CNN (**seed 0 only**), FFT heuristic. Windows used: 691,929 of 692,577 (99.91%) with all quantities finite. Within each participant, windows were ranked by each confidence score and the top-q retained so realized coverage is matched across estimators (100/90/80/75/70/60/50%). Participant is the unit; paired participant-level bootstrap 95% CIs; Wilcoxon with Holm correction within HR estimator. Primary: composite vs peak–FFT (AURC and matched-coverage retained MAE). Everything else (HSNR, learned error model, other pairs) is secondary/exploratory.

## AURC (participant mean; lower is better)
| HR estimator | composite | peak–FFT | SNR | HSNR | template | motion | random | learned err. |
|---|---|---|---|---|---|---|---|---|
| classical HR4 | 2.69 | 2.58 | 2.98 | 2.18 | 2.64 | 3.04 | 3.02 | – |
| CNN PPG+ACC s0 | 2.13 | 2.01 | 2.29 | 1.72 | 2.08 | 2.43 | 2.36 | – |
| FFT heuristic | 1.99 | 1.85 | 2.13 | 1.69 | 2.03 | 2.40 | 2.65 | 1.76 |

Median-over-participants AURC is much closer (e.g. HR4 composite 1.48 vs peak–FFT 1.58): the mean ordering is driven by a few high-error participants (P5, P2, P18; see figure).

## Primary: composite − peak–FFT
- AURC difference (positive = composite worse): classical +0.12 (CI −0.18, 0.49, Holm p 0.22); CNN +0.12 (−0.18, 0.51, p 0.20); FFT +0.14 (−0.07, 0.49, p 0.74). None significant: **peak–FFT does not demonstrably outperform composite SQI, and composite does not outperform it either** on AURC.
- Matched-coverage retained MAE (negative = composite better): classical −0.05 to −0.17 bpm, CNN −0.06 to −0.12 bpm at 90–60% coverage (Holm-significant at 90–70%, CIs exclude 0 at 90–70% for CNN); FFT ≈0 at all coverages. Composite is better in the 70–90% coverage regime for learned models, tied for the FFT estimator.

## Secondary / exploratory
- HSNR has the lowest AURC for every HR estimator (vs composite: CNN −0.41 CI −0.95,−0.07; FFT −0.30). It was added post hoc → hypothesis-generating, needs confirmation on held-out data.
- Learned error model (FFT estimator only, trained on training participants' errors): AURC 1.76 vs composite 1.99 (−0.22, CI −0.47,−0.07); not better than HSNR. Exploratory.
- Motion-only is no better than random for classical/CNN (CI spans 0).
- All quality estimators beat random in AURC except SNR/motion/template in some cases (see statistical_comparisons.csv).
- Validation-threshold safeguard (phase_b_validation_threshold_*.csv): thresholds fixed on training participants give realized coverage below target on unseen participants (e.g. composite/HR4 target 90% → 86%), with no participant left with zero retained windows. Matched-rank results above are the primary results; threshold-based deployment would need calibration.

## Limitations
CNN rows use seed-0 predictions only (seeds 1/2 not rerun through Phase B). 20 participants. Window-level ranking within participant is an oracle-coverage design (per-participant quantile), not a deployable fixed threshold. Multiple secondary comparisons; Holm applied only within HR estimator. Figures: figures_b/.
