# Signal-Processing Report (Phase 2)

Status: **implemented and unit-tested on synthetic signals with known ground truth. Not yet run on real data.** Real-data figures and numbers are produced by `notebooks/00_colab_runner.ipynb` → `results/batch1/multisite_quality_report.html`. Nothing on this page reports real-data performance.

## 1. Pipeline (per 8-s window, no cross-window or label information)

| Step | Choice | Justification |
|---|---|---|
| Sampling rate | read from `ppg_fs` key; integrity check asserts 100 Hz | Paper Table 2; verified per file at run time |
| Missing / invalid | windows with non-finite PPG/ACC, flat green PPG, or `hr_gt` outside 30–210 bpm are excluded **and logged** (`exclusions.csv`) | Matches the official DL loader's range; nothing dropped silently |
| Detrend | linear, per window | Removes slow baseline drift before filtering |
| Band-pass | Butterworth, order 2, 0.7–3.5 Hz, `filtfilt` (zero-phase, effective order 4), scipy default odd-padding at edges | Identical to the official heuristic preprocessing → like-for-like baseline reproduction; band covers 42–210 bpm |
| Causality | zero-phase is **offline only**; `bandpass(..., causal=True)` gives a causal SOS variant | No real-time claim is made for zero-phase results |
| Peak detection | `find_peaks`, min distance 60/210 s, prominence ≥ 0.4 × (P95 − P5) | A 0.3 × IQR rule counted dicrotic waves as beats at ≤ 55 bpm (unit-test sweep 40–175 bpm); P95–P5 rule passed at all rates and two noise levels |
| IBI → HR | 60 / median of physiologically plausible IBIs (0.29–2.0 s) | Median tolerates one missed or extra beat |
| FFT HR | Hann, zero-pad 8192, peak in 0.5–3.0 Hz, parabolic interpolation, reject outside 30–180 bpm | Mirrors the official FFT baseline (Appendix B.2) |
| DL input | FFT-resample 800 → 200 (25 Hz) + per-window z-score, no band-pass | Exactly the official supervised pipeline. Note: paper text says "polyphase", the code uses `scipy.signal.resample` (FFT); we follow the code |

## 2. Signal-quality indices (all label-free — enforced by a unit test that inspects function signatures)

| Family | Features | Notes |
|---|---|---|
| SQI-1 SNR | `snr_db` (Xue et al. CHI'25: dominant 0.8–3 Hz bin / mean of other in-band bins), `snr_harmonic_db` (f0 and 2f0 bands vs rest of 0.5–5 Hz) | First matches the PPG Earring paper, so our earlobe SNRs are comparable to its reported 16.35 dB in-the-wild value (different hardware fs and window length — comparison only indicative) |
| SQI-2 Morphology | `template_corr` = mean Pearson r of each beat with the window's median beat | Beat half-width 0.4 × median IBI |
| SQI-3 Peak consistency | `ibi_cv`, `ibi_plausible_frac`, `amp_cv`, `n_beats`, `hr_peak_fft_diff` | Last one = agreement between two independent HR estimators, which is label-free |
| SQI-4 Spectral | `dom_freq_hz`, `spec_conc` (±0.15 Hz around f0 / 0.5–3.5 Hz), `spec_entropy` (normalised), `peak_ratio`, `xue_valid` (CHI'25 validity criteria 1–2) | "Second-highest peak" = second local maximum, not the adjacent leakage bin (bug caught by unit test) |
| SQI-5 Motion | `acc_mag_mean/std`, `acc_dyn_rms`, `acc_motion_power` (= paper §4.3 definition), `acc_dom_freq_hz`, `acc_band_power_frac` | ACC units must be verified on real files (g vs counts) |
| SQI-5b Cadence lock | `ppg_acc_freq_dist_hz`, `ppg_acc_coincident`, `acc_peak_conc` | **Added during the Batch 1 dry run** — see §3 |
| SQI-6 Temperature | `temp_mean`, `temp_slope` | The windowed release probably has no temperature key (it is not among the merged keys in the official code); the feature returns NaN if absent. Not assumed to help |
| Other | `skewness` (Elgendi; the SQI PulseDB uses), `ac_dc_ratio` (perfusion proxy) | |
| Composite | `sqi_composite` = mean z-score of `snr_db`, `template_corr`, `ibi_plausible_frac`, `spec_conc` | Batch 1 uses dataset-wide z-stats **descriptively**. Batch 2 refits them on training subjects per fold |

## 3. Dry-run observation that changed the design (synthetic data — mechanism, not a finding)

On the synthetic watch signal, error **rose** with the PPG-only composite SQI. Cause: a periodic motion artifact at walking cadence makes the PPG look clean and periodic, so SNR, spectral concentration and template correlation all rate it highly while its dominant frequency is the cadence, not the pulse. This "cadence lock" failure is well known for wrist PPG. A label-free detector was added: the distance between the PPG dominant frequency and the accelerometer dominant frequency, its double, or its half. **Implication for H1 and H3:** a PPG-only quality score may be non-monotone in motion-heavy data. Batch 2 therefore compares PPG-only, ACC-only and combined confidence scores for selective prediction. Whether this happens on real earlobe data, where motion is reported to be lower, is an open empirical question.

## 4. Verification performed

40 unit tests pass (`pytest`), including: HR recovery at 45–175 bpm (FFT < 1.5 bpm, peaks < 2 bpm error on clean signals); SQIs monotone in added noise; no label arguments in SQI functions; zero-phase filter shift ≤ 1 sample; per-window preprocessing independent of other windows; cadence-lock flagging. End-to-end dry run of `run_batch1` on 6 synthetic participants × 4 devices: all integrity checks pass, every report artifact is produced.

## 5. Figures produced on real data by the runner

Raw PPG, filtered PPG with detected peaks, and the spectrum with ECG-reference and PPG-estimate markers, for 2 random high-SQI, 2 random low-SQI and 2 random high-motion earring windows (seeded random draws from label-free strata — not hand-picked). Also: HR / SNR / ACC distributions by device; per-subject MAE across SQI, motion and cadence-distance quintiles.
