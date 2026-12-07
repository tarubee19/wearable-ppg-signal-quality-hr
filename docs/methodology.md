# Methodology

## Data handling
- **Input:** the official windowed release of Multi-site PPG: 8-s windows at a 1-s stride, 800 samples at 100 Hz, green PPG, 3-axis ACC, and the reference HR `hr_gt` (60 / median RR from Pan–Tompkins on chest ECG, supplied by the dataset authors).
- **Integrity checks:** shapes, sampling rate, NaNs and label range (`src/data/integrity.py`). All 20 participants passed; counts match the dataset paper.
- **Normalisation:** filtering and normalisation are per window, so no whole-recording information is used.

## Signal processing (`src/signal/`)
- **Filtering:** linear detrend, then a 2nd-order zero-phase Butterworth band-pass at 0.7–3.5 Hz.
- **FFT HR:** Hann window, 8,192-point FFT, peak frequency in 0.5–3.0 Hz.
- **Peak-count HR:** systolic peaks with prominence 0.4 × (P95 − P5) and a minimum distance equivalent to 210 bpm. This threshold was chosen after a unit test showed that IQR-based thresholds counted dicrotic waves at ≤ 55 bpm.
- **Label-free SQIs:**
  - SNR (PPG-Earring definition);
  - harmonic SNR;
  - spectral concentration;
  - beat-template correlation;
  - fraction of plausible inter-beat intervals.
- **Composite SQI:** the equal-weight mean of the z-scores of SNR, template correlation, IBI plausibility and spectral concentration, each oriented so that higher means better. The z-statistics are refit on the training participants of each fold.
- **Motion:** dynamic ACC RMS. Motion terciles use quantiles from training participants.

## Models
- **Training-free:** FFT and peak counting.
- **Classical models** (scikit-learn defaults, not tuned):
  - model types: linear, ridge, random forest, histogram gradient boosting, and residual variants that predict a correction to the FFT HR;
  - feature sets: HR-1 PPG, HR-2 PPG+ACC, HR-3 PPG+SQI, HR-4 PPG+ACC+SQI;
  - **primary classical model:** gradient boosting residual on HR-4.
- **CNNs** (`src/models/cnn_hr.py`):
  - **CNN1D:** PPG resampled to 200 samples, 4 × [Conv-BN-ReLU-MaxPool] blocks (32–64–64–128 channels), global average pooling, then a fully connected layer.
  - **Two-branch CNN:** the same PPG branch plus a 3-channel ACC branch, concatenated before the output layer.
  - **Training:** L1 loss on standardised targets; Adam; early stopping on validation participants; per-epoch atomic checkpoints.

## Evaluation protocol
- **Cross-validation:** participant-disjoint 5-fold CV with seed 0 (`results/source/splits/hr_folds_Earring.json`).
- **Validation participants:** 3 participants per training pool serve as validation.
- **Coverage of participants:** every participant is tested exactly once and never seen in training. Disjointness is asserted by tests.
- **Selective prediction (H3):**
  - confidence = composite SQI, with peak–FFT agreement as an alternative;
  - cut-offs are quantiles of the confidence on validation participants;
  - realised test coverage is reported;
  - baseline: random rejection at matched coverage.
- **Leakage-sensitivity experiment (H4):** the same primary model is trained and tested on a random window split. Windows of the same person, often seconds apart, then appear in both train and test. This experiment is labelled as such in every table.
