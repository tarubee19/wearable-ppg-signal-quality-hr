# Data Dictionary

Source codes: **[code]** read from official repo · **[doc]** paper/README · **[VERIFY]** confirmed on real files by `run_batch1` (see `multisite_dataset_summary.json → keys_present`, `integrity_checks.csv`).

## Multi-site PPG — `alignment_windows_<Px>_<Device>.npz` (one per participant × device)

| Key | Shape | dtype (expected) | Meaning | Status |
|---|---|---|---|---|
| `t0_ms`, `t1_ms` | (W,) | float64 | Window start/end, epoch ms on phone clock | [code][VERIFY] |
| `ppg_green`, `ppg_ir` | (W, 800) | float | Raw (un-normalised) reflective PPG, 100 Hz | [code][VERIFY] |
| `ppg_fs` | () | float | PPG sampling rate | [code][VERIFY = 100] |
| `ppg_t_ms` | (W, 800) | float | Per-sample timestamps (optional) | [code][VERIFY presence] |
| `accel_x/y/z` | (W, 800) | float | Device accelerometer (optional, units unverified) | [code][VERIFY presence + units] |
| `ecg` | (W, Lmax) | float | Polar ECG sliced by time, 130 Hz, zero-padded | [code] |
| `ecg_valid_len` | (W,) | int | Valid ECG samples per window | [code] |
| `hr_gt` | (W,) | float | Reference HR (bpm) from ECG, already quality-filtered | [code][doc] |
| `n_peaks` | (W,) | int | ECG beats detected in window | [code] |

Derived per-window table (`window_summary.parquet`): participant, device, t0_ms, window_idx, `hr_ref_bpm`, all SQI columns (green and `ir_`-prefixed subset), motion features, heuristic `hr_fft_bpm` / `hr_peaks_bpm`, absolute errors, `sqi_composite`.

## PulseDB v2.0 — per-subject `Subj_Wins` struct array (MAT v7.3)

| Field | Shape per segment | Meaning | Used |
|---|---|---|---|
| `SubjectID` | str | pXXXXXX (source-specific ID) | ID (+ source digit → `Subj_Name`) |
| `CaseID` | scalar | Record within subject | temporal grouping |
| `SegmentID` | scalar | Temporal order within case | ordering |
| `T` | (1250,) | Absolute sample time in retrieved clip (v2.0) | gap measurement (calibration / trend) |
| `PPG_F` | (1250,) | PPG band-passed 0.5–8 Hz (Chebyshev-II), normalised | **primary input** |
| `PPG_Raw` | (1250,) | PPG min-max [0,1] per segment | ablation |
| `PPG_Record(_F)` | (1250,) | Non-normalised PPG (v2.0) | normalisation ablation |
| `ECG_F` | (1250,) | ECG 0.5–40 Hz | secondary comparison only |
| `ABP_Raw` | (1250,) | Arterial pressure, mmHg | label provenance check only — never an input |
| `SegSBP`, `SegDBP` | scalar | Segment-mean beat-wise SBP/DBP (mmHg) | **targets** |
| `ABP_Lag`, `PPG_ABP_Corr` | scalar | Lag-aligned PPG–ABP correlation (QC ≥ 0.9) | descriptive only (uses ABP → never as feature) |
| `Age`, `Gender`, `Height`, `Weight`, `BMI` | scalar | Demographics (H/W/BMI VitalDB only) | not used in primary models (D-005) |
