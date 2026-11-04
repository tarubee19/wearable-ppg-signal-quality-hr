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
