# Dataset Inventory

Status legend: **[doc]** = stated in paper/README; **[code]** = read from official source code; **[VERIFY]** = must be confirmed on actual files (automated check exists in `src/data/integrity.py`; result written to `results/reports/` by the Colab runner).

## A. Multi-site PPG

| Property | Value | Source |
|---|---|---|
| Host | https://huggingface.co/datasets/snowballlab/Multisite-PPG | [doc] |
| Code | https://github.com/jiayimaggieshao/wearable-ppg-dataset (cloned 2026-12-04, GPL-3.0) | [doc] |
| License | Data CC BY-NC 4.0; code GPL-3.0 | [doc] |
| Size | > 4 GB full; `sample_data/` contains P7, P8 only | [doc] |
| Participants | 20 (P1…P20) | [doc] [VERIFY] |
| Layout (windowed) | `ppg_windowed_data/<Px>/alignment_windows_<Px>_<Device>.npz` (participants_config docstring) or `alignment_windows_*_<Device>.npz` glob | [code] [VERIFY exact names] |
| Layout (raw) | `raw_data/<Px>/<Px>_<Role>_raw.npz`, `<Px>_polar_ecg_raw.npz` | [code] |
| Window NPZ keys | `t0_ms`, `t1_ms`, `ecg`, `ecg_valid_len`, `ppg_fs`, `ppg_ir`, `ppg_green`, `ppg_t_ms` (optional), `accel_x/y/z` (if present in IR channel file), `hr_gt`, `n_peaks` | [code: merge_alignment_windows_dual_channel.py] [VERIFY] |
| Window | 8 s, 1-s stride; 800 samples @ 100 Hz | [doc][code] |
| PPG / ACC fs | 100 Hz | [doc] [VERIFY via `ppg_fs` key] |
| ACC presence in windowed files | Copied only `if ak in ir` → may be absent | [code] [VERIFY] |
| Temperature in windowed files | Not among merged keys → likely absent from windowed release | [code] [VERIFY] |
| ECG | 130 Hz, sliced by timestamp; padded with `ecg_valid_len` | [doc][code] |
| Label | `hr_gt` = 60 / median RR from NeuroKit2 Pan-Tompkins; already QC-filtered | [doc] |
| Label calculated or supplied | Supplied in file (calculated by the authors) | [doc] |
| Normalization of windows | None in release; heuristics do detrend+bandpass at run time; DL does per-window z-score at run time | [code: preprocess.py, data_preprocess_ppg.py] |
| Whole-recording information in preprocessing | None found: filtering and normalisation are per window. ECG QC is per window. | [code] |
| Activity self-reports | Mentioned in paper; location in release unknown | [VERIFY] |
| Expected window counts | Earring 692,577; Ring 774,046; Watch 904,541; Necklace 904,550 | [doc] [VERIFY] |
| Sync caveat | Phone-clock alignment; adequate for window HR, not for PTT/PAT | [doc] |

## Storage (Colab)

```
/content/drive/MyDrive/quality_aware_ppg/
  datasets/multisite_ppg/        # snapshot_download target
  processed/  checkpoints/  experiment_logs/  results/  figures/  reports/
  manifest.json                  # file, size, sha1, source, download date
```
Raw data never enters the Git repository (`.gitignore` blocks `*.npz`, `*.mat`, `datasets/`).
