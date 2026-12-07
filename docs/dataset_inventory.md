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

## B. PulseDB v2.0

| Property | Value | Source |
|---|---|---|
| Code | https://github.com/pulselabteam/PulseDB (cloned 2026-12-04) | [doc] |
| Data hosts | Box, Google Drive, OneDrive (per-subject .mat files); VitalDB-only supplementary subsets on Kaggle | [doc] |
| License | PulseDB_MIMIC: ODbL 1.0 / DbCL; PulseDB_Vital + Info files: CC BY-NC-SA 4.0 | [doc] |
| Credentialing | None required for PulseDB itself (derived data redistributed under the licenses above); no PhysioNet login needed | [doc] |
| Subjects / segments | 5,361 / 5,245,454 | [doc] |
| File format | One MAT v7.3 (HDF5) file per subject; 1-D struct array `Subj_Wins` | [doc][code: Generate_Subsets.m] |
| Segment | 10 s, non-overlapping, 125 Hz → 1,250 samples | [doc] [VERIFY] |
| Signal fields | `ECG_Raw`, `PPG_Raw` (min-max [0,1] per segment), `ABP_Raw` (mmHg), `ECG_F`, `PPG_F`, `ABP_F`; v2.0 adds `T`, `ECG_Record`, `PPG_Record`, `ECG_Record_F`, `PPG_Record_F` | [doc] |
| Labels | `SegSBP`, `SegDBP` = mean of beat-wise ABP peaks / troughs in the same 10-s segment | [doc] |
| IDs / ordering | `SubjectID` (pXXXXXX), `CaseID` (record), `SegmentID` (temporal order within a case); `T` = absolute sample time within the retrieved clip | [doc] |
| Consecutive segments? | Ordered by `SegmentID` within `CaseID`, but bad-quality segments were removed → gaps; use `T` to measure real time gaps | [doc] [VERIFY] |
| Demographics | Age, Gender; Height/Weight/BMI only for VitalDB | [doc] |
| QC applied upstream | flatline/saturation, ≥1 cycle, PPG skewness ≥ 0, PPG–ABP r ≥ 0.9 | [doc] |
| Official split | Train ↔ CalBased share subjects; CalFree disjoint (279 subj) | [doc] — see decision D-004 |
| Download plan | Phase 1: 50 subjects (25 MIMIC + 25 Vital) for pipeline validation → Phase 5: 500–1,000 subjects within Colab/Drive budget | — |

## Storage (Colab)

```
/content/drive/MyDrive/quality_aware_ppg/
  datasets/multisite_ppg/        # snapshot_download target
  datasets/pulsedb/              # per-subject .mat files
  processed/  checkpoints/  experiment_logs/  results/  figures/  reports/
  manifest.json                  # file, size, sha1, source, download date
```
Raw data never enters the Git repository (`.gitignore` blocks `*.npz`, `*.mat`, `datasets/`).
