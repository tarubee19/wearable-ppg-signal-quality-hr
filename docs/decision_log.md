> Provenance note: the original project log; entries about PulseDB/BP concern a separate extension not included here.

# Research Decision Log

Format per entry: Decision · Reason · Alternatives considered · Evidence · Consequences.

---

### D-001 (2026-12-04) — Data access path: run on Google Colab, not in the authoring workspace
- **Decision:** The code is written and unit-tested in the authoring workspace on synthetic signals that mirror the real file schema. All real-data execution happens in a Colab runtime with persistent Google Drive storage.
- **Reason:** The authoring workspace's network allowlist blocks huggingface.co, Box, Google Drive downloads, Kaggle and VitalDB. Only GitHub (git) and PyPI are reachable.
- **Alternatives:** (a) route downloads through the user's browser — rejected, it would circumvent the network policy; (b) ask the user to upload ~4 GB + PulseDB to the chat — impractical.
- **Evidence:** HTTP probes returned connection failures for all data hosts; `git clone` of both official repos succeeded.
- **Consequences:** Batch 1 integrity checks, dataset summaries and quality reports for *real* data are produced by `notebooks/00_colab_runner.ipynb`, not by this workspace. No real-data numbers appear anywhere until that notebook runs.

### D-002 — Use the official 8-s / 1-s-stride windowed release as the primary HR input
- **Reason:** Matches the dataset paper's benchmarks (enables baseline reproduction); labels already ECG-QC'd.
- **Alternatives:** Re-window from raw data with the official `prepare_windowed_dataset` pipeline (kept as an option for non-overlapping windows).
- **Evidence:** Paper §3.3.2, Appendix B.1; repo `prepare_windowed_dataset/config.py` (`ALIGNMENT_WINDOW_SEC=8.0`, `ALIGNMENT_WINDOW_STRIDE_SEC=1.0`).
- **Consequences:** Adjacent windows share 7/8 of samples → windows are strongly dependent. Hence (i) all inference is at subject level, (ii) any within-subject split (calibration, random-window leakage test) must insert a temporal gap ≥ 8 s.

### D-003 — Primary HR protocol: subject-wise 5-fold GroupKFold with an inner subject-wise validation split; LOSO as the reproduction protocol
- **Reason:** Spec requires subject-wise primary evaluation with disjoint train/val/test participants.
- **Evidence found in official code:** `model_baselines/data_preprocess/data_preprocess_utils.train_val_split` performs a *random window-level* 80/20 train/validation split within the 19 training participants (`train_test_split(..., test_size=0.2, random_state=0)`). With 1-s stride, validation windows overlap training windows by up to 7 s, so early stopping uses a leaky validation signal. The held-out LOSO test subject is still clean.
- **Consequences:** Our reproduction (Phase 3) runs the official protocol as-is *and* a variant with subject-wise validation; the difference is reported, not hidden.

### D-004 — PulseDB: do not use the official Train / CalBased split for the primary BP result
- **Reason:** In PulseDB the official *Training* and *Calibration-based testing* subsets share the same 2,506 subjects (PulseDB paper, subset definitions). That is subject overlap, violating our strict subject-wise requirement.
- **Decision:** Build our own subject-wise 70/15/15 split over subject IDs (GroupShuffleSplit, seed 0) from per-subject segment files. The official *Calibration-free* subset (279 subjects disjoint from training) is used only as a secondary comparison to the paper.
- **Consequences:** Our numbers are not directly comparable to papers that report on CalBased; this is stated in the report.

### D-005 — PulseDB input channel: PPG_F only for primary models
- **Reason:** Target application is an earlobe PPG wearable; ECG would not be available.
- **Note:** The official baseline ResNet uses ECG+PPG (2 channels); our reproduction comparison therefore uses an ECG+PPG secondary run, clearly labelled.

### D-006 — Signal-quality indices are computed without labels
- SQIs use only the PPG/ACC window. Reference HR is never used to define "good quality". Thresholds for SQI groups and motion bins are fit on training subjects only.

### D-007 — Package name `src/signal/`
- Kept to match the specified layout. It does not shadow the stdlib `signal` module because it is always imported as `src.signal`.

### D-008 — PyTorch from PyPI
- The PyTorch CPU wheel index was blocked in the authoring workspace; the PyPI wheel (CUDA build, running on CPU here) was used. In Colab the preinstalled torch is used. Versions are recorded at runtime in `results/reports/environment_<date>.json`.

### D-009 (2026-12-04) — Raw data on Colab local disk, not Google Drive
- **Decision:** Multi-site PPG windowed data (5.38 GB) lives on the Colab VM disk (`/content/data`); only code-derived artefacts (feature caches, summaries, figures, logs) go to Drive.
- **Reason:** The user's Drive had 8.4 GB free of 30 GB (shared with Gmail). The windowed release (5.38 GB) plus the sample (1.42 GB) would have left about 1.6 GB.
- **Consequences:** If the runtime is recycled, the data must be re-downloaded (~2 min from Hugging Face). Feature caches persist on Drive, so finished participants are not recomputed. A 2.1 GB partial download was moved off Drive; Drive keeps it in Bin until the user empties it.

### D-010 — Feature extraction optimised before the full run
- First real-data timing: ~20 windows/s per worker → ~7 h projected for all devices on a 2-CPU runtime. Profiling showed filter design rebuilt per call, double filtering, and slow scipy.stats wrappers.
- Fix: cached filter design, one vectorised `filtfilt` per participant, numpy moments, vectorised template correlation → 5.6× faster locally. Outputs are identical to the previous implementation to 1e-10 (checked on 127 windows, all 42 columns).

### D-011 — PulseDB access via a Drive shortcut to the public folder
- A shortcut to the public `Segment_Files` folder was added to My Drive (shortcuts use no quota). Colab reads per-subject .mat files through the Drive mount.

### Open verification items raised by the first real data (P1 earring)
- **Accelerometer units:** median |acc| = 1.54 and median dynamic RMS = 0.27 at mostly-rest. That does not look like units of g (expected ≈ 1.0 and ≪ 0.1 at rest). Units must be confirmed from the firmware/repo before any absolute motion thresholds are used. Motion bins use within-training quantiles, so H2/HR-6 do not depend on units.
- **IR vs green:** FFT HR on IR PPG MAE 8.70 bpm vs 1.73 bpm on green for P1. That contrasts with the CHI'25 lab finding that IR ≈ green at the earlobe. Possible causes: sensor LED settings in this dataset, IR more sensitive to motion in the wild. Examine across all participants.

## D-012 (2026-12-04) — Batch 2 analysis and BP pipeline
- `analyze_hr.py` reuses saved predictions only (no retraining). CNN numbers are recomputed from `cnn_pred_*.parquet`, not copied from earlier reports.
- `run_bp.py` uses 25 MIMIC + 25 VitalDB subjects (first files alphabetically, not chosen by label). PPG morphology features (template beat, widths, APG ratios) + label-free SQIs; optional age/sex feature set reported separately.
- BP-3 CNN runs on CPU: 10 s PPG_F decimated 125→62.5 Hz (signal is already band-limited to 0.5–8 Hz), training capped at 1,500 evenly spaced segments per subject, early stopping on validation subjects (patience 5), per-epoch atomic checkpoints. No GPU needed for this size.
- Official PulseDB Train/CalBased overlap is not re-checked from the Info files (not downloaded); per the PulseDB paper, CalBased subsets share subjects with training by design, which is why our own subject-wise split is used.
