# Reproducibility

| Level | Data needed | Command | Time |
|---|---|---|---|
| Tests | none | `python -m pytest -q` (44 tests) | < 1 min |
| Figures and summary tables from verified results | none | `python scripts/make_figures.py` | seconds |
| Full pipeline | Multi-site PPG windowed release (CC BY-NC 4.0) in `$DATA/multisite_ppg/ppg_windowed_data` | `src.experiments.run_batch1` → `run_hr_classical` → `run_hr_cnn` → `analyze_hr` → `phase_ab` / `phase_c` | hours; CNNs need a GPU |

- **Environment:** `requirements.txt` was verified with Python 3.13. Colab pins are in `requirements-colab.txt`.
- **Seeds:** CV split seed 0; CNN seeds 0, 1 and 2; bootstrap seed 0.
- **Resumability:** CNN training checkpoints every epoch, atomically; a crash and resume was verified. Feature tables are cached per participant and device.
- **Integrity:** `tests/test_results_integrity.py` checks every headline number against `results/source/hypothesis_tests.json`, and checks that the saved splits are participant-disjoint.
- **Original run history:** `decision_log.md`, `phase_a_report.md`, `phase_b_report.md` and `phase_c_report.md`. The decision log also covers the separate BP extension.
