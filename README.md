# Reliability-Aware Heart-Rate Estimation from Wearable Earlobe PPG

**Signal quality, accelerometer fusion, quality-aware rejection and participant-independent evaluation — tested on 692,577 windows from 20 people wearing a PPG earring.**

![Overview of H1–H4](figures/overview/overview_h1_h4.png)

## Abstract

Wearable photoplethysmography (PPG) is easy to wear but its accuracy depends on signal quality, motion and on how a model is evaluated. Using the public **Multi-site PPG** dataset (20 participants, 692,577 eight-second earring windows, ECG-derived reference heart rate), this study pre-registered and tested four hypotheses about making wearable heart-rate (HR) estimation *reliable*, with every participant held out from training and all inference done at the participant level.

- **H1 — Signal quality predicts error (supported).** A label-free composite signal-quality index (SQI) was negatively correlated with HR error in **20/20 participants** (mean per-participant Spearman ρ = **−0.26**, 95 % CI −0.30 to −0.22; Holm p = 9.5 × 10⁻⁶). Low-quality windows had **+1.78 bpm** higher error than high-quality windows (CI 0.72–2.96).
- **H2 — Accelerometer fusion improves HR (overall improvement supported).** A two-branch PPG + accelerometer CNN reduced participant error from **2.63 to 2.37 bpm** (−0.26 bpm, −10 %; CI −0.45 to −0.12; **19/20 participants improved**; Holm p = 1.9 × 10⁻⁴). The gain appeared in every motion tercile, but was not larger at high motion, so the "especially under motion" part of the hypothesis was not supported. Across three training seeds the mean gain was 0.18 bpm (CI 0.07–0.33).
- **H3 — Quality-aware rejection improves the estimates that are reported (retained-error criterion supported).** Abstaining on the lowest-quality ~25 % of windows (thresholds fixed on validation participants) lowered retained-window error for every model: classical **3.03 → 2.39 bpm**, PPG CNN **2.63 → 2.12 bpm**, fused CNN **2.37 → 1.92 bpm** at 75 % coverage (classical paired Δ −0.64 bpm, CI −1.05 to −0.29, 19/20). The second pre-registered criterion — area under the risk–coverage curve lower than random rejection with a CI excluding zero — was not met.
- **H4 — Honest evaluation matters (supported).** The same model scored **1.94 bpm** under a random-window split but **3.03 bpm** on unseen participants (+1.10 bpm, CI 0.42–1.93; 19/20 participants): random-window evaluation understated error by **36 %**.

**Central contribution:** signal quality is not just a description of PPG — it tells the system *when a physiological estimate can be trusted*, so a wearable can withhold unreliable readings instead of reporting them confidently.

## Why this matters for wearable earlobe sensing

The data come from an **earring-form PPG device** (Multi-site PPG, co-authored by Prof. Qiuyue Xue's group; earlobe PPG design in *PPG Earring*, CHI 2025). The project builds skills that transfer to earlobe-cuff blood-pressure research — optical signal processing, quality assessment under motion, multimodal fusion, reliability-aware estimation, and participant-independent validation.
**This repository estimates heart rate only. It does not estimate blood pressure and does not validate any earlobe-cuff device.**

## Research questions (pre-registered 2026-12-04, before any model saw real data)

| ID | Hypothesis | Verdict |
|---|---|---|
| H1 | Lower PPG signal quality is associated with higher HR error | **Supported** |
| H2 | Adding accelerometer input improves HR vs PPG-only, especially under higher motion | **Overall improvement supported**; motion-specific part not supported |
| H3 | Rejecting low-quality windows lowers error among retained windows | **Retained-error reduction supported**; AURC-vs-random criterion not met |
| H4 | Subject-independent evaluation gives higher error than evaluation with subject overlap | **Supported** |

Full registry, amendments (all logged before the corresponding results) and outcomes: [`docs/hypothesis_registry.md`](docs/hypothesis_registry.md).

## Data

| | |
|---|---|
| Dataset | Multi-site PPG (Shao et al., 2026; arXiv:2605.17859), Hugging Face `snowballlab/Multisite-PPG` |
| Licence | Data **CC BY-NC 4.0** (not redistributed here); dataset code GPL-3.0 |
| Participants | 20 (P1–P20), in-the-wild |
| Primary device | Earring: **692,577** valid 8-s windows (1-s stride), 192 h |
| Other devices (exploratory) | Ring 774,046 · Watch 904,541 · Necklace 904,550 windows |
| Signals | Green PPG, 3-axis accelerometer, 100 Hz; reference HR from chest ECG (130 Hz, Pan–Tompkins, supplied by the authors) |

All counts reproduce the dataset paper exactly (`results/source/multisite_dataset_summary.json`). See [`docs/dataset_and_ethics.md`](docs/dataset_and_ethics.md).

## Methods in brief

- **Signal processing:** detrend + zero-phase Butterworth band-pass 0.7–3.5 Hz; HR by FFT (Hann, 8,192-point) and systolic-peak counting.
- **Label-free SQIs per window:** SNR, harmonic SNR, spectral concentration, beat-template correlation, inter-beat-interval plausibility; **composite SQI** = mean of z-scored SNR, template correlation, IBI plausibility and spectral concentration, with z-statistics refit on training participants in every fold.
- **Models:** training-free FFT and peak counting; classical regressors on four feature sets (PPG, +ACC, +SQI, +ACC+SQI; primary classical = histogram gradient boosting predicting a correction to the FFT HR); 1-D CNN on PPG and a two-branch PPG/ACC CNN (L1 loss).
- **Evaluation:** participant-disjoint 5-fold CV (seed 0) with 3 validation participants inside each training pool; every participant tested exactly once. Quality/motion thresholds come only from training (terciles) or validation (rejection cut-offs) participants.
- **Statistics:** window errors → per-participant MAE → inference over participants; 95 % CIs by participant bootstrap (10,000); Wilcoxon signed-rank; Holm correction over the primary tests.

Details: [`docs/methodology.md`](docs/methodology.md), [`docs/statistical_analysis.md`](docs/statistical_analysis.md).

## Key results (earring, 20 unseen participants)

| Result | Value (95 % CI) | Participants | Test |
|---|---|---|---|
| H1: per-participant ρ(SQI, \|error\|), primary classical model | −0.26 (−0.30, −0.22); median −0.24 | 20/20 negative | Wilcoxon p = 1.9 × 10⁻⁶, Holm 9.5 × 10⁻⁶ |
| H1: same, FFT / CNN PPG / CNN PPG+ACC | −0.27 / −0.21 / −0.24 | 20 / 19 / 20 negative | all p ≤ 3.8 × 10⁻⁶ |
| H1: MAE low − high SQI tercile | +1.78 bpm (0.72, 2.96) | 17/20 | p = 7.1 × 10⁻⁴ |
| H2: CNN MAE, PPG → PPG+ACC | 2.63 → 2.37 bpm; Δ −0.26 (−0.45, −0.12) | 19/20 improved | p = 6.3 × 10⁻⁵, Holm 1.9 × 10⁻⁴ |
| H2: gain by motion tercile (low / medium / high) | 0.41 / 0.21 / 0.25 bpm | 17 / 16 / 16 | high − low +0.16 (−0.15, 0.53), n.s. |
| H3: retained MAE at 75 % coverage, classical | 3.03 → 2.39 bpm; Δ −0.64 (−1.05, −0.29) | 19/20 | p = 2.6 × 10⁻⁴, Holm 5.2 × 10⁻⁴ |
| H3: PPG CNN / fused CNN | 2.63 → 2.12 / 2.37 → 1.92 bpm | 20/20 / 19/20 | p = 1.9 × 10⁻⁶ / 8.2 × 10⁻⁵ |
| H3: AURC, composite SQI − random (classical) | −0.33 (−0.85, 0.24) | 16/20 lower | p = 0.058 (criterion not met) |
| H4: random-window vs participant-disjoint | 1.94 vs 3.03 bpm; Δ +1.10 (0.42, 1.93) | 19/20 worse | p = 3.8 × 10⁻⁶, Holm 1.5 × 10⁻⁵ |

Machine-readable: [`results/summary_tables/`](results/summary_tables/). Source of every number: [`results/source/hypothesis_tests.json`](results/source/hypothesis_tests.json).

| | |
|---|---|
| ![H1](figures/h1/h1_sqi_vs_hr_error.png) | **H1.** Left: per-participant correlation between composite SQI and absolute HR error for four estimators (mean, 95 % bootstrap CI). Right: error by SQI tercile. |
| ![H2](figures/h2/h2_accelerometer_fusion.png) | **H2.** Left: each line is one participant (green = improved with ACC). Middle: improvement in every motion tercile. Right: robustness across three CNN training seeds. |
| ![H3](figures/h3/h3_risk_coverage.png) | **H3.** Risk–coverage curves: retained-window error as the system abstains on low-quality windows; composite SQI vs estimator agreement vs random rejection. |
| ![H4](figures/h4/h4_evaluation_protocol.png) | **H4.** The same model under random-window vs participant-disjoint evaluation; each line is one participant. |

## Repository layout

```
src/            signal processing (filters, peaks, HR, SQIs), data loading/integrity, splits, CNNs, metrics, experiments
configs/        multisite_hr.yaml (verified experiment configuration)
scripts/        make_figures.py (figures + summary tables from verified results)
tests/          44 unit and integrity tests (signal processing, SQIs, splits, metrics, checkpointing, results integrity)
results/source/ verified result files from the original runs; summary_tables/ derived tables; robustness/ seed and SQI studies
figures/        h1–h4, overview, robustness
docs/           research overview, hypotheses + registry, methodology, dataset & ethics, statistics, limitations, reproducibility
reports/        final_research_report.md, cv_pointers_qiuyue_xue.md

```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                   # unit + integrity tests (no data needed)
python scripts/make_figures.py        # figures and summary tables from results/ (no data needed)
```

Full pipeline (requires the dataset, ~4 GB, CC BY-NC 4.0 — download from Hugging Face `snowballlab/Multisite-PPG` into `$DATA/multisite_ppg/`; CPU for features/classical models, a GPU recommended for the CNNs):

```bash
python -m src.experiments.run_batch1 --multisite-root $DATA/multisite_ppg/ppg_windowed_data --out $RESULTS/batch1
python -m src.experiments.run_hr_classical --help     # classical models, SQI/motion strata, selective prediction, H4 split
python -m src.experiments.run_hr_cnn --help           # PPG CNN and two-branch PPG/ACC CNN (checkpointed, resumable)
python -m src.experiments.analyze_hr --help           # H1–H4 tests, Holm, risk–coverage
python -m src.experiments.phase_ab --help             # seed robustness and quality-estimator comparison
```

See [`docs/reproducibility.md`](docs/reproducibility.md).

## Limitations (summary)

20 participants (wide CIs); ACC units undocumented (motion terciles are relative); CNN gain varies by training seed (one of three seeds showed no gain); rejection improves the *reported* windows at the cost of 25 % fewer estimates; non-earring sites differ in hardware and wear time; HR only. Full list: [`docs/limitations.md`](docs/limitations.md).

## Citation

See [`CITATION.cff`](CITATION.cff). Please also cite the Multi-site PPG dataset (Shao et al., 2026) and PPG Earring (Xue et al., CHI 2025).

## Acknowledgements

Data: Multi-site PPG dataset by J. Shao, J. Ye, S. Liu, Z. Englhardt, G. Narayanswamy, V. Iyer and Q. Xue. Code licence: MIT (this repository); the dataset keeps its own licence.
