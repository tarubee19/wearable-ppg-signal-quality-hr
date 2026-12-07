# Hypotheses, tests and verdicts

The original registry with amendments and outcome records is in [`hypothesis_registry.md`](hypothesis_registry.md). That file is unedited; its H5/H6 rows belong to the separate BP extension, which is not included here.

| ID | Hypothesis | Pre-registered test | Supported if | Verdict |
|---|---|---|---|---|
| H1 | Lower PPG quality ↔ higher HR error | Per-participant Spearman(composite SQI, \|error\|), Wilcoxon over participants; MAE by SQI tercile (edges from training participants) | ρ < 0 with CI excluding 0 **and** low − high tercile MAE > 0 with CI excluding 0 | **Supported** (both criteria) |
| H2 | ACC improves HR vs PPG-only, especially at high motion | Paired per-participant ΔMAE, CNN vs two-branch CNN (same folds, seed 0); ΔMAE in high vs low motion tercile | Overall ΔMAE < 0 with CI excluding 0; high-motion gain larger than low-motion gain (CI excluding 0) | **Overall improvement supported**; motion-dependence not supported |
| H3 | Rejecting low-quality windows lowers retained error | Composite SQI; cut-offs from validation participants for 90/80/70/60 % target coverage; random-rejection baseline | Retained MAE at 80 % target < full MAE (CI excluding 0) **and** AURC < random (CI excluding 0) | **Retained-error criterion supported**; AURC criterion not met (CI −0.85 to 0.24) |
| H4 | Participant-independent error > error with participant overlap | Same model, participant-disjoint 5-fold CV vs random-window split | MAE(disjoint) > MAE(random) | **Supported** |

The H2 primary model pair and the H3 validation-threshold rule were fixed by amendment **before** the corresponding results were computed. The registry records what had and had not been seen at that point.
