import numpy as np
import pandas as pd

from src.evaluation.confidence_intervals import subject_bootstrap_ci
from src.evaluation.metrics import directional_accuracy, per_subject, regression_metrics, risk_coverage


def test_regression_metrics_known_values():
    m = regression_metrics([60, 70, 80, 90], [62, 68, 80, 96])
    assert np.isclose(m["MAE_bpm"], 2.5)
    assert np.isclose(m["signed_bias_bpm"], 1.5)
    assert np.isclose(m["RMSE_bpm"], np.sqrt((4 + 4 + 0 + 36) / 4))
    assert m["within_5_bpm"] == 0.75


def test_failures_counted_not_hidden():
    m = regression_metrics([60, 70, 80], [60, np.nan, 80])
    assert m["n_failed"] == 1 and m["n"] == 2


def test_risk_coverage_perfect_confidence():
    err = np.array([5, 4, 3, 2, 1.0])
    tab, aurc = risk_coverage(err, confidence=-err, coverages=(1.0, 0.6))
    assert tab.loc[0, "retained_MAE"] == 3.0
    assert tab.loc[1, "retained_MAE"] == 2.0
    _, aurc_bad = risk_coverage(err, confidence=err)
    assert aurc < aurc_bad


def test_bootstrap_ci_contains_mean():
    r = subject_bootstrap_ci(np.arange(20.0), n_boot=2000)
    assert r["ci_low"] < r["mean"] < r["ci_high"] and r["n_subjects"] == 20


def test_per_subject_aggregation():
    df = pd.DataFrame({"subject": ["a"] * 3 + ["b"] * 2, "y_true": [1, 2, 3, 1, 1], "y_pred": [1, 2, 3, 3, 3]})
    ps = per_subject(df)
    assert set(ps["subject"]) == {"a", "b"}
    assert ps.set_index("subject").loc["b", "MAE_bpm"] == 2.0


def test_directional_accuracy_threshold():
    assert directional_accuracy([1, -1, 10, -10], [1, 1, 1, -1], threshold=5) == 1.0
