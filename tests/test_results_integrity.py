"""The headline numbers quoted in README and the report must match the verified result files."""
import json
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1]
J = json.loads((R / "results/source/hypothesis_tests.json").read_text())


def test_h1():
    s = J["H1"]["classical_primary_hist_gbr_resid"]["per_subject_spearman_abs"]
    assert (round(s["mean"], 2), round(s["ci_low"], 2), round(s["ci_high"], 2), s["n_negative"]) == (-0.26, -0.30, -0.22, 20)
    assert round(s["median"], 2) == -0.24


def test_h2():
    c = J["H2"]["cnn"]
    assert (round(c["MAE_ppg"]["mean"], 2), round(c["MAE_ppg_acc"]["mean"], 2)) == (2.63, 2.37)
    d = c["paired_dMAE_ppgacc_minus_ppg"]
    assert (round(d["mean"], 2), round(d["ci_low"], 2), round(d["ci_high"], 2), d["n_a_lower"]) == (-0.26, -0.45, -0.12, 19)
    assert c["H2_motion_part_supported"] is False


def test_h3():
    for k, full, kept in (("classical_primary_hist_gbr_resid", 3.03, 2.39), ("cnn_HR-1_ppg_cnn", 2.63, 2.12), ("cnn_HR-2_ppg_acc_cnn", 2.37, 1.92)):
        t = J["H3"][k]["table"]
        assert round(t["sqi_composite|1.0"]["retained_MAE"], 2) == full and round(t["sqi_composite|0.8"]["retained_MAE"], 2) == kept
        assert abs(t["sqi_composite|0.8"]["realized_coverage"] - 0.753) < 1e-3


def test_h4_and_participant_table():
    h = J["H4"]
    assert (round(h["MAE_random_window_split_LEAKAGE"]["mean"], 2), round(h["MAE_subject_wise_CV"]["mean"], 2)) == (1.94, 3.03)
    P = pd.read_csv(R / "results/summary_tables/h4_participant_level.csv")
    assert len(P) == 20 and abs(P.subject_wise.mean() - h["MAE_subject_wise_CV"]["mean"]) < 1e-3


def test_splits_participant_disjoint():
    for p in (R / "results/source/splits").glob("*.json"):
        for f in json.loads(p.read_text())["folds"]:
            assert not (set(f["train"]) & set(f["test"]) or set(f["val"]) & set(f["test"]) or set(f["train"]) & set(f["val"]))
