import numpy as np
import pytest

from src.data.split_utils import (LeakageError, assert_disjoint, group_shuffle_split, grouped_kfold_with_val,
                                  loso_with_val, temporal_calibration_split)

SUBS = [f"P{i}" for i in range(1, 21)]


def test_kfold_disjoint_and_complete():
    folds = grouped_kfold_with_val(SUBS, 5, 3, seed=0)
    tested = []
    for f in folds:
        assert not set(f["train"]) & set(f["test"])
        assert not set(f["val"]) & set(f["test"])
        assert not set(f["train"]) & set(f["val"])
        assert set(f["train"]) | set(f["val"]) | set(f["test"]) == set(SUBS)
        tested += f["test"]
    assert sorted(tested) == sorted(SUBS)


def test_kfold_deterministic():
    assert grouped_kfold_with_val(SUBS, seed=3) == grouped_kfold_with_val(SUBS, seed=3)


def test_loso_has_one_test_subject():
    folds = loso_with_val(SUBS)
    assert len(folds) == 20 and all(len(f["test"]) == 1 for f in folds)


def test_group_shuffle_split_fractions():
    subs = [f"s{i}" for i in range(100)]
    sp = group_shuffle_split(subs)
    assert (len(sp["train"]), len(sp["val"]), len(sp["test"])) == (70, 15, 15)


def test_leakage_detected():
    with pytest.raises(LeakageError):
        assert_disjoint(train=["a", "b"], test=["b"])


def test_temporal_calibration_split_gap():
    t = np.arange(0, 400, 10.0)  # 10-s segments
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(t))
    cal, ev = temporal_calibration_split(t[perm], k=5, gap=10.0)
    tc, te = t[perm][cal], t[perm][ev]
    assert len(cal) == 5 and tc.max() < te.min()
    assert te.min() - tc.max() >= 10.0


def test_temporal_calibration_infeasible():
    assert temporal_calibration_split(np.arange(3.0), k=5, gap=1) == (None, None)
