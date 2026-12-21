"""Subject-wise splitting. Every split is saved to disk and verified disjoint.

Primary HR protocol: 5-fold GroupKFold over participants (outer test); within the training
participants, a further subject-wise validation hold-out. Primary BP protocol:
GroupShuffleSplit 70/15/15 over subjects.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class LeakageError(AssertionError):
    pass


def assert_disjoint(**groups) -> None:
    names = list(groups)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            inter = set(groups[names[i]]) & set(groups[names[j]])
            if inter:
                raise LeakageError(f"subject leakage between {names[i]} and {names[j]}: {sorted(inter)[:5]}")


def grouped_kfold_with_val(subjects, n_folds: int = 5, n_val: int = 3, seed: int = 0) -> list[dict]:
    """Outer k folds over shuffled subjects; inner val = n_val subjects from the training pool."""
    subs = np.array(sorted(set(subjects), key=str))
    rng = np.random.default_rng(seed)
    rng.shuffle(subs)
    folds = np.array_split(subs, n_folds)
    out = []
    for k in range(n_folds):
        test = sorted(folds[k].tolist(), key=str)
        pool = [s for s in subs if s not in set(test)]
        r2 = np.random.default_rng(seed * 1000 + k)
        val = sorted(r2.choice(pool, size=min(n_val, len(pool) - 1), replace=False).tolist(), key=str)
        train = sorted([s for s in pool if s not in set(val)], key=str)
        assert_disjoint(train=train, val=val, test=test)
        out.append({"fold": k, "train": train, "val": val, "test": test})
    allt = [s for f in out for s in f["test"]]
    assert sorted(allt, key=str) == sorted(subs.tolist(), key=str), "each subject must be tested exactly once"
    return out


def loso_with_val(subjects, n_val: int = 3, seed: int = 0) -> list[dict]:
    subs = sorted(set(subjects), key=str)
    return grouped_kfold_with_val(subs, n_folds=len(subs), n_val=n_val, seed=seed)


def group_shuffle_split(subjects, frac=(0.70, 0.15, 0.15), seed: int = 0) -> dict:
    subs = np.array(sorted(set(subjects), key=str))
    rng = np.random.default_rng(seed)
    rng.shuffle(subs)
    n = len(subs)
    n_tr, n_va = int(round(frac[0] * n)), int(round(frac[1] * n))
    split = {"train": sorted(subs[:n_tr].tolist(), key=str), "val": sorted(subs[n_tr:n_tr + n_va].tolist(), key=str),
             "test": sorted(subs[n_tr + n_va:].tolist(), key=str)}
    assert_disjoint(**split)
    return split


def random_window_split(n_windows: int, frac_test: float = 0.2, seed: int = 0):
    """LEAKAGE-SENSITIVITY ONLY (H4). Labelled as such wherever used."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n_windows)
    k = int(frac_test * n_windows)
    return np.sort(idx[k:]), np.sort(idx[:k])


def temporal_calibration_split(order_key, k: int, gap: float, min_eval: int = 1):
    """Earliest ``k`` windows for calibration; evaluation windows start >= ``gap`` after the
    last calibration window ends (in units of order_key, e.g. seconds). Returns (cal_idx, eval_idx)
    as positions into ``order_key`` or (None, None) if infeasible."""
    order_key = np.asarray(order_key, dtype=float)
    o = np.argsort(order_key, kind="stable")
    if k == 0:
        return np.array([], int), o
    if len(o) < k + min_eval:
        return None, None
    cal = o[:k]
    cutoff = order_key[cal].max() + gap
    ev = o[order_key[o] >= cutoff]
    if len(ev) < min_eval:
        return None, None
    return cal, ev


def save_split(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=str))
