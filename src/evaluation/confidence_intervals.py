"""Participant-level bootstrap. Windows are never resampled as if independent."""
from __future__ import annotations

import numpy as np


def subject_bootstrap_ci(per_subject_values, n_boot: int = 10000, alpha: float = 0.05,
                         stat=np.mean, seed: int = 0) -> dict:
    v = np.asarray(per_subject_values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"mean": np.nan, "sd": np.nan, "median": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n_subjects": 0}
    rng = np.random.default_rng(seed)
    boots = np.array([stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n_boot)])
    return {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else np.nan,
            "median": float(np.median(v)), "ci_low": float(np.quantile(boots, alpha / 2)),
            "ci_high": float(np.quantile(boots, 1 - alpha / 2)), "n_subjects": int(len(v))}


def paired_subject_bootstrap(a, b, **kw) -> dict:
    """CI on mean(a - b) over subjects (a, b aligned per subject)."""
    return subject_bootstrap_ci(np.asarray(a, float) - np.asarray(b, float), **kw)
