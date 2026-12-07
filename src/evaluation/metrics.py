"""Regression + selective-prediction metrics. Window-level metrics are always also
aggregated per subject; subject is the unit of inference."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def regression_metrics(y_true, y_pred, unit: str = "bpm", within=(5, 10)) -> dict:
    y, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    ok = np.isfinite(y) & np.isfinite(p)
    n_fail = int((~ok).sum())
    y, p = y[ok], p[ok]
    e = p - y
    out = {"n": int(len(y)), "n_failed": n_fail,
           f"MAE_{unit}": float(np.mean(np.abs(e))) if len(e) else np.nan,
           f"RMSE_{unit}": float(np.sqrt(np.mean(e ** 2))) if len(e) else np.nan,
           f"signed_bias_{unit}": float(np.mean(e)) if len(e) else np.nan,
           f"error_std_{unit}": float(np.std(e, ddof=1)) if len(e) > 1 else np.nan,
           f"median_absolute_error_{unit}": float(np.median(np.abs(e))) if len(e) else np.nan}
    const = len(y) < 3 or np.std(y) == 0 or np.std(p) == 0
    out["pearson_r"] = np.nan if const else float(pearsonr(y, p)[0])
    out["spearman_r"] = np.nan if const else float(spearmanr(y, p)[0])
    for w in within:
        out[f"within_{w}_{unit}"] = float(np.mean(np.abs(e) <= w)) if len(e) else np.nan
    return out


def per_subject(df: pd.DataFrame, subject_col="subject", y="y_true", p="y_pred", unit="bpm") -> pd.DataFrame:
    rows = []
    for s, g in df.groupby(subject_col):
        r = regression_metrics(g[y], g[p], unit)
        r[subject_col] = s
        rows.append(r)
    return pd.DataFrame(rows)


def risk_coverage(abs_err, confidence, coverages=(1.0, 0.9, 0.8, 0.7, 0.6)) -> tuple[pd.DataFrame, float]:
    """Keep the most-confident fraction. Returns table + area under risk(MAE)-coverage curve."""
    e = np.asarray(abs_err, float)
    c = np.asarray(confidence, float)
    ok = np.isfinite(e) & np.isfinite(c)
    e, c = e[ok], c[ok]
    o = np.argsort(-c, kind="stable")
    cum = np.cumsum(e[o]) / np.arange(1, len(e) + 1)
    cov = np.arange(1, len(e) + 1) / len(e)
    rows = []
    for k in coverages:
        m = max(1, int(np.floor(k * len(e))))
        sel = e[o[:m]]
        rows.append({"coverage": k, "n_retained": m, "retained_MAE": float(sel.mean()),
                     "retained_RMSE": float(np.sqrt((sel ** 2).mean()))})
    trap = getattr(np, "trapezoid", None) or np.trapz  # numpy<2 fallback
    aurc = float(trap(cum, cov)) if len(e) > 1 else np.nan
    return pd.DataFrame(rows), aurc


def directional_accuracy(d_true, d_pred, threshold: float = 0.0) -> float:
    t, p = np.asarray(d_true, float), np.asarray(d_pred, float)
    m = np.abs(t) >= threshold if threshold > 0 else np.ones_like(t, bool)
    m &= np.isfinite(t) & np.isfinite(p)
    return float(np.mean(np.sign(t[m]) == np.sign(p[m]))) if m.any() else np.nan
