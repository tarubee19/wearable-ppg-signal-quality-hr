"""Per-window feature table: time-domain, morphology, SQIs, motion.

Used by classical HR models (Phase 3) and SQI analysis (Phase 2/4). Every feature is
computed from the window's own samples -> no cross-window or label leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .filters import preprocess_ppg
from .signal_quality import motion_features, ppg_acc_coincidence, ppg_sqis, temperature_features


def time_domain(xf: np.ndarray) -> dict:
    d1 = np.diff(xf)
    return {"td_std": float(xf.std()), "td_range": float(np.ptp(xf)),
            "td_kurtosis": float(((xf - xf.mean()) ** 4).mean() / max(xf.var() ** 2, 1e-30) - 3.0),
            "td_zero_cross_rate": float(np.mean(np.diff(np.sign(xf)) != 0)),
            "td_d1_std": float(d1.std()),
            "td_hjorth_mobility": float(d1.std() / (xf.std() + 1e-12))}


def window_features(ppg: np.ndarray, fs: float, acc: tuple | None = None, temp=None, xf=None) -> dict:
    if xf is None and np.all(np.isfinite(ppg)):
        xf = preprocess_ppg(ppg, fs)
    out = ppg_sqis(ppg, fs, xf=xf)
    if out.get("sqi_valid_input", 0) == 1.0:
        out.update(time_domain(xf))
    if acc is not None:
        out.update(motion_features(*acc, fs))
        out.update(ppg_acc_coincidence(out.get("dom_freq_hz", np.nan), *acc, fs))
    if temp is not None:
        out.update(temperature_features(temp))
    return out


def feature_table(ppg: np.ndarray, fs: float, acc: dict | None = None, temp=None,
                  show_progress: bool = False) -> pd.DataFrame:
    """ppg: (n_windows, n_samples). acc: dict with accel_x/y/z arrays of same shape."""
    it = range(ppg.shape[0])
    if show_progress:
        from tqdm import tqdm
        it = tqdm(it, desc="features")
    rows = []
    finite = np.isfinite(ppg).all(1)
    XF = np.full(ppg.shape, np.nan)
    if finite.any():
        XF[finite] = preprocess_ppg(ppg[finite], fs)   # one vectorised filtfilt over all windows
    for i in it:
        a = (acc["accel_x"][i], acc["accel_y"][i], acc["accel_z"][i]) if acc else None
        t = temp[i] if temp is not None else None
        rows.append(window_features(ppg[i], fs, a, t, xf=XF[i] if finite[i] else None))
    return pd.DataFrame(rows)
