"""Filtering for PPG / accelerometer windows.

Default PPG filter (justification in docs/signal_processing_report.md):
  * linear detrend, then 2nd-order Butterworth band-pass 0.7-3.5 Hz (42-210 bpm),
    applied zero-phase with ``filtfilt`` -> effective 4th order, no phase distortion.
  * Matches the Multi-site PPG official heuristic preprocessing (preprocess.py) so that
    baseline reproduction is like-for-like.
  * Edge handling: scipy default odd-extension padding (padlen = 3*max(len(a),len(b))).
  * OFFLINE ONLY: filtfilt is non-causal. ``causal=True`` gives an sosfilt variant for
    any real-time claim; results must say which was used.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.signal import butter, detrend, filtfilt, sosfilt

PPG_BAND_HZ = (0.7, 3.5)
PPG_ORDER = 2


def bandpass(x: np.ndarray, fs: float, low: float = PPG_BAND_HZ[0], high: float = PPG_BAND_HZ[1],
             order: int = PPG_ORDER, causal: bool = False, axis: int = -1) -> np.ndarray:
    """Butterworth band-pass along ``axis``. Works on 1-D windows or (n_windows, n_samples)."""
    nyq = fs / 2.0
    if not 0 < low < high < nyq:
        raise ValueError(f"invalid band {low}-{high} Hz for fs={fs}")
    x = np.asarray(x, dtype=np.float64)
    if causal:
        return sosfilt(_design(order, low / nyq, high / nyq, True), x, axis=axis)
    b, a = _design(order, low / nyq, high / nyq, False)
    return filtfilt(b, a, x, axis=axis)


@lru_cache(maxsize=32)
def _design(order, lo, hi, sos):
    """Filter design is cached: it was ~45% of per-window feature time when rebuilt per call."""
    if sos:
        return butter(order, [lo, hi], btype="band", output="sos")
    return butter(order, [lo, hi], btype="band")


def preprocess_ppg(x: np.ndarray, fs: float, causal: bool = False) -> np.ndarray:
    """Linear detrend + band-pass, per window (no cross-window information is used)."""
    x = detrend(np.asarray(x, dtype=np.float64), type="linear", axis=-1)
    return bandpass(x, fs, causal=causal)


def zscore(x: np.ndarray, axis: int = -1, eps: float = 1e-6) -> np.ndarray:
    """Per-window z-score (statistics from the window itself only)."""
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean(axis=axis, keepdims=True)) / (x.std(axis=axis, keepdims=True) + eps)


def dynamic_acceleration(ax: np.ndarray, ay: np.ndarray, az: np.ndarray) -> np.ndarray:
    """Per-window mean-removed 3-axis acceleration magnitude (removes gravity/orientation).

    Matches the Multi-site PPG paper's motion-power definition (Sec. 4.3): subtract the
    window mean of each axis, then take the vector norm.
    """
    a = np.stack([ax, ay, az], axis=0).astype(np.float64)
    a = a - a.mean(axis=-1, keepdims=True)
    return np.sqrt((a ** 2).sum(axis=0))
