"""Systolic-peak detection for band-passed PPG windows.

Method: scipy.signal.find_peaks on the filtered signal with
  * minimum peak distance = 60 / HR_MAX seconds (HR_MAX = 210 bpm -> 0.286 s),
  * prominence >= ``prom_frac`` x robust amplitude (IQR of the window).
Peaks are not re-located on the unfiltered signal: filtfilt is zero-phase, so filtered
peak positions are not shifted (they can still differ slightly in shape-dependent ways).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

HR_MIN_BPM = 30.0
HR_MAX_BPM = 210.0


def detect_peaks(x_filt: np.ndarray, fs: float, prom_frac: float = 0.4,
                 hr_max: float = HR_MAX_BPM) -> np.ndarray:
    """Prominence threshold = prom_frac x (P95 - P5) of the window.

    Chosen over 0.3 x IQR after a unit test showed IQR-based thresholds counted the
    dicrotic wave as a beat at HR <= 55 bpm (synthetic sweep 40-175 bpm, see tests).
    """
    x = np.asarray(x_filt, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("detect_peaks expects a single 1-D window")
    if not np.all(np.isfinite(x)) or x.std() == 0:
        return np.array([], dtype=int)
    p95, p5 = np.percentile(x, [95, 5])
    amp = max(p95 - p5, 1e-12)
    dist = max(1, int(np.floor(fs * 60.0 / hr_max)))
    peaks, _ = find_peaks(x, distance=dist, prominence=prom_frac * amp)
    return peaks


def inter_beat_intervals(peaks: np.ndarray, fs: float) -> np.ndarray:
    """Inter-beat intervals in seconds."""
    return np.diff(np.asarray(peaks)) / fs
