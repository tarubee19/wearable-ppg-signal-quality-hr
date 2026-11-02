"""Heuristic HR estimators (no learned parameters).

* ``hr_peaks``: 60 / median plausible IBI. Median is robust to one missed/extra beat.
* ``hr_fft``: Hann window, zero-pad to 8192, dominant peak in 0.5-3.0 Hz, parabolic
  interpolation, reject outside 30-180 bpm. This mirrors the official repo's FFT baseline
  (paper Appendix B.2) so the comparison is like-for-like.
Both return NaN on failure; failures are counted, never silently dropped.
"""
from __future__ import annotations

import numpy as np

from .filters import preprocess_ppg
from .peak_detection import HR_MAX_BPM, HR_MIN_BPM, detect_peaks, inter_beat_intervals

FFT_NFFT = 8192
FFT_BAND_HZ = (0.5, 3.0)
FFT_HR_RANGE = (30.0, 180.0)


def hr_peaks(x: np.ndarray, fs: float, prefiltered: bool = False) -> float:
    xf = x if prefiltered else preprocess_ppg(x, fs)
    pk = detect_peaks(xf, fs)
    if len(pk) < 3:
        return float("nan")
    ibi = inter_beat_intervals(pk, fs)
    ibi = ibi[(ibi >= 60.0 / HR_MAX_BPM) & (ibi <= 60.0 / HR_MIN_BPM)]
    if len(ibi) < 2:
        return float("nan")
    return float(60.0 / np.median(ibi))


def spectrum(x: np.ndarray, fs: float, nfft: int = FFT_NFFT):
    x = np.asarray(x, dtype=np.float64)
    x = (x - x.mean()) * np.hanning(len(x))
    p = np.abs(np.fft.rfft(x, n=nfft)) ** 2
    f = np.fft.rfftfreq(nfft, d=1.0 / fs)
    return f, p


def hr_fft(x: np.ndarray, fs: float, prefiltered: bool = False) -> float:
    xf = x if prefiltered else preprocess_ppg(x, fs)
    f, p = spectrum(xf, fs)
    band = (f >= FFT_BAND_HZ[0]) & (f <= FFT_BAND_HZ[1])
    if not band.any() or p[band].max() <= 0:
        return float("nan")
    idx = np.flatnonzero(band)
    k = idx[np.argmax(p[band])]
    if 0 < k < len(p) - 1:  # parabolic interpolation on log power
        y0, y1, y2 = np.log(p[k - 1] + 1e-30), np.log(p[k] + 1e-30), np.log(p[k + 1] + 1e-30)
        denom = y0 - 2 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if denom != 0 else 0.0
    else:
        delta = 0.0
    hr = 60.0 * (f[k] + delta * (f[1] - f[0]))
    return float(hr) if FFT_HR_RANGE[0] <= hr <= FFT_HR_RANGE[1] else float("nan")
