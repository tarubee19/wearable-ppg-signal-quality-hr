"""Model-input preparation (per window; no information from other windows or labels).

``official_dl_input`` reproduces the Multi-site PPG supervised pipeline exactly
(data_preprocess_ppg.py): FFT resample 800 -> 200 samples (25 Hz) with
``scipy.signal.resample``, then per-window z-score; NO band-pass.
(Paper Appendix B.3 says "polyphase resampling" but the code uses FFT-based
``scipy.signal.resample`` — we follow the code and note the discrepancy.)
"""
from __future__ import annotations

import numpy as np
from scipy.signal import resample

from ..signal.filters import preprocess_ppg, zscore

TARGET_LEN = 200


def official_dl_input(ppg: np.ndarray, target_len: int = TARGET_LEN) -> np.ndarray:
    x = resample(np.asarray(ppg, dtype=np.float64), target_len, axis=1)
    return zscore(x, axis=1).astype(np.float32)


def filtered_dl_input(ppg: np.ndarray, fs: float, target_len: int = TARGET_LEN) -> np.ndarray:
    """Ablation variant: band-pass then resample + z-score."""
    return official_dl_input(preprocess_ppg(ppg, fs), target_len)


def acc_dl_input(ax, ay, az, target_len: int = TARGET_LEN, axes: str = "xyz") -> np.ndarray:
    """Accelerometer channels, resampled + per-window z-scored like PPG (official accel run used z only)."""
    m = {"x": ax, "y": ay, "z": az}
    return np.stack([official_dl_input(m[c], target_len) for c in axes], axis=-1)
