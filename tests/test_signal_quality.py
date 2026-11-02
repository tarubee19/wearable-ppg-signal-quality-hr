import inspect

import numpy as np
import pytest

from src.data.synthetic import _pulse_train
from src.signal import signal_quality as sq
from src.signal.filters import bandpass, dynamic_acceleration, preprocess_ppg
from src.signal.hr_estimation import hr_fft, hr_peaks

FS = 100.0
T = np.arange(800) / FS


def clean(hr=72.0):
    return _pulse_train(T, np.arange(0.1, 8, 60 / hr))


@pytest.mark.parametrize("hr", [45, 60, 72, 100, 140, 175])
def test_hr_estimators_recover_known_rate(hr):
    x = clean(hr)
    assert abs(hr_fft(x, FS) - hr) < 1.5
    assert abs(hr_peaks(x, FS) - hr) < 2.0


def test_estimators_return_nan_not_crash_on_flat_or_nan():
    assert np.isnan(hr_peaks(np.ones(800), FS))
    out = sq.ppg_sqis(np.full(800, np.nan), FS)
    assert out["sqi_valid_input"] == 0.0


def test_quality_monotone_in_noise():
    rng = np.random.default_rng(0)
    x = clean()
    good = sq.ppg_sqis(x + 0.02 * rng.standard_normal(800), FS)
    bad = sq.ppg_sqis(x + 1.5 * rng.standard_normal(800), FS)
    assert good["snr_db"] > bad["snr_db"]
    assert good["template_corr"] > bad["template_corr"]
    assert good["spec_entropy"] < bad["spec_entropy"]
    assert good["xue_valid"] == 1.0


def test_sqi_functions_take_no_label_argument():
    """Guard for the 'quality must be label-free' rule."""
    for fn in (sq.ppg_sqis, sq.spectral_sqis, sq.beat_sqis, sq.motion_features):
        params = set(inspect.signature(fn).parameters)
        assert not params & {"hr", "hr_gt", "label", "y", "y_true", "sbp", "dbp"}


def test_dynamic_acc_removes_gravity():
    z = np.ones(800)
    dyn = dynamic_acceleration(np.zeros(800), np.zeros(800), z)
    assert np.allclose(dyn, 0)


def test_bandpass_zero_phase_preserves_peak_position():
    x = clean(72)
    y = bandpass(x - x.mean(), FS)
    from scipy.signal import correlate
    lag = np.argmax(correlate(y, x - x.mean(), mode="full")) - (len(x) - 1)
    assert abs(lag) <= 1


def test_bandpass_rejects_invalid_band():
    with pytest.raises(ValueError):
        bandpass(np.zeros(100), 5.0, 0.7, 3.5)


def test_composite_sqi_uses_reference_stats():
    import pandas as pd
    df = pd.DataFrame({c: np.arange(10.0) for c in sq.COMPOSITE_COMPONENTS})
    s, ref = sq.composite_sqi(df)
    s2, _ = sq.composite_sqi(df.iloc[:3], ref)
    assert np.allclose(s.iloc[:3].values, s2.values)


def test_preprocess_is_per_window():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((3, 800))
    stacked = preprocess_ppg(X, FS)
    single = preprocess_ppg(X[1], FS)
    assert np.allclose(stacked[1], single)


def test_cadence_lock_flagged():
    t = T
    cad = 1.8
    ppg_like_cadence = np.sin(2 * np.pi * cad * t)
    ax = 0.5 * np.sin(2 * np.pi * cad * t)
    f0 = sq.spectral_sqis(preprocess_ppg(ppg_like_cadence + 1.0, FS), FS)["dom_freq_hz"]
    r = sq.ppg_acc_coincidence(f0, ax, ax, ax, FS)
    assert r["ppg_acc_coincident"] == 1.0
    r2 = sq.ppg_acc_coincidence(1.1, ax, ax, ax, FS)
    assert r2["ppg_acc_coincident"] == 0.0
