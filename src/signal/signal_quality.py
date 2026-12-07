"""Label-free signal-quality indices (SQIs) for one PPG window.

RULE: nothing in this module may read a reference HR / BP label. Every SQI is a function of
the PPG (and optionally accelerometer) samples of the same window only.

SQI families (spec Phase 2):
  1 SNR            snr_db           - Xue et al. CHI'25 definition: power of the dominant
                                       0.8-3.0 Hz bin over mean power of the other bins in band.
                   snr_harmonic_db  - power within +/-0.1 Hz of f0 and 2*f0 vs rest of 0.5-5 Hz.
  2 Morphology     template_corr    - mean Pearson r of each beat with the window's median beat.
  3 Peak consist.  ibi_cv, ibi_plausible_frac, amp_cv, n_beats, hr_peak_fft_diff
  4 Spectral       dom_freq_hz, spec_conc (power within +/-0.15 Hz of f0 / 0.5-3.5 Hz power),
                   spec_entropy (normalised 0-1), peak_ratio (1st/2nd spectral peak),
                   xue_valid (CHI'25 validity criteria 1 & 2)
  5 Motion         see ``motion_features``
  6 Temperature    see ``temperature_features`` (secondary; only if channel present)
Also: skewness (Elgendi 2016; used by PulseDB QC), perfusion-like amplitude (raw AC/DC).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from .filters import dynamic_acceleration, preprocess_ppg
from .hr_estimation import hr_fft, spectrum
from .peak_detection import HR_MAX_BPM, HR_MIN_BPM, detect_peaks, inter_beat_intervals

SNR_BAND = (0.8, 3.0)


def _band(f, lo, hi):
    return (f >= lo) & (f <= hi)


def spectral_sqis(xf: np.ndarray, fs: float) -> dict:
    f, p = spectrum(xf, fs)
    out = {}
    b = _band(f, *SNR_BAND)
    pb = p[b]
    k = int(np.argmax(pb))
    f0 = float(f[b][k])
    out["dom_freq_hz"] = f0
    # SQI-1a: CHI'25 SNR (bins at FFT resolution of the un-padded window)
    n = len(xf)
    fr, pr = spectrum(xf, fs, nfft=n)
    br = _band(fr, *SNR_BAND)
    prb = pr[br]
    kr = int(np.argmax(prb))
    noise = (prb.sum() - prb[kr]) / max(len(prb) - 1, 1)
    out["snr_db"] = float(10 * np.log10(prb[kr] / noise)) if noise > 0 else np.nan
    # Xue validity criteria 1 & 2 (criterion 3, temporal continuity, needs neighbouring windows)
    # "second-highest peak" = second-highest *local maximum*, not the adjacent leakage bin
    lpk, _ = find_peaks(np.r_[0, prb, 0])
    lp = np.sort(prb[lpk - 1])[::-1]
    second = lp[1] if len(lp) > 1 else 0.0
    out["xue_valid"] = float(bool(len(lp) >= 1 and lp[0] >= 2 * second
                                   and lp[0] >= 2 * prb.mean() and lp[0] >= 2 * np.median(prb)))
    # SQI-1b: harmonic SNR
    wide = _band(f, 0.5, 5.0)
    sig = (_band(f, f0 - 0.1, f0 + 0.1) | _band(f, 2 * f0 - 0.1, 2 * f0 + 0.1)) & wide
    ps, pn = p[sig].sum(), p[wide & ~sig].sum()
    out["snr_harmonic_db"] = float(10 * np.log10(ps / pn)) if pn > 0 and ps > 0 else np.nan
    # SQI-4
    rel = _band(f, 0.5, 3.5)
    out["spec_conc"] = float(p[_band(f, f0 - 0.15, f0 + 0.15)].sum() / max(p[rel].sum(), 1e-30))
    q = p[rel] / max(p[rel].sum(), 1e-30)
    out["spec_entropy"] = float(-(q * np.log(q + 1e-30)).sum() / np.log(len(q)))
    pk, _ = find_peaks(pb)
    if len(pk) >= 2:
        top = np.sort(pb[pk])[::-1]
        out["peak_ratio"] = float(top[0] / max(top[1], 1e-30))
    else:
        out["peak_ratio"] = np.nan
    return out


def beat_sqis(xf: np.ndarray, fs: float) -> dict:
    pk = detect_peaks(xf, fs)
    out = {"n_beats": float(len(pk))}
    if len(pk) < 3:
        out.update(ibi_cv=np.nan, ibi_plausible_frac=0.0, amp_cv=np.nan, template_corr=np.nan,
                   hr_peaks_bpm=np.nan)
        return out
    ibi = inter_beat_intervals(pk, fs)
    ok = (ibi >= 60 / HR_MAX_BPM) & (ibi <= 60 / HR_MIN_BPM)
    out["ibi_plausible_frac"] = float(ok.mean())
    out["ibi_cv"] = float(ibi.std() / ibi.mean())
    amps = xf[pk]
    out["amp_cv"] = float(np.std(amps) / (abs(np.mean(amps)) + 1e-12))
    out["hr_peaks_bpm"] = float(60 / np.median(ibi[ok])) if ok.sum() >= 2 else np.nan
    # SQI-2: beat template correlation, beats centred on peaks, half-width = 0.4 * median IBI
    hw = int(0.4 * np.median(ibi) * fs)
    beats = [xf[p - hw:p + hw] for p in pk if p - hw >= 0 and p + hw <= len(xf)]
    if len(beats) >= 3 and hw > 2:
        B = np.vstack(beats)
        tmpl = np.median(B, axis=0)
        Bc = B - B.mean(1, keepdims=True)
        tc = tmpl - tmpl.mean()
        den = np.sqrt((Bc ** 2).sum(1) * (tc ** 2).sum())
        ok = den > 0
        out["template_corr"] = float(np.mean((Bc[ok] @ tc) / den[ok])) if ok.any() else np.nan
    else:
        out["template_corr"] = np.nan
    return out


def ppg_sqis(x_raw: np.ndarray, fs: float, xf: np.ndarray | None = None) -> dict:
    """All PPG-only SQIs for one raw window. ``xf`` = already-preprocessed window (optional)."""
    x_raw = np.asarray(x_raw, dtype=np.float64)
    if not np.all(np.isfinite(x_raw)) or x_raw.std() == 0:
        return {"sqi_valid_input": 0.0}
    if xf is None:
        xf = preprocess_ppg(x_raw, fs)
    out = {"sqi_valid_input": 1.0}
    out.update(spectral_sqis(xf, fs))
    out.update(beat_sqis(xf, fs))
    c = xf - xf.mean()
    m2 = (c ** 2).mean()
    out["skewness"] = float((c ** 3).mean() / m2 ** 1.5) if m2 > 0 else np.nan
    dc = abs(np.mean(x_raw))
    out["ac_dc_ratio"] = float(np.std(xf) / dc) if dc > 0 else np.nan
    hf = hr_fft(xf, fs, prefiltered=True)
    out["hr_fft_bpm"] = hf
    out["hr_peak_fft_diff"] = float(abs(out["hr_peaks_bpm"] - hf)) if np.isfinite(hf) and np.isfinite(out.get("hr_peaks_bpm", np.nan)) else np.nan
    return out


def motion_features(ax, ay, az, fs: float) -> dict:
    """SQI-5. ACC units are whatever the file provides (verify: g or raw counts)."""
    ax, ay, az = (np.asarray(v, dtype=np.float64) for v in (ax, ay, az))
    mag = np.sqrt(ax ** 2 + ay ** 2 + az ** 2)
    dyn = dynamic_acceleration(ax, ay, az)
    f, p = spectrum(dyn, fs, nfft=4096)
    band = _band(f, 0.5, 5.0)
    tot = p[_band(f, 0.1, fs / 2)].sum()
    return {
        "acc_mag_mean": float(mag.mean()),
        "acc_mag_std": float(mag.std()),
        "acc_dyn_rms": float(np.sqrt((dyn ** 2).mean())),
        "acc_motion_power": float((dyn ** 2).mean()),   # paper Sec. 4.3 definition
        "acc_dom_freq_hz": float(f[band][np.argmax(p[band])]) if band.any() else np.nan,
        "acc_band_power_frac": float(p[band].sum() / tot) if tot > 0 else np.nan,
    }


def ppg_acc_coincidence(ppg_dom_hz: float, ax, ay, az, fs: float, tol_hz: float = 0.1) -> dict:
    """SQI-5b, label-free cadence-lock detector.

    A periodic motion artifact (e.g. walking cadence) produces a clean, periodic PPG that
    PPG-only SQIs rate as high quality while its dominant frequency is the cadence, not the
    pulse. Flag windows where the PPG dominant frequency coincides with the dominant
    accelerometer frequency or its 2x / 0.5x multiple. Added after the Batch 1 synthetic
    dry run showed composite SQI *increasing* with error under periodic motion.
    """
    dyn = dynamic_acceleration(np.asarray(ax, float), np.asarray(ay, float), np.asarray(az, float))
    f, p = spectrum(dyn, fs, nfft=4096)
    b = _band(f, 0.5, 3.5)
    if not b.any() or p[b].max() <= 0 or not np.isfinite(ppg_dom_hz):
        return {"ppg_acc_freq_dist_hz": np.nan, "ppg_acc_coincident": np.nan, "acc_peak_conc": np.nan}
    fa = float(f[b][np.argmax(p[b])])
    dist = min(abs(ppg_dom_hz - fa), abs(ppg_dom_hz - 2 * fa), abs(ppg_dom_hz - 0.5 * fa))
    conc = float(p[_band(f, fa - 0.15, fa + 0.15)].sum() / max(p[b].sum(), 1e-30))
    return {"ppg_acc_freq_dist_hz": float(dist), "ppg_acc_coincident": float(dist <= tol_hz),
            "acc_peak_conc": conc}


def temperature_features(temp: np.ndarray) -> dict:
    """SQI-6 (secondary). Returns NaNs when the channel is absent."""
    if temp is None or len(temp) == 0 or not np.isfinite(temp).any():
        return {"temp_mean": np.nan, "temp_slope": np.nan}
    t = np.asarray(temp, dtype=np.float64)
    return {"temp_mean": float(np.nanmean(t)),
            "temp_slope": float(np.polyfit(np.arange(len(t)), t, 1)[0]) if len(t) > 1 else np.nan}


COMPOSITE_COMPONENTS = ("snr_db", "template_corr", "ibi_plausible_frac", "spec_conc")


def composite_sqi(df, ref_stats: dict | None = None):
    """Equal-weight mean of z-scored SQIs (all oriented so higher = better quality).

    ``ref_stats`` (means/stds) MUST come from training subjects; returned for reuse.
    Spectral entropy is excluded to avoid double-counting spectral concentration.
    """
    import pandas as pd
    cols = list(COMPOSITE_COMPONENTS)
    if ref_stats is None:
        ref_stats = {c: (float(df[c].mean()), float(df[c].std() or 1.0)) for c in cols}
    z = pd.DataFrame({c: (df[c] - ref_stats[c][0]) / ref_stats[c][1] for c in cols})
    return z.mean(axis=1, skipna=True), ref_stats
