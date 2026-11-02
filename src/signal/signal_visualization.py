"""Representative-window plots. Examples are drawn at random (seeded) from label-free
quality strata — never hand-picked — so success and failure cases are both shown."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .filters import preprocess_ppg
from .hr_estimation import spectrum
from .peak_detection import detect_peaks


def plot_window(ppg, fs, title, path, acc_dyn=None, hr_ref=None, hr_est=None):
    t = np.arange(len(ppg)) / fs
    xf = preprocess_ppg(ppg, fs)
    pk = detect_peaks(xf, fs)
    n = 4 if acc_dyn is not None else 3
    fig, ax = plt.subplots(n, 1, figsize=(9, 2.1 * n), constrained_layout=True)
    ax[0].plot(t, ppg, lw=0.8, color="#555")
    ax[0].set(ylabel="Raw PPG (ADC counts)", title=title)
    ax[1].plot(t, xf, lw=0.9, color="#1f5fa8")
    ax[1].plot(t[pk], xf[pk], "o", ms=4, color="#d1495b", label=f"{len(pk)} detected peaks")
    ax[1].set(ylabel="Filtered PPG (a.u.)\n0.7-3.5 Hz", xlabel="Time (s)")
    ax[1].legend(loc="upper right", fontsize=8)
    f, p = spectrum(xf, fs)
    m = f <= 5
    ax[2].plot(f[m] * 60, p[m] / p[m].max(), color="#1f5fa8")
    if hr_ref is not None and np.isfinite(hr_ref):
        ax[2].axvline(hr_ref, color="k", ls="--", lw=1, label=f"ECG ref {hr_ref:.0f} bpm")
    if hr_est is not None and np.isfinite(hr_est):
        ax[2].axvline(hr_est, color="#d1495b", ls=":", lw=1.5, label=f"PPG est {hr_est:.0f} bpm")
    ax[2].set(xlabel="Frequency (bpm)", ylabel="Norm. power")
    if hr_ref is not None or hr_est is not None:
        ax[2].legend(fontsize=8)
    if acc_dyn is not None:
        ax[3].plot(t, acc_dyn, color="#6a994e", lw=0.8)
        ax[3].set(xlabel="Time (s)", ylabel="Dynamic |acc|\n(file units)")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return str(path)


def hist(values, xlabel, path, bins=60, logy=False, by=None):
    fig, ax = plt.subplots(figsize=(6, 3.2), constrained_layout=True)
    if by is None:
        ax.hist(values[np.isfinite(values)], bins=bins, color="#1f5fa8")
    else:
        for k, v in by.items():
            v = np.asarray(v)
            ax.hist(v[np.isfinite(v)], bins=bins, histtype="step", lw=1.4, label=k, density=True)
        ax.legend(fontsize=8)
    ax.set(xlabel=xlabel, ylabel="Density" if by else "Windows")
    if logy:
        ax.set_yscale("log")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return str(path)


def binned_error_plot(x, err, subjects, xlabel, path, n_bins=5, edges=None):
    """Median of per-subject MAE within bins of x (bins from ``edges``), with subject spread."""
    import pandas as pd
    df = pd.DataFrame({"x": x, "e": err, "s": subjects}).dropna()
    if edges is None:
        edges = np.unique(np.quantile(df["x"], np.linspace(0, 1, n_bins + 1)))
    df["bin"] = pd.cut(df["x"], edges, include_lowest=True)
    ps = df.groupby(["bin", "s"], observed=True)["e"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(6.5, 3.4), constrained_layout=True)
    labels = [f"{b.left:.3g}–{b.right:.3g}" for b in ps["bin"].cat.categories]
    data = [ps.loc[ps["bin"] == b, "e"].values for b in ps["bin"].cat.categories]
    ax.boxplot(data, tick_labels=labels, showfliers=False)
    ax.set(xlabel=xlabel, ylabel="Per-subject MAE (bpm)")
    ax.tick_params(axis="x", labelrotation=25, labelsize=7)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return str(path)
