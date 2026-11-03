"""BATCH 1 (Phases 1-2) on real data: inspection, integrity, SQIs, heuristic HR vs reference.

Usage (Colab):
  python -m src.experiments.run_batch1 --multisite-root $DATA/multisite_ppg/ppg_windowed_data --out $RESULTS/batch1

Resumable: per-(participant, device) feature tables are cached as parquet; finished parts
are skipped on re-run. CPU only — no GPU needed for anything in this batch.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.integrity import check_device
from ..data.multisite_loader import DEVICES, list_participants, load_device
from ..evaluation.confidence_intervals import subject_bootstrap_ci
from ..evaluation.metrics import regression_metrics
from ..signal.features import feature_table
from ..signal.filters import dynamic_acceleration
from ..signal.signal_quality import composite_sqi
from ..signal import signal_visualization as viz


def env_info() -> dict:
    import importlib
    v = {}
    for m in ("numpy", "scipy", "pandas", "sklearn", "torch", "matplotlib", "h5py", "mat73", "pyarrow"):
        try:
            v[m] = importlib.import_module(m).__version__
        except Exception as e:  # noqa: BLE001
            v[m] = f"unavailable ({type(e).__name__})"
    return {"python": sys.version.split()[0], "platform": platform.platform(), "packages": v,
            "timestamp": dt.datetime.now().isoformat(timespec="seconds")}


CHUNK = 4000


def _features_job(args):
    root, pid, dev, stride, allow_syn, cache = args
    out = Path(cache) / f"{pid}_{dev}.parquet"
    d = load_device(root, pid, dev, allow_synthetic=allow_syn, skip_keys=("ecg",))
    if d is None:
        return None
    integ = check_device(d)
    if out.exists():
        return pid, dev, str(out), integ, d.exclusions, d.n, d.fs, sorted(d.arrays)
    a = d.arrays
    idx = np.arange(0, d.n, stride)
    parts = []
    for c0 in range(0, len(idx), CHUNK):  # chunked to bound memory (OOM at ~6.5 GB/worker otherwise)
        ci = idx[c0:c0 + CHUNK]
        acc = {k: a[k][ci] for k in ("accel_x", "accel_y", "accel_z")} if d.has_acc() else None
        f1 = feature_table(a["ppg_green"][ci], d.fs, acc=acc)
        f2 = feature_table(a["ppg_ir"][ci], d.fs)[["snr_db", "template_corr", "hr_fft_bpm", "hr_peaks_bpm"]]
        parts.append(f1.join(f2.add_prefix("ir_")))
    ft = pd.concat(parts, ignore_index=True)
    ft.insert(0, "window_idx", idx)
    ft.insert(0, "t0_ms", a["t0_ms"][idx].astype(np.float64))
    ft.insert(0, "device", dev)
    ft.insert(0, "participant", pid)
    ft["hr_ref_bpm"] = a["hr_gt"][idx].astype(float)
    ft.to_parquet(out)
    return pid, dev, str(out), integ, d.exclusions, d.n, d.fs, sorted(d.arrays)


def multisite(args, out: Path):
    cache = out / "cache_features"
    cache.mkdir(parents=True, exist_ok=True)
    root = Path(args.multisite_root)
    parts = args.participants or list_participants(root)
    jobs = [(str(root), p, dev, (1 if dev == "Earring" else args.other_device_stride), args.allow_synthetic, str(cache))
            for p in parts for dev in args.devices]
    t = time.time()
    res = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(_features_job, jobs):
            if r is not None:
                res.append(r)
                print(f"  done {r[0]}/{r[1]} n={r[5]}  ({time.time() - t:.0f}s)", flush=True)
    integ = pd.DataFrame([x for r in res for x in r[3]])
    integ.to_csv(out / "integrity_checks.csv", index=False)
    excl = pd.DataFrame([{"participant": r[0], "device": r[1], "reason": k, "n": v} for r in res for k, v in r[4]],
                        columns=["participant", "device", "reason", "n"])
    excl.to_csv(out / "exclusions.csv", index=False)
    W = pd.concat([pd.read_parquet(r[2]) for r in res], ignore_index=True)
    # composite SQI: reference stats from ALL earring windows is descriptive only (Batch 1 has no model);
    # Batch 2 refits these stats on training subjects per fold.
    W["sqi_composite"], ref = composite_sqi(W)
    W["err_fft_bpm"] = (W["hr_fft_bpm"] - W["hr_ref_bpm"]).abs()
    W["err_peaks_bpm"] = (W["hr_peaks_bpm"] - W["hr_ref_bpm"]).abs()
    W.to_parquet(out / "window_summary.parquet")
    W.sample(min(len(W), 20000), random_state=0).to_csv(out / "window_summary_sample.csv", index=False)

    # participant summary
    nwin = pd.DataFrame([{"participant": r[0], "device": r[1], "n_windows_valid": r[5], "fs": r[6]} for r in res])
    ps = W.groupby(["participant", "device"]).agg(
        n_windows_analysed=("hr_ref_bpm", "size"), hr_ref_mean=("hr_ref_bpm", "mean"), hr_ref_sd=("hr_ref_bpm", "std"),
        snr_db_median=("snr_db", "median"), sqi_composite_median=("sqi_composite", "median"),
        acc_dyn_rms_median=("acc_dyn_rms", "median") if "acc_dyn_rms" in W else ("snr_db", "size"),
        mae_fft=("err_fft_bpm", "mean"), mae_peaks=("err_peaks_bpm", "mean"),
        fft_fail_frac=("hr_fft_bpm", lambda s: float(s.isna().mean())),
        peaks_fail_frac=("hr_peaks_bpm", lambda s: float(s.isna().mean()))).reset_index()
    ps = nwin.merge(ps, on=["participant", "device"], how="left")
    ps["hours_valid"] = ps["n_windows_valid"] / 3600.0  # 1-s stride -> one window per second
    ps.to_csv(out / "participant_summary.csv", index=False)

    # heuristic baseline vs reference, subject-level stats (Phase 2 steps 10-11)
    heur = []
    for dev, g in W.groupby("device"):
        for meth in ("fft", "peaks"):
            per = g.groupby("participant").apply(lambda h: regression_metrics(h["hr_ref_bpm"], h[f"hr_{meth}_bpm"])["MAE_bpm"],
                                                 include_groups=False)
            ci = subject_bootstrap_ci(per.values)
            m = regression_metrics(g["hr_ref_bpm"], g[f"hr_{meth}_bpm"])
            heur.append({"device": dev, "method": meth, "subject_MAE_mean": ci["mean"], "subject_MAE_sd": ci["sd"],
                         "subject_MAE_median": ci["median"], "ci95_low": ci["ci_low"], "ci95_high": ci["ci_high"],
                         "n_subjects": ci["n_subjects"], "pooled_MAE": m["MAE_bpm"], "pooled_RMSE": m["RMSE_bpm"],
                         "pearson_r": m["pearson_r"], "failure_frac": m["n_failed"] / max(len(g), 1)})
    heur = pd.DataFrame(heur)
    heur.to_csv(out / "heuristic_hr_vs_reference.csv", index=False)

    # SQI-vs-error association, per subject Spearman (descriptive; H1 is formally tested in Batch 2)
    from scipy.stats import spearmanr
    assoc = []
    for (dev, p), g in W.groupby(["device", "participant"]):
        for c in ["snr_db", "template_corr", "spec_conc", "spec_entropy", "ibi_cv", "sqi_composite", "acc_dyn_rms", "ppg_acc_freq_dist_hz"]:
            if c in g and g[c].notna().sum() > 30:
                r = spearmanr(g[c], g["err_fft_bpm"], nan_policy="omit")[0]
                assoc.append({"device": dev, "participant": p, "sqi": c, "spearman_rho": r})
    assoc = pd.DataFrame(assoc)
    assoc.to_csv(out / "sqi_error_association_per_subject.csv", index=False)

    figs = figures(W, args, out)
    summary = {
        "generated": dt.datetime.now().isoformat(timespec="seconds"),
        "SYNTHETIC_DATA": bool(args.allow_synthetic),
        "data_root": str(root), "devices": args.devices,
        "n_participants": int(W["participant"].nunique()),
        "participants": sorted(W["participant"].unique(), key=lambda s: int(s[1:])),
        "windows_valid_by_device": nwin.groupby("device")["n_windows_valid"].sum().to_dict(),
        "windows_valid_by_participant_device": {f"{r.participant}/{r.device}": int(r.n_windows_valid) for r in nwin.itertuples()},
        "hours_valid_by_device": (nwin.groupby("device")["n_windows_valid"].sum() / 3600).round(2).to_dict(),
        "paper_expected_windows": {"Earring": 692577, "Ring": 774046, "Watch": 904541, "Necklace": 904550},
        "sample_rates_hz": nwin.groupby("device")["fs"].unique().apply(lambda v: [float(x) for x in v]).to_dict(),
        "keys_present": {f"{r[0]}/{r[1]}": r[7] for r in res[:4]},
        "exclusions_total": excl.groupby("reason")["n"].sum().to_dict() if len(excl) else {},
        "integrity_failures": integ.loc[~integ["passed"], ["check", "scope", "detail"]].to_dict("records")[:200],
        "integrity_pass_rate": float(integ["passed"].mean()) if len(integ) else None,
        "stride_used_for_features": {d: (1 if d == "Earring" else args.other_device_stride) for d in args.devices},
        "hr_ref_distribution": W.groupby("device")["hr_ref_bpm"].describe(percentiles=[.05, .25, .5, .75, .95]).round(2).to_dict("index"),
        "sqi_distribution": W.groupby("device")[["snr_db", "template_corr", "spec_conc", "spec_entropy", "sqi_composite"]]
                             .median().round(3).to_dict("index"),
        "acc_dyn_rms_distribution": (W.groupby("device")["acc_dyn_rms"].describe(percentiles=[.5, .9, .99]).round(4).to_dict("index")
                                     if "acc_dyn_rms" in W else "accelerometer not present in windowed files"),
        "sqi_reference_stats_descriptive": ref,
        "heuristic_baselines": heur.round(3).to_dict("records"),
        "median_subject_spearman_sqi_vs_fft_error": assoc.groupby(["device", "sqi"])["spearman_rho"].median().round(3)
                                                        .unstack().to_dict("index") if len(assoc) else {},
        "environment": env_info(),
    }
    (out / "multisite_dataset_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    html_report(out / "multisite_quality_report.html", "Multi-site PPG — Batch 1 data & signal-quality report",
                summary, figs, [("Participant summary", ps), ("Heuristic HR vs ECG reference (subject-level)", heur),
                                ("Integrity checks (failures only)", integ[~integ["passed"]])], args.allow_synthetic)
    return summary


def figures(W, args, out):
    fd = out / "figures"
    fd.mkdir(exist_ok=True)
    figs = []
    figs.append(viz.hist(W["hr_ref_bpm"].values, "Reference HR from ECG (bpm)", fd / "hr_ref_by_device.png",
                         by={d: g["hr_ref_bpm"] for d, g in W.groupby("device")}))
    figs.append(viz.hist(W["snr_db"].values, "SNR (dB, Xue et al. definition)", fd / "snr_by_device.png",
                         by={d: g["snr_db"] for d, g in W.groupby("device")}))
    if "acc_dyn_rms" in W:
        figs.append(viz.hist(np.log10(W["acc_dyn_rms"].values + 1e-6), "log10 dynamic acc RMS (file units)",
                             fd / "acc_by_device.png", by={d: np.log10(g["acc_dyn_rms"] + 1e-6) for d, g in W.groupby("device")}))
    for dev, g in W.groupby("device"):
        figs.append(viz.binned_error_plot(g["sqi_composite"].values, g["err_fft_bpm"].values, g["participant"].values,
                                          f"{dev}: composite SQI quintile (label-free)", fd / f"err_vs_sqi_{dev}.png"))
        if "acc_dyn_rms" in g:
            figs.append(viz.binned_error_plot(g["acc_dyn_rms"].values, g["err_fft_bpm"].values, g["participant"].values,
                                              f"{dev}: dynamic-acc RMS quintile", fd / f"err_vs_motion_{dev}.png"))
            figs.append(viz.binned_error_plot(g["ppg_acc_freq_dist_hz"].values, g["err_fft_bpm"].values, g["participant"].values,
                                              f"{dev}: |f_PPG - f_ACC| (Hz) quintile, low = cadence lock", fd / f"err_vs_cadence_{dev}.png"))
    # representative windows: random draws (seeded) from earring SQI strata — not hand-picked
    rng = np.random.default_rng(0)
    E = W[W["device"] == "Earring"] if (W["device"] == "Earring").any() else W
    q = E["sqi_composite"].quantile([0.1, 0.9]).values
    strata = {"high_quality": E[E["sqi_composite"] >= q[1]], "low_quality": E[E["sqi_composite"] <= q[0]]}
    if "acc_dyn_rms" in E:
        strata["motion_corrupted"] = E[E["acc_dyn_rms"] >= E["acc_dyn_rms"].quantile(0.98)]
    for name, S in strata.items():
        for j in range(2):
            if not len(S):
                continue
            r = S.iloc[int(rng.integers(len(S)))]
            d = load_device(args.multisite_root, r["participant"], r["device"], allow_synthetic=args.allow_synthetic,
                            skip_keys=("ecg",))
            i = int(np.searchsorted(d.arrays["t0_ms"], r["t0_ms"]))
            a = d.arrays
            dyn = dynamic_acceleration(a["accel_x"][i], a["accel_y"][i], a["accel_z"][i]) if d.has_acc() else None
            figs.append(viz.plot_window(a["ppg_green"][i], d.fs,
                                        f"{name.replace('_', ' ')} #{j + 1} — {r['participant']} {r['device']} "
                                        f"(SQI={r['sqi_composite']:.2f}, SNR={r['snr_db']:.1f} dB)",
                                        fd / f"example_{name}_{j + 1}.png", dyn, r["hr_ref_bpm"], r["hr_fft_bpm"]))
    return figs


def html_report(path, title, summary, figs, tables, synthetic):
    def img(p):
        return f'<img src="data:image/png;base64,{base64.b64encode(Path(p).read_bytes()).decode()}" style="max-width:100%;margin:6px 0">'
    banner = ('<p style="background:#fde2e1;padding:10px;border:2px solid #c0392b"><b>SYNTHETIC DATA — pipeline dry run only. '
              'No number on this page describes the real dataset.</b></p>') if synthetic else ""
    h = [f"<html><head><meta charset='utf-8'><title>{title}</title><style>body{{font-family:sans-serif;max-width:1000px;margin:auto;padding:12px}}"
         "table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ccc;padding:3px 6px}</style></head><body>",
         f"<h1>{title}</h1>", banner, f"<p>Generated {summary.get('generated')}</p>"]
    keep = {k: v for k, v in summary.items() if k not in ("environment", "windows_valid_by_participant_device", "keys_present")}
    h.append("<h2>Summary</h2><pre style='font-size:11px;white-space:pre-wrap'>" + json.dumps(keep, indent=1, default=str)[:20000] + "</pre>")
    for name, df in tables:
        h.append(f"<h2>{name}</h2>" + (df.round(3).to_html(index=False) if len(df) else "<p>none</p>"))
    h.append("<h2>Figures</h2>" + "".join(img(f) for f in figs))
    h.append("</body></html>")
    Path(path).write_text("\n".join(h))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--multisite-root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--devices", nargs="+", default=list(DEVICES))
    ap.add_argument("--participants", nargs="*")
    ap.add_argument("--other-device-stride", type=int, default=8,
                    help="non-earring devices: analyse every k-th window (k=8 -> non-overlapping)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--allow-synthetic", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "environment.json").write_text(json.dumps(env_info(), indent=1))
    if a.multisite_root:
        print("[batch1] Multi-site PPG ...")
        s = multisite(a, out)
        print(json.dumps({k: s[k] for k in ("n_participants", "windows_valid_by_device", "integrity_pass_rate")}, indent=1))


if __name__ == "__main__":
    main()
