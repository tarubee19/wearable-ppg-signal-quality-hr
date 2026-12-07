"""BATCH 2 / Phases 3-4, CPU part: heuristic + classical-ML HR baselines under subject-wise CV,
SQI / motion stratification (HR-6, HR-7), selective prediction (HR-8), leakage sensitivity (H4).

Input: window_summary.parquet produced by run_batch1 (label-free features + hr_ref_bpm).
Every threshold (SQI z-stats, SQI tercile edges, motion tercile edges, selective-prediction
cut-offs) is fit on TRAINING (or validation) participants of the fold only.
Outputs (appended, never overwritten): HR_results.csv (per fold x participant x stratum),
hr_predictions_<exp>.parquet, splits/hr_folds.json, risk_coverage.csv, summary json.
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore", message="An input array is constant")

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..data.split_utils import assert_disjoint, grouped_kfold_with_val, random_window_split, save_split
from ..evaluation.confidence_intervals import paired_subject_bootstrap, subject_bootstrap_ci
from ..evaluation.metrics import regression_metrics, risk_coverage
from ..signal.signal_quality import composite_sqi
from .registry import Registry, code_version

PPG_FEATS = ["hr_fft_bpm", "hr_peaks_bpm", "dom_freq_hz", "n_beats", "td_std", "td_range", "td_kurtosis",
             "td_zero_cross_rate", "td_d1_std", "td_hjorth_mobility", "skewness", "ac_dc_ratio", "amp_cv"]
SQI_FEATS = ["snr_db", "snr_harmonic_db", "template_corr", "ibi_cv", "ibi_plausible_frac", "spec_conc",
             "spec_entropy", "peak_ratio", "xue_valid", "hr_peak_fft_diff"]
ACC_FEATS = ["acc_mag_mean", "acc_mag_std", "acc_dyn_rms", "acc_motion_power", "acc_dom_freq_hz",
             "acc_band_power_frac", "ppg_acc_freq_dist_hz", "ppg_acc_coincident", "acc_peak_conc"]
FEATURE_SETS = {"HR-1_ppg": PPG_FEATS, "HR-2_ppg_acc": PPG_FEATS + ACC_FEATS,
                "HR-3_ppg_sqi": PPG_FEATS + SQI_FEATS, "HR-4_ppg_acc_sqi": PPG_FEATS + ACC_FEATS + SQI_FEATS}


def make_models(seed: int):
    return {
        "linear": make_pipeline(StandardScaler(), LinearRegression()),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "random_forest": RandomForestRegressor(n_estimators=100, max_depth=16, min_samples_leaf=20,
                                               max_samples=0.2, n_jobs=-1, random_state=seed),
        "hist_gbr": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                  l2_regularization=1.0, random_state=seed),
        # residual variants: learn a correction to the FFT estimate (trees cannot extrapolate HR range)
        "ridge_resid": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "hist_gbr_resid": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                        l2_regularization=1.0, random_state=seed),
    }


def _prep(X: pd.DataFrame, med: pd.Series | None = None):
    """Median-impute NaNs with TRAINING medians (returned for reuse on val/test)."""
    if med is None:
        med = X.median()
    return X.fillna(med).fillna(0.0).to_numpy(np.float32), med


def _rows(df, pred_col, exp_id, model, mods, site, protocol, fold, coverage=1.0, extra=None):
    out = []
    for s, g in df.groupby("participant"):
        m = regression_metrics(g["hr_ref_bpm"], g[pred_col])
        out.append({"experiment_id": exp_id, "model_name": model, "input_modalities": mods, "dataset": "multisite_ppg",
                    "wearable_site": site, "split_protocol": protocol, "fold": fold, "participant_id": s,
                    "MAE_bpm": m["MAE_bpm"], "RMSE_bpm": m["RMSE_bpm"], "signed_bias_bpm": m["signed_bias_bpm"],
                    "error_std_bpm": m["error_std_bpm"], "median_absolute_error_bpm": m["median_absolute_error_bpm"],
                    "pearson_r": m["pearson_r"], "spearman_r": m["spearman_r"], "within_5_bpm": m["within_5_bpm"],
                    "within_10_bpm": m["within_10_bpm"], "coverage": coverage, "n_windows": m["n"],
                    "n_failed": m["n_failed"], "motion_group": "all", "SQI_group": "all", **(extra or {})})
    return out


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reg = Registry(out / "experiment_registry.jsonl")
    W = pd.read_parquet(args.window_summary)
    W = W[np.isfinite(W["hr_ref_bpm"])]
    rows, rc_rows, summ = [], [], {"generated": dt.datetime.now().isoformat(timespec="seconds"),
                                   "code_version": code_version(Path(__file__).parents[2]), "seed": args.seed}
    sites = args.sites
    for site in sites:
        D = W[W["device"] == site].reset_index(drop=True)
        if args.max_windows_per_participant:
            D = (D.groupby("participant", group_keys=False)
                 .apply(lambda g: g.iloc[:: max(1, len(g) // args.max_windows_per_participant)]))
        subjects = sorted(D["participant"].unique(), key=lambda s: int(str(s)[1:]) if str(s)[1:].isdigit() else s)
        folds = grouped_kfold_with_val(subjects, n_folds=args.folds, n_val=args.n_val, seed=args.seed)
        save_split({"site": site, "seed": args.seed, "folds": folds}, out / "splits" / f"hr_folds_{site}.json")
        preds = []
        for f in folds:
            k = f["fold"]
            tr, va, te = (D[D["participant"].isin(f[x])] for x in ("train", "val", "test"))
            assert_disjoint(train=tr["participant"].unique(), val=va["participant"].unique(), test=te["participant"].unique())
            te = te.copy()
            # heuristic baselines (no fitting) -------------------------------------------------
            for meth in ("fft", "peaks"):
                rows += _rows(te.assign(_p=te[f"hr_{meth}_bpm"]), "_p", f"B{2 if meth == 'peaks' else 3}_heuristic_{meth}",
                              meth, "ppg_green", site, f"grouped{args.folds}fold", k)
            # label-free quality score with TRAINING-subject statistics -------------------------
            _, ref = composite_sqi(tr)
            for part in (tr, va, te):
                part.loc[:, "sqi_c"] = composite_sqi(part, ref)[0].values if len(part) else []
            sqi_edges = np.nanquantile(tr["sqi_c"], [1 / 3, 2 / 3])
            mot_edges = np.nanquantile(tr["acc_dyn_rms"], [1 / 3, 2 / 3]) if "acc_dyn_rms" in tr else None
            te["SQI_group"] = np.select([te["sqi_c"] <= sqi_edges[0], te["sqi_c"] <= sqi_edges[1]], ["low", "medium"], "high")
            if mot_edges is not None:
                te["motion_group"] = np.select([te["acc_dyn_rms"] <= mot_edges[0], te["acc_dyn_rms"] <= mot_edges[1]],
                                               ["low", "medium"], "high")
            # classical ML -------------------------------------------------------------------
            for fs_name, cols in FEATURE_SETS.items():
                cols = [c for c in cols if c in D]
                Xtr, med = _prep(tr[cols])
                Xva, _ = _prep(va[cols], med)
                Xte, _ = _prep(te[cols], med)
                for mname, model in make_models(args.seed).items():
                    if mname in args.skip_models:
                        continue
                    exp = f"{fs_name}_{mname}"
                    run_id = f"{exp}_{site}_f{k}_s{args.seed}"
                    resid = mname.endswith("_resid")
                    base = {n: part["hr_fft_bpm"].fillna(med["hr_fft_bpm"]).to_numpy() for n, part in (("tr", tr), ("va", va), ("te", te))}
                    ytr = tr["hr_ref_bpm"].to_numpy() - (base["tr"] if resid else 0)
                    model.fit(Xtr, ytr)
                    pcol = f"pred_{exp}"
                    te[pcol] = model.predict(Xte) + (base["te"] if resid else 0)
                    val_mae = (float(np.mean(np.abs(model.predict(Xva) + (base["va"] if resid else 0) - va["hr_ref_bpm"].to_numpy())))
                               if len(va) else np.nan)
                    rows += _rows(te, pcol, fs_name, mname, fs_name.split("_", 1)[1], site, f"grouped{args.folds}fold", k,
                                  extra={"val_MAE_bpm": val_mae})
                    for grp_col in ("SQI_group", "motion_group"):
                        if grp_col not in te:
                            continue
                        for gname, g in te.groupby(grp_col):
                            for r in _rows(g, pcol, fs_name, mname, fs_name.split("_", 1)[1], site, f"grouped{args.folds}fold", k):
                                r[grp_col] = gname
                                rows.append(r)
                    reg.log(run_id, "complete", val_MAE_bpm=val_mae, n_train=len(tr), n_test=len(te))
            # HR-8 selective prediction on the primary model ---------------------------------
            prim = next(f"pred_HR-4_ppg_acc_sqi_{m}" for m in (args.primary_model, "hist_gbr", "ridge")
                        if f"pred_HR-4_ppg_acc_sqi_{m}" in te)
            err = (te[prim] - te["hr_ref_bpm"]).abs().to_numpy()
            rng = np.random.default_rng(args.seed + k)
            confs = {"sqi_composite": te["sqi_c"].to_numpy(),
                     "estimator_agreement": -te["hr_peak_fft_diff"].to_numpy(),
                     "random": rng.random(len(te))}
            if "ppg_acc_freq_dist_hz" in te:
                confs["sqi_plus_cadence"] = te["sqi_c"].to_numpy() + np.clip(te["ppg_acc_freq_dist_hz"].fillna(1).to_numpy(), 0, 0.5)
            for cname, c in confs.items():
                for s, idx in te.groupby("participant").indices.items():
                    tab, aurc = risk_coverage(err[idx], c[idx])
                    for r in tab.to_dict("records"):
                        rc_rows.append({"site": site, "fold": k, "participant_id": s, "confidence": cname, "AURC": aurc, **r})
            preds.append(te)
        P = pd.concat(preds, ignore_index=True)
        P.drop(columns=[c for c in P.columns if c.startswith(("td_", "acc_", "ir_"))]).to_parquet(out / f"hr_predictions_{site}.parquet")
        # H4 leakage-sensitivity: random window split, same primary model
        if args.leakage and site == "Earring":
            cols = [c for c in FEATURE_SETS["HR-4_ppg_acc_sqi"] if c in D]
            tri, tei = random_window_split(len(D), 0.2, args.seed)
            Xtr, med = _prep(D.iloc[tri][cols])
            Xte, _ = _prep(D.iloc[tei][cols], med)
            pm = args.primary_model
            b_tr = D.iloc[tri]["hr_fft_bpm"].fillna(med["hr_fft_bpm"]).to_numpy() if pm.endswith("_resid") else 0
            b_te = D.iloc[tei]["hr_fft_bpm"].fillna(med["hr_fft_bpm"]).to_numpy() if pm.endswith("_resid") else 0
            m = make_models(args.seed)[pm].fit(Xtr, D.iloc[tri]["hr_ref_bpm"].to_numpy() - b_tr)
            T = D.iloc[tei].copy()
            T["_p"] = m.predict(Xte) + b_te
            rows += _rows(T, "_p", "H4_leakage_random_window", pm, "ppg_acc_sqi", site,
                          "random_window_LEAKAGE_SENSITIVITY_ONLY", -1)
    R = pd.DataFrame(rows)
    R["date"] = dt.date.today().isoformat()
    R["code_version"] = summ["code_version"]
    R["seed"] = args.seed
    hdr = not (out / "HR_results.csv").exists()
    R.to_csv(out / "HR_results.csv", mode="a", header=hdr, index=False)
    RC = pd.DataFrame(rc_rows)
    RC.to_csv(out / "risk_coverage.csv", mode="a", header=not (out / "risk_coverage.csv").exists(), index=False)
    summ["headline"] = headline(R, RC)
    (out / f"hr_classical_summary_s{args.seed}.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps(summ["headline"], indent=1, default=str)[:6000])


def headline(R: pd.DataFrame, RC: pd.DataFrame) -> dict:
    """Subject-level mean, SD, median, bootstrap CI for every (site, experiment, model) on the all-window rows."""
    h = {}
    A = R[(R["motion_group"] == "all") & (R["SQI_group"] == "all")]
    for (site, exp, model, prot), g in A.groupby(["wearable_site", "experiment_id", "model_name", "split_protocol"]):
        ci = subject_bootstrap_ci(g.groupby("participant_id")["MAE_bpm"].mean().values, n_boot=5000)
        h[f"{site}|{exp}|{model}|{prot}"] = {k: round(v, 3) if isinstance(v, float) else v for k, v in ci.items()}
    # paired H2 (ACC adds?) and H1 (low vs high SQI) for the primary model on Earring
    try:
        E = R[(R["wearable_site"] == "Earring") & (R["model_name"] == "hist_gbr_resid") & (R["motion_group"] == "all") & (R["SQI_group"] == "all")]
        a = E[E["experiment_id"] == "HR-2_ppg_acc"].groupby("participant_id")["MAE_bpm"].mean()
        b = E[E["experiment_id"] == "HR-1_ppg"].groupby("participant_id")["MAE_bpm"].mean()
        h["H2_paired_dMAE_ppgacc_minus_ppg_Earring_hist_gbr_resid"] = paired_subject_bootstrap(a.loc[b.index], b, n_boot=5000)
        S = R[(R["wearable_site"] == "Earring") & (R["model_name"] == "hist_gbr_resid") & (R["experiment_id"] == "HR-4_ppg_acc_sqi")]
        lo = S[S["SQI_group"] == "low"].groupby("participant_id")["MAE_bpm"].mean()
        hi = S[S["SQI_group"] == "high"].groupby("participant_id")["MAE_bpm"].mean()
        idx = lo.index.intersection(hi.index)
        h["H1_paired_dMAE_lowSQI_minus_highSQI_Earring"] = paired_subject_bootstrap(lo.loc[idx], hi.loc[idx], n_boot=5000)
    except Exception as e:  # noqa: BLE001
        h["paired_tests_error"] = repr(e)
    if len(RC):
        t = RC.groupby(["site", "confidence", "coverage"])["retained_MAE"].mean().round(3).unstack()
        h["HR8_retained_MAE_by_confidence_coverage"] = {f"{a}|{b}": {str(c): v for c, v in r.items()} for (a, b), r in t.iterrows()}
        a = RC.groupby(["site", "confidence"])["AURC"].mean().round(3)
        h["HR8_AURC"] = {f"{s}|{c}": v for (s, c), v in a.items()}
    return h


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-summary", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sites", nargs="+", default=["Earring", "Ring", "Watch", "Necklace"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-val", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-windows-per-participant", type=int, default=0)
    ap.add_argument("--skip-models", nargs="*", default=[])
    ap.add_argument("--primary-model", default="hist_gbr_resid",
                    help="model used for HR-8 selective prediction and H4 (fixed a priori)")
    ap.add_argument("--no-leakage", dest="leakage", action="store_false")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
