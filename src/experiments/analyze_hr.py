"""BATCH 2 / Phases 4 + 8 (HR): hypothesis tests H1-H4, site comparison, ablations, figures.

Pure analysis of saved artifacts - no model is retrained here.
Inputs : window_summary.parquet (Batch 1), <batch2>/hr_predictions_<site>.parquet, HR_results.csv,
         splits/hr_folds_<site>.json (classical), cnn_pred_*.parquet (GPU runs).
Outputs: <out>/hr_analysis/*.csv, hypothesis_tests_hr.json, figures/*.png

Label use: reference HR is used ONLY to score errors. Every quality/motion threshold is fit on
training (tercile edges) or validation (selective-prediction cut-offs) participants of the fold.
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, wilcoxon

from ..evaluation.confidence_intervals import subject_bootstrap_ci
from ..evaluation.metrics import regression_metrics, risk_coverage
from ..signal.signal_quality import composite_sqi

COVS = (1.0, 0.9, 0.8, 0.7, 0.6)
PRIMARY = "pred_HR-4_ppg_acc_sqi_hist_gbr_resid"
SITES = ("Earring", "Ring", "Watch", "Necklace")


def _ci(v, n_boot=10000):
    return {k: (round(x, 4) if isinstance(x, float) else x) for k, x in subject_bootstrap_ci(np.asarray(v, float), n_boot=n_boot).items()}


def _wil(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(wilcoxon(v).pvalue) if len(v) >= 5 and np.any(v != 0) else np.nan


def paired(a: pd.Series, b: pd.Series) -> dict:
    """a - b over subjects present in both."""
    idx = a.dropna().index.intersection(b.dropna().index)
    d = (a.loc[idx] - b.loc[idx]).to_numpy()
    return {**_ci(d), "wilcoxon_p": _wil(d), "n_a_lower": int((d < 0).sum()), "n_a_higher": int((d > 0).sum())}


def load(a):
    b2 = Path(a.batch2)
    W = pd.read_parquet(a.window_summary)
    W = W[np.isfinite(W["hr_ref_bpm"])]
    preds = {s: pd.read_parquet(b2 / f"hr_predictions_{s}.parquet") for s in SITES if (b2 / f"hr_predictions_{s}.parquet").exists()}
    folds = {s: json.loads((b2 / "splits" / f"hr_folds_{s}.json").read_text())["folds"] for s in preds}
    cnn = []
    for p in sorted(Path(a.cnn_dir).glob("cnn_pred_*.parquet")):
        d = pd.read_parquet(p)
        name = p.stem.replace("cnn_pred_", "")
        d["exp"] = "HR-2_ppg_acc_cnn" if name.startswith("HR-2") else "HR-1_ppg_cnn"
        d["fold"] = int(name.split("_f")[-1].split("_")[0])
        cnn.append(d)
    C = pd.concat(cnn, ignore_index=True) if cnn else pd.DataFrame()
    R = pd.read_csv(b2 / "HR_results.csv") if (b2 / "HR_results.csv").exists() else pd.DataFrame()
    return W, preds, folds, C, R


def fold_of(folds):
    return {s: f["fold"] for f in folds for s in f["test"]}


def add_window_context(P, W, site, folds):
    """Attach acc_dyn_rms and training-fold motion terciles (edges from TRAINING subjects only)."""
    Ws = W[W["device"] == site]
    cols = [c for c in ("acc_dyn_rms", "ppg_acc_freq_dist_hz", "snr_db", "template_corr") if c in Ws and c not in P]
    if cols:
        P = P.merge(Ws[["participant", "t0_ms"] + cols], on=["participant", "t0_ms"], how="left")
    fo = fold_of(folds)
    P["fold"] = P["participant"].map(fo)
    if "acc_dyn_rms" in P and "motion_group" not in P:
        P["motion_group"] = None
        for f in folds:
            e = np.nanquantile(Ws[Ws["participant"].isin(f["train"])]["acc_dyn_rms"], [1 / 3, 2 / 3])
            m = P["fold"] == f["fold"]
            P.loc[m, "motion_group"] = np.select([P.loc[m, "acc_dyn_rms"] <= e[0], P.loc[m, "acc_dyn_rms"] <= e[1]],
                                                 ["low", "medium"], "high")
    return P


def subj_mae(P, col, y="hr_ref_bpm"):
    return P.assign(_e=(P[col] - P[y]).abs()).groupby("participant")["_e"].mean()


# ------------------------------------------------------------------------------------------ H1
def h1(P, pred_cols, sqi="sqi_c"):
    rows, tests = [], {}
    for name, col in pred_cols.items():
        e = P[col] - P["hr_ref_bpm"]
        per = []
        for s, g in P.assign(_e=e, _ae=e.abs()).groupby("participant"):
            ok = g[[sqi, "_e"]].notna().all(1)
            g = g[ok]
            if len(g) < 30:
                continue
            r = {"model": name, "participant": s, "n": len(g),
                 "spearman_sqi_abs_err": spearmanr(g[sqi], g["_ae"])[0], "pearson_sqi_abs_err": pearsonr(g[sqi], g["_ae"])[0],
                 "spearman_sqi_signed_err": spearmanr(g[sqi], g["_e"])[0], "pearson_sqi_signed_err": pearsonr(g[sqi], g["_e"])[0]}
            if "acc_dyn_rms" in g and g["acc_dyn_rms"].notna().sum() > 30:
                r["spearman_motion_abs_err"] = spearmanr(g["acc_dyn_rms"], g["_ae"], nan_policy="omit")[0]
            for grp in ("low", "medium", "high"):
                gg = g[g["SQI_group"] == grp]
                r[f"MAE_sqi_{grp}"] = float(gg["_ae"].mean()) if len(gg) else np.nan
                r[f"RMSE_sqi_{grp}"] = float(np.sqrt((gg["_e"] ** 2).mean())) if len(gg) else np.nan
                if "motion_group" in g:
                    gm = g[g["motion_group"] == grp]
                    r[f"MAE_motion_{grp}"] = float(gm["_ae"].mean()) if len(gm) else np.nan
            per.append(r)
        D = pd.DataFrame(per)
        rows.append(D)
        rho = D["spearman_sqi_abs_err"]
        pooled_ok = P[[sqi]].join(e.rename("_e")).dropna()
        tests[name] = {
            "per_subject_spearman_abs": {**_ci(rho, 10000), "wilcoxon_p_vs_0": _wil(rho),
                                         "n_negative": int((rho < 0).sum()), "n_subjects": int(rho.notna().sum())},
            "per_subject_pearson_abs_mean": float(D["pearson_sqi_abs_err"].mean()),
            "per_subject_spearman_signed_mean": float(D["spearman_sqi_signed_err"].mean()),
            "pooled_spearman_abs": float(spearmanr(pooled_ok[sqi], pooled_ok["_e"].abs())[0]),
            "pooled_pearson_abs": float(pearsonr(pooled_ok[sqi], pooled_ok["_e"].abs())[0]),
            "MAE_by_SQI_tercile_subject_mean": {g: float(D[f"MAE_sqi_{g}"].mean()) for g in ("low", "medium", "high")},
            "RMSE_by_SQI_tercile_subject_mean": {g: float(D[f"RMSE_sqi_{g}"].mean()) for g in ("low", "medium", "high")},
            "paired_low_minus_high_SQI": paired(D.set_index("participant")["MAE_sqi_low"], D.set_index("participant")["MAE_sqi_high"]),
        }
        if "MAE_motion_low" in D:
            tests[name]["MAE_by_motion_tercile_subject_mean"] = {g: float(D[f"MAE_motion_{g}"].mean()) for g in ("low", "medium", "high")}
            tests[name]["paired_high_minus_low_motion"] = paired(D.set_index("participant")["MAE_motion_high"],
                                                                 D.set_index("participant")["MAE_motion_low"])
            tests[name]["per_subject_spearman_motion_abs"] = _ci(D["spearman_motion_abs_err"])
        t = tests[name]
        t["H1_supported"] = bool(t["per_subject_spearman_abs"]["median"] < 0 and t["per_subject_spearman_abs"]["ci_high"] < 0
                                 and t["paired_low_minus_high_SQI"]["ci_low"] > 0)
    return pd.concat(rows, ignore_index=True), tests


# ------------------------------------------------------------------------------------------ H2
def h2(P, a_col, b_col, label):
    """a = PPG+ACC, b = PPG-only."""
    A, B = subj_mae(P, a_col), subj_mae(P, b_col)
    out = {"label": label, "MAE_ppg_acc": _ci(A), "MAE_ppg": _ci(B),
           "pooled_ppg_acc": regression_metrics(P["hr_ref_bpm"], P[a_col]),
           "pooled_ppg": regression_metrics(P["hr_ref_bpm"], P[b_col]),
           "paired_dMAE_ppgacc_minus_ppg": paired(A, B)}
    out["relative_change_pct"] = float(100 * out["paired_dMAE_ppgacc_minus_ppg"]["mean"] / out["MAE_ppg"]["mean"])
    by = {}
    for grp in ("low", "medium", "high"):
        g = P[P["motion_group"] == grp]
        if len(g):
            by[grp] = paired(subj_mae(g, a_col), subj_mae(g, b_col))
    out["dMAE_by_motion"] = by
    if {"low", "high"} <= set(by):
        dl = subj_mae(P[P["motion_group"] == "low"], a_col) - subj_mae(P[P["motion_group"] == "low"], b_col)
        dh = subj_mae(P[P["motion_group"] == "high"], a_col) - subj_mae(P[P["motion_group"] == "high"], b_col)
        out["dMAE_high_minus_low_motion"] = paired(dh, dl)
    d = out["paired_dMAE_ppgacc_minus_ppg"]
    out["H2_overall_supported"] = bool(d["mean"] < 0 and d["ci_high"] < 0)
    out["H2_motion_part_supported"] = bool(out.get("dMAE_high_minus_low_motion", {}).get("ci_high", 1) < 0)
    return out


# ------------------------------------------------------------------------------------------ H3
def sqi_for_fold(W, site, f):
    """Composite SQI for val and test windows with TRAINING-subject reference stats."""
    Ws = W[W["device"] == site]
    _, ref = composite_sqi(Ws[Ws["participant"].isin(f["train"])])
    out = {}
    for k in ("val", "test"):
        g = Ws[Ws["participant"].isin(f[k])][["participant", "t0_ms", "hr_peak_fft_diff"]].copy()
        g["sqi_c"] = composite_sqi(Ws[Ws["participant"].isin(f[k])], ref)[0].values
        out[k] = g
    return out


def h3(P, W, site, folds, pred_cols, seed=0):
    """Thresholds = quantiles of the confidence score on VALIDATION participants (label-free)."""
    rows = []
    rng = np.random.default_rng(seed)
    for f in folds:
        s = sqi_for_fold(W, site, f)
        te = P[P["participant"].isin(f["test"])].drop(columns=[c for c in ("sqi_c",) if c in P]).merge(
            s["test"][["participant", "t0_ms", "sqi_c"]], on=["participant", "t0_ms"], how="left")
        confs = {"sqi_composite": (s["val"]["sqi_c"].to_numpy(), te["sqi_c"].to_numpy()),
                 "estimator_agreement": (-s["val"]["hr_peak_fft_diff"].to_numpy(), -te["hr_peak_fft_diff"].to_numpy())}
        for name, col in pred_cols.items():
            err = (te[col] - te["hr_ref_bpm"]).abs().to_numpy()
            for cname, (cv, ct) in confs.items():
                cv = cv[np.isfinite(cv)]
                ct = np.where(np.isfinite(ct), ct, -np.inf)          # missing confidence -> rejected first
                for cov in COVS:
                    thr = -np.inf if cov >= 1 else np.quantile(cv, 1 - cov)
                    keep = ct >= thr if cov < 1 else np.ones(len(ct), bool)
                    for p, idx in te.groupby("participant").indices.items():
                        k = keep[idx]
                        e = err[idx]
                        rows.append({"site": site, "model": name, "confidence": cname, "fold": f["fold"], "participant": p,
                                     "target_coverage": cov, "threshold": thr, "realized_coverage": float(k.mean()),
                                     "retained_MAE": float(e[k].mean()) if k.any() else np.nan,
                                     "retained_RMSE": float(np.sqrt((e[k] ** 2).mean())) if k.any() else np.nan,
                                     "full_MAE": float(e.mean())})
                # random rejection matched to realized coverage per participant
            for cov in COVS:
                for p, idx in te.groupby("participant").indices.items():
                    e = err[idx]
                    m = max(1, int(round(cov * len(e))))
                    sel = rng.permutation(len(e))[:m]
                    rows.append({"site": site, "model": name, "confidence": "random", "fold": f["fold"], "participant": p,
                                 "target_coverage": cov, "threshold": np.nan, "realized_coverage": m / len(e),
                                 "retained_MAE": float(e[sel].mean()), "retained_RMSE": float(np.sqrt((e[sel] ** 2).mean())),
                                 "full_MAE": float(e.mean())})
    S = pd.DataFrame(rows)
    # within-test ranking AURC (no threshold needed; ranking is label-free)
    au = []
    for f in folds:
        s = sqi_for_fold(W, site, f)
        te = P[P["participant"].isin(f["test"])].drop(columns=[c for c in ("sqi_c",) if c in P]).merge(
            s["test"][["participant", "t0_ms", "sqi_c"]], on=["participant", "t0_ms"], how="left")
        for name, col in pred_cols.items():
            err = (te[col] - te["hr_ref_bpm"]).abs().to_numpy()
            for cname, c in (("sqi_composite", te["sqi_c"].to_numpy()), ("estimator_agreement", -te["hr_peak_fft_diff"].to_numpy()),
                             ("random", rng.random(len(te)))):
                for p, idx in te.groupby("participant").indices.items():
                    _, a = risk_coverage(err[idx], np.where(np.isfinite(c[idx]), c[idx], -1e9))
                    au.append({"site": site, "model": name, "confidence": cname, "participant": p, "AURC": a})
    return S, pd.DataFrame(au)


def h3_tests(S, AU):
    out = {}
    for (model,), g in S.groupby(["model"]):
        sq = g[g["confidence"] == "sqi_composite"]
        full = sq[sq["target_coverage"] == 1.0].set_index("participant")["retained_MAE"]
        c80 = sq[sq["target_coverage"] == 0.8].set_index("participant")["retained_MAE"]
        a = AU[AU["model"] == model].pivot_table(index="participant", columns="confidence", values="AURC")
        tab = g.groupby(["confidence", "target_coverage"]).agg(realized_coverage=("realized_coverage", "mean"),
                                                               retained_MAE=("retained_MAE", "mean"),
                                                               retained_RMSE=("retained_RMSE", "mean"),
                                                               n_subj_with_nothing_retained=("retained_MAE", lambda x: int(x.isna().sum())))
        out[model] = {"table": {f"{c}|{k}": {kk: round(float(vv), 4) for kk, vv in r.items()} for (c, k), r in tab.iterrows()},
                      "dMAE_80cov_minus_full": paired(c80, full),
                      "AURC_subject_mean": {c: float(a[c].mean()) for c in a},
                      "dAURC_sqi_minus_random": paired(a["sqi_composite"], a["random"]),
                      "dAURC_agreement_minus_random": paired(a["estimator_agreement"], a["random"])}
        o = out[model]
        o["H3_supported"] = bool(o["dMAE_80cov_minus_full"]["ci_high"] < 0 and o["dAURC_sqi_minus_random"]["ci_high"] < 0)
    return out


# ------------------------------------------------------------------------------------------ H4
def h4(R):
    A = R[(R["wearable_site"] == "Earring") & (R["motion_group"] == "all") & (R["SQI_group"] == "all")]
    leak = A[A["experiment_id"] == "H4_leakage_random_window"].groupby("participant_id")["MAE_bpm"].mean()
    cv = A[(A["experiment_id"] == "HR-4_ppg_acc_sqi") & (A["model_name"] == "hist_gbr_resid")].groupby("participant_id")["MAE_bpm"].mean()
    if not len(leak):
        return {"status": "not run"}
    d = paired(cv, leak)
    return {"MAE_subject_wise_CV": _ci(cv), "MAE_random_window_split_LEAKAGE": _ci(leak), "paired_dMAE_cv_minus_leak": d,
            "H4_supported": bool(d["mean"] > 0 and d["ci_low"] > 0)}


# ------------------------------------------------------------------------------------------ tables
def model_table(R, C):
    A = R[(R["motion_group"] == "all") & (R["SQI_group"] == "all")]
    rows = []
    for (site, exp, m, prot), g in A.groupby(["wearable_site", "experiment_id", "model_name", "split_protocol"]):
        per = g.groupby("participant_id")[["MAE_bpm", "RMSE_bpm", "signed_bias_bpm"]].mean()
        rows.append({"site": site, "experiment": exp, "model": m, "protocol": prot, **{f"MAE_{k}": v for k, v in _ci(per["MAE_bpm"], 5000).items()},
                     "RMSE_subject_mean": per["RMSE_bpm"].mean(), "bias_subject_mean": per["signed_bias_bpm"].mean()})
    if len(C):
        for exp, g in C.groupby("exp"):
            per = g.groupby("participant").apply(lambda h: pd.Series(regression_metrics(h["y"], h["pred"])))
            rows.append({"site": "Earring", "experiment": exp.rsplit("_cnn", 1)[0], "model": "cnn" if "acc" not in exp else "cnn_two_branch",
                         "protocol": "grouped5fold", **{f"MAE_{k}": v for k, v in _ci(per["MAE_bpm"], 5000).items()},
                         "RMSE_subject_mean": per["RMSE_bpm"].mean(), "bias_subject_mean": per["signed_bias_bpm"].mean()})
    return pd.DataFrame(rows)


def site_table(R, preds, W):
    rows = []
    for site, P in preds.items():
        for col, name in ((PRIMARY, "hist_gbr_resid (HR-4)"), ("hr_fft_bpm", "FFT heuristic")):
            if col not in P:
                continue
            per = P.assign(_e=P[col] - P["hr_ref_bpm"]).groupby("participant")["_e"].agg(
                MAE=lambda e: e.abs().mean(), RMSE=lambda e: np.sqrt((e ** 2).mean()), bias="mean")
            Ws = W[W["device"] == site]
            r = {"site": site, "method": name, "n_participants": P["participant"].nunique(), "n_windows": len(P),
                 **{f"MAE_{k}": v for k, v in _ci(per["MAE"], 5000).items()}, "RMSE_subject_mean": per["RMSE"].mean(),
                 "bias_subject_mean": per["bias"].mean(), "snr_db_median": Ws["snr_db"].median(),
                 "template_corr_median": Ws["template_corr"].median(),
                 "acc_dyn_rms_median": Ws["acc_dyn_rms"].median() if "acc_dyn_rms" in Ws else np.nan}
            if "motion_group" in P:
                for grp in ("low", "medium", "high"):
                    g = P[P["motion_group"] == grp]
                    r[f"MAE_motion_{grp}"] = subj_mae(g, col).mean() if len(g) else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def holm(pvals: dict) -> dict:
    items = sorted([(k, v) for k, v in pvals.items() if v is not None and np.isfinite(v)], key=lambda x: x[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = {"p_raw": p, "p_holm": running}
    return out


# ------------------------------------------------------------------------------------------ figures
def figures(out, MT, ST, H1D, S, Ecnn, preds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = out / "figures"
    fd.mkdir(parents=True, exist_ok=True)
    E = MT[(MT["site"] == "Earring") & (MT["protocol"].str.startswith("grouped"))].sort_values("MAE_mean")
    fig, ax = plt.subplots(figsize=(9, max(4, 0.28 * len(E))))
    lab = E["experiment"] + " | " + E["model"]
    ax.errorbar(E["MAE_mean"], range(len(E)), xerr=[E["MAE_mean"] - E["MAE_ci_low"], E["MAE_ci_high"] - E["MAE_mean"]], fmt="o", capsize=2)
    ax.set_yticks(range(len(E)), lab, fontsize=7)
    ax.set(xlabel="Per-participant MAE (bpm), mean with 95% participant bootstrap CI", title="Earring HR, subject-wise 5-fold CV (ablation view)")
    fig.tight_layout(); fig.savefig(fd / "hr_model_comparison_ablation.png", dpi=130); plt.close(fig)
    if len(Ecnn):
        per = Ecnn.groupby(["participant", "exp"]).apply(lambda g: np.mean(np.abs(g["pred"] - g["y"]))).unstack()
        per = per.loc[sorted(per.index, key=lambda s: int(str(s)[1:]))]
        fig, ax = plt.subplots(figsize=(10, 4))
        x = np.arange(len(per))
        for c, mk in zip(per.columns, ("o", "s")):
            ax.scatter(x, per[c], marker=mk, label=c)
        for i in range(len(per)):
            ax.plot([i, i], per.iloc[i].values, "k-", lw=0.6)
        ax.set_xticks(x, per.index)
        ax.set(xlabel="Participant (each tested once, unseen in training)", ylabel="MAE (bpm)", title="Earring CNN: PPG vs PPG+ACC per participant")
        ax.legend(); fig.tight_layout(); fig.savefig(fd / "hr_participant_level_cnn.png", dpi=130); plt.close(fig)
    for kind in ("sqi", "motion"):
        cols = [f"MAE_{kind}_{g}" for g in ("low", "medium", "high")]
        if not set(cols) <= set(H1D):
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        for i, (m, g) in enumerate(H1D.groupby("model")):
            mu = g[cols].mean(); se = g[cols].std() / np.sqrt(g[cols].notna().sum())
            ax.errorbar(np.arange(3) + 0.08 * i, mu, yerr=1.96 * se, marker="o", capsize=3, label=m)
        ax.set_xticks(range(3), ["low", "medium", "high"])
        ax.set(xlabel=f"{'Composite SQI' if kind == 'sqi' else 'Dynamic acceleration'} tercile (edges from training participants)",
               ylabel="MAE (bpm), mean over participants ±95% CI", title=f"Earring HR error by {kind.upper() if kind == 'sqi' else kind}")
        ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(fd / f"hr_error_by_{kind}.png", dpi=130); plt.close(fig)
    if len(S):
        fig, ax = plt.subplots(1, len(S["model"].unique()), figsize=(6 * len(S["model"].unique()), 4), squeeze=False)
        for i, (m, g) in enumerate(S.groupby("model")):
            for c, h in g.groupby("confidence"):
                t = h.groupby("target_coverage")[["realized_coverage", "retained_MAE"]].mean()
                ax[0, i].plot(t["realized_coverage"], t["retained_MAE"], "o-", label=c)
            ax[0, i].set(xlabel="Coverage (fraction of windows retained; thresholds from validation participants)",
                         ylabel="Retained MAE (bpm)", title=f"Risk-coverage: {m}")
            ax[0, i].invert_xaxis(); ax[0, i].legend()
        fig.tight_layout(); fig.savefig(fd / "hr_risk_coverage.png", dpi=130); plt.close(fig)
    if len(ST):
        fig, ax = plt.subplots(figsize=(8, 4))
        for i, (m, g) in enumerate(ST.groupby("method")):
            ax.errorbar(np.arange(len(g)) + 0.1 * i, g["MAE_mean"], yerr=[g["MAE_mean"] - g["MAE_ci_low"], g["MAE_ci_high"] - g["MAE_mean"]],
                        fmt="o", capsize=3, label=m)
            ax.set_xticks(range(len(g)), g["site"])
        ax.set(ylabel="Per-participant MAE (bpm), 95% CI", xlabel="Wearable site", title="HR error by wearable site (subject-wise CV)")
        ax.legend(); fig.tight_layout(); fig.savefig(fd / "hr_site_comparison.png", dpi=130); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-summary", required=True)
    ap.add_argument("--batch2", required=True)
    ap.add_argument("--cnn-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bp-summary", default=None, help="bp_summary.json for Holm across H1-H5")
    a = ap.parse_args(argv)
    out = Path(a.out)
    (out).mkdir(parents=True, exist_ok=True)
    W, preds, folds, C, R = load(a)
    res = {}
    for s in list(preds):
        preds[s] = add_window_context(preds[s], W, s, folds[s])
    E = preds["Earring"]
    # verify CNN numbers from raw prediction files
    cnn_cols = {}
    if len(C):
        for exp, g in C.groupby("exp"):
            k = f"pred_{exp}"
            E = E.merge(g[["participant", "t0_ms", "pred"]].rename(columns={"pred": k}), on=["participant", "t0_ms"], how="left")
            cnn_cols[exp] = k
        res["cnn_recomputed_from_predictions"] = {
            exp: {"subject_MAE": _ci(g.groupby("participant").apply(lambda h: np.mean(np.abs(h["pred"] - h["y"]))), 10000),
                  "n_windows": int(len(g)), "n_participants": int(g["participant"].nunique()),
                  "pooled": regression_metrics(g["y"], g["pred"])} for exp, g in C.groupby("exp")}
        res["cnn_join_coverage"] = {k: float(E[v].notna().mean()) for k, v in cnn_cols.items()}
    preds["Earring"] = E
    pc = {"classical_primary_hist_gbr_resid": PRIMARY, "fft_heuristic": "hr_fft_bpm"}
    pc.update({f"cnn_{k}": v for k, v in cnn_cols.items()})
    pc = {k: v for k, v in pc.items() if v in E}
    H1D, res["H1"] = h1(E[E[list(pc.values())].notna().all(1)], pc)
    H1D.to_csv(out / "H1_per_subject.csv", index=False)
    res["H2"] = {}
    if {"HR-1_ppg_cnn", "HR-2_ppg_acc_cnn"} <= set(cnn_cols):
        Ec = E[E[[cnn_cols["HR-1_ppg_cnn"], cnn_cols["HR-2_ppg_acc_cnn"]]].notna().all(1)]
        res["H2"]["cnn"] = h2(Ec, cnn_cols["HR-2_ppg_acc_cnn"], cnn_cols["HR-1_ppg_cnn"], "CNN two-branch vs CNN (primary deep)")
    for m in ("hist_gbr_resid", "hist_gbr", "random_forest", "ridge"):
        a_, b_ = f"pred_HR-2_ppg_acc_{m}", f"pred_HR-1_ppg_{m}"
        if a_ in E and b_ in E:
            res["H2"][f"classical_{m}"] = h2(E, a_, b_, f"classical {m}")
    sel = {k: v for k, v in pc.items() if k != "fft_heuristic"}
    S, AU = h3(E, W, "Earring", folds["Earring"], sel)
    S.to_csv(out / "H3_selective_prediction_val_thresholds.csv", index=False)
    AU.to_csv(out / "H3_AURC_per_subject.csv", index=False)
    res["H3"] = h3_tests(S, AU)
    res["H4"] = h4(R) if len(R) else {"status": "not run"}
    MT = model_table(R, C)
    MT.to_csv(out / "HR_model_table.csv", index=False)
    ST = site_table(R, preds, W)
    ST.to_csv(out / "HR_site_comparison.csv", index=False)
    # ablation: earring, primary model family + CNN + selective (80% coverage, SQI, val thresholds)
    abl = MT[(MT["site"] == "Earring") & MT["protocol"].str.startswith("grouped")][["experiment", "model", "MAE_mean", "MAE_ci_low", "MAE_ci_high", "RMSE_subject_mean"]].copy()
    for m, v in res["H3"].items():
        t = v["table"].get("sqi_composite|0.8")
        if t:
            abl = pd.concat([abl, pd.DataFrame([{"experiment": "selective_80pct_sqi", "model": m, "MAE_mean": t["retained_MAE"],
                                                 "RMSE_subject_mean": t["retained_RMSE"],
                                                 "note": f"realized coverage {t['realized_coverage']:.3f}"}])])
    abl.to_csv(out / "HR_ablation.csv", index=False)
    # primary pre-registered p-values (deep model is primary for H2 as its run was pre-specified first)
    p = {"H1": res["H1"].get("classical_primary_hist_gbr_resid", {}).get("per_subject_spearman_abs", {}).get("wilcoxon_p_vs_0"),
         "H2": res["H2"].get("cnn", {}).get("paired_dMAE_ppgacc_minus_ppg", {}).get("wilcoxon_p"),
         "H3": res["H3"].get("classical_primary_hist_gbr_resid", {}).get("dMAE_80cov_minus_full", {}).get("wilcoxon_p"),
         "H4": res["H4"].get("paired_dMAE_cv_minus_leak", {}).get("wilcoxon_p")}
    if a.bp_summary and Path(a.bp_summary).exists():
        h5 = json.loads(Path(a.bp_summary).read_text()).get("H5_primary", [])
        h5 = [r for r in h5 if r.get("split_protocol") == "gss70_15_15"] or h5
        p["H5"] = h5[0]["wilcoxon_p"] if h5 else None
    res["holm"] = holm({k: v for k, v in p.items() if v is not None})
    (out / "hypothesis_tests_hr.json").write_text(json.dumps(res, indent=1, default=lambda o: float(o) if isinstance(o, np.floating) else str(o)))
    figures(out, MT, ST, H1D, S, C, preds)
    print(json.dumps({k: res[k] for k in ("holm",)}, indent=1, default=str))
    for k in ("H1", "H2", "H3", "H4"):
        print(k, json.dumps(res[k], default=str)[:1500])


if __name__ == "__main__":
    main()
