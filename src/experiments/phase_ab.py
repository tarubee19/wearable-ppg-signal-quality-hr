"""Phase A (HR CNN seed reproducibility) + Phase B (label-free quality estimators for selective prediction).

Subcommands (run in order; every step reuses saved artifacts and writes ONLY under --out):
  audit      verify seed-0 checkpoints, configs, split IDs and prediction files; recompute participant MAE
  train      train seeds 1 and 2 of the two existing CNNs with the seed-0 configuration (only the seed changes)
  analyze_a  seed reproducibility, paired PPG vs PPG+ACC, motion analysis (original motion groups)
  analyze_b  quality estimators vs random rejection: matched-coverage risk, AURC, paired stats, optional error model

Label rules: reference HR is used only to score errors (and, in the optional error model, as the target on
TRAINING participants of an estimator that has no training step: the FFT heuristic). Every threshold is set on
validation participants; matched-coverage curves rank windows by a label-free confidence only.
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")

import argparse
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from ..evaluation.confidence_intervals import subject_bootstrap_ci
from ..signal.signal_quality import COMPOSITE_COMPONENTS, composite_sqi

EXPS = {"HR-1_ppg": "cnn_ppg", "HR-2_ppg_acc": "cnn_ppg_acc"}
SITE = "Earring"
COVS = (1.0, 0.9, 0.8, 0.75, 0.7, 0.6, 0.5)
PRIMARY_EST = "classical_hist_gbr_resid_HR4"


def _ci(v, n=10000):
    return {k: (round(x, 4) if isinstance(x, float) else x) for k, x in subject_bootstrap_ci(np.asarray(v, float), n_boot=n).items()}


def _wil(d):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    return float(wilcoxon(d).pvalue) if len(d) >= 5 and np.any(d != 0) else np.nan


def holm(p: dict) -> dict:
    items = sorted([(k, v) for k, v in p.items() if v is not None and np.isfinite(v)], key=lambda x: x[1])
    out, run, m = {}, 0.0, len(items)
    for i, (k, v) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


def log(out: Path, msg: str):
    line = f"- {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M:%S} UTC — {msg}\n"
    with open(out / "phase_a_b_experiment_log.md", "a") as f:
        f.write(line)
    print(line.strip(), flush=True)


def folds_of(a):
    return json.loads((Path(a.batch2) / "splits" / f"hr_folds_{SITE}.json").read_text())["folds"]


# ================================================================================================ audit
def audit(a):
    import torch
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    folds = folds_of(a)
    R = pd.read_csv(Path(a.batch2) / "HR_results_cnn.csv")
    rep, cfgs, ok = {"runs": []}, [], True
    for exp in EXPS:
        for f in folds:
            rid = f"{exp}_cnn_{SITE}_f{f['fold']}_s0"
            ck = Path(a.ckpt_dir) / rid / "best.pt"
            pp = Path(a.batch2) / f"cnn_pred_{rid}.parquet"
            r = {"run_id": rid, "checkpoint": ck.exists(), "predictions": pp.exists()}
            if ck.exists():
                s = torch.load(ck, map_location="cpu", weights_only=False)
                r.update(seed=s["seed"], best_epoch=s["epoch"], best_val_mae=s["best_val"], epochs_logged=len(s["history"]),
                         model=s["model_cfg"].get("model"), params=s["model_cfg"].get("params"),
                         split_matches_registry=(s["split_ids"] == f))
                tc = {k: v for k, v in s["train_cfg"].items() if k not in ("data_root", "cache", "out", "ckpt_dir", "seeds", "experiments")}
                cfgs.append(json.dumps(tc, sort_keys=True))
                r["train_cfg"] = tc
                ok &= r["split_matches_registry"] and s["seed"] == 0
            if pp.exists():
                P = pd.read_parquet(pp)
                r["test_participants_match"] = sorted(P["participant"].unique()) == sorted(f["test"])
                mae = P.assign(e=(P["pred"] - P["y"]).abs()).groupby("participant")["e"].mean()
                ref = R[(R["experiment_id"] == exp) & (R["seed"] == 0) & (R["fold"] == f["fold"])].groupby("participant_id")["MAE_bpm"].last()
                r["max_abs_diff_vs_reported_MAE"] = float((mae - ref.reindex(mae.index)).abs().max())
                r["n_windows"] = int(len(P))
                ok &= r["test_participants_match"] and r["max_abs_diff_vs_reported_MAE"] < 1e-4
            else:
                ok = False
            rep["runs"].append(r)
    rep["train_cfg_identical_across_runs"] = len(set(cfgs)) == 1
    rep["train_args"] = json.loads(cfgs[0]) if cfgs else None
    rep["all_checks_pass"] = bool(ok and rep["train_cfg_identical_across_runs"])
    # seed-0 participant MAE from predictions (verification of 2.63 / 2.37)
    for exp in EXPS:
        P = pd.concat([pd.read_parquet(Path(a.batch2) / f"cnn_pred_{exp}_cnn_{SITE}_f{k}_s0.parquet") for k in range(len(folds))])
        rep[f"{exp}_seed0_participant_MAE"] = _ci(P.assign(e=(P["pred"] - P["y"]).abs()).groupby("participant")["e"].mean())
    (out / "phase_a_audit.json").write_text(json.dumps(rep, indent=1, default=str))
    log(out, f"A1 audit: all_checks_pass={rep['all_checks_pass']}; seed-0 MAE PPG {rep['HR-1_ppg_seed0_participant_MAE']['mean']} / "
             f"PPG+ACC {rep['HR-2_ppg_acc_seed0_participant_MAE']['mean']}; train args {rep['train_args']}")
    if not rep["all_checks_pass"]:
        raise SystemExit("audit failed — see phase_a_audit.json")


# ================================================================================================ train
def train(a):
    import shutil

    from . import run_hr_cnn
    out = Path(a.out)
    rep = json.loads((out / "phase_a_audit.json").read_text())
    t = rep["train_args"]
    runs = out / "cnn_runs"
    (runs / "splits").mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(a.batch2) / "splits" / f"hr_folds_{SITE}.json", runs / "splits" / f"hr_folds_{SITE}.json")  # activates fold assert
    argv = ["--data-root", a.data_root, "--cache", a.cache, "--out", str(runs), "--ckpt-dir", a.new_ckpt_dir,
            "--site", t["site"], "--folds", str(t["folds"]), "--n-val", str(t["n_val"]), "--split-seed", str(t["split_seed"]),
            "--epochs", str(t["epochs"]), "--patience", str(t["patience"]), "--lr", str(t["lr"]), "--bs", str(t["bs"]),
            "--seeds", *[str(s) for s in a.seeds]]
    if t.get("amp"):
        argv.append("--amp")
    log(out, f"A2 training start: seeds {a.seeds}, args identical to seed 0 except seed: {' '.join(argv[8:])}")
    t0 = time.time()
    run_hr_cnn.main(argv)
    log(out, f"A2 training done in {(time.time() - t0) / 60:.1f} min (wall clock, includes cache build)")


# ================================================================================================ helpers
def load_cnn_preds(a, seeds):
    rows, missing = [], []
    for exp, name in EXPS.items():
        for s in seeds:
            for k in range(5):
                rid = f"{exp}_cnn_{SITE}_f{k}_s{s}"
                p = (Path(a.batch2) if s == 0 else Path(a.out) / "cnn_runs") / f"cnn_pred_{rid}.parquet"
                if not p.exists():
                    missing.append(rid)
                    continue
                d = pd.read_parquet(p)
                d["model"], d["seed"], d["fold"] = name, s, k
                rows.append(d)
    return pd.concat(rows, ignore_index=True), missing


def groups_frame(a):
    """Original motion/SQI groups (training-fold terciles) from the classical prediction file."""
    G = pd.read_parquet(Path(a.batch2) / f"hr_predictions_{SITE}.parquet",
                        columns=["participant", "t0_ms", "motion_group", "SQI_group"])
    return G


def subj_mae(df, col="abs_err"):
    return df.groupby("participant")[col].mean()


# ================================================================================================ Phase A
def analyze_a(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(a.out)
    fig_dir = out / "phase_a_figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    P, missing = load_cnn_preds(a, (0, 1, 2))
    if missing:
        log(out, f"A analysis: MISSING prediction files {missing}")
    P = P.merge(groups_frame(a), on=["participant", "t0_ms"], how="left")
    P["abs_err"] = (P["pred"] - P["y"]).abs()
    P = P.rename(columns={"y": "hr_ref_bpm", "pred": "hr_pred_bpm", "t0_ms": "window_id_t0_ms"})
    P[["participant", "window_id_t0_ms", "hr_ref_bpm", "hr_pred_bpm", "abs_err", "motion_group", "SQI_group", "seed", "model", "fold"]] \
        .to_parquet(out / "phase_a_window_predictions.parquet")
    P = P.rename(columns={"window_id_t0_ms": "t0_ms"})
    seeds = sorted(P["seed"].unique())
    # ---- seed results
    sr = []
    M = {}
    for (m, s), g in P.groupby(["model", "seed"]):
        v = subj_mae(g)
        M[(m, s)] = v
        c = _ci(v)
        sr.append({"model": m, "seed": s, "origin": "original (seed 0)" if s == 0 else "new (Phase A)", "n_participants": len(v),
                   "n_windows": len(g), "MAE_mean": c["mean"], "MAE_sd_participants": c["sd"], "MAE_median": c["median"],
                   "MAE_ci_low": c["ci_low"], "MAE_ci_high": c["ci_high"], "pooled_window_MAE": float(g["abs_err"].mean())})
    SR = pd.DataFrame(sr)
    agg = SR.groupby("model")["MAE_mean"].agg(across_seed_mean="mean", across_seed_sd="std", n_seeds="count").reset_index()
    SR = pd.concat([SR, agg.assign(seed="all")], ignore_index=True)
    SR.to_csv(out / "phase_a_seed_results.csv", index=False)
    # ---- participant results
    pr = []
    for m in EXPS.values():
        T = pd.DataFrame({s: M[(m, s)] for s in seeds if (m, s) in M})
        for p, row in T.iterrows():
            pr.append({"model": m, "participant": p, **{f"MAE_seed{s}": row[s] for s in T.columns},
                       "MAE_seed_mean": row.mean(), "MAE_seed_sd": row.std(), "MAE_seed_range": row.max() - row.min()})
    PR = pd.DataFrame(pr)
    PR["rank_worst_within_model"] = PR.groupby("model")["MAE_seed_mean"].rank(ascending=False).astype(int)
    PR.sort_values(["model", "rank_worst_within_model"]).to_csv(out / "phase_a_participant_results.csv", index=False)
    # ---- paired comparison (improvement = PPG-only - PPG+ACC; positive = PPG+ACC better)
    pc, pvals = [], {}
    for s in list(seeds) + ["seed_mean"]:
        if s == "seed_mean":
            a_ = PR[PR.model == "cnn_ppg"].set_index("participant")["MAE_seed_mean"]
            b_ = PR[PR.model == "cnn_ppg_acc"].set_index("participant")["MAE_seed_mean"]
        else:
            a_, b_ = M[("cnn_ppg", s)], M[("cnn_ppg_acc", s)]
        d = (a_ - b_.reindex(a_.index)).dropna()
        c = _ci(d)
        p = _wil(d)
        pvals[str(s)] = p
        pc.append({"seed": s, "n_participants": len(d), "mean_improvement_bpm": c["mean"], "median_improvement_bpm": c["median"],
                   "ci_low": c["ci_low"], "ci_high": c["ci_high"], "n_improved": int((d > 0).sum()), "n_worsened": int((d < 0).sum()),
                   "wilcoxon_p": p, "relative_improvement_pct": float(100 * d.mean() / a_.mean())})
    PC = pd.DataFrame(pc)
    hp = holm({k: v for k, v in pvals.items() if k != "seed_mean"})
    PC["wilcoxon_p_holm_over_seeds"] = PC["seed"].astype(str).map(hp)
    PC.to_csv(out / "phase_a_paired_comparison.csv", index=False)
    # ---- motion analysis (original groups)
    ma = []
    for s in list(seeds) + ["seed_mean"]:
        imp = {}
        for grp in ("low", "medium", "high"):
            G = P[P["motion_group"] == grp]
            if s == "seed_mean":
                A_ = G[G.model == "cnn_ppg"].groupby(["participant", "seed"])["abs_err"].mean().groupby("participant").mean()
                B_ = G[G.model == "cnn_ppg_acc"].groupby(["participant", "seed"])["abs_err"].mean().groupby("participant").mean()
            else:
                A_ = subj_mae(G[(G.model == "cnn_ppg") & (G.seed == s)])
                B_ = subj_mae(G[(G.model == "cnn_ppg_acc") & (G.seed == s)])
            d = (A_ - B_.reindex(A_.index)).dropna()
            imp[grp] = d
            c = _ci(d)
            ma.append({"seed": s, "motion_group": grp, "n_participants": len(d), "MAE_ppg": float(A_.mean()), "MAE_ppg_acc": float(B_.mean()),
                       "mean_improvement_bpm": c["mean"], "ci_low": c["ci_low"], "ci_high": c["ci_high"],
                       "n_improved": int((d > 0).sum()), "wilcoxon_p": _wil(d)})
        hl = (imp["high"] - imp["low"].reindex(imp["high"].index)).dropna()
        c = _ci(hl)
        ma.append({"seed": s, "motion_group": "high_minus_low", "n_participants": len(hl), "mean_improvement_bpm": c["mean"],
                   "ci_low": c["ci_low"], "ci_high": c["ci_high"], "n_improved": int((hl > 0).sum()), "wilcoxon_p": _wil(hl)})
    MA = pd.DataFrame(ma)
    MA.to_csv(out / "phase_a_motion_analysis.csv", index=False)
    # ---- figures
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for i, m in enumerate(EXPS.values()):
        T = PR[PR.model == m].sort_values("MAE_seed_mean")
        x = np.arange(len(T))
        for s, mk in zip(seeds, ("o", "s", "^")):
            ax[i].scatter(x, T[f"MAE_seed{s}"], marker=mk, s=22, label=f"seed {s}" + (" (original)" if s == 0 else ""))
        ax[i].set_xticks(x, T["participant"], rotation=90, fontsize=7)
        ax[i].set(title=f"{m}: participant MAE by seed", xlabel="Participant (sorted by seed-mean MAE)", ylabel="MAE (bpm)")
        ax[i].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(fig_dir / "phase_a_participant_mae_by_seed.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    S = PC[PC.seed != "seed_mean"]
    ax.errorbar(S["seed"].astype(str), S["mean_improvement_bpm"], yerr=[S["mean_improvement_bpm"] - S["ci_low"], S["ci_high"] - S["mean_improvement_bpm"]],
                fmt="o", capsize=4)
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlabel="Seed", ylabel="Mean paired improvement, PPG − PPG+ACC (bpm, 95% CI)", title="PPG+ACC benefit by training seed (n = 20)")
    fig.tight_layout(); fig.savefig(fig_dir / "phase_a_paired_improvement_by_seed.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    for j, s in enumerate(seeds):
        g = MA[(MA.seed == s) & MA.motion_group.isin(["low", "medium", "high"])]
        ax.errorbar(np.arange(3) + 0.1 * j, g["mean_improvement_bpm"], yerr=[g["mean_improvement_bpm"] - g["ci_low"], g["ci_high"] - g["mean_improvement_bpm"]],
                    fmt="o", capsize=3, label=f"seed {s}")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(3), ["low", "medium", "high"])
    ax.set(xlabel="Motion tercile (original definition: training-participant dynamic-ACC terciles)",
           ylabel="Improvement, PPG − PPG+ACC (bpm, 95% CI)", title="PPG+ACC benefit by motion level")
    ax.legend(); fig.tight_layout(); fig.savefig(fig_dir / "phase_a_motion_improvement.png", dpi=130); plt.close(fig)
    log(out, "A4/A5 analysis written: phase_a_seed_results.csv, phase_a_participant_results.csv, phase_a_paired_comparison.csv, phase_a_motion_analysis.csv")
    print(SR.round(3).to_string()); print(PC.round(4).to_string()); print(MA.round(3).to_string())


# ================================================================================================ Phase B
CONF = {"composite_sqi": ("sqi_c", 1), "peak_fft_agreement": ("hr_peak_fft_diff", -1), "snr": ("snr_db", 1),
        "hsnr": ("snr_harmonic_db", 1), "template_corr": ("template_corr", 1), "motion_only": ("acc_dyn_rms", -1)}
ERR_FEATS = ["sqi_c", "hr_peak_fft_diff", "snr_db", "snr_harmonic_db", "template_corr", "acc_motion_power", "acc_dyn_rms"]


def build_b_frame(a, folds):
    cols = ["participant", "device", "t0_ms", "hr_ref_bpm", "hr_fft_bpm", "hr_peak_fft_diff", "snr_db", "snr_harmonic_db",
            "template_corr", "acc_dyn_rms", "acc_motion_power"] + [c for c in COMPOSITE_COMPONENTS]
    W = pd.read_parquet(a.window_summary, columns=list(dict.fromkeys(cols)))
    W = W[(W["device"] == SITE) & np.isfinite(W["hr_ref_bpm"])].drop(columns="device")
    W["fold"] = W["participant"].map({s: f["fold"] for f in folds for s in f["test"]})
    W["sqi_c"] = np.nan
    refs = {}
    for f in folds:
        _, ref = composite_sqi(W[W["participant"].isin(f["train"])])
        refs[f["fold"]] = ref
        m = W["participant"].isin(f["test"])
        W.loc[m, "sqi_c"] = composite_sqi(W[m], ref)[0].values
    C = pd.read_parquet(Path(a.batch2) / f"hr_predictions_{SITE}.parquet", columns=["participant", "t0_ms", "pred_HR-4_ppg_acc_sqi_hist_gbr_resid"])
    W = W.merge(C.rename(columns={"pred_HR-4_ppg_acc_sqi_hist_gbr_resid": PRIMARY_EST}), on=["participant", "t0_ms"], how="left")
    N = pd.concat([pd.read_parquet(Path(a.batch2) / f"cnn_pred_HR-2_ppg_acc_cnn_{SITE}_f{k}_s0.parquet") for k in range(5)])
    W = W.merge(N[["participant", "t0_ms", "pred"]].rename(columns={"pred": "cnn_ppg_acc_seed0"}), on=["participant", "t0_ms"], how="left")
    W = W.rename(columns={"hr_fft_bpm": "fft_heuristic"})
    return W, refs


def conf_value(D, name):
    col, sign = CONF[name]
    return sign * D[col].to_numpy(float)


def matched(err, conf, rng, covs=COVS):
    """Keep top-k by confidence (ties broken randomly); identical realised coverage for every method."""
    n = len(err)
    o = np.lexsort((rng.random(n), -conf))
    cum = np.cumsum(err[o])
    res = {}
    for c in covs:
        k = max(1, int(round(c * n)))
        rej = err[o[k:]]
        res[c] = (k / n, cum[k - 1] / k, float(rej.mean()) if len(rej) else np.nan)
    curve = cum / np.arange(1, n + 1)
    trap = getattr(np, "trapezoid", None) or np.trapz
    aurc = float(trap(curve, np.arange(1, n + 1) / n))
    return res, aurc


def analyze_b(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.ensemble import HistGradientBoostingRegressor
    out = Path(a.out)
    fig_dir = out / "phase_b_figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    folds = folds_of(a)
    W, refs = build_b_frame(a, folds)
    t0 = time.time()
    need = [CONF[k][0] for k in CONF] + [PRIMARY_EST, "cnn_ppg_acc_seed0", "fft_heuristic"]
    ok = W[need].notna().all(1) & np.isfinite(W[need].to_numpy(float)).all(1)
    excl = (~ok).groupby(W["participant"]).mean()
    log(out, f"B1 common window set: {int(ok.sum())} of {len(W)} earring windows ({100 * ok.mean():.2f}%) have every estimator and every "
             f"confidence finite; max excluded fraction for one participant {excl.max():.3f}")
    # ---- B6 optional learned error model (FFT estimator only; FFT has no training, so targets on training participants are not in-sample)
    W["learned_error_model"] = np.nan
    if not a.skip_error_model:
        for f in folds:
            tr = W[W["participant"].isin(f["train"]) & ok].copy()
            ref = refs[f["fold"]]
            tr["sqi_c"] = composite_sqi(tr, ref)[0].values
            y = (tr["fft_heuristic"] - tr["hr_ref_bpm"]).abs().clip(upper=60)
            mdl = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0)
            mdl.fit(tr[ERR_FEATS].to_numpy(float), y.to_numpy())
            m = W["participant"].isin(f["test"]) & ok
            W.loc[m, "learned_error_model"] = -mdl.predict(W.loc[m, ERR_FEATS].to_numpy(float))
        log(out, "B6 learned error model trained per fold on TRAINING participants' FFT errors (no test labels); used only for the FFT estimator")
    D = W[ok].copy()
    rng = np.random.default_rng(0)
    rows, aurcs = [], []
    ests = {PRIMARY_EST: PRIMARY_EST, "cnn_ppg_acc_seed0": "cnn_ppg_acc_seed0", "fft_heuristic": "fft_heuristic"}
    for est, col in ests.items():
        names = list(CONF) + (["learned_error_model"] if est == "fft_heuristic" and not a.skip_error_model else [])
        for p, g in D.groupby("participant"):
            err = (g[col] - g["hr_ref_bpm"]).abs().to_numpy(float)
            full = float(err.mean())
            for nm in names:
                cv = g["learned_error_model"].to_numpy(float) if nm == "learned_error_model" else conf_value(g, nm)
                res, au = matched(err, cv, rng)
                aurcs.append({"hr_estimator": est, "confidence": nm, "participant": p, "AURC": au, "full_MAE": full})
                for c, (rc, rm, rj) in res.items():
                    rows.append({"hr_estimator": est, "confidence": nm, "participant": p, "target_coverage": c, "realized_coverage": rc,
                                 "retained_MAE": rm, "rejected_MAE": rj, "full_MAE": full})
            # random rejection: expected retained MAE over 50 permutations; AURC of random = full MAE (exact expectation)
            rr = {c: [] for c in COVS}
            for _ in range(50):
                res, _a = matched(err, rng.random(len(err)), rng)
                for c, (rc, rm, rj) in res.items():
                    rr[c].append((rc, rm, rj))
            for c, v in rr.items():
                v = np.array(v, float)
                rows.append({"hr_estimator": est, "confidence": "random", "participant": p, "target_coverage": c, "realized_coverage": v[0, 0],
                             "retained_MAE": float(np.nanmean(v[:, 1])), "rejected_MAE": float(np.nanmean(v[:, 2])), "full_MAE": full})
            aurcs.append({"hr_estimator": est, "confidence": "random", "participant": p, "AURC": full, "full_MAE": full})
    RC = pd.DataFrame(rows)
    AU = pd.DataFrame(aurcs)
    RC.to_csv(out / "phase_b_risk_coverage_participant.csv", index=False)
    AU.to_csv(out / "phase_b_aurc_participant.csv", index=False)
    # ---- summary table (participant means)
    S = RC.groupby(["hr_estimator", "confidence", "target_coverage"]).agg(
        realized_coverage=("realized_coverage", "mean"), retained_MAE=("retained_MAE", "mean"), rejected_MAE=("rejected_MAE", "mean"),
        full_MAE=("full_MAE", "mean")).reset_index()
    rnd = S[S.confidence == "random"].set_index(["hr_estimator", "target_coverage"])["retained_MAE"]
    S["reduction_vs_full_bpm"] = S["full_MAE"] - S["retained_MAE"]
    S["reduction_vs_random_bpm"] = S.set_index(["hr_estimator", "target_coverage"]).index.map(rnd).to_numpy() - S["retained_MAE"].to_numpy()
    A = AU.groupby(["hr_estimator", "confidence"])["AURC"].agg(["mean", "median"]).reset_index().rename(columns={"mean": "AURC_mean", "median": "AURC_median"})
    S = S.merge(A, on=["hr_estimator", "confidence"])
    S.to_csv(out / "phase_b_estimator_summary.csv", index=False)
    # ---- validation-threshold (deployable) check: cut-offs = quantiles of confidence on VALIDATION participants
    vt = []
    for f in folds:
        val = W[W["participant"].isin(f["val"]) & ok].copy()
        val["sqi_c"] = composite_sqi(val, refs[f["fold"]])[0].values
        te = D[D["participant"].isin(f["test"])]
        for nm in CONF:
            cv_val, cv_te = conf_value(val, nm), conf_value(te, nm)
            for c in COVS:
                thr = -np.inf if c >= 1 else np.quantile(cv_val, 1 - c)
                keep = cv_te >= thr
                for est in ests:
                    e = (te[est] - te["hr_ref_bpm"]).abs().to_numpy(float)
                    for p, ix in te.groupby("participant").indices.items():
                        k = keep[ix]
                        vt.append({"hr_estimator": est, "confidence": nm, "fold": f["fold"], "participant": p, "target_coverage": c,
                                   "threshold_from_validation": thr, "realized_coverage": float(k.mean()),
                                   "retained_MAE": float(e[ix][k].mean()) if k.any() else np.nan})
    VT = pd.DataFrame(vt)
    VT.to_csv(out / "phase_b_validation_threshold_participant.csv", index=False)
    VT.groupby(["hr_estimator", "confidence", "target_coverage"]).agg(realized_coverage=("realized_coverage", "mean"),
                                                                        retained_MAE=("retained_MAE", "mean"),
                                                                        n_participants_none_retained=("retained_MAE", lambda x: int(x.isna().sum()))) \
        .reset_index().to_csv(out / "phase_b_validation_threshold_summary.csv", index=False)
    # ---- statistics: composite vs peak-FFT (primary family per HR estimator, Holm over AURC + 6 coverages)
    st = []
    for est in ests:
        fam = {}
        au = AU[AU.hr_estimator == est].pivot(index="participant", columns="confidence", values="AURC")
        d = (au["composite_sqi"] - au["peak_fft_agreement"]).dropna()
        c = _ci(d)
        fam["AURC"] = _wil(d)
        st.append({"hr_estimator": est, "comparison": "composite_sqi - peak_fft_agreement", "metric": "AURC", "coverage": np.nan,
                   "mean_diff_bpm": c["mean"], "median_diff_bpm": c["median"], "ci_low": c["ci_low"], "ci_high": c["ci_high"],
                   "n_composite_better": int((d < 0).sum()), "n_peakfft_better": int((d > 0).sum()), "wilcoxon_p": fam["AURC"]})
        R = RC[RC.hr_estimator == est]
        for cov in COVS[1:]:
            t = R[R.target_coverage == cov].pivot(index="participant", columns="confidence", values="retained_MAE")
            d = (t["composite_sqi"] - t["peak_fft_agreement"]).dropna()
            c = _ci(d)
            fam[f"cov{cov}"] = _wil(d)
            st.append({"hr_estimator": est, "comparison": "composite_sqi - peak_fft_agreement", "metric": "retained_MAE", "coverage": cov,
                       "mean_diff_bpm": c["mean"], "median_diff_bpm": c["median"], "ci_low": c["ci_low"], "ci_high": c["ci_high"],
                       "n_composite_better": int((d < 0).sum()), "n_peakfft_better": int((d > 0).sum()), "wilcoxon_p": fam[f"cov{cov}"]})
        hp = holm(fam)
        for r in st:
            if r["hr_estimator"] == est and "p_holm" not in r:
                r["p_holm_within_estimator"] = hp.get("AURC" if r["metric"] == "AURC" else f"cov{r['coverage']}")
                r["p_holm"] = True
        # secondary: every estimator AURC vs random and vs composite (Holm across this secondary family)
        sec = {}
        for nm in [c for c in au.columns if c not in ("random", "composite_sqi")] + ["composite_sqi"]:
            for base in ("random", "composite_sqi"):
                if nm == base:
                    continue
                d = (au[nm] - au[base]).dropna()
                c = _ci(d)
                key = f"{nm}-{base}"
                sec[key] = _wil(d)
                st.append({"hr_estimator": est, "comparison": f"{nm} - {base}", "metric": "AURC (secondary)", "coverage": np.nan,
                           "mean_diff_bpm": c["mean"], "median_diff_bpm": c["median"], "ci_low": c["ci_low"], "ci_high": c["ci_high"],
                           "n_composite_better": int((d < 0).sum()), "n_peakfft_better": int((d > 0).sum()), "wilcoxon_p": sec[key], "_key": key})
        hs = holm(sec)
        for r in st:
            if r["hr_estimator"] == est and r.get("_key"):
                r["p_holm_within_estimator"] = hs.get(r.pop("_key"))
    ST = pd.DataFrame(st).drop(columns=["p_holm"], errors="ignore")
    ST = ST.rename(columns={"n_composite_better": "n_first_better", "n_peakfft_better": "n_second_better"})
    ST.to_csv(out / "phase_b_statistical_comparisons.csv", index=False)
    # ---- figures
    for est in ests:
        g = S[S.hr_estimator == est]
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for nm, h in g.groupby("confidence"):
            ax.plot(h["realized_coverage"], h["retained_MAE"], "o-", ms=3, label=f"{nm} (AURC {h['AURC_mean'].iloc[0]:.2f})",
                    ls="--" if nm == "random" else "-")
        ax.invert_xaxis()
        ax.set(xlabel="Realised coverage (fraction of each participant's windows retained)", ylabel="Retained MAE (bpm), mean over 20 participants",
               title=f"Risk-coverage by quality estimator — HR estimator: {est}")
        ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(fig_dir / f"phase_b_risk_coverage_{est}.png", dpi=130); plt.close(fig)
    au = AU[AU.hr_estimator == PRIMARY_EST].pivot(index="participant", columns="confidence", values="AURC")
    au = au.loc[sorted(au.index, key=lambda s: int(s[1:]))]
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(au))
    for nm, mk in (("composite_sqi", "o"), ("peak_fft_agreement", "s"), ("random", "x")):
        ax.scatter(x, au[nm], marker=mk, label=nm)
    for i in x:
        ax.plot([i, i], [au["composite_sqi"].iloc[i], au["peak_fft_agreement"].iloc[i]], "k-", lw=0.6)
    ax.set_xticks(x, au.index, fontsize=7)
    ax.set(xlabel="Participant (unseen)", ylabel="AURC (bpm)", title=f"Per-participant AURC, {PRIMARY_EST}")
    ax.legend(); fig.tight_layout(); fig.savefig(fig_dir / "phase_b_participant_aurc_composite_vs_peakfft.png", dpi=130); plt.close(fig)
    R = RC[(RC.hr_estimator == PRIMARY_EST) & RC.confidence.isin(["composite_sqi", "peak_fft_agreement", "random"])]
    parts = sorted(R.participant.unique(), key=lambda s: int(s[1:]))
    fig, ax = plt.subplots(4, 5, figsize=(16, 11), sharex=True)
    for i, p in enumerate(parts):
        a_ = ax.flat[i]
        for nm, h in R[R.participant == p].groupby("confidence"):
            a_.plot(h["realized_coverage"], h["retained_MAE"], "o-", ms=2, label=nm, ls="--" if nm == "random" else "-")
        a_.set_title(p, fontsize=9); a_.invert_xaxis()
    ax.flat[0].legend(fontsize=6)
    fig.supxlabel("Realised coverage"); fig.supylabel("Retained MAE (bpm)")
    fig.suptitle(f"Participant-level risk-coverage curves ({PRIMARY_EST})")
    fig.tight_layout(); fig.savefig(fig_dir / "phase_b_participant_risk_coverage.png", dpi=110); plt.close(fig)
    log(out, f"B2-B5 analysis written in {(time.time() - t0) / 60:.1f} min CPU wall clock")
    pd.set_option("display.width", 250)
    print(S[S.target_coverage.isin([1.0, 0.8, 0.5])].round(3).to_string())
    print(ST.round(4).to_string())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["audit", "train", "analyze_a", "analyze_b"])
    ap.add_argument("--batch2", required=True)
    ap.add_argument("--ckpt-dir", required=True, help="original checkpoints")
    ap.add_argument("--out", required=True)
    ap.add_argument("--window-summary")
    ap.add_argument("--new-ckpt-dir")
    ap.add_argument("--data-root")
    ap.add_argument("--cache")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--skip-error-model", action="store_true")
    a = ap.parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    {"audit": audit, "train": train, "analyze_a": analyze_a, "analyze_b": analyze_b}[a.cmd](a)


if __name__ == "__main__":
    main()
