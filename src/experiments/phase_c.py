"""Phase C: Phase B selective-prediction analysis repeated for PPG+ACC CNN seeds 1 and 2.

No training. Reuses: window summary (label-free quality features), the fold registry, and the stored
window-level CNN predictions of seeds 0 (original), 1 and 2 (Phase A). Quality estimators never see HR labels;
the composite SQI uses z-statistics from each fold's TRAINING participants (as in Phase B).

Same common window set as Phase B (every Phase B estimator/confidence finite) intersected with finite seed-1/2
predictions. Same matched-coverage ranking (per participant, top-k by confidence, random tie-break), same AURC.
Seed 0 is recomputed with this script only as a consistency check; the Phase B seed-0 files remain the reference.

Seeds are NOT independent participant samples: per-seed statistics use n = 20 participants; the combined result
is descriptive (participant-level seed-mean), and its bootstrap CI reflects participant variability only.

  python -m src.experiments.phase_c --batch2 B2 --cnn-runs OUT/cnn_runs --window-summary WS --out OUT/phase_c
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .phase_ab import CONF, COVS, PRIMARY_EST, SITE, _ci, _wil, build_b_frame, conf_value, holm, matched

EST4 = ["composite_sqi", "peak_fft_agreement", "hsnr", "random"]
SEEDS = (0, 1, 2)
N_RANDOM = 50


def log(out: Path, msg: str):
    import datetime as dt
    line = f"- {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M:%S} UTC — {msg}\n"
    with open(out / "phase_c_experiment_log.md", "a") as f:
        f.write(line)
    print(line.strip(), flush=True)


def load_seed_preds(a, seed):
    base = Path(a.batch2) if seed == 0 else Path(a.cnn_runs)
    P = pd.concat([pd.read_parquet(base / f"cnn_pred_HR-2_ppg_acc_cnn_{SITE}_f{k}_s{seed}.parquet") for k in range(5)])
    assert not P.duplicated(["participant", "t0_ms"]).any(), f"duplicate windows in seed {seed}"
    return P[["participant", "t0_ms", "pred"]].rename(columns={"pred": f"cnn_ppg_acc_seed{seed}"})


def per_participant(D, col, seed):
    """Matched-coverage retained/rejected MAE and AURC per participant for the four estimators."""
    rng = np.random.default_rng(0)  # identical RNG stream for every seed
    rows, aurcs = [], []
    for p, g in D.groupby("participant", sort=True):
        err = (g[col] - g["hr_ref_bpm"]).abs().to_numpy(float)
        full = float(err.mean())
        for nm in EST4[:-1]:
            res, au = matched(err, conf_value(g, nm), rng)
            aurcs.append({"seed": seed, "confidence": nm, "participant": p, "AURC": au, "full_MAE": full})
            for c, (rc, rm, rj) in res.items():
                rows.append({"seed": seed, "confidence": nm, "participant": p, "target_coverage": c, "realized_coverage": rc,
                             "retained_MAE": rm, "rejected_MAE": rj, "full_MAE": full, "n_windows": len(err)})
        rr = {c: [] for c in COVS}
        for _ in range(N_RANDOM):
            res, _a = matched(err, rng.random(len(err)), rng)
            for c, v in res.items():
                rr[c].append(v)
        for c, v in rr.items():
            v = np.array(v, float)
            rows.append({"seed": seed, "confidence": "random", "participant": p, "target_coverage": c, "realized_coverage": v[0, 0],
                         "retained_MAE": float(np.nanmean(v[:, 1])), "rejected_MAE": float(np.nanmean(v[:, 2])), "full_MAE": full,
                         "n_windows": len(err)})
        aurcs.append({"seed": seed, "confidence": "random", "participant": p, "AURC": full, "full_MAE": full})
    return pd.DataFrame(rows), pd.DataFrame(aurcs)


COMPARISONS = [("hsnr", "composite_sqi"), ("peak_fft_agreement", "composite_sqi"),
               ("composite_sqi", "random"), ("peak_fft_agreement", "random"), ("hsnr", "random")]


def compare(RC, AU, label):
    """Paired participant-level differences (first - second; negative = first better). Holm within each comparison
    family (AURC + 6 coverages) for one seed/label."""
    st = []
    au = AU.pivot(index="participant", columns="confidence", values="AURC")
    for a_, b_ in COMPARISONS:
        fam, rec = {}, []
        d = (au[a_] - au[b_]).dropna()
        fam["AURC"] = _wil(d)
        rec.append(("AURC", np.nan, d))
        for cov in COVS[1:]:
            t = RC[RC.target_coverage == cov].pivot(index="participant", columns="confidence", values="retained_MAE")
            d = (t[a_] - t[b_]).dropna()
            fam[f"cov{cov}"] = _wil(d)
            rec.append(("retained_MAE", cov, d))
        hp = holm(fam)
        for metric, cov, d in rec:
            c = _ci(d)
            key = "AURC" if metric == "AURC" else f"cov{cov}"
            st.append({"seed": label, "comparison": f"{a_} - {b_}", "metric": metric, "coverage": cov, "n_participants": len(d),
                       "mean_diff_bpm": c["mean"], "median_diff_bpm": c["median"], "ci_low": c["ci_low"], "ci_high": c["ci_high"],
                       "n_first_better": int((d < 0).sum()), "n_second_better": int((d > 0).sum()), "n_tied": int((d == 0).sum()),
                       "wilcoxon_p": fam[key], "p_holm_within_comparison": hp.get(key),
                       "exploratory": a_ == "hsnr"})
    return pd.DataFrame(st)


def seed_table(RC, AU, seed):
    S = RC.groupby(["confidence", "target_coverage"]).agg(realized_coverage=("realized_coverage", "mean"),
                                                            retained_MAE=("retained_MAE", "mean"),
                                                            retained_MAE_median=("retained_MAE", "median"),
                                                            rejected_MAE=("rejected_MAE", "mean"), full_MAE=("full_MAE", "mean")).reset_index()
    rnd = S[S.confidence == "random"].set_index("target_coverage")["retained_MAE"]
    S["reduction_vs_full_bpm"] = S["full_MAE"] - S["retained_MAE"]
    S["reduction_vs_random_bpm"] = S["target_coverage"].map(rnd) - S["retained_MAE"]
    # participants improved vs full-coverage MAE and vs random rejection, at this coverage
    w = RC.pivot_table(index=["participant", "target_coverage"], columns="confidence", values="retained_MAE")
    full = RC.groupby("participant")["full_MAE"].first()
    imp_full, imp_rnd = [], []
    for _, r in S.iterrows():
        x = w.xs(r.target_coverage, level="target_coverage")
        imp_full.append(int((x[r.confidence] < full.loc[x.index] - 1e-12).sum()))
        imp_rnd.append(int((x[r.confidence] < x["random"] - 1e-12).sum()) if r.confidence != "random" else np.nan)
    S["n_participants_improved_vs_full"], S["n_participants_improved_vs_random"] = imp_full, imp_rnd
    A = AU.groupby("confidence")["AURC"].agg(AURC_mean="mean", AURC_median="median").reset_index()
    S = S.merge(A, on="confidence")
    aurc_rank = A.set_index("confidence")["AURC_mean"].rank().astype(int)
    S["AURC_rank_mean"] = S["confidence"].map(aurc_rank)
    S.insert(0, "hr_estimator", f"cnn_ppg_acc_seed{seed}")
    S.insert(1, "seed", seed)
    S["exploratory"] = S["confidence"].eq("hsnr")
    return S


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch2", required=True)
    ap.add_argument("--cnn-runs", required=True, help="folder with Phase A seed-1/2 cnn_pred_*.parquet")
    ap.add_argument("--window-summary", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-error-model", action="store_true")  # unused; build_b_frame signature compatibility
    a = ap.parse_args(argv)
    out = Path(a.out)
    (out / "phase_c_figures").mkdir(parents=True, exist_ok=True)
    (out / "intermediate").mkdir(exist_ok=True)
    t0 = time.time()
    import json
    folds = json.loads((Path(a.batch2) / "splits" / f"hr_folds_{SITE}.json").read_text())["folds"]
    W, _ = build_b_frame(a, folds)
    for s in (1, 2):
        W = W.merge(load_seed_preds(a, s), on=["participant", "t0_ms"], how="left")
    phase_b_need = [CONF[k][0] for k in CONF] + [PRIMARY_EST, "cnn_ppg_acc_seed0", "fft_heuristic"]
    ok_b = W[phase_b_need].notna().all(1) & np.isfinite(W[phase_b_need].to_numpy(float)).all(1)
    seed_cols = [f"cnn_ppg_acc_seed{s}" for s in SEEDS]
    ok = ok_b & np.isfinite(W[seed_cols].to_numpy(float)).all(1)
    D = W[ok].copy()
    log(out, f"C1 window set: Phase B common set {int(ok_b.sum())} windows; with seed-1/2 predictions finite {int(ok.sum())} "
             f"({int(ok_b.sum() - ok.sum())} dropped); participants {D.participant.nunique()}; load {time.time() - t0:.0f} s")
    D[["participant", "t0_ms"]].to_parquet(out / "intermediate" / "phase_c_window_set.parquet", index=False)
    RCs, AUs, STs, Ss = [], [], [], []
    for s in SEEDS:
        t1 = time.time()
        RC, AU = per_participant(D, f"cnn_ppg_acc_seed{s}", s)
        RC.to_csv(out / "intermediate" / f"rc_seed{s}.csv", index=False)
        AU.to_csv(out / "intermediate" / f"aurc_seed{s}.csv", index=False)
        S = seed_table(RC, AU, s)
        ST = compare(RC, AU, s)
        if s in (1, 2):
            S.to_csv(out / f"phase_c_cnn_seed{s}.csv", index=False)
        else:
            S.to_csv(out / "intermediate" / "phase_c_cnn_seed0_recomputed_check.csv", index=False)
        RCs.append(RC); AUs.append(AU); STs.append(ST); Ss.append(S)
        log(out, f"C2 seed {s}: per-participant matched coverage + AURC + comparisons done in {time.time() - t1:.0f} s")
    RC, AU = pd.concat(RCs), pd.concat(AUs)
    RC.to_csv(out / "phase_c_risk_coverage_curves.csv", index=False)
    AU.to_csv(out / "phase_c_aurc_participant.csv", index=False)
    # combined descriptive: participant-level mean over seeds 0,1,2 (participant remains the unit; n = 20)
    RCm = RC.groupby(["confidence", "participant", "target_coverage"])[["realized_coverage", "retained_MAE", "rejected_MAE", "full_MAE"]] \
        .mean().reset_index()
    AUm = AU.groupby(["confidence", "participant"])[["AURC", "full_MAE"]].mean().reset_index()
    STm = compare(RCm, AUm, "seed_mean_descriptive")
    ST = pd.concat(STs + [STm], ignore_index=True)
    ST.to_csv(out / "phase_c_paired_comparisons.csv", index=False)
    # seed consistency of the key differences (descriptive)
    cons = []
    for (cmp_, metric, cov), g in ST[ST.seed.isin(SEEDS)].groupby(["comparison", "metric", "coverage"], dropna=False):
        cons.append({"comparison": cmp_, "metric": metric, "coverage": cov,
                     **{f"mean_diff_seed{int(r.seed)}": r.mean_diff_bpm for r in g.itertuples()},
                     **{f"ci_excludes_0_seed{int(r.seed)}": bool(r.ci_low > 0 or r.ci_high < 0) for r in g.itertuples()},
                     "same_sign_all_seeds": bool(np.all(np.sign(g.mean_diff_bpm) == np.sign(g.mean_diff_bpm.iloc[0]))),
                     "seed_range_bpm": float(g.mean_diff_bpm.max() - g.mean_diff_bpm.min())})
    pd.DataFrame(cons).to_csv(out / "phase_c_seed_consistency.csv", index=False)
    S = pd.concat(Ss, ignore_index=True)
    S.to_csv(out / "phase_c_estimator_summary_all_seeds.csv", index=False)
    # participant-level HSNR ranking per seed
    rk = AU.assign(rank=AU.groupby(["seed", "participant"])["AURC"].rank(method="min"))
    rk.groupby(["seed", "confidence"])["rank"].agg(mean_rank="mean", n_participants_rank1=lambda x: int((x == 1).sum())) \
        .reset_index().to_csv(out / "phase_c_participant_rank_summary.csv", index=False)
    figures(out, S, AU, ST)
    log(out, f"C3 Phase C complete in {(time.time() - t0) / 60:.1f} min CPU wall clock")
    pd.set_option("display.width", 250)
    print(S[S.target_coverage.isin([1.0, 0.8, 0.7, 0.5])][["seed", "confidence", "target_coverage", "realized_coverage", "retained_MAE",
                                                           "AURC_mean", "AURC_median", "n_participants_improved_vs_random"]].round(3).to_string())
    print(ST[ST.metric == "AURC"].round(4).to_string())


def figures(out, S, AU, ST):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = out / "phase_c_figures"
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
    for i, s in enumerate(SEEDS):
        for nm, h in S[S.seed == s].groupby("confidence"):
            ax[i].plot(h["realized_coverage"], h["retained_MAE"], "o-", ms=3, ls="--" if nm == "random" else "-",
                       label=f"{nm}{' (exploratory)' if nm == 'hsnr' else ''} (AURC {h['AURC_mean'].iloc[0]:.2f})")
        ax[i].invert_xaxis()
        ax[i].set(title=f"PPG+ACC CNN, seed {s}" + (" (original)" if s == 0 else ""), xlabel="Realised coverage")
        ax[i].legend(fontsize=7)
    ax[0].set_ylabel("Retained MAE (bpm), mean over 20 participants")
    fig.tight_layout(); fig.savefig(fd / "phase_c_risk_coverage_by_seed.png", dpi=130); plt.close(fig)
    # key differences per seed with CIs
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.3), sharey=False)
    for j, cmp_ in enumerate(["hsnr - composite_sqi", "peak_fft_agreement - composite_sqi"]):
        g = ST[(ST.comparison == cmp_)]
        for k, lab in enumerate(list(SEEDS) + ["seed_mean_descriptive"]):
            h = g[g.seed == lab]
            xs = np.r_[0, np.arange(1, len(COVS))] + (k - 1.5) * 0.12
            ax[j].errorbar(xs, h["mean_diff_bpm"], yerr=[h["mean_diff_bpm"] - h["ci_low"], h["ci_high"] - h["mean_diff_bpm"]],
                           fmt="o" if lab != "seed_mean_descriptive" else "D", capsize=2, ms=4,
                           label=f"seed {lab}" if lab != "seed_mean_descriptive" else "seed mean (descriptive)")
        ax[j].axhline(0, color="k", lw=0.8)
        ax[j].set_xticks(range(len(COVS)), ["AURC"] + [f"{int(c * 100)}%" for c in COVS[1:]])
        ax[j].set(title=f"{cmp_} (negative = first better){' — HSNR exploratory' if 'hsnr' in cmp_ else ''}",
                  ylabel="Paired difference (bpm, 95% participant CI)")
        ax[j].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(fd / "phase_c_paired_differences_by_seed.png", dpi=130); plt.close(fig)
    # per-participant AURC, HSNR vs composite, each seed
    fig, ax = plt.subplots(figsize=(10, 4))
    for s, mk in zip(SEEDS, ("o", "s", "^")):
        p = AU[AU.seed == s].pivot(index="participant", columns="confidence", values="AURC")
        p = p.loc[sorted(p.index, key=lambda x: int(x[1:]))]
        ax.scatter(np.arange(len(p)) + (s - 1) * 0.2, p["hsnr"] - p["composite_sqi"], marker=mk, label=f"seed {s}")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(p)), p.index, fontsize=7)
    ax.set(ylabel="AURC: HSNR − composite (bpm)", xlabel="Participant",
           title="Per-participant HSNR − composite AURC by seed (HSNR exploratory; negative = HSNR better)")
    ax.legend(); fig.tight_layout(); fig.savefig(fd / "phase_c_participant_hsnr_minus_composite.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
