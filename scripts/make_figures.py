"""Regenerate the H1-H4 summary figures and tables from the verified result files in results/ (no raw data needed).

    python scripts/make_figures.py
Inputs : results/source/hypothesis_tests.json, results/source/HR_results.csv, results/robustness/phase_a_*.csv
Outputs: figures/h1..h4, figures/overview, results/summary_tables/*.csv
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path(__file__).resolve().parents[1]
J = json.loads((R / "results/source/hypothesis_tests.json").read_text())
F = R / "figures"; T = R / "results/summary_tables"; T.mkdir(parents=True, exist_ok=True)
EST = {"fft_heuristic": "FFT (no training)", "classical_primary_hist_gbr_resid": "Gradient boosting (primary classical)",
       "cnn_HR-1_ppg_cnn": "CNN, PPG only", "cnn_HR-2_ppg_acc_cnn": "Two-branch CNN, PPG + ACC"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def h1():
    rows = []
    for k, lab in EST.items():
        s = J["H1"][k]["per_subject_spearman_abs"]; t = J["H1"][k].get("MAE_by_SQI_tercile_subject_mean", {})
        d = J["H1"][k].get("paired_low_minus_high_SQI", {})
        rows.append({"estimator": lab, "rho_mean": s["mean"], "rho_ci_low": s["ci_low"], "rho_ci_high": s["ci_high"], "rho_median": s["median"],
                     "n_negative": s["n_negative"], "n": s["n_subjects"], "wilcoxon_p": s["wilcoxon_p_vs_0"],
                     "MAE_low_SQI": t.get("low"), "MAE_mid_SQI": t.get("medium"), "MAE_high_SQI": t.get("high"),
                     "low_minus_high": d.get("mean"), "lmh_ci_low": d.get("ci_low"), "lmh_ci_high": d.get("ci_high")})
    D = pd.DataFrame(rows); D.to_csv(T / "h1_sqi_vs_error.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    y = np.arange(len(D))
    ax[0].errorbar(D.rho_mean, y, xerr=[D.rho_mean - D.rho_ci_low, D.rho_ci_high - D.rho_mean], fmt="o", capsize=4, color="#1f5f8b")
    for i, r in D.iterrows():
        ax[0].text(r.rho_ci_high + 0.01, i, f"{r.n_negative}/{r.n} negative", va="center", fontsize=8)
    ax[0].axvline(0, color="k", lw=.6); ax[0].set_yticks(y, D.estimator); ax[0].set_xlim(-0.4, 0.12)
    ax[0].set(xlabel="per-participant Spearman ρ (SQI vs |HR error|)", title="H1: higher quality → lower error\n(mean, 95 % participant-bootstrap CI; n = 20)")
    w = 0.25; x = np.arange(len(D))
    for j, (c, lab, col) in enumerate((("MAE_low_SQI", "low SQI", "#c0392b"), ("MAE_mid_SQI", "medium SQI", "#e1a95f"), ("MAE_high_SQI", "high SQI", "#27ae60"))):
        ax[1].bar(x + (j - 1) * w, D[c], w, label=lab, color=col)
    ax[1].set_xticks(x, [e.replace(" (", "\n(").replace(", ", "\n") for e in D.estimator], fontsize=8)
    ax[1].set(ylabel="mean per-participant MAE (bpm)", title="HR error by SQI tercile\n(tercile edges from training participants)"); ax[1].legend()
    fig.tight_layout(); fig.savefig(F / "h1/h1_sqi_vs_hr_error.png", dpi=150); plt.close(fig)
    return D


def h2():
    c = J["H2"]["cnn"]
    P = pd.read_csv(R / "results/robustness/phase_a_participant_results.csv")
    W = P.pivot(index="participant", columns="model", values="MAE_seed0")
    Ms = pd.read_csv(R / "results/robustness/phase_a_motion_analysis.csv")
    Sd = pd.read_csv(R / "results/robustness/phase_a_paired_comparison.csv")
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for p, r in W.iterrows():
        col = "#27ae60" if r.cnn_ppg_acc < r.cnn_ppg else "#c0392b"
        ax[0].plot([0, 1], [r.cnn_ppg, r.cnn_ppg_acc], "-o", color=col, alpha=.7, ms=3)
    ax[0].set_xticks([0, 1], ["CNN, PPG only", "Two-branch CNN,\nPPG + ACC"]); ax[0].set_ylabel("participant MAE (bpm)")
    ax[0].set_title(f"H2: {c['paired_dMAE_ppgacc_minus_ppg']['n_a_lower']}/20 participants improved (seed 0)\n"
                    f"mean {c['MAE_ppg']['mean']:.2f} → {c['MAE_ppg_acc']['mean']:.2f} bpm")
    m = Ms[Ms.seed.astype(str) == "0"]
    m = m[m.motion_group.isin(["low", "medium", "high"])]
    ax[1].bar(m.motion_group, m.mean_improvement_bpm, yerr=[m.mean_improvement_bpm - m.ci_low, m.ci_high - m.mean_improvement_bpm], capsize=4, color="#1f5f8b")
    for i, r in enumerate(m.itertuples()):
        ax[1].text(i, r.ci_high + .02, f"{r.n_improved}/20", ha="center", fontsize=8)
    ax[1].set(xlabel="motion tercile (training-participant thresholds)", ylabel="improvement, PPG − (PPG+ACC) MAE (bpm)",
              title="Gain in every motion tercile (seed 0, 95 % CI)\nnot larger at high motion")
    s = Sd.copy(); s["lab"] = s.seed.astype(str).str.replace("seed_mean", "mean of 3")
    ax[2].errorbar(range(len(s)), s.mean_improvement_bpm, yerr=[s.mean_improvement_bpm - s.ci_low, s.ci_high - s.mean_improvement_bpm], fmt="o", capsize=4, color="#1f5f8b")
    ax[2].axhline(0, color="k", lw=.6); ax[2].set_xticks(range(len(s)), ["seed " + x if x != "mean of 3" else x for x in s.lab])
    ax[2].set(ylabel="improvement (bpm)", title="Robustness across CNN training seeds\n(paired improvement, 95 % CI)")
    fig.tight_layout(); fig.savefig(F / "h2/h2_accelerometer_fusion.png", dpi=150); plt.close(fig)
    D = pd.DataFrame([{"comparison": "PPG+ACC − PPG (seed 0)", **{k: c["paired_dMAE_ppgacc_minus_ppg"][k] for k in ("mean", "median", "ci_low", "ci_high", "n_a_lower", "wilcoxon_p")},
                       "MAE_ppg": c["MAE_ppg"]["mean"], "MAE_ppg_acc": c["MAE_ppg_acc"]["mean"], "relative_change_pct": c["relative_change_pct"]}])
    D.to_csv(T / "h2_fusion_primary.csv", index=False); m.to_csv(T / "h2_motion_strata_seed0.csv", index=False); Sd.to_csv(T / "h2_seed_robustness.csv", index=False)


def h3():
    keys = [("classical_primary_hist_gbr_resid", "Gradient boosting (primary classical)"), ("cnn_HR-1_ppg_cnn", "CNN, PPG only"),
            ("cnn_HR-2_ppg_acc_cnn", "Two-branch CNN, PPG + ACC")]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3), sharey=False); rows = []
    for a, (k, lab) in zip(ax, keys):
        t = J["H3"][k]["table"]
        for conf, col, name in (("sqi_composite", "#1f5f8b", "composite SQI"), ("estimator_agreement", "#e1a95f", "peak–FFT agreement"), ("random", "#999999", "random rejection")):
            pts = sorted([(v["realized_coverage"], v["retained_MAE"]) for kk, v in t.items() if kk.startswith(conf + "|")])
            a.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=col, label=name)
            for cov_t in ("0.6", "0.7", "0.8", "0.9", "1.0"):
                v = t[f"{conf}|{cov_t}"]; rows.append({"estimator": lab, "confidence": name, "target_coverage": float(cov_t),
                                                       "realized_coverage": v["realized_coverage"], "retained_MAE": v["retained_MAE"]})
        full, kept = t["sqi_composite|1.0"]["retained_MAE"], t["sqi_composite|0.8"]
        a.annotate(f"{full:.2f} → {kept['retained_MAE']:.2f} bpm\nat {kept['realized_coverage']:.0%} coverage", (kept["realized_coverage"], kept["retained_MAE"]),
                   xytext=(0.62, full - 0.1), fontsize=8, arrowprops=dict(arrowstyle="->", lw=.6))
        a.invert_xaxis(); a.set(xlabel="coverage (fraction of windows reported)", ylabel="retained-window MAE (bpm)", title=f"H3: {lab}")
        a.legend(fontsize=8)
    fig.suptitle("Quality-aware rejection: thresholds from validation participants only; mean of 20 unseen participants", fontsize=10)
    fig.tight_layout(); fig.savefig(F / "h3/h3_risk_coverage.png", dpi=150); plt.close(fig)
    D = pd.DataFrame(rows); D.to_csv(T / "h3_risk_coverage.csv", index=False)
    P = []
    for k, lab in keys:
        d = J["H3"][k].get("dMAE_80cov_minus_full", {}); a = J["H3"][k].get("dAURC_sqi_minus_random", {})
        P.append({"estimator": lab, "full_MAE": J["H3"][k]["table"]["sqi_composite|1.0"]["retained_MAE"],
                  "retained_MAE_80target": J["H3"][k]["table"]["sqi_composite|0.8"]["retained_MAE"],
                  "realized_coverage": J["H3"][k]["table"]["sqi_composite|0.8"]["realized_coverage"],
                  "dMAE_mean": d.get("mean"), "dMAE_ci_low": d.get("ci_low"), "dMAE_ci_high": d.get("ci_high"), "n_improved": d.get("n_a_lower"),
                  "wilcoxon_p": d.get("wilcoxon_p"), "dAURC_vs_random": a.get("mean"), "dAURC_ci_low": a.get("ci_low"), "dAURC_ci_high": a.get("ci_high")})
    pd.DataFrame(P).to_csv(T / "h3_primary.csv", index=False)


def h4():
    H = pd.read_csv(R / "results/source/HR_results.csv")
    e = H[(H.wearable_site == "Earring")]
    rw = e[e.split_protocol.str.startswith("random")].set_index("participant_id").MAE_bpm
    sw = e[(e.split_protocol == "grouped5fold") & (e.experiment_id == "HR-4_ppg_acc_sqi") & (e.model_name == "hist_gbr_resid") & (e.motion_group == "all") & (e.SQI_group == "all")].set_index("participant_id").MAE_bpm
    Dp = pd.DataFrame({"random_window": rw, "subject_wise": sw}).dropna()
    assert len(Dp) == 20 and abs(Dp.subject_wise.mean() - J["H4"]["MAE_subject_wise_CV"]["mean"]) < 1e-3, "participant table does not reproduce H4"
    h = J["H4"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    vals = [h["MAE_random_window_split_LEAKAGE"], h["MAE_subject_wise_CV"]]
    ax[0].bar([0, 1], [v["mean"] for v in vals], yerr=[[v["mean"] - v["ci_low"] for v in vals], [v["ci_high"] - v["mean"] for v in vals]], capsize=5,
              color=["#999999", "#1f5f8b"])
    ax[0].set_xticks([0, 1], ["random-window split\n(windows of a person in\ntrain and test)", "participant-disjoint\n5-fold CV"])
    under = 100 * (vals[1]["mean"] - vals[0]["mean"]) / vals[1]["mean"]
    ax[0].set(ylabel="mean per-participant MAE (bpm)", title=f"H4: same model, two evaluation protocols\nrandom-window under-states error by {under:.0f} %")
    for p, r in Dp.iterrows():
        ax[1].plot([0, 1], [r.random_window, r.subject_wise], "-o", ms=3, alpha=.7, color="#c0392b" if r.subject_wise > r.random_window else "#27ae60")
    ax[1].set_xticks([0, 1], ["random-window", "participant-disjoint"]); ax[1].set_ylabel("participant MAE (bpm)")
    ax[1].set_title(f"{h['paired_dMAE_cv_minus_leak']['n_a_higher']}/20 participants worse under participant-independent evaluation")
    fig.tight_layout(); fig.savefig(F / "h4/h4_evaluation_protocol.png", dpi=150); plt.close(fig)
    pd.DataFrame([{"random_window_MAE": vals[0]["mean"], "rw_ci": f"{vals[0]['ci_low']:.2f}-{vals[0]['ci_high']:.2f}", "subject_wise_MAE": vals[1]["mean"],
                   "sw_ci": f"{vals[1]['ci_low']:.2f}-{vals[1]['ci_high']:.2f}", **{f"diff_{k}": h['paired_dMAE_cv_minus_leak'][k] for k in ("mean", "ci_low", "ci_high", "n_a_higher", "wilcoxon_p")},
                   "understatement_pct_of_subject_wise": under}]).to_csv(T / "h4_protocol.csv", index=False)
    Dp.to_csv(T / "h4_participant_level.csv")


def overview(H1):
    h3 = pd.read_csv(T / "h3_primary.csv"); c = J["H2"]["cnn"]; h = J["H4"]
    fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
    r = H1[H1.estimator.str.startswith("Gradient")].iloc[0]
    ax[0].bar(["low", "medium", "high"], [r.MAE_low_SQI, r.MAE_mid_SQI, r.MAE_high_SQI], color=["#c0392b", "#e1a95f", "#27ae60"])
    ax[0].set(title=f"H1 supported\nρ = {r.rho_mean:.2f} [{r.rho_ci_low:.2f}, {r.rho_ci_high:.2f}], 20/20", xlabel="SQI tercile", ylabel="MAE (bpm)")
    ax[1].bar(["PPG", "PPG+ACC"], [c["MAE_ppg"]["mean"], c["MAE_ppg_acc"]["mean"]], color=["#999999", "#1f5f8b"])
    ax[1].set(title=f"H2 overall gain supported\n−0.26 bpm [−0.45, −0.12], 19/20", ylabel="MAE (bpm)")
    x = np.arange(3)
    ax[2].bar(x - .2, h3.full_MAE, .4, label="all windows", color="#999999"); ax[2].bar(x + .2, h3.retained_MAE_80target, .4, label="75 % kept by SQI", color="#1f5f8b")
    ax[2].set_xticks(x, ["Classical", "CNN PPG", "CNN PPG+ACC"]); ax[2].legend(fontsize=7)
    ax[2].set(title="H3 retained-error reduction supported\n(AURC vs random: not significant)", ylabel="MAE (bpm)")
    ax[3].bar(["random-window", "participant-\ndisjoint"], [h["MAE_random_window_split_LEAKAGE"]["mean"], h["MAE_subject_wise_CV"]["mean"]], color=["#999999", "#1f5f8b"])
    ax[3].set(title="H4 supported\n1.94 vs 3.03 bpm (+1.10 [0.42, 1.93])", ylabel="MAE (bpm)")
    fig.suptitle("Earring PPG heart rate, Multi-site PPG dataset: 20 participants, 692,577 windows, participant-level inference", fontsize=10)
    fig.tight_layout(); fig.savefig(F / "overview/overview_h1_h4.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    for d in ("h1", "h2", "h3", "h4", "overview"):
        (F / d).mkdir(parents=True, exist_ok=True)
    H1 = h1(); h2(); h3(); h4(); overview(H1)
    print(sorted(str(p.relative_to(R)) for p in F.rglob("*.png") if "robustness" not in str(p)))
