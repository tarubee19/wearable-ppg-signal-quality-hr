"""BATCH 3 / Phases 9-12: consolidate results into the repository and run the QC checklist.

Copies (never overwrites a valid earlier file; existing files are kept with a timestamp suffix)
the final tables and figures from the Drive results tree into <repo>/results, merges classical and
CNN HR rows into one HR_results.csv, verifies split disjointness from the saved split files,
checks that no raw dataset file is inside the repo, runs the test-suite and writes
results/reports/qc_report.json. Finally zips the repository (code + docs + results, no data).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import pandas as pd

RAW_EXT = {".npz", ".mat", ".h5", ".hdf5", ".edf", ".npy"}


def _copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.rename(dst.with_name(f"{dst.stem}.prev_{dt.datetime.now():%Y%m%d%H%M%S}{dst.suffix}"))
    shutil.copy2(src, dst)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive-results", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--zip-out", required=True)
    a = ap.parse_args(argv)
    R, repo = Path(a.drive_results), Path(a.repo)
    T, F = repo / "results" / "tables", repo / "results" / "figures"
    qc = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "checks": {}}

    # ---- tables
    hr = []
    if (R / "batch2" / "HR_results.csv").exists():
        hr.append(pd.read_csv(R / "batch2" / "HR_results.csv").assign(model_family="classical"))
    if (R / "batch2" / "HR_results_cnn.csv").exists():
        c = pd.read_csv(R / "batch2" / "HR_results_cnn.csv").rename(columns={"n": "n_windows"})
        hr.append(c.assign(model_family="cnn"))
    if hr:
        H = pd.concat(hr, ignore_index=True)
        T.mkdir(parents=True, exist_ok=True)
        H.to_csv(T / "HR_results.csv", index=False)
        qc["checks"]["HR_results_rows"] = len(H)
    copies = {"hr_analysis/HR_model_table.csv": "HR_model_table.csv", "hr_analysis/HR_site_comparison.csv": "HR_site_comparison.csv",
              "hr_analysis/HR_ablation.csv": "HR_ablation.csv", "hr_analysis/H1_per_subject.csv": "H1_per_subject.csv",
              "hr_analysis/H3_selective_prediction_val_thresholds.csv": "H3_selective_prediction.csv",
              "hr_analysis/H3_AURC_per_subject.csv": "H3_AURC_per_subject.csv",
              "hr_analysis/hypothesis_tests_hr.json": "hypothesis_tests.json",
              "batch1/participant_summary.csv": "multisite_participant_summary.csv",
              "batch1/multisite_dataset_summary.json": "multisite_dataset_summary.json",
              "batch1/heuristic_hr_vs_reference.csv": "heuristic_hr_vs_reference.csv",
              "batch1/integrity_checks.csv": "multisite_integrity_checks.csv", "batch1/exclusions.csv": "multisite_exclusions.csv",
              }
    copied = []
    for s, d in copies.items():
        if (R / s).exists():
            _copy(R / s, T / d)
            copied.append(d)
    for sub in ("batch2/splits",):
        for p in (R / sub).glob("*.json"):
            _copy(p, T / "splits" / p.name)
    for reg in ("batch2/experiment_registry.jsonl",):
        if (R / reg).exists():
            _copy(R / reg, T / f"experiment_registry_{reg.split('/')[0]}.jsonl")
    qc["checks"]["tables_copied"] = copied
    # ---- figures
    figs = []
    for sub in ("hr_analysis/figures", "batch1/figures"):
        for p in (R / sub).glob("*.png"):
            _copy(p, F / p.name)
            figs.append(p.name)
    qc["checks"]["figures"] = sorted(figs)

    # ---- split disjointness
    dis = {}
    for p in (T / "splits").glob("*.json"):
        o = json.loads(p.read_text())
        items = o.get("folds") or o.get("splits") or []
        ok = all(not (set(f["train"]) & set(f["test"]) or set(f["val"]) & set(f["test"]) or set(f["train"]) & set(f["val"]))
                 for f in items)
        dis[p.name] = {"n_splits": len(items), "disjoint": ok}
    qc["checks"]["split_disjointness"] = dis
    # ---- raw data never inside repo
    raw = [str(p.relative_to(repo)) for p in repo.rglob("*") if p.suffix.lower() in RAW_EXT and ".git" not in p.parts]
    qc["checks"]["raw_data_files_in_repo"] = raw
    # ---- tests
    t = subprocess.run(["python", "-m", "pytest", "-q"], cwd=repo, capture_output=True, text=True)
    qc["checks"]["pytest"] = t.stdout.strip().splitlines()[-1] if t.stdout else t.stderr[-300:]
    # ---- hypotheses present
    hj = T / "hypothesis_tests.json"
    if hj.exists():
        h = json.loads(hj.read_text())
        qc["checks"]["hypothesis_outputs"] = {k: (k in h) for k in ("H1", "H2", "H3", "H4", "holm")}
    (repo / "results" / "reports").mkdir(parents=True, exist_ok=True)
    (repo / "results" / "reports" / "qc_report.json").write_text(json.dumps(qc, indent=1, default=str))
    print(json.dumps(qc, indent=1, default=str)[:4000])
    # ---- zip repo (exclude caches, data, checkpoints)
    with zipfile.ZipFile(a.zip_out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in repo.rglob("*"):
            if p.is_dir() or "__pycache__" in p.parts or ".pytest_cache" in p.parts or p.suffix.lower() in RAW_EXT:
                continue
            z.write(p, Path(repo.name) / p.relative_to(repo))
    print("zip ->", a.zip_out)


if __name__ == "__main__":
    main()
