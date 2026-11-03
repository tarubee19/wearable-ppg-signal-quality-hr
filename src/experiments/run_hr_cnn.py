"""BATCH 2 GPU part: HR-1 (PPG-only CNN) and HR-2 (PPG+ACC two-branch CNN), subject-wise CV.

* Folds come from the SAME split function/seed as the classical runner -> identical folds
  (verified against splits/hr_folds_<site>.json when it exists).
* Inputs = official pipeline: FFT-resample 800->200 + per-window z-score (no band-pass).
* Early stopping on VALIDATION PARTICIPANTS only. Test participants never touch training.
* Resumable: per-epoch atomic checkpoint (model, optimizer, epoch, seed, configs, split ids,
  best val, history) to --ckpt-dir; finished runs are skipped via the registry.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from ..data.multisite_loader import list_participants, load_device
from ..data.preprocessing import official_dl_input
from ..data.split_utils import grouped_kfold_with_val
from ..evaluation.metrics import regression_metrics
from ..models.cnn_hr import CNN1D, TwoBranchCNN, n_params
from .registry import Registry, code_version, load_checkpoint, save_checkpoint


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True  # residual nondeterminism: atomicAdd in some CUDA kernels


def build_cache(root, site, cache_path):
    """Preprocessed float32 arrays for all participants, cached to disk (npz)."""
    if Path(cache_path).exists():
        z = np.load(cache_path, allow_pickle=True)
        return {k: z[k] for k in z.files}
    P, A, Y, S, T = [], [], [], [], []
    for pid in list_participants(root):
        d = load_device(root, pid, site, skip_keys=("ecg",))
        if d is None:
            continue
        a = d.arrays
        for c0 in range(0, d.n, 20000):
            sl = slice(c0, c0 + 20000)
            P.append(official_dl_input(a["ppg_green"][sl]))
            A.append(np.stack([official_dl_input(a[k][sl]) for k in ("accel_x", "accel_y", "accel_z")], 1))
        Y.append(a["hr_gt"].astype(np.float32))
        S.append(np.array([pid] * d.n))
        T.append(a["t0_ms"])
        print(f"  cached {pid}: {d.n}", flush=True)
    out = {"ppg": np.concatenate(P)[:, None, :], "acc": np.concatenate(A), "y": np.concatenate(Y),
           "subject": np.concatenate(S), "t0_ms": np.concatenate(T)}
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **out)
    return out


def loader(D, idx, bs, shuffle, seed, use_acc):
    t = [torch.from_numpy(D["ppg"][idx]), torch.from_numpy(D["acc"][idx] if use_acc else np.zeros((len(idx), 1, 1), np.float32)),
         torch.from_numpy(D["y"][idx])]
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(TensorDataset(*t), batch_size=bs, shuffle=shuffle, generator=g, num_workers=0, drop_last=False)


@torch.no_grad()
def predict(model, dl, dev):
    model.eval()
    out = []
    for p, a, _ in dl:
        out.append(model(p.to(dev), a.to(dev)).float().cpu().numpy())
    return np.concatenate(out)


def run(args):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reg = Registry(out / "experiment_registry.jsonl")
    D = build_cache(args.data_root, args.site, args.cache)
    subjects = sorted(set(D["subject"]), key=lambda s: int(s[1:]))
    folds = grouped_kfold_with_val(subjects, n_folds=args.folds, n_val=args.n_val, seed=args.split_seed)
    ref = out / "splits" / f"hr_folds_{args.site}.json"
    if ref.exists():
        assert json.loads(ref.read_text())["folds"] == folds, "CNN folds differ from classical folds"
    rows = []
    for exp, use_acc in (("HR-1_ppg", False), ("HR-2_ppg_acc", True)):
        if exp not in args.experiments:
            continue
        for f in folds:
            for seed in args.seeds:
                run_id = f"{exp}_cnn_{args.site}_f{f['fold']}_s{seed}"
                if reg.is_complete(run_id):
                    print("skip (complete)", run_id)
                    continue
                seed_all(seed)
                idx = {k: np.flatnonzero(np.isin(D["subject"], f[k])) for k in ("train", "val", "test")}
                model = (TwoBranchCNN() if use_acc else CNN1D()).to(dev)
                opt = torch.optim.Adam(model.parameters(), lr=args.lr)
                ck = Path(args.ckpt_dir) / run_id
                start, best, hist = load_checkpoint(ck, model, opt)
                cfg = {"model": type(model).__name__, "params": n_params(model), "lr": args.lr, "bs": args.bs,
                       "max_epochs": args.epochs, "patience": args.patience, "loss": "L1", "amp": args.amp}
                mu, sd = float(D["y"][idx["train"]].mean()), float(D["y"][idx["train"]].std())  # TRAINING subjects only
                cfg.update(target_mu=mu, target_sd=sd)
                tr = loader(D, idx["train"], args.bs, True, seed, use_acc)
                va = loader(D, idx["val"], 4096, False, seed, use_acc)
                scaler = torch.amp.GradScaler(enabled=args.amp and dev == "cuda")
                bad = sum(1 for h in hist[::-1] if h["val_mae"] > best - 1e-9) if hist else 0
                reg.log(run_id, "running", start_epoch=start)
                for ep in range(start, args.epochs):
                    model.train()
                    t0, tot, n = time.time(), 0.0, 0
                    for p, a, y in tr:
                        p, a, y = p.to(dev), a.to(dev), y.to(dev)
                        opt.zero_grad(set_to_none=True)
                        with torch.autocast(device_type="cuda", enabled=args.amp and dev == "cuda"):
                            loss = torch.nn.functional.l1_loss(model(p, a), (y - mu) / sd)
                        scaler.scale(loss).backward()
                        scaler.step(opt)
                        scaler.update()
                        tot += loss.item() * sd * len(y)
                        n += len(y)
                    vmae = float(np.mean(np.abs(predict(model, va, dev) * sd + mu - D["y"][idx["val"]])))
                    improved = vmae < best - 1e-6
                    best = min(best, vmae)
                    bad = 0 if improved else bad + 1
                    hist.append({"epoch": ep, "train_l1": tot / n, "val_mae": vmae, "sec": time.time() - t0})
                    save_checkpoint(ck, model=model, optimizer=opt, epoch=ep, seed=seed, model_cfg=cfg, train_cfg=vars(args),
                                    split_ids=f, best_val=best, history=hist, exp_id=run_id, is_best=improved)
                    print(f"{run_id} ep{ep} train {tot / n:.2f} val {vmae:.2f} ({time.time() - t0:.0f}s)", flush=True)
                    if args.crash_after_epoch is not None and ep == args.crash_after_epoch:
                        raise SystemExit("simulated runtime termination (test only)")
                    if bad >= args.patience:
                        break
                # evaluate best checkpoint on test participants
                state = torch.load(ck / "best.pt", map_location=dev, weights_only=False)
                model.load_state_dict(state["model"])
                te = loader(D, idx["test"], 4096, False, seed, use_acc)
                pred = predict(model, te, dev) * sd + mu
                P = pd.DataFrame({"participant": D["subject"][idx["test"]], "t0_ms": D["t0_ms"][idx["test"]],
                                  "y": D["y"][idx["test"]], "pred": pred})
                P.to_parquet(out / f"cnn_pred_{run_id}.parquet")
                for s, g in P.groupby("participant"):
                    m = regression_metrics(g["y"], g["pred"])
                    rows.append({"experiment_id": exp, "model_name": "cnn" if not use_acc else "cnn_two_branch",
                                 "input_modalities": "ppg_green" + ("+acc_xyz" if use_acc else ""), "dataset": "multisite_ppg",
                                 "wearable_site": args.site, "split_protocol": f"grouped{args.folds}fold", "fold": f["fold"],
                                 "participant_id": s, "seed": seed, "coverage": 1.0, "motion_group": "all", "SQI_group": "all",
                                 "code_version": code_version(Path(__file__).parents[2]), **{k: m[k] for k in m}})
                reg.log(run_id, "complete", best_val_mae=best, epochs_run=len(hist), params=cfg["params"])
                pd.DataFrame(rows[-len(P.participant.unique()):]).to_csv(
                    out / "HR_results_cnn.csv", mode="a", header=not (out / "HR_results_cnn.csv").exists(), index=False)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--site", default="Earring")
    ap.add_argument("--experiments", nargs="+", default=["HR-1_ppg", "HR-2_ppg_acc"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-val", type=int, default=3)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--crash-after-epoch", type=int, default=None, help=argparse.SUPPRESS)
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
