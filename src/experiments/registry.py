"""Experiment registry + atomic, resumable checkpointing (Execution addendum §C, §G).

* Registry: one JSON-lines file; an experiment ID is 'complete' only when its metrics file
  exists AND its registry status is 'complete'. Results are appended, never overwritten.
* Checkpoints: written to <dir>/last.pt via temp-file + os.replace (atomic on POSIX/Drive FUSE
  as far as the filesystem allows); best.pt on validation improvement.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path


def code_version(repo_root: str | Path = ".") -> str:
    try:
        return subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:  # noqa: BLE001
        return "nogit"


def config_hash(cfg: dict) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:10]


class Registry:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)

    def _records(self):
        return [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    def status(self, exp_id: str) -> str | None:
        st = None
        for r in self._records():
            if r["experiment_id"] == exp_id:
                st = r["status"]
        return st

    def is_complete(self, exp_id: str) -> bool:
        return self.status(exp_id) == "complete"

    def log(self, exp_id: str, status: str, **info) -> None:
        rec = {"experiment_id": exp_id, "status": status, "time": dt.datetime.now().isoformat(timespec="seconds"), **info}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())


def atomic_torch_save(obj, path: str | Path) -> None:
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    os.close(fd)
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def save_checkpoint(ckpt_dir, *, model, optimizer, epoch, seed, model_cfg, train_cfg, split_ids,
                    best_val, history, exp_id, scheduler=None, is_best=False) -> None:
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
             "scheduler": scheduler.state_dict() if scheduler else None, "epoch": epoch, "seed": seed,
             "model_cfg": model_cfg, "train_cfg": train_cfg, "split_ids": split_ids, "best_val": best_val,
             "history": history, "experiment_id": exp_id}
    atomic_torch_save(state, Path(ckpt_dir) / "last.pt")
    if is_best:
        atomic_torch_save(state, Path(ckpt_dir) / "best.pt")


def load_checkpoint(ckpt_dir, model, optimizer=None, scheduler=None):
    """Returns (start_epoch, best_val, history) — (0, inf, []) if nothing to resume."""
    import torch
    p = Path(ckpt_dir) / "last.pt"
    if not p.exists():
        return 0, float("inf"), []
    s = torch.load(p, map_location="cpu", weights_only=False)
    model.load_state_dict(s["model"])
    if optimizer is not None:
        optimizer.load_state_dict(s["optimizer"])
    if scheduler is not None and s.get("scheduler"):
        scheduler.load_state_dict(s["scheduler"])
    return s["epoch"] + 1, s["best_val"], s["history"]
