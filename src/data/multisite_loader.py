"""Loader for the Multi-site PPG *windowed* release.

Expected layout (from official ``participants_config.py``; verified at runtime):
    <windowed_root>/<Px>/alignment_windows_*_<Device>.npz
Keys (from official ``merge_alignment_windows_dual_channel.py``):
    t0_ms, t1_ms, ppg_green, ppg_ir, ppg_fs, hr_gt, ecg, ecg_valid_len,
    optional: accel_x/y/z, ppg_t_ms, n_peaks
Nothing is filtered or dropped silently: ``load_device`` returns the arrays plus an
exclusion log the caller must persist.
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEVICES = ("Earring", "Ring", "Watch", "Necklace")
REQUIRED_KEYS = ("t0_ms", "t1_ms", "ppg_green", "ppg_ir", "ppg_fs", "hr_gt")
OPTIONAL_KEYS = ("accel_x", "accel_y", "accel_z", "ppg_t_ms", "n_peaks", "ecg", "ecg_valid_len", "temp")
HR_VALID = (30.0, 210.0)  # official DL loader range (data_preprocess_ppg.py BPM_MIN/MAX)


@dataclass
class DeviceData:
    participant: str
    device: str
    fs: float
    arrays: dict
    path: str
    exclusions: list = field(default_factory=list)  # (reason, count)

    @property
    def n(self) -> int:
        return int(len(self.arrays["hr_gt"]))

    def has_acc(self) -> bool:
        return all(k in self.arrays for k in ("accel_x", "accel_y", "accel_z"))


def list_participants(root: str | Path) -> list[str]:
    ps = [p.name for p in Path(root).iterdir() if p.is_dir() and re.fullmatch(r"P\d+", p.name)]
    return sorted(ps, key=lambda s: int(s[1:]))


def find_file(root: str | Path, participant: str, device: str) -> str | None:
    hits = sorted(glob.glob(os.path.join(str(root), participant, f"alignment_windows_*_{device}.npz")))
    hits = [h for h in hits if not h.endswith("_preprocess.npz")]
    if len(hits) > 1:
        raise ValueError(f"multiple {device} files for {participant}: {hits}")
    return hits[0] if hits else None


def load_device(root: str | Path, participant: str, device: str, allow_synthetic: bool = False,
                drop_invalid: bool = True, skip_keys: tuple = ()) -> DeviceData | None:
    """``skip_keys`` (e.g. ("ecg",)) avoids loading large unused arrays — the ECG block is
    ~1.5x the size of all PPG+ACC data and caused an out-of-memory kill on Colab (12 GB)."""
    path = find_file(root, participant, device)
    if path is None:
        return None
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)
        if "synthetic" in keys and not allow_synthetic:
            raise RuntimeError(f"{path} is SYNTHETIC; refusing to load for real analysis")
        missing = [k for k in REQUIRED_KEYS if k not in keys]
        if missing:
            raise KeyError(f"{path}: missing required keys {missing}")
        arr = {}
        for k in keys:
            if k in REQUIRED_KEYS + OPTIONAL_KEYS and k not in skip_keys:
                v = np.asarray(z[k])
                # signal blocks -> float32 (halves memory; ADC/acc values need << 7 significant digits).
                # Timestamps stay float64.
                arr[k] = v.astype(np.float32) if (v.ndim == 2 and v.dtype == np.float64) else v
    fs = float(np.asarray(arr.pop("ppg_fs")).item())
    n = len(arr["hr_gt"])
    exclusions = []
    if drop_invalid:
        hr = arr["hr_gt"].astype(float)
        bad_hr = ~np.isfinite(hr) | (hr < HR_VALID[0]) | (hr > HR_VALID[1])
        bad_sig = ~np.isfinite(arr["ppg_green"]).all(1) | ~np.isfinite(arr["ppg_ir"]).all(1)
        if all(k in arr for k in ("accel_x", "accel_y", "accel_z")):
            for k in ("accel_x", "accel_y", "accel_z"):
                bad_sig |= ~np.isfinite(arr[k]).all(1)
        flat = arr["ppg_green"].std(1) == 0
        for reason, m in (("hr_gt_invalid_or_out_of_range", bad_hr), ("nonfinite_signal", bad_sig & ~bad_hr),
                          ("flat_green_ppg", flat & ~bad_hr & ~bad_sig)):
            if m.any():
                exclusions.append((reason, int(m.sum())))
        keep = ~(bad_hr | bad_sig | flat)
        arr = {k: (v[keep] if (v.ndim >= 1 and len(v) == n) else v) for k, v in arr.items()}
    return DeviceData(participant, device, fs, arr, path, exclusions)


def load_all(root: str | Path, device: str, participants=None, **kw) -> list[DeviceData]:
    participants = participants or list_participants(root)
    out = []
    for p in participants:
        d = load_device(root, p, device, **kw)
        if d is not None:
            out.append(d)
    return out
