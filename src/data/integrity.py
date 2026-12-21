"""Automated dataset-integrity checks (spec Phase 1). Each check returns a record
{check, scope, passed, detail}; nothing raises unless ``strict`` is used by the caller."""
from __future__ import annotations

import numpy as np

from .multisite_loader import DeviceData

EXPECTED_FS = 100.0
WIN_S = 8.0


def _rec(check, scope, passed, detail=""):
    return {"check": check, "scope": scope, "passed": bool(passed), "detail": str(detail)}


def check_device(d: DeviceData) -> list[dict]:
    s = f"{d.participant}/{d.device}"
    a = d.arrays
    n, L = a["ppg_green"].shape
    r = [
        _rec("sample_rate_is_100hz", s, abs(d.fs - EXPECTED_FS) < 1e-6, d.fs),
        _rec("window_length_matches_8s", s, L == int(round(WIN_S * d.fs)), L),
        _rec("green_ir_same_shape", s, a["ppg_ir"].shape == a["ppg_green"].shape, a["ppg_ir"].shape),
        _rec("label_length_matches", s, len(a["hr_gt"]) == n, len(a["hr_gt"])),
        _rec("float_dtypes", s, all(np.issubdtype(a[k].dtype, np.floating) for k in ("ppg_green", "ppg_ir", "hr_gt")),
             {k: str(a[k].dtype) for k in ("ppg_green", "ppg_ir", "hr_gt")}),
        _rec("hr_in_30_210", s, bool(np.all((a["hr_gt"] >= 30) & (a["hr_gt"] <= 210))),
             f"min={np.min(a['hr_gt']) if n else None} max={np.max(a['hr_gt']) if n else None}"),
        _rec("no_nonfinite_ppg", s, np.isfinite(a["ppg_green"]).all() and np.isfinite(a["ppg_ir"]).all()),
    ]
    t0, t1 = a["t0_ms"].astype(float), a["t1_ms"].astype(float)
    dur = t1 - t0
    r.append(_rec("window_duration_8000ms", s, bool(np.allclose(dur, WIN_S * 1000, atol=20)),
                  f"median={np.median(dur) if n else None}"))
    r.append(_rec("timestamps_monotonic", s, bool(np.all(np.diff(t0) >= 0)), f"n_backsteps={(np.diff(t0) < 0).sum()}"))
    r.append(_rec("timestamps_plausible_epoch_ms", s, bool(n == 0 or (1.5e12 < t0.min() < 2.2e12)), t0.min() if n else None))
    dup = n - len(np.unique(np.rint(t0)))
    r.append(_rec("no_duplicate_window_starts", s, dup == 0, f"dups={dup}"))
    if n > 1:
        hashes = {hash(row.tobytes()) for row in a["ppg_green"]}
        r.append(_rec("no_duplicate_window_content", s, len(hashes) == n, f"unique={len(hashes)}/{n}"))
    r.append(_rec("accelerometer_present", s, d.has_acc(), "accel_x/y/z keys"))
    if d.has_acc():
        r.append(_rec("acc_shape_matches_ppg", s, all(a[k].shape == a["ppg_green"].shape for k in ("accel_x", "accel_y", "accel_z"))))
    if "ppg_t_ms" in a and n:
        dt = np.diff(a["ppg_t_ms"].astype(float), axis=1)
        r.append(_rec("ppg_sample_spacing_10ms", s, bool(np.abs(np.median(dt) - 1000 / d.fs) < 1), f"median_dt={np.median(dt):.3f}"))
    return r


def preprocessed_inputs_finite(X: np.ndarray, scope: str) -> dict:
    return _rec("no_nan_inf_after_preprocessing", scope, bool(np.isfinite(X).all()), f"n_bad={(~np.isfinite(X)).sum()}")
