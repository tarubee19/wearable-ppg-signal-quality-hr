"""Synthetic data in the *official file schemas* — for tests and pipeline dry-runs ONLY.

Nothing generated here may appear in any results table. Files are written with a
``synthetic`` flag key and loaders refuse them unless ``allow_synthetic=True``.

PPG model: sum of Gaussian pulses (systolic + dicrotic) at beat times drawn from an
HR trajectory with HRV, plus baseline wander, white noise, and motion artifacts whose
amplitude is driven by the same latent motion process that drives the accelerometer.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _pulse_train(t, beat_times, width=0.08, dic_delay=0.25, dic_amp=0.35):
    x = np.zeros_like(t)
    for bt in beat_times:
        x += np.exp(-0.5 * ((t - bt) / width) ** 2)
        x += dic_amp * np.exp(-0.5 * ((t - bt - dic_delay) / (1.4 * width)) ** 2)
    return x


def synth_recording(duration_s: float, fs: float = 100.0, hr_mean: float = 75.0,
                    motion_level: float = 0.2, noise: float = 0.05, seed: int = 0):
    """Continuous recording -> (t, ppg_green, ppg_ir, acc (3,N), hr_inst(N), motion(N))."""
    rng = np.random.default_rng(seed)
    n = int(duration_s * fs)
    t = np.arange(n) / fs
    # slow HR drift + bouts of activity
    motion = np.clip(np.convolve(rng.random(n) < 0.0002, np.ones(int(20 * fs)), "same"), 0, 1)
    motion = motion_level * (0.1 + 1.5 * motion) * (1 + 0.5 * rng.standard_normal(n).cumsum() / np.sqrt(n))
    motion = np.clip(motion, 0, None)
    hr_inst = hr_mean + 8 * np.sin(2 * np.pi * t / 600) + 25 * np.convolve(motion, np.ones(int(5 * fs)) / (5 * fs), "same")
    beats, tb = [], 0.0
    while tb < duration_s:
        k = min(int(tb * fs), n - 1)
        tb += 60.0 / hr_inst[k] * (1 + 0.03 * rng.standard_normal())
        beats.append(tb)
    pulse = _pulse_train(t, np.array(beats))
    wander = 0.3 * np.sin(2 * np.pi * 0.25 * t + rng.random() * 6)
    step_f = 1.8 + 0.3 * rng.standard_normal()
    acc = np.vstack([motion * np.sin(2 * np.pi * step_f * t + ph) + 0.01 * rng.standard_normal(n)
                     for ph in (0, 1, 2)])
    acc[2] += 1.0  # gravity on z
    artifact = 1.2 * motion * np.sin(2 * np.pi * step_f * t + 0.7) + 0.6 * motion * rng.standard_normal(n)
    green = 1000 + 40 * (pulse + wander + artifact + noise * rng.standard_normal(n))
    ir = 1500 + 60 * (pulse + 0.6 * wander + 1.3 * artifact + noise * rng.standard_normal(n))
    return t, green, ir, acc, hr_inst, motion


def write_multisite_like(root: Path, participants=("P1", "P2", "P3", "P4", "P5", "P6"),
                         devices=("Earring",), minutes: float = 6.0, fs: float = 100.0,
                         win_s: float = 8.0, stride_s: float = 1.0, seed: int = 0) -> Path:
    """Write ``<root>/<Px>/alignment_windows_<Px>_<Device>.npz`` with official keys."""
    root = Path(root)
    for pi, pid in enumerate(participants):
        for di, dev in enumerate(devices):
            rng_seed = seed + 100 * pi + di
            hr0 = 60 + 6 * pi
            ml = {"Earring": 0.15, "Necklace": 0.25, "Ring": 0.5, "Watch": 0.6}.get(dev, 0.3)
            t, g, ir, acc, hr_inst, _ = synth_recording(minutes * 60, fs, hr0, ml * (1 + 0.3 * pi), seed=rng_seed)
            L, S = int(win_s * fs), int(stride_s * fs)
            starts = np.arange(0, len(t) - L + 1, S)
            t0_ms = (1.7e12 + t[starts] * 1000).astype(np.float64)
            out = {
                "t0_ms": t0_ms, "t1_ms": t0_ms + win_s * 1000,
                "ppg_green": np.stack([g[s:s + L] for s in starts]).astype(np.float32),
                "ppg_ir": np.stack([ir[s:s + L] for s in starts]).astype(np.float32),
                "accel_x": np.stack([acc[0, s:s + L] for s in starts]).astype(np.float32),
                "accel_y": np.stack([acc[1, s:s + L] for s in starts]).astype(np.float32),
                "accel_z": np.stack([acc[2, s:s + L] for s in starts]).astype(np.float32),
                "hr_gt": np.array([hr_inst[s:s + L].mean() for s in starts], dtype=np.float32),
                "ppg_fs": np.array(fs), "ecg": np.zeros((len(starts), int(win_s * 130)), np.float32),
                "ecg_valid_len": np.full(len(starts), int(win_s * 130)),
                "n_peaks": np.full(len(starts), 8), "synthetic": np.array(True),
            }
            d = root / pid
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / f"alignment_windows_{pid}_{dev}.npz", **out)
    return root


