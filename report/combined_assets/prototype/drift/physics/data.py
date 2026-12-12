"""Loading helpers: every module reads the data through these, so the dt subsampling and
training-set normalisation are defined once."""
from __future__ import annotations

import json
import os

import numpy as np

DATA_DIR = os.environ.get("DRIFT_DATA", os.path.join(os.path.dirname(__file__), "..", "..", "data"))


def load_split(system: str, split: str, dt: float = 0.1, data_dir: str | None = None):
    """Return dict(states [N, T+1, d], energy [N, T+1], t, meta) subsampled to step dt."""
    base = os.path.join(data_dir or DATA_DIR, f"{system}_{split}")
    z = np.load(base + ".npz")
    meta = json.load(open(base + ".meta.json"))
    stride = int(round(dt / meta["dt_store"]))
    if stride < 1 or abs(stride * meta["dt_store"] - dt) > 1e-9:
        raise ValueError(f"dt={dt} is not a multiple of the stored dt {meta['dt_store']}")
    return dict(states=z["states"][:, ::stride], energy=z["energy"][:, ::stride],
                t=z["t"][::stride], meta=meta, dt=dt)


def transitions(states: np.ndarray, K: int = 1):
    """All length-(K+1) windows from trajectories: returns [M, K+1, d]."""
    N, T1, d = states.shape
    idx = np.arange(T1 - K)[:, None] + np.arange(K + 1)[None, :]
    return states[:, idx].reshape(-1, K + 1, d)


def norm_stats(system: str, dt: float = 0.1, data_dir: str | None = None):
    """Training-set statistics used everywhere for standardisation (states and one-step deltas)."""
    s = load_split(system, "train", dt, data_dir)["states"]
    x = s.reshape(-1, s.shape[-1])
    dx = (s[:, 1:] - s[:, :-1]).reshape(-1, s.shape[-1])
    e = load_split(system, "train", dt, data_dir)["energy"]
    return dict(x_mean=x.mean(0), x_std=x.std(0), dx_mean=dx.mean(0), dx_std=dx.std(0),
                median_train_energy=float(np.median(e)))
