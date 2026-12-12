"""Module 1 - generate the fixed, energy-checked splits.

Each trajectory is integrated on its own with DOP853 (rtol = atol = 1e-10) and stored every
DT_STORE = 0.05 time units, so the dt-sweep can subsample (0.1 -> every 2nd, 0.2 -> every 4th ...).
Output: data/{system}_{split}.npz with states [N, T+1, d], energy [N, T+1], x0 [N, d], t [T+1]
plus data/{system}_{split}.meta.json.

Usage:  python -m drift.physics.generate            (all systems)
        python -m drift.physics.generate S2 --out data
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
from scipy.integrate import solve_ivp

from .systems import get_system

DT_STORE = 0.05
RTOL = ATOL = 1e-10
ENERGY_TOL = 1e-8  # max relative energy variation allowed along a reference trajectory
VERSION = "v0"

# Split plan. Horizons are in time units: 10 units = 100 steps at dt = 0.1, 100 units = 1,000 steps.
E_RANGE = {"S1": (0.1, 1.6), "S2": (0.1, 1.6), "S3": (0.5, 4.0)}
SPLITS = {
    #  split       n    horizon  energy range (None -> system default)   seed offset
    "train":    (500,  10.0,    None,          0),
    "val":      (100,  10.0,    None,          1),
    "test":     (100, 100.0,    None,          2),
}
EXTRA = {"S2": {"test_ood": (100, 100.0, (1.7, 1.95), 3)}}
SYS_SEED = {"S1": 1000, "S2": 2000, "S3": 3000}


def _integrate(args):
    name, x0, horizon = args
    sysm = get_system(name)
    n = int(round(horizon / DT_STORE))
    t = np.arange(n + 1) * DT_STORE
    sol = solve_ivp(lambda _t, x: sysm.true_rhs(x), (0.0, t[-1]), x0, method="DOP853",
                    t_eval=t, rtol=RTOL, atol=ATOL)
    assert sol.success, sol.message
    return sol.y.T


def make_split(name, split, n, horizon, e_range, seed, out_dir, workers=2):
    sysm = get_system(name)
    e_range = e_range or E_RANGE[name]
    x0 = sysm.sample_x0(n, e_range, seed)
    t0 = time.time()
    with Pool(workers) as pool:
        trajs = pool.map(_integrate, [(name, x, horizon) for x in x0])
    states = np.stack(trajs)  # [N, T+1, d]
    energy = sysm.energy(states)
    rel = np.max(np.abs(energy - energy[:, :1]), axis=1) / np.abs(energy[:, 0])
    keep = rel < ENERGY_TOL
    if not keep.all():
        print(f"  {name}/{split}: rejected {np.sum(~keep)} trajectories (energy check)")
    states, energy, x0 = states[keep], energy[keep], x0[keep]
    t = np.arange(states.shape[1]) * DT_STORE
    path = os.path.join(out_dir, f"{name}_{split}")
    np.savez_compressed(path + ".npz", states=states, energy=energy, x0=x0, t=t)
    meta = dict(system=name, split=split, version=VERSION, n=int(states.shape[0]),
                dim=sysm.dim, dt_store=DT_STORE, horizon=horizon, n_samples=int(states.shape[1]),
                energy_range=list(e_range), seed=seed, solver="DOP853", rtol=RTOL, atol=ATOL,
                max_rel_energy_error=float(rel[keep].max()), n_rejected=int((~keep).sum()),
                fput_beta=getattr(sysm, "beta", None), seconds=round(time.time() - t0, 1))
    with open(path + ".meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  {name}/{split}: {states.shape}  max rel dE={meta['max_rel_energy_error']:.1e}  "
          f"{meta['seconds']}s")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("systems", nargs="*", default=["S1", "S2", "S3"])
    ap.add_argument("--out", default="data")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name in a.systems:
        plan = dict(SPLITS, **EXTRA.get(name, {}))
        for split, (n, horizon, e_range, off) in plan.items():
            make_split(name, split, n, horizon, e_range, SYS_SEED[name] + off, a.out, a.workers)


if __name__ == "__main__":
    main()
