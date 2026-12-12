"""Baseline run v0: B0 oracle (exact field + Euler/RK4/leapfrog, dt sweep) and B1 (K=1, sigma=0,
10 seeds), evaluated with the shared evaluator on every system.

Usage: python scripts/run_baseline.py [S1 S2 S3] [--steps 20000] [--out runs]
Writes runs/<run>/<system>/{config.json, metrics.csv, per_ic.npz, curves.npz, checkpoints.npz}
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from drift.baselines.b1_numpy import B1  # noqa: E402
from drift.eval.metrics import evaluate  # noqa: E402
from drift.integrators import make_stepper  # noqa: E402
from drift.physics.systems import get_system  # noqa: E402

DT_SWEEP = (0.05, 0.1, 0.2, 0.4)


def save(out, rows, per_ic=None, curves=None, cfg=None):
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "metrics.csv"), index=False)
    if per_ic:
        np.savez(os.path.join(out, "per_ic.npz"), **per_ic)
    if curves:
        np.savez(os.path.join(out, "curves.npz"), **curves)
    if cfg:
        json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2, default=str)


def run_b0(name, out_root):
    sysm = get_system(name)
    rows, per_ic, curves, oracle_vpt = [], {}, {}, None
    # RK4 at dt = 0.1 first: on S3 its VPT is the reference that model VPTs are divided by
    order = [("rk4", 0.1)] + [(m, dt) for m in ("rk4", "leapfrog", "euler") for dt in DT_SWEEP
                              if (m, dt) != ("rk4", 0.1)]
    for method, dt in order:
        n = int(round(100.0 / dt))  # fixed physical horizon of 100 time units
        row, pic, cur = evaluate(make_stepper(sysm.true_rhs, dt, method), name, dt=dt, n_steps=n,
                                 oracle_vpt=oracle_vpt if (name == "S3" and dt == 0.1) else None)
        if name == "S3" and (method, dt) == ("rk4", 0.1):
            oracle_vpt = pic["vpt"]
            row, pic, cur = evaluate(make_stepper(sysm.true_rhs, dt, method), name, dt=dt,
                                     n_steps=n, oracle_vpt=oracle_vpt)
        row.update(model="B0", integrator=method)
        rows.append(row)
        key = f"{method}_dt{dt}"
        per_ic.update({f"{key}/{k}": v for k, v in pic.items()})
        curves.update({f"{key}/{k}": v for k, v in cur.items()})
    save(os.path.join(out_root, "B0", name), rows, per_ic, curves,
         dict(model="B0", system=name, dt_sweep=DT_SWEEP, horizon_time=100.0))
    if name == "S2":  # out-of-range test: oracle reference at dt = 0.1
        r2 = []
        for method in ("rk4", "leapfrog"):
            row, _, _ = evaluate(make_stepper(sysm.true_rhs, 0.1, method), name, split="test_ood")
            row.update(model="B0", integrator=method)
            r2.append(row)
        save(os.path.join(out_root, "B0", "S2_ood"), r2)
    return oracle_vpt


def run_b1(name, out_root, steps, oracle_vpt):
    t0 = time.time()
    m = B1(name, steps=steps).train()
    t_train = time.time() - t0
    rows, per_ic, curves = [], {}, {}
    splits = ["test"] + (["test_ood"] if name == "S2" else [])
    S = m.cfg["seeds"]
    for ci, ck in enumerate(m.ckpts):
        final = ci == len(m.ckpts) - 1
        for s in range(S):
            for split in (splits if final else ["test"]):
                row, pic, cur = evaluate(m.stepper(ck["params"], s), name, split=split,
                                         oracle_vpt=oracle_vpt if split == "test" else None)
                row.update(model="B1", K=1, sigma=0.0, seed=s, ckpt=ci, step=ck["step"],
                           val_loss=float(ck["val_loss"][s]), final=final)
                rows.append(row)
                if split == "test":
                    for k, v in pic.items():
                        per_ic.setdefault(f"ckpt{ci}/{k}", []).append(v)
                    if final:
                        for k, v in cur.items():
                            curves.setdefault(k, []).append(v)
    per_ic = {k: np.stack(v) for k, v in per_ic.items()}   # [seeds, ICs]
    curves = {k: np.stack(v) for k, v in curves.items()}   # [seeds, T+1]
    cfg = dict(m.cfg, train_seconds=round(t_train, 1), checkpoint_steps=[c["step"] for c in m.ckpts])
    out = os.path.join(out_root, "B1_K1_s0", name)
    save(out, rows, per_ic, curves, cfg)
    np.savez_compressed(os.path.join(out, "checkpoints.npz"),
                        **{f"ckpt{i}/{k}": v for i, c in enumerate(m.ckpts) for k, v in c["params"].items()},
                        **{f"ckpt{i}/val_loss": c["val_loss"] for i, c in enumerate(m.ckpts)})
    print(f"  B1 {name}: trained {S} seeds in {t_train:.0f}s, {m.cfg['n_params']} params/seed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("systems", nargs="*", default=["S1", "S2", "S3"])
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    for name in a.systems:
        print(f"== {name}")
        t0 = time.time()
        ovpt = run_b0(name, a.out)
        print(f"  B0 done in {time.time() - t0:.0f}s")
        run_b1(name, a.out, a.steps, ovpt)
