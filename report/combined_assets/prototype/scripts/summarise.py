"""Summarise runs/ into results/baseline_summary.csv + figures. Usage: python scripts/summarise.py"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from drift.eval.stats import bootstrap_ci, spearman_ci  # noqa: E402

RUNS, OUT = "runs", "results"
SYS = ["S1", "S2", "S3"]
TITLE = {"S1": "S1 mass-spring", "S2": "S2 pendulum", "S3": "S3 β-FPUT chain (8 masses)"}
COL = {"B1 (learned)": "#257de0", "B0 RK4": "#f47230", "B0 leapfrog": "#00b894", "B0 Euler": "#f2a600"}
METRICS = ["one_step_mse", "vpt", "vpt_rel", "log10_drift_final", "abs_b_rel", "blowup_rate"]


def fmt(m, lo, hi):
    return f"{m:.3g} [{lo:.3g}, {hi:.3g}]"


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for s in SYS:
        b0 = pd.read_csv(f"{RUNS}/B0/{s}/metrics.csv")
        for _, r in b0[b0.dt == 0.1].iterrows():
            rows.append(dict(system=s, split="test", model=f"B0 {r.integrator}", **{
                m: f"{r[m]:.3g}" for m in METRICS if m in r and pd.notna(r[m])}))
        b1 = pd.read_csv(f"{RUNS}/B1_K1_s0/{s}/metrics.csv")
        for split in sorted(b1.split.unique()):
            f = b1[(b1.final) & (b1.split == split)]
            d = dict(system=s, split=split, model="B1 K=1 σ=0 (10 seeds)")
            for m in METRICS:
                if m in f and f[m].notna().any():
                    d[m] = fmt(*bootstrap_ci(f[m].values))
            rows.append(d)
        if s == "S2":
            for _, r in pd.read_csv(f"{RUNS}/B0/S2_ood/metrics.csv").iterrows():
                rows.append(dict(system=s, split="test_ood", model=f"B0 {r.integrator}", **{
                    m: f"{r[m]:.3g}" for m in METRICS if m in r and pd.notna(r[m])}))
    summ = pd.DataFrame(rows)
    summ.to_csv(f"{OUT}/baseline_summary.csv", index=False)
    print(summ.to_string(index=False))

    # dt sweep for the oracle (H4's B0 arm)
    sw = pd.concat([pd.read_csv(f"{RUNS}/B0/{s}/metrics.csv") for s in SYS])
    sw[["system", "integrator", "dt", "n_steps", "log10_drift_final", "vpt", "b_rel", "blowup_rate"]] \
        .sort_values(["system", "integrator", "dt"]).to_csv(f"{OUT}/oracle_dt_sweep.csv", index=False)

    # Figure 1: error and drift vs time, per system
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True)
    for j, s in enumerate(SYS):
        c0 = np.load(f"{RUNS}/B0/{s}/curves.npz")
        c1 = np.load(f"{RUNS}/B1_K1_s0/{s}/curves.npz")
        for i, (key, ylab) in enumerate([("err_median", "standardised state RMSE (median IC)"),
                                         ("drift_median", "relative energy drift (median IC)")]):
            a = ax[i, j]
            for lab, k in [("B0 RK4", "rk4_dt0.1"), ("B0 leapfrog", "leapfrog_dt0.1"), ("B0 Euler", "euler_dt0.1")]:
                y = np.clip(c0[f"{k}/{key}"], 1e-12, 1e8)
                a.plot(c0[f"{k}/t"], y, color=COL[lab], lw=2, label=lab)
            t, y = c1["t"][0], np.clip(c1[key], 1e-12, 1e8)
            a.fill_between(t, y.min(0), y.max(0), color=COL["B1 (learned)"], alpha=0.18, lw=0)
            a.plot(t, np.median(y, 0), color=COL["B1 (learned)"], lw=2, label="B1 (learned)")
            if key == "err_median":
                a.axhline(0.25, color="#9c9c9c", lw=1, ls="--")
                a.text(1, 0.3, "VPT threshold 0.25", color="#555", fontsize=8)
            a.set_yscale("log")
            a.grid(alpha=0.25, lw=0.6)
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)
            if j == 0:
                a.set_ylabel(ylab, fontsize=9)
            if i == 0:
                a.set_title(TITLE[s], fontsize=11)
            if i == 1:
                a.set_xlabel("time (Δt = 0.1, 1,000 steps)")
    ax[0, 0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("Baseline v0: oracle integrators (B0) vs residual MLP (B1, K=1, σ=0; band = range over 10 seeds)", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_error_and_drift_vs_time.png", dpi=150)

    # Figure 2: H5 pilot - per (seed, checkpoint), |b| vs drift and one-step MSE vs drift
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    h5 = []
    for j, s in enumerate(SYS):
        f = pd.read_csv(f"{RUNS}/B1_K1_s0/{s}/metrics.csv")
        f = f[f.split == "test"]
        y = f.log10_drift_final.values
        for i, (xcol, xl) in enumerate([("abs_b_rel", "|b| (relative energy bias per step)"),
                                         ("one_step_mse", "one-step MSE (standardised)")]):
            x = f[xcol].values
            rho, lo, hi = spearman_ci(np.log10(x), y)
            h5.append(dict(system=s, predictor=xcol, spearman_rho=rho, ci_lo=lo, ci_hi=hi, n=len(x)))
            a = ax[i, j]
            a.scatter(x, y, s=22, color=COL["B1 (learned)"], alpha=0.7, edgecolor="white", lw=0.5)
            a.set_xscale("log")
            a.set_xlabel(xl, fontsize=9)
            a.set_title(f"{s}: Spearman ρ = {rho:.2f} [{lo:.2f}, {hi:.2f}]", fontsize=10)
            a.grid(alpha=0.25, lw=0.6)
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)
            if j == 0:
                a.set_ylabel("log10 energy drift at step 1,000", fontsize=9)
    fig.suptitle("H5 pilot on B1 only: 10 seeds × 10 checkpoints per system (not a test of H5)", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_h5_pilot_bias_vs_drift.png", dpi=150)
    pd.DataFrame(h5).to_csv(f"{OUT}/h5_pilot_spearman.csv", index=False)
    print(pd.DataFrame(h5).to_string(index=False))


if __name__ == "__main__":
    main()
