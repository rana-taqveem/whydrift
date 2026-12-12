"""Module 5 - evaluator. Framework-agnostic: it only needs stepper(x) -> x_next on numpy arrays
of shape [N, d] (wrap a torch/JAX model with a numpy adapter). Never trains anything.

evaluate(stepper, system, ...) returns (row, per_ic, curves):
  row    - one flat dict of run-level metrics (mean over test initial conditions)
  per_ic - per-initial-condition arrays (for hierarchical bootstrap over seeds x ICs)
  curves - error / drift vs step, for figures
"""
from __future__ import annotations

import numpy as np

from ..physics.data import load_split, norm_stats
from ..physics.systems import get_system

VPT_THRESHOLD = 0.25
BLOWUP_STD = 1e3        # |standardised state| beyond this counts as blow-up
DRIFT_CAP = 1e8         # cap for log-averaging drift of blown-up rollouts
ERR_CAP = 10.0          # cap for error AUC
HORIZON_MARKS = (10, 100, 500, 1000)
N_BIAS_STATES = 10_000
N_ENERGY_BINS = 5


def rollout(stepper, x0, n_steps, x_std):
    """Free-running rollout, no ground truth fed back. Diverged rows become NaN and stay NaN."""
    N, d = x0.shape
    traj = np.full((N, n_steps + 1, d), np.nan)
    traj[:, 0] = x = x0.copy()
    alive = np.ones(N, bool)
    with np.errstate(all="ignore"):
        for t in range(1, n_steps + 1):
            if not alive.any():
                break
            x = x.copy()
            x[alive] = stepper(x[alive])
            bad = ~np.isfinite(x).all(1) | (np.abs(x / x_std).max(1) > BLOWUP_STD)
            alive &= ~bad
            x[~alive] = np.nan
            traj[:, t] = x
    return traj


def energy_bias(stepper, system, states, n=N_BIAS_STATES, seed=0):
    """b: mean one-step change in TRUE energy under the learned map.

    The exact flow Phi* conserves E, so E(Phi*(x)) = E(x) and the design's definition
    (vs Phi*) equals the proposal's numerator; we report both absolute and relative forms.
    """
    rng = np.random.default_rng(seed)
    x = states.reshape(-1, states.shape[-1])
    x = x[rng.choice(len(x), size=min(n, len(x)), replace=False)]
    with np.errstate(all="ignore"):
        E0 = system.energy(x)
        dE = system.energy(stepper(x)) - E0
    rel = dE / E0
    edges = np.quantile(E0, np.linspace(0, 1, N_ENERGY_BINS + 1))
    bins = np.clip(np.searchsorted(edges, E0, side="right") - 1, 0, N_ENERGY_BINS - 1)
    per_bin = [float(np.mean(rel[bins == k])) for k in range(N_ENERGY_BINS)]
    return dict(b=float(np.mean(dE)), s=float(np.std(dE)), b_rel=float(np.mean(rel)),
                s_rel=float(np.std(rel)), abs_b_rel=float(abs(np.mean(rel))),
                b_rel_bins=per_bin, bin_edges=edges.tolist())


def evaluate(stepper, system_name, split="test", dt=0.1, n_steps=1000, oracle_vpt=None,
             data_dir=None):
    system = get_system(system_name)
    data = load_split(system_name, split, dt, data_dir)
    st = norm_stats(system_name, dt, data_dir)
    x_std, eps = st["x_std"], 0.01 * st["median_train_energy"]
    truth = data["states"][:, : n_steps + 1]
    n_steps = truth.shape[1] - 1

    # one-step accuracy on every test transition (standardised units)
    x, y = truth[:, :-1].reshape(-1, truth.shape[-1]), truth[:, 1:].reshape(-1, truth.shape[-1])
    with np.errstate(all="ignore"):
        one_step_mse = float(np.mean(((stepper(x) - y) / x_std) ** 2))

    # long rollout
    traj = rollout(stepper, truth[:, 0], n_steps, x_std)
    with np.errstate(all="ignore"):
        err = np.sqrt(np.mean(((traj - truth) / x_std) ** 2, axis=-1))  # [N, T+1]
        err = np.where(np.isfinite(err), err, np.inf)
        E0 = system.energy(truth[:, 0])
        drift = np.abs(system.energy(traj) - E0[:, None]) / np.maximum(np.abs(E0[:, None]), eps)
        drift = np.where(np.isfinite(drift), drift, np.inf)

    over = err > VPT_THRESHOLD
    first = np.where(over.any(1), over.argmax(1), n_steps)
    vpt = first * dt
    blown = ~np.isfinite(traj[:, -1]).all(-1)
    late = slice(n_steps // 2, n_steps + 1)
    tt = np.arange(n_steps + 1)[late] * dt
    slope = np.array([np.polyfit(tt, d_[late], 1)[0] if np.isfinite(d_[late]).all() else np.nan
                      for d_ in drift])
    log_drift_final = np.log10(np.clip(drift[:, -1], 1e-16, DRIFT_CAP))
    log_drift_late = np.log10(np.clip(drift[:, late].mean(1), 1e-16, DRIFT_CAP))

    per_ic = dict(vpt=vpt, log_drift_final=log_drift_final, log_drift_late=log_drift_late,
                  drift_slope=slope, blown=blown.astype(float))
    row = dict(system=system_name, split=split, dt=dt, n_steps=n_steps,
               one_step_mse=one_step_mse,
               vpt=float(vpt.mean()), vpt_median=float(np.median(vpt)),
               log10_drift_final=float(log_drift_final.mean()),
               log10_drift_late=float(log_drift_late.mean()),
               drift_slope_median=float(np.nanmedian(slope)) if np.isfinite(slope).any() else np.nan,
               blowup_rate=float(blown.mean()),
               err_auc=float(np.mean(np.minimum(err, ERR_CAP))))
    for h in HORIZON_MARKS:
        if h <= n_steps:
            row[f"err@{h}"] = float(np.median(err[:, h]))
    if oracle_vpt is not None:  # S3: report VPT relative to the oracle (chaos limits both)
        rel = vpt / np.maximum(oracle_vpt, dt)
        per_ic["vpt_rel"] = rel
        row["vpt_rel"] = float(rel.mean())
    bias = energy_bias(stepper, system, truth[:, :-1])
    row.update({k: v for k, v in bias.items() if not isinstance(v, list)})
    row["b_rel_bins"] = bias["b_rel_bins"]
    curves = dict(t=np.arange(n_steps + 1) * dt, err_median=np.median(err, 0),
                  drift_median=np.median(drift, 0), drift_q90=np.quantile(drift, 0.9, 0))
    return row, per_ic, curves
