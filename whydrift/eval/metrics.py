"""Rollout metrics (T4). Owner: Sami. Definitions fixed by DECISIONS.md section 4.

Pure functions of arrays. Conventions:
- pred, ref: [n_ic, T+1, d] in physical units; step 0 is the initial state.
- A blown-up (non-finite) state has infinite error and infinite drift from
  that step on, so it can never look good in a median. It is never dropped.
- Energy is always System.energy, never a learned energy.
- Per-IC values are summarised by the median over ICs.
"""

import numpy as np

import whydrift  # noqa: F401  (float64)

VPT_THRESH = 0.25
ERR_STEPS = (10, 100, 500, 1000)
TREND_WINDOW = (500, 1000)  # steps, inclusive
ERR_AUC_CAP = 10.0  # standardised error saturates; cap so one blow-up cannot dominate the AUC
DRIFT_FLOOR = 1e-16  # log10 of an exactly-zero drift


def _inf_nan(a):
    a = np.asarray(a, dtype=np.float64)
    return np.where(np.isnan(a), np.inf, a)


def state_error(pred, ref, state_std):
    """Standardised RMS state error ||(x_hat - x) / sigma_x|| / sqrt(d), [n_ic, T+1]. NaN -> inf."""
    z = (np.asarray(pred) - np.asarray(ref)) / np.asarray(state_std)
    return _inf_nan(np.sqrt(np.mean(z ** 2, axis=-1)))


def vpt_per_ic(e, dt, thresh=VPT_THRESH):
    """Valid prediction time per IC: time of the first step with e > thresh; T*dt if never.

    Returns (vpt [n_ic] in time units, capped [n_ic] bool = never exceeded).
    """
    e = _inf_nan(e)
    over = e > thresh
    capped = ~over.any(axis=1)
    first = np.where(capped, e.shape[1] - 1, np.argmax(over, axis=1))
    return first * dt, capped


def vpt(e, dt, thresh=VPT_THRESH) -> float:
    """Median VPT over ICs, time units."""
    return float(np.median(vpt_per_ic(e, dt, thresh)[0]))


def energy_drift(system, pred, eps_E):
    """|E(x_t) - E(x_0)| / max(|E(x_0)|, eps_E), [n_ic, T+1], true energy. NaN -> inf."""
    E = np.asarray(system.energy(np.asarray(pred)))
    E0 = E[:, :1]
    return _inf_nan(np.abs(E - E0) / np.maximum(np.abs(E0), eps_E))


def drift_trend_per_ic(drift, dt, window=TREND_WINDOW):
    """Least-squares slope of log10(drift) against time over steps window[0]..window[1], per IC.

    Units: decades per time unit. +inf for an IC that is non-finite anywhere in the window.
    """
    lo, hi = window
    d = np.asarray(drift)[:, lo:hi + 1]
    t = np.arange(lo, lo + d.shape[1]) * dt
    finite = np.isfinite(d).all(axis=1)
    y = np.log10(np.maximum(np.where(np.isfinite(d), d, 1.0), DRIFT_FLOOR))
    tc = t - t.mean()
    slope = (y - y.mean(axis=1, keepdims=True)) @ tc / (tc @ tc)
    return np.where(finite, slope, np.inf)


def drift_trend(drift, dt, window=TREND_WINDOW) -> float:
    """Slope of log10(median-over-ICs drift) against time over the window (H4's 'trend')."""
    med = np.median(_inf_nan(drift), axis=0, keepdims=True)
    return float(drift_trend_per_ic(med, dt, window)[0])


def err_at(e, steps=ERR_STEPS) -> dict:
    """Median standardised error at the given steps (NaN if the rollout is shorter)."""
    e = _inf_nan(e)
    return {f"err_t{k}": float(np.median(e[:, k])) if k < e.shape[1] else float("nan") for k in steps}


def err_auc(e, cap=ERR_AUC_CAP) -> float:
    """Median over ICs of the time-average of min(e, cap) over steps 1..T."""
    e = np.minimum(_inf_nan(e)[:, 1:], cap)
    return float(np.median(e.mean(axis=1)))


def phase_error(pred, ref, state_std) -> float:
    """1-DOF systems only: median |wrapped angle difference| in the standardised phase plane
    at the final step, radians. NaN for d > 2. Blown-up ICs count as pi (worst)."""
    pred, ref = np.asarray(pred), np.asarray(ref)
    if pred.shape[-1] != 2:
        return float("nan")
    sd = np.asarray(state_std)
    zp, zr = pred[:, -1] / sd, ref[:, -1] / sd
    dphi = np.arctan2(zp[:, 1], zp[:, 0]) - np.arctan2(zr[:, 1], zr[:, 0])
    dphi = np.abs((dphi + np.pi) % (2 * np.pi) - np.pi)
    return float(np.median(np.where(np.isfinite(dphi), dphi, np.pi)))


def blowup_rate(pred) -> float:
    """Fraction of ICs whose rollout went non-finite at any step."""
    return float((~np.isfinite(np.asarray(pred)).all(axis=(1, 2))).mean())


def rollout_metrics(system, pred, ref, state_std, eps_E, dt) -> dict:
    """All rollout columns of one metrics row (contracts.METRIC_VALUE_COLUMNS plus extras)."""
    e = state_error(pred, ref, state_std)
    drift = energy_drift(system, pred, eps_E)
    v, capped = vpt_per_ic(e, dt)
    T = drift.shape[1] - 1
    med_drift = np.median(drift, axis=0)
    row = dict(
        vpt=float(np.median(v)),
        vpt_capped_frac=float(capped.mean()),
        horizon=float(T * dt),
        **{f"drift_t{k}": float(med_drift[k]) if k <= T else float("nan") for k in ERR_STEPS},
        drift_final=float(med_drift[T]),
        drift_max=float(np.median(drift.max(axis=1))),
        drift_trend=drift_trend(drift, dt) if T >= TREND_WINDOW[1] else float("nan"),
        **err_at(e),
        err_auc=err_auc(e),
        phase_err=phase_error(pred, ref, state_std),
        blowup=blowup_rate(pred),
    )
    return row
