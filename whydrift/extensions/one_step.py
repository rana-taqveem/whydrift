"""One-step predictors of long-run behaviour (exploratory).

A one-step error e = x_hat_{t+1} - x_{t+1} can be split by direction:

- along grad E: changes the energy. Its mean over states is (to first order)
  the energy bias b that H5 already uses.
- along the true flow f(x_{t+1}): moves the state forward or back along its own
  orbit, i.e. the model runs early or late. tau = <e, f> / <f, f> is that time
  shift (time units); tau / dt is the shift per step as a fraction of the step.

A systematic tau adds up like n * mean(tau), just as a systematic b does, but it
changes the timing (phase) of the motion, not the energy. So mean(tau) is a
candidate one-step predictor of trajectory loss (VPT, final state error), which
b does not predict well.

The third quantity is the phase-space volume change of one step,
log|det J| with J = d x_{t+1} / d x_t. A Hamiltonian flow keeps volume (det J = 1);
a step that systematically grows or shrinks volume spirals orbits out or in.
"""

import jax
import jax.numpy as jnp
import numpy as np

import whydrift  # noqa: F401  (float64)

N_JAC_STATES = 1000  # Jacobians are d x d per state; a subsample is enough


def _true_flow(system, x):
    return system.true_rhs(x)


def decompose(system, stepper, xs, ys, dt, bins=None) -> dict:
    """xs, ys: [N, d] true one-step pairs (physical units). stepper: x -> x_next.
    bins: optional energy edges; adds tau_bin{k}, the mean tau of states with E(x) in bin k."""
    xs, ys = jnp.asarray(xs), jnp.asarray(ys)
    pred = stepper(xs)
    err = pred - ys
    f = _true_flow(system, ys)
    tau = jnp.sum(err * f, axis=-1) / jnp.sum(f * f, axis=-1)          # time shift per step
    gE = jax.vmap(jax.grad(lambda x: system.energy(x)))(ys)
    e_rel = jnp.sum(err * gE, axis=-1) / system.energy(ys)               # first-order rel. energy error
    tau_rel = np.asarray(tau) / dt
    e_rel = np.asarray(e_rel)
    ok = np.isfinite(tau_rel) & np.isfinite(e_rel)
    tau_rel, e_rel = tau_rel[ok], e_rel[ok]
    extra = {}
    if bins is not None:
        e_x = np.asarray(system.energy(xs))[ok]
        for k in range(len(bins) - 1):
            m = (e_x >= bins[k]) & (e_x < bins[k + 1])
            extra[f"tau_bin{k}"] = float(np.mean(tau_rel[m])) if m.any() else float("nan")
    return dict(**extra,
        tau_bias=float(np.mean(tau_rel)),       # mean time shift per step / dt (signed)
        tau_spread=float(np.std(tau_rel)),
        tau_abs_mean=float(np.mean(np.abs(tau_rel))),
        e_lin_bias=float(np.mean(e_rel)),       # first-order energy bias (should track b)
        n_ok=int(ok.sum()),
    )


def volume_change(stepper, xs, n=N_JAC_STATES, seed=0) -> dict:
    """Mean and spread of log|det J| of one step over a subsample of states."""
    xs = np.asarray(xs)
    pick = np.random.default_rng(seed).choice(len(xs), min(n, len(xs)), replace=False)
    x = jnp.asarray(xs[pick])
    jac = jax.vmap(jax.jacfwd(lambda z: stepper(z[None])[0]))(x)        # [n, d, d]
    sign, logdet = jnp.linalg.slogdet(jac)
    ld = np.asarray(logdet)
    ld = ld[np.isfinite(ld)]
    return dict(logdet_bias=float(np.mean(ld)), logdet_spread=float(np.std(ld)))
