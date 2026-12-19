"""Energy bias b: the mean one-step change in TRUE energy under a stepper. Owner: Sami.

The exact flow conserves energy, E(Phi*(x)) = E(x), so the one-step energy error
against the exact step is simply E(Phi(x)) - E(x). No reference integration is
needed (DECISIONS.md section 4).

    delta_i     = E(Phi(x_i)) - E(x_i)           absolute
    delta_rel_i = delta_i / E(x_i)               relative (the proposal's b, primary)

Over n steps a systematic per-step error adds up like n * b, a random one like
sqrt(n) * s, which is why b should predict long-run drift (H5).
Only System.energy is ever used here, never a learned energy.
"""

import jax.numpy as jnp
import numpy as np

import whydrift  # noqa: F401  (float64)


def energy_bias(system, stepper, x, bins=None) -> dict:
    """x: [N, d] states in physical units. stepper: x -> x_next.

    bins: optional increasing energy edges; adds b_rel_bin{k} / b_bin{k} for
    states whose energy falls in [edges[k], edges[k+1]) (NaN if a bin is empty).
    Non-finite steps are excluded and counted in 'n_nonfinite'.
    """
    x = jnp.asarray(x)
    e0 = system.energy(x)
    e1 = system.energy(stepper(x))
    delta = e1 - e0
    ok = jnp.isfinite(delta)
    d = np.asarray(delta)[np.asarray(ok)]
    rel = d / np.asarray(e0)[np.asarray(ok)]
    out = dict(
        b=float(np.mean(d)) if d.size else float("nan"),
        s=float(np.std(d)) if d.size else float("nan"),
        b_rel=float(np.mean(rel)) if rel.size else float("nan"),
        s_rel=float(np.std(rel)) if rel.size else float("nan"),
        n=int(d.size),
        n_nonfinite=int((~np.asarray(ok)).sum()),
    )
    if bins is not None:
        e_ok = np.asarray(e0)[np.asarray(ok)]
        for k in range(len(bins) - 1):
            m = (e_ok >= bins[k]) & (e_ok < bins[k + 1])
            out[f"b_bin{k}"] = float(np.mean(d[m])) if m.any() else float("nan")
            out[f"b_rel_bin{k}"] = float(np.mean(rel[m])) if m.any() else float("nan")
    return out


def energy_bias_jax(system, stepper, x):
    """Traceable version for use inside jit/vmap (e.g. per seed in the trainer).

    Returns (b, b_rel) as JAX scalars; non-finite steps are ignored.
    """
    e0 = system.energy(x)
    delta = system.energy(stepper(x)) - e0
    ok = jnp.isfinite(delta)
    n = jnp.maximum(jnp.sum(ok), 1)
    b = jnp.sum(jnp.where(ok, delta, 0.0)) / n
    b_rel = jnp.sum(jnp.where(ok, delta / e0, 0.0)) / n
    return b, b_rel
