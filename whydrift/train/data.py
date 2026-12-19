"""Training windows and training-set statistics. Owner: Saad's lane (T2).

Statistics come from the TRAIN split only. They are saved as runs/{id}/stats.json
and reused by the model (normalisation) and by evaluation.
"""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import whydrift  # noqa: F401  (float64)

_STD_FLOOR = 1e-12


def make_windows(states, K: int):
    """Every start t in 0..T-K of every trajectory.

    states [N, T+1, d] -> x0 [M, d], targets [M, K, d], M = N * (T - K + 1);
    targets[:, k-1] is the true state k steps after x0.
    """
    states = np.asarray(states)
    N, T1, d = states.shape
    if not 1 <= K <= T1 - 1:
        raise ValueError(f"K={K} needs trajectories longer than {K} steps, got {T1 - 1}")
    win = np.lib.stride_tricks.sliding_window_view(states, K + 1, axis=1)  # [N, T-K+1, d, K+1]
    win = np.moveaxis(win, -1, 2).reshape(-1, K + 1, d)
    return win[:, 0].copy(), win[:, 1:].copy()


def sample_windows(states, K: int, key, batch: int):
    """Random windows without materialising all of them (traceable).

    states [N, T+1, d] (a JAX array) -> x0 [batch, d], targets [batch, K, d].
    Sampled uniformly over (trajectory, start) with replacement.
    """
    N, T1, d = states.shape
    k_i, k_t = jax.random.split(key)
    i = jax.random.randint(k_i, (batch,), 0, N)
    t = jax.random.randint(k_t, (batch,), 0, T1 - K)

    def one(ii, tt):
        return jax.lax.dynamic_slice(states[ii], (tt, 0), (K + 1, d))

    win = jax.vmap(one)(i, t)
    return win[:, 0], win[:, 1:]


def _std(a, axis=0):
    return np.maximum(np.std(a, axis=axis), _STD_FLOOR)


def train_stats(system, train_states, dt: float) -> dict:
    """Per-dimension statistics of the training split at the run's dt.

    train_states: [N, T+1, d] from load_split(system, "train", dt=dt).
    """
    s = np.asarray(train_states)
    flat = s.reshape(-1, s.shape[-1])
    n = system.n
    q = flat[:, :n]
    delta = (s[:, 1:] - s[:, :-1]).reshape(-1, s.shape[-1])
    xdot = np.asarray(system.true_rhs(jnp.asarray(flat)))
    accel = np.asarray(system.true_accel(jnp.asarray(q)))
    energy = np.asarray(system.energy(jnp.asarray(flat)))
    z = np.zeros((len(q), 1))
    bond = np.diff(np.concatenate([z, q, z], axis=1), axis=1)  # fixed ends; pooled over bonds (G3)
    return dict(
        dt=float(dt),
        n_states=int(flat.shape[0]),
        state_mean=np.mean(flat, axis=0).tolist(),
        state_std=_std(flat).tolist(),
        q_mean=np.mean(q, axis=0).tolist(),
        q_std=_std(q).tolist(),
        delta_std=_std(delta).tolist(),
        xdot_std=_std(xdot).tolist(),
        accel_std=_std(accel).tolist(),
        energy_median=float(np.median(energy)),
        bond_mean=float(np.mean(bond)),
        bond_std=float(_std(bond.ravel())),
    )


def save_stats(path, stats: dict) -> None:
    Path(path).write_text(json.dumps(stats, indent=2))


def load_stats(path) -> dict:
    return json.loads(Path(path).read_text())
