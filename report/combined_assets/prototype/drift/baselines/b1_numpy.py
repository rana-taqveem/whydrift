"""B1 residual next-state MLP, x_{t+1} = x_t + h_theta(x_t), in plain numpy.

Two tanh hidden layers, Adam, fixed step budget, no early stopping, 10 checkpoints.
All seeds train together: every parameter has a leading seed axis [S, ...].
Supports K = 1 and training noise sigma (added to the start state, in units of each
dimension's training std). Multi-step K > 1 and the continuous-time models (M1-M3, G3)
need autodiff and live in the team's framework trainer; this is the reference baseline.
"""
from __future__ import annotations

import numpy as np

from ..physics.data import load_split, norm_stats, transitions


def init_params(S, d, H, seed):
    rng = np.random.default_rng(seed)
    def lin(i, o, scale=1.0):
        return rng.standard_normal((S, i, o)) * scale / np.sqrt(i), np.zeros((S, 1, o))
    W1, b1 = lin(d, H)
    W2, b2 = lin(H, H)
    W3, b3 = lin(H, d, 0.1)
    return dict(W1=W1, b1=b1, W2=W2, b2=b2, W3=W3, b3=b3)


def n_params(p):
    return int(sum(v[0].size for v in p.values()))


def forward(p, z):
    h1 = np.tanh(z @ p["W1"] + p["b1"])
    h2 = np.tanh(h1 @ p["W2"] + p["b2"])
    return h2 @ p["W3"] + p["b3"], (h1, h2)


def loss_and_grads(p, z, y):
    out, (h1, h2) = forward(p, z)
    S, B, d = y.shape
    r = out - y
    loss = np.mean(r**2, axis=(1, 2))  # per seed
    g = 2 * r / (B * d)
    G = dict(W3=np.swapaxes(h2, 1, 2) @ g, b3=g.sum(1, keepdims=True))
    ga2 = (g @ np.swapaxes(p["W3"], 1, 2)) * (1 - h2**2)
    G.update(W2=np.swapaxes(h1, 1, 2) @ ga2, b2=ga2.sum(1, keepdims=True))
    ga1 = (ga2 @ np.swapaxes(p["W2"], 1, 2)) * (1 - h1**2)
    G.update(W1=np.swapaxes(z, 1, 2) @ ga1, b1=ga1.sum(1, keepdims=True))
    return loss, G


class B1:
    def __init__(self, system, dt=0.1, width=64, seeds=10, steps=20_000, batch=256, lr=1e-3,
                 lr_final=1e-5, sigma=0.0, n_ckpt=10, init_seed=0, data_dir=None):
        self.cfg = dict(model="B1", system=system, dt=dt, width=width, seeds=seeds, steps=steps,
                        batch=batch, lr=lr, lr_final=lr_final, sigma=sigma, K=1, n_ckpt=n_ckpt,
                        init_seed=init_seed, optimiser="adam", integrator="none")
        self.system, self.dt, self.data_dir = system, dt, data_dir
        self.st = norm_stats(system, dt, data_dir)

    def _z(self, x):
        return (x - self.st["x_mean"]) / self.st["x_std"]

    def train(self, log_every=2000):
        c, st = self.cfg, self.st
        tr = transitions(load_split(self.system, "train", self.dt, self.data_dir)["states"], 1)
        va = transitions(load_split(self.system, "val", self.dt, self.data_dir)["states"], 1)
        S, d = c["seeds"], tr.shape[-1]
        p = init_params(S, d, c["width"], c["init_seed"])
        self.cfg["n_params"] = n_params(p)
        m = {k: np.zeros_like(v) for k, v in p.items()}
        v = {k: np.zeros_like(v_) for k, v_ in p.items()}
        rngs = [np.random.default_rng(1000 + s) for s in range(S)]
        ck_at = set(np.linspace(c["steps"] / c["n_ckpt"], c["steps"], c["n_ckpt"]).astype(int))
        self.ckpts, self.history = [], []
        b1_, b2_, eps = 0.9, 0.999, 1e-8
        for it in range(1, c["steps"] + 1):
            idx = np.stack([r.integers(0, len(tr), c["batch"]) for r in rngs])  # [S, B]
            x, y = tr[idx, 0], tr[idx, 1]
            if c["sigma"] > 0:
                x = x + np.stack([r.standard_normal(x.shape[1:]) for r in rngs]) * c["sigma"] * st["x_std"]
            z = self._z(x)
            tgt = ((y - x) - st["dx_mean"]) / st["dx_std"]
            loss, G = loss_and_grads(p, z, tgt)
            lr = c["lr_final"] + 0.5 * (c["lr"] - c["lr_final"]) * (1 + np.cos(np.pi * it / c["steps"]))
            for k in p:
                m[k] = b1_ * m[k] + (1 - b1_) * G[k]
                v[k] = b2_ * v[k] + (1 - b2_) * G[k] ** 2
                p[k] = p[k] - lr * (m[k] / (1 - b1_**it)) / (np.sqrt(v[k] / (1 - b2_**it)) + eps)
            if it in ck_at:
                val = self.val_loss(p, va)
                self.ckpts.append(dict(step=it, params={k: v_.copy() for k, v_ in p.items()},
                                       val_loss=val))
            if it % log_every == 0:
                self.history.append((it, float(loss.mean())))
                print(f"    step {it:6d}  train {loss.mean():.2e}  (seed spread {loss.min():.1e}-{loss.max():.1e})")
        self.params = p
        return self

    def val_loss(self, p, va):
        """One-step validation loss per seed in standardised state units (the usual selection rule)."""
        x, y = va[:, 0], va[:, 1]
        out = np.stack([self.stepper(p, s)(x) for s in range(p["W1"].shape[0])])
        return np.mean(((out - y) / self.st["x_std"]) ** 2, axis=(1, 2))

    def stepper(self, p, s):
        P = {k: v[s] for k, v in p.items()}
        st = self.st

        def phi(x):
            z = (x - st["x_mean"]) / st["x_std"]
            h1 = np.tanh(z @ P["W1"] + P["b1"])
            h2 = np.tanh(h1 @ P["W2"] + P["b2"])
            return x + st["dx_mean"] + st["dx_std"] * (h2 @ P["W3"] + P["b3"])
        return phi
