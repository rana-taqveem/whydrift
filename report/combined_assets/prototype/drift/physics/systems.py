"""Module 1 - exact physics for S1, S2, S3.

State layout: x = (q, p) concatenated, x.shape = [..., d], q = x[..., :d//2], p = x[..., d//2:].
Unit masses, so dq/dt = p. All functions are numpy, vectorised over leading axes.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


class System:
    name: str
    dim: int
    separable = True  # every true system here is H = T(p) + V(q)

    # --- to implement -------------------------------------------------------
    def accel(self, q):  # dp/dt = -dV/dq
        raise NotImplementedError

    def potential(self, q):
        raise NotImplementedError

    # --- shared -------------------------------------------------------------
    def split(self, x):
        n = self.dim // 2
        return x[..., :n], x[..., n:]

    def true_rhs(self, x):
        q, p = self.split(x)
        return np.concatenate([p, self.accel(q)], axis=-1)

    def energy(self, x):
        q, p = self.split(x)
        return 0.5 * np.sum(p**2, axis=-1) + self.potential(q)

    def sample_x0(self, n, e_range, seed):
        raise NotImplementedError


class MassSpring(System):
    """S1: qdot = p, pdot = -q, E = p^2/2 + q^2/2."""
    name, dim = "S1", 2

    def accel(self, q):
        return -q

    def potential(self, q):
        return 0.5 * np.sum(q**2, axis=-1)

    def sample_x0(self, n, e_range, seed):
        rng = np.random.default_rng(seed)
        E = rng.uniform(*e_range, size=n)
        th = rng.uniform(0, 2 * np.pi, size=n)  # uniform phase on the energy circle
        r = np.sqrt(2 * E)
        return np.stack([r * np.cos(th), r * np.sin(th)], axis=-1)


class Pendulum(System):
    """S2: qdot = p, pdot = -sin q, E = p^2/2 + (1 - cos q). Separatrix at E = 2."""
    name, dim = "S2", 2

    def accel(self, q):
        return -np.sin(q)

    def potential(self, q):
        return np.sum(1.0 - np.cos(q), axis=-1)

    def sample_x0(self, n, e_range, seed):
        assert e_range[1] < 2.0, "keep below the separatrix"
        rng = np.random.default_rng(seed)
        E = rng.uniform(*e_range, size=n)
        qmax = np.arccos(1.0 - E)
        q = rng.uniform(-1, 1, size=n) * qmax
        p = np.sqrt(np.maximum(2 * (E - (1 - np.cos(q))), 0.0)) * rng.choice([-1.0, 1.0], size=n)
        return np.stack([q, p], axis=-1)


class FPUTBeta(System):
    """S3: beta-FPUT chain, 8 unit masses, fixed ends q0 = q9 = 0, 9 springs.

    Spring potential V(r) = r^2/2 + beta r^4/4, r_i = q_{i+1} - q_i  (proposal v2, beta = 1).
    """
    name = "S3"

    def __init__(self, n_mass: int = 8, beta: float = 1.0):
        self.n, self.beta, self.dim = n_mass, beta, 2 * n_mass

    def _stretch(self, q):
        z = np.zeros(q.shape[:-1] + (1,))
        qq = np.concatenate([z, q, z], axis=-1)  # [..., n+2]
        return np.diff(qq, axis=-1)  # [..., n+1]

    def spring_force(self, r):  # V'(r)
        return r + self.beta * r**3

    def potential(self, q):
        r = self._stretch(q)
        return np.sum(0.5 * r**2 + 0.25 * self.beta * r**4, axis=-1)

    def accel(self, q):
        f = self.spring_force(self._stretch(q))  # [..., n+1]
        return f[..., 1:] - f[..., :-1]  # force on mass i = V'(r_i) - V'(r_{i-1})

    def sample_x0(self, n, e_range, seed):
        """Random direction in (q, p), rescaled so total energy hits a uniform target E."""
        rng = np.random.default_rng(seed)
        E = rng.uniform(*e_range, size=n)
        out = np.empty((n, self.dim))
        for i in range(n):
            v = rng.standard_normal(self.dim)
            c = brentq(lambda s: self.energy(s * v) - E[i], 0.0, 10.0 * np.sqrt(E[i]) + 10.0)
            out[i] = c * v
        return out


SYSTEMS = {"S1": MassSpring, "S2": Pendulum, "S3": FPUTBeta}


def get_system(name: str) -> System:
    return SYSTEMS[name]()
