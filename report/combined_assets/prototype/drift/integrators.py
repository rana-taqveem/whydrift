"""Module 3 - reference integrators (numpy). The trainer re-implements the same three formulas
in the chosen autodiff framework; tests/test_integrators.py pins their order so both agree.

step(field, x, dt, method): field(x) -> dx/dt, x [..., d].
Leapfrog (velocity Verlet) needs a separable field: dp/dt may depend on q only.
"""
from __future__ import annotations

import numpy as np


def euler(field, x, dt):
    return x + dt * field(x)


def rk4(field, x, dt):
    k1 = field(x)
    k2 = field(x + 0.5 * dt * k1)
    k3 = field(x + 0.5 * dt * k2)
    k4 = field(x + dt * k3)
    return x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def leapfrog(field, x, dt):
    n = x.shape[-1] // 2
    q, p = x[..., :n], x[..., n:]

    def acc(q_):
        return field(np.concatenate([q_, np.zeros_like(q_)], axis=-1))[..., n:]

    p_half = p + 0.5 * dt * acc(q)
    q_new = q + dt * p_half
    p_new = p_half + 0.5 * dt * acc(q_new)
    return np.concatenate([q_new, p_new], axis=-1)


METHODS = {"euler": euler, "rk4": rk4, "leapfrog": leapfrog}


def step(field, x, dt, method="rk4"):
    return METHODS[method](field, x, dt)


def make_stepper(field, dt, method="rk4"):
    """Turn a vector field into the map Phi(x) the evaluator rolls out."""
    return lambda x: step(field, x, dt, method)
