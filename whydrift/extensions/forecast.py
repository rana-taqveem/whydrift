"""One-step phase forecast for 1-DOF systems (exploratory X2c).

After n steps the phase (angle along the orbit) of a rollout is off by two parts,
both computed from one-step quantities:

  1. direct timing error: every step runs early or late by tau (in units of dt),
     so the phase moves by  omega(E0) * n * dt * tau.
  2. energy-driven timing error: a systematic relative energy bias b moves the
     energy to E0 (1 + k b) after k steps; if the frequency depends on energy
     (pendulum, not mass-spring) the phase then drifts by
         sum_k omega'(E0) * k * b * E0 * dt  =  0.5 * omega'(E0) * b * E0 * dt * n^2.

omega(E) is the true system's frequency: 1 for the mass-spring, and
pi / (2 K(m)), m = E / 2, for the pendulum (K = complete elliptic integral).
b is taken per energy bin (b_rel_bin*), tau from the one-step decomposition.
"""

import numpy as np
from scipy.special import ellipk


def omega(system: str, E):
    E = np.asarray(E, float)
    if system == "s1":
        return np.ones_like(E)
    if system == "s2":
        return np.pi / (2 * ellipk(np.clip(E / 2, 0, 1 - 1e-12)))
    raise ValueError("phase forecast is for the 1-DOF systems s1, s2")


def domega_dE(system: str, E, h=1e-5):
    return (omega(system, E + h) - omega(system, E - h)) / (2 * h)


def forecast_phase(system, E0, tau, b_of_E, dt, n):
    """Per-IC forecast |phase error| (rad, capped at pi). E0 [n_ic]; b_of_E(E0) -> [n_ic]."""
    E0 = np.asarray(E0, float)
    direct = omega(system, E0) * n * dt * tau
    energy = 0.5 * domega_dE(system, E0) * b_of_E(E0) * E0 * dt * n**2
    return np.minimum(np.abs(direct + energy), np.pi), np.abs(direct), np.abs(energy)
