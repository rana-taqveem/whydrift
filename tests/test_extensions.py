"""Checks of the exploratory measures against known numerical analysis (mass-spring, exact oracle)."""

import jax.numpy as jnp
import numpy as np
import pytest

import whydrift  # noqa: F401
from whydrift.extensions.one_step import decompose, volume_change
from whydrift.extensions.projection import projected_rollout
from whydrift.integrators import oracle_stepper
from whydrift.physics.systems import make_system

H = 0.1


def _pairs(system, n=500):
    """Evenly spaced phases (the time average along an orbit) at a few energies."""
    ang = np.tile(np.linspace(0, 2 * np.pi, n // 5, endpoint=False), 5)
    e = np.repeat(np.linspace(0.1, 1.6, 5), n // 5)
    r = np.sqrt(2 * e)
    xs = np.stack([r * np.cos(ang), r * np.sin(ang)], axis=-1)
    # exact mass-spring flow: rotation by -H in the (q, p) plane
    c, s = np.cos(H), np.sin(H)
    ys = np.stack([c * xs[:, 0] + s * xs[:, 1], -s * xs[:, 0] + c * xs[:, 1]], axis=-1)
    return xs, ys


@pytest.fixture(scope="module")
def s1():
    return make_system("s1")


def test_leapfrog_keeps_volume(s1):
    xs, _ = _pairs(s1)
    assert abs(volume_change(oracle_stepper(s1, H, "leapfrog"), xs)["logdet_bias"]) < 1e-12


def test_rk4_volume_and_energy_bias(s1):
    # RK4 on the harmonic oscillator: E_{k+1}/E_k = 1 - h^6/72 + h^8/576, and det J is the same factor
    xs, ys = _pairs(s1)
    st = oracle_stepper(s1, H, "rk4")
    expect = np.log(1 - H**6 / 72 + H**8 / 576)
    assert volume_change(st, xs)["logdet_bias"] == pytest.approx(expect, rel=1e-6)
    assert decompose(s1, st, xs, ys, H)["e_lin_bias"] == pytest.approx(-H**6 / 72 + H**8 / 576, rel=1e-3)


def test_euler_volume(s1):
    xs, _ = _pairs(s1)
    assert volume_change(oracle_stepper(s1, H, "euler"), xs)["logdet_bias"] == pytest.approx(np.log(1 + H**2), rel=1e-9)


def test_leapfrog_timing_bias(s1):
    # leapfrog's frequency on the oscillator is (2/h) asin(h/2) ~ 1 + h^2/24: it runs early by that much per step
    xs, ys = _pairs(s1)
    tau = decompose(s1, oracle_stepper(s1, H, "leapfrog"), xs, ys, H)["tau_bias"]
    assert tau == pytest.approx((2 / H) * np.arcsin(H / 2) - 1, rel=0.01)


def test_exact_step_has_no_bias(s1):
    xs, ys = _pairs(s1)
    exact = lambda x: jnp.stack([jnp.cos(H) * x[:, 0] + jnp.sin(H) * x[:, 1],
                                 -jnp.sin(H) * x[:, 0] + jnp.cos(H) * x[:, 1]], axis=-1)
    d = decompose(s1, exact, xs, ys, H)
    assert abs(d["tau_bias"]) < 1e-12 and abs(d["e_lin_bias"]) < 1e-12


def test_projection_removes_drift(s1):
    xs, _ = _pairs(s1, n=20)
    traj = np.asarray(projected_rollout(s1, oracle_stepper(s1, H, "euler"), xs, 200))
    e = np.asarray(s1.energy(traj))
    assert np.max(np.abs(e - e[:, :1]) / e[:, :1]) < 1e-12


def test_separate_penalty_runs(tmp_path):
    from whydrift.extensions.analyse import baseline_dirs
    for name in ("s1_M3s", "s2_M1", "tau_lam0.03__s1_M3s", "naive_b_lam10__s2_M1"):
        (tmp_path / name).mkdir()
    (tmp_path / "s2_M1" / "penalty.json").write_text("{}")
    assert list(baseline_dirs(tmp_path)) == [tmp_path / "s1_M3s"]


def test_penalty_estimators():
    from whydrift.extensions.penalty import squared_bias
    x = jnp.array([1., 3., 4., 6.])
    assert squared_bias(x, "split") == 10
    assert squared_bias(x, "naive") == 12.25


def test_matched_timing_control():
    from whydrift.extensions.forecast import forecast_phase
    energy = np.array([0.4, 1.1])
    for system in ("s1", "s2"):
        total, direct, indirect = forecast_phase(system, energy, 1e-4,
                                                 lambda e: np.zeros_like(e), 0.1, 1000)
        np.testing.assert_allclose(total, direct)
        np.testing.assert_allclose(indirect, 0)
