"""Tests that protect the results. Run: python -m pytest tests  (or python tests/test_core.py)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from drift.integrators import step  # noqa: E402
from drift.physics.data import load_split  # noqa: E402
from drift.physics.systems import get_system  # noqa: E402


def test_accel_is_minus_grad_potential():
    rng = np.random.default_rng(0)
    for name in ["S1", "S2", "S3"]:
        s = get_system(name)
        q = rng.standard_normal(s.dim // 2) * 0.7
        h = 1e-6
        num = np.array([-(s.potential(q + h * e) - s.potential(q - h * e)) / (2 * h)
                        for e in np.eye(len(q))])
        assert np.allclose(num, s.accel(q), atol=1e-6), name


def test_sampler_hits_target_energy_range():
    for name, rng_ in [("S1", (0.1, 1.6)), ("S2", (1.7, 1.95)), ("S3", (0.5, 4.0))]:
        s = get_system(name)
        E = s.energy(s.sample_x0(200, rng_, seed=1))
        assert E.min() >= rng_[0] - 1e-9 and E.max() <= rng_[1] + 1e-9, name


def test_s1_data_matches_analytic_solution():
    d = load_split("S1", "test", dt=0.1)
    x0, t = d["states"][:, 0], d["t"]
    q = x0[:, :1] * np.cos(t) + x0[:, 1:] * np.sin(t)
    assert np.max(np.abs(q - d["states"][..., 0])) < 1e-7


def test_stored_data_conserves_energy():
    for name, splits in [("S1", ["train", "test"]), ("S2", ["train", "test", "test_ood"]),
                         ("S3", ["train", "test"])]:
        for sp in splits:
            E = load_split(name, sp, dt=0.05)["energy"]
            assert np.max(np.abs(E - E[:, :1]) / np.abs(E[:, :1])) < 1e-8, (name, sp)


def test_splits_are_disjoint():
    for name in ["S1", "S2", "S3"]:
        x0 = {sp: load_split(name, sp)["states"][:, 0] for sp in ["train", "val", "test"]}
        a = np.concatenate(list(x0.values()))
        assert len(np.unique(np.round(a, 10), axis=0)) == len(a), name


def test_integrator_orders_on_s1():
    s = get_system("S1")
    x0 = np.array([[1.0, 0.0]])
    T = 2.0
    for method, order in [("euler", 1), ("rk4", 4), ("leapfrog", 2)]:
        errs = []
        for dt in [0.02, 0.01]:
            x = x0.copy()
            for _ in range(int(round(T / dt))):
                x = step(s.true_rhs, x, dt, method)
            errs.append(np.abs(x[0, 0] - np.cos(T)))
        p = np.log2(errs[0] / errs[1])
        assert abs(p - order) < 0.3, (method, p)


def test_leapfrog_energy_bounded():
    s = get_system("S2")
    x = np.array([[1.0, 0.5]])
    E0 = s.energy(x)
    errs = []
    for _ in range(20000):
        x = step(s.true_rhs, x, 0.1, "leapfrog")
        errs.append(abs(s.energy(x) - E0))
    assert max(errs) < 5e-3 and max(errs[-1000:]) < 2 * max(errs[:1000])


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
