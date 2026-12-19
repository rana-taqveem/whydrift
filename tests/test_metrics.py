import numpy as np
import pytest
from fakes import s1_exact

from whydrift.eval import metrics as M
from whydrift.eval.rollout import rollout
from whydrift.integrators import oracle_stepper

STD = np.array([1.0, 1.0])


def _s1_ref(s1, n_ic, n_steps, dt, seed=0):
    x0 = np.asarray(s1.sample_x0(n_ic, (0.1, 1.6), seed=seed))
    t = np.arange(n_steps + 1) * dt
    return x0, np.asarray(s1_exact(x0[:, None, :], t[None, :, None]))


def test_state_error_is_rms_over_dims():
    pred = np.zeros((1, 2, 2))
    ref = np.array([[[0.0, 0.0], [3.0, 4.0]]])
    e = M.state_error(pred, ref, np.array([1.0, 2.0]))
    np.testing.assert_allclose(e[0], [0.0, np.sqrt((9 + 4) / 2)])


def test_vpt_first_crossing_and_cap():
    e = np.array([[0.0, 0.1, 0.3, 0.1], [0.0, 0.0, 0.0, 0.0], [0.0, np.nan, 0.0, 0.0]])
    v, capped = M.vpt_per_ic(e, dt=0.5)
    np.testing.assert_allclose(v, [1.0, 1.5, 0.5])
    np.testing.assert_array_equal(capped, [False, True, False])
    assert M.vpt(e, 0.5) == 1.0


def test_oracle_rk4_small_dt_is_capped_with_tiny_drift(s1):
    dt, n = 0.05, 1000
    x0, ref = _s1_ref(s1, 8, n, dt)
    pred = np.asarray(rollout(oracle_stepper(s1, dt, "rk4"), x0, n))
    row = M.rollout_metrics(s1, pred, ref, STD, eps_E=0.01 * 0.8, dt=dt)
    assert row["vpt"] == pytest.approx(n * dt)
    assert row["vpt_capped_frac"] == 1.0
    assert row["drift_final"] < 1e-6 and row["blowup"] == 0.0
    assert row["err_t1000"] < 1e-3 and row["phase_err"] < 1e-3


def test_euler_drift_matches_closed_form(s1):
    dt, n = 0.1, 1000
    x0, ref = _s1_ref(s1, 4, n, dt)
    pred = np.asarray(rollout(oracle_stepper(s1, dt, "euler"), x0, 50))
    drift = M.energy_drift(s1, pred, eps_E=1e-3)
    expected = (1 + dt ** 2) ** np.arange(51) - 1  # Euler on S1 multiplies E by (1 + dt^2) per step
    np.testing.assert_allclose(drift, np.broadcast_to(expected, drift.shape), rtol=1e-9, atol=1e-12)


def test_constant_energy_offset_gives_known_drift(s1):
    """A fake rollout that sits on a circle of energy 1.21 * E0 has drift exactly 0.21."""
    x0, ref = _s1_ref(s1, 5, 1000, 0.1)
    pred = ref.copy()
    pred[:, 1:] *= 1.1
    drift = M.energy_drift(s1, pred, eps_E=1e-3)
    np.testing.assert_allclose(drift[:, 1:], 0.21, rtol=1e-12)
    assert M.drift_trend(drift, 0.1) == pytest.approx(0.0, abs=1e-12)


def test_growing_drift_has_positive_trend_and_leapfrog_bounded(s1):
    dt, n = 0.2, 1000
    x0, _ = _s1_ref(s1, 4, n, dt)
    eu = M.energy_drift(s1, np.asarray(rollout(oracle_stepper(s1, dt, "euler"), x0, n)), 1e-3)
    lf = M.energy_drift(s1, np.asarray(rollout(oracle_stepper(s1, dt, "leapfrog"), x0, n)), 1e-3)
    # Euler: log10 drift grows ~ log10(1+dt^2)/dt per time unit once drift >> 1
    assert M.drift_trend(eu, dt) == pytest.approx(np.log10(1 + dt ** 2) / dt, rel=1e-3)
    assert abs(M.drift_trend(lf, dt)) < 1e-3
    assert np.max(lf) < 0.02


def test_nan_trajectory_is_a_blowup():
    pred = np.zeros((4, 1001, 2))
    pred[0, 300:] = np.nan
    ref = np.zeros_like(pred)
    assert M.blowup_rate(pred) == 0.25
    e = M.state_error(pred, ref, STD)
    v, _ = M.vpt_per_ic(e, 0.1)
    assert v[0] == pytest.approx(30.0)
    trend = M.drift_trend_per_ic(np.where(np.isnan(pred[..., 0]), np.inf, 1e-3), 0.1)
    assert np.isinf(trend[0]) and trend[1] == 0.0


def test_blowup_drift_is_inf_and_dominates_median(s1):
    pred = np.tile(np.array([1.0, 0.0]), (3, 11, 1))
    pred[:2, 5:] = np.nan
    d = M.energy_drift(s1, pred, 1e-3)
    assert np.isinf(d[0, 5]) and d[2, 5] == 0.0
    assert np.isinf(np.median(d[:, 10]))


def test_phase_error_s1_quarter_turn_and_nan_for_s3():
    ref = np.array([[[1.0, 0.0], [1.0, 0.0]]])
    pred = np.array([[[1.0, 0.0], [0.0, 1.0]]])
    assert M.phase_error(pred, ref, STD) == pytest.approx(np.pi / 2)
    assert np.isnan(M.phase_error(np.zeros((1, 2, 16)), np.zeros((1, 2, 16)), np.ones(16)))


def test_err_auc_caps_blowups():
    e = np.full((2, 11), 1.0)
    e[1, 3:] = np.inf
    assert M.err_auc(e) == pytest.approx((1.0 + (2 + 8 * M.ERR_AUC_CAP) / 10) / 2)
