"""T7: the B0 oracle sweep scores the true equations like a learned model."""

import numpy as np
import pytest

from whydrift.eval.evaluate import columns
from whydrift.eval.oracle import oracle_rows
from whydrift.physics.generate import generate

N_STEPS = 1000


@pytest.fixture(scope="module")
def rows(tmp_path_factory):
    out = tmp_path_factory.mktemp("oracle_data")
    generate("s1", out, small=True)
    rs = oracle_rows("s1", dts=(0.1, 0.2), data_dir=out, n_steps=N_STEPS)
    return {(r["integrator"], r["dt"]): r for r in rs}


def test_one_row_per_method_and_dt(rows):
    assert set(rows) == {(m, dt) for m in ("rk4", "leapfrog", "euler") for dt in (0.1, 0.2)}
    for r in rows.values():
        assert list(r) == columns() and r["model"] == "B0"


@pytest.mark.parametrize("dt", [0.1, 0.2])
def test_s1_euler_bias_and_drift_are_closed_form(rows, dt):
    r = rows[("euler", dt)]
    assert r["b"] == pytest.approx(dt ** 2, rel=1e-9)  # E_next = (1 + dt^2) E exactly
    assert r["drift_final"] == pytest.approx((1 + dt ** 2) ** N_STEPS - 1, rel=1e-6)
    assert r["drift_trend"] > 0


@pytest.mark.parametrize("dt", [0.1, 0.2])
def test_s1_leapfrog_is_bounded_and_rk4_tiny(rows, dt):
    lf, rk = rows[("leapfrog", dt)], rows[("rk4", dt)]
    assert lf["drift_max"] < dt ** 2 and lf["blowup"] == 0
    assert abs(lf["drift_trend"]) < 0.01
    assert rk["drift_final"] < 1e-3 and rk["b"] < 0  # RK4 slowly loses energy on the oscillator
    assert np.isclose(rk["vpt_rel"], 1.0)
