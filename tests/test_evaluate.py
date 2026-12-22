"""T6: evaluate() turns a trained run into one metrics row per (seed, checkpoint)."""

import csv

import numpy as np
import pytest

from whydrift.contracts import METRIC_COLUMNS
from whydrift.eval.evaluate import columns, energy_bins, evaluate
from whydrift.physics.generate import generate
from whydrift.train.loop import train

N_STEPS = 200  # keep tests fast; real runs use 1,000


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("eval_data")
    generate("s1", out, small=True)
    return out


def cfg(**updates):
    base = dict(system="s1", model="M3", width=8, target_params=None, activation="tanh",
                integrator="rk4", rollout_integrator="rk4", dt=0.1, K=1, noise_sigma=0.0,
                optimizer=dict(name="adam", lr=1e-2, batch_size=32), updates=40, ckpt_every=20,
                seeds=[0, 1], precision="float64")
    return base | updates


@pytest.fixture(scope="module")
def runs(data, tmp_path_factory):
    out = tmp_path_factory.mktemp("eval_runs")
    return {
        "M3": train(cfg(), out, data, verbose=False),
        "B1": train(cfg(model="B1", integrator="none", rollout_integrator="none"), out, data, verbose=False),
        "M3s": train(cfg(model="M3s"), out, data, verbose=False),
    }


@pytest.mark.parametrize("name", ["M3", "B1", "M3s"])
def test_one_row_per_seed_and_checkpoint(runs, data, name):
    rows = evaluate(runs[name], data_dir=data, n_steps=N_STEPS)
    assert len(rows) == 2 * 2
    assert {(r["seed"], r["ckpt_step"]) for r in rows} == {(0, 20), (0, 40), (1, 20), (1, 40)}
    assert list(rows[0])[: len(METRIC_COLUMNS)] == list(METRIC_COLUMNS)
    assert list(rows[0]) == columns()
    for r in rows:
        assert r["model"] == name and r["split"] == "test"
        assert 0 <= r["vpt"] <= N_STEPS * 0.1 + 1e-9 and r["horizon"] == pytest.approx(N_STEPS * 0.1)
        assert np.isfinite(r["mse_1step"]) and r["mse_1step"] >= 0
        assert np.isfinite(r["b"]) and np.isfinite(r["b_abs"])
    f = runs[name] / "metrics_test.csv"
    with f.open() as fh:
        assert len(list(csv.DictReader(fh))) == 4


def test_val_columns_come_from_train_log(runs, data):
    rows = evaluate(runs["M3"], data_dir=data, n_steps=N_STEPS, write=False)
    with (runs["M3"] / "train_log.csv").open() as fh:
        log = {(int(r["step"]), int(r["seed"])): r for r in csv.DictReader(fh)}
    for r in rows:
        lg = log[(r["ckpt_step"], r["seed"])]
        assert r["b_val"] == float(lg["b_val"]) and r["val_loss"] == float(lg["val_loss"])


def test_rerun_is_identical(runs, data):
    a = evaluate(runs["M3"], data_dir=data, n_steps=N_STEPS, write=False)
    b = evaluate(runs["M3"], data_dir=data, n_steps=N_STEPS, write=False)
    assert repr(a) == repr(b)  # repr: NaN columns (steps past N_STEPS) compare equal, floats exactly


def test_mismatch_cell_rk4_to_leapfrog(runs, data):
    rows = evaluate(runs["M3s"], rollout_integrator="leapfrog", data_dir=data, n_steps=N_STEPS)
    assert all(r["rollout_integrator"] == "rk4" and r["rollout_integrator_eval"] == "leapfrog" for r in rows)
    assert (runs["M3s"] / "metrics_test_leapfrog.csv").exists()
    rk = evaluate(runs["M3s"], data_dir=data, n_steps=N_STEPS, write=False)
    assert [r["drift_final"] for r in rows] != [r["drift_final"] for r in rk]


def test_leapfrog_refused_for_non_separable(runs, data):
    with pytest.raises(ValueError):
        evaluate(runs["M3"], rollout_integrator="leapfrog", data_dir=data, n_steps=N_STEPS, write=False)


def test_energy_bins_span_training_range():
    np.testing.assert_allclose(energy_bins("s1"), np.linspace(0.1, 1.6, 6))
    np.testing.assert_allclose(energy_bins("s3")[[0, -1]], [0.5, 4.0])
