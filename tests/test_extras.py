"""Report extras: diagnostics are right on cases with a known answer, and every figure and table renders."""

import numpy as np
import pytest

from test_figures import VERDICTS, _ok, table  # noqa: F401  (fixture re-used)
from whydrift.analysis import extras as X
from whydrift.analysis.hypotheses import final_rows, main_rows
from whydrift.physics.generate import generate, system_for
from whydrift.train.loop import train


# ---------------------------------------------------------------- pure functions

def test_phase_of_exact_s1_flow_grows_like_time():
    t = np.linspace(0, 50, 2001)
    x = np.stack([np.cos(t + 0.3), -np.sin(t + 0.3)], -1)       # exact S1 solution
    ph = X.unwrapped_phase(x)
    assert np.allclose(ph - ph[0], t, atol=1e-9)
    assert np.allclose(X.unwrapped_phase(x) - X.unwrapped_phase(x), 0)


def test_signed_energy_change_and_runaway_count():
    s1 = system_for("s1")
    t = np.linspace(0, 10, 101)
    good = np.stack([np.cos(t), -np.sin(t)], -1)                # E constant
    grow = good * np.sqrt(np.linspace(1, 3, 101))[:, None]      # E grows to 3 E0
    trajs = np.stack([good, grow])[None]                        # [S=1, N=2, T+1, 2]
    sg = X.signed_rel_energy(s1, trajs)
    assert np.allclose(sg[0, 0], 0, atol=1e-12) and np.isclose(sg[0, 1, -1], 2.0)
    stats = dict(energy_median=0.5, state_std=[1.0, 1.0])
    cs = X.curve_set(trajs, good[None].repeat(2, 0), s1, stats, 0.1)
    assert cs["runaway"].tolist() == [1]
    assert np.isclose(cs["sgn"][0, -1], 1.0)                    # mean over the two ICs


def test_sci_and_macro_names(tmp_path):
    assert X.sci(6.3e-11) == "6.3\\times10^{-11}" and X.sci(1e-5) == "1.0\\times10^{-5}" and X.sci(0) == "0"
    X.numbers_tex({"rhoBOne": "0.94"}, tmp_path / "n.tex")
    assert "\\newcommand{\\rhoBOne}{0.94}" in (tmp_path / "n.tex").read_text()
    with pytest.raises(ValueError):
        X.numbers_tex({"driftM1One": "1"}, tmp_path / "bad.tex")


# ---------------------------------------------------------------- figures and tables from a synthetic table

def test_static_extras_render(table, tmp_path):  # noqa: F811
    X.style()
    mr = main_rows(table)
    fr = final_rows(mr)
    _ok(X.fig_h5a(fr, tmp_path))
    _ok(X.fig_h2(fr, VERDICTS, tmp_path))
    _ok(X.fig_h1_h5b(fr, mr, VERDICTS, tmp_path))
    _ok(X.fig_pipeline(tmp_path))


def test_tables_write_and_t4_reads_verdicts(table, tmp_path):  # noqa: F811
    fr = final_rows(main_rows(table))
    oracle = [r for r in table if r["model"] == "B0"]
    meta = {s: {"splits": {sp: dict(n=n, time=tt, e_range=[0.1, 1.6], n_rejected=0)
                           for sp, n, tt in (("train", 500, 40.0), ("val", 100, 40.0), ("test", 100, 400.0))}}
            for s in ("s1", "s2", "s3")}
    verdicts = VERDICTS + [dict(hypothesis="H5", scope=f"{s}/(a)", verdict="PASS", estimate=0.3, ci=[0.2, 0.4],
                                metric="rho") for s in ("s1", "s2", "s3")]
    X.tables(fr, oracle, verdicts, meta, tmp_path)
    for name in ("t1_systems", "t2_models", "t3_performance", "t4_hypotheses"):
        txt = (tmp_path / f"{name}.tex").read_text()
        assert txt.startswith("\\begin{tabular}") and txt.rstrip().endswith("\\end{tabular}")
    t4 = (tmp_path / "t4_hypotheses.tex").read_text()
    assert "0.30 / 0.30 / 0.30" in t4                            # H5a observed values come from the verdicts
    assert "H5a" in t4 and "PASS" in t4


def test_cached_figures_render(tmp_path, table):  # noqa: F811
    X.style()
    fr = final_rows(main_rows(table))
    rng = np.random.default_rng(0)
    cache = {}
    for s in ("s1", "s2", "s3"):
        for m in X.BASE_MODELS:
            k = X.key(s, m, None, 0.1)
            cache[f"sgn|{k}"] = rng.normal(size=(10, 1001)) * 1e-4
            cache[f"phase|{k}"] = np.abs(rng.normal(size=(10, 1001))) * 1e-2
        for m in X.SEP_MODELS:
            cache[f"sgn|{X.key(s, m, 'leapfrog', 0.1)}"] = rng.normal(size=(10, 1001)) * 1e-5
        for integ in ("rk4", "leapfrog"):
            for dt in X.DTS:
                for m in ("M3s", "B0", "G3"):
                    cache[f"drift|{X.key(s, m, integ, dt)}"] = np.abs(rng.normal(size=(10 if m != "B0" else 1,
                                                                                    1001))) * 1e-3
                    cache[f"runaway|{X.key(s, m, integ, dt)}"] = np.zeros(10, int)
    t = np.linspace(0, 100, 1001)
    cache["ref|s1"] = np.stack([np.cos(t), -np.sin(t)], -1)
    for m in X.BASE_MODELS:
        cache[f"traj|{X.key('s1', m, None, 0.1)}"] = 1.01 * cache["ref|s1"]
    _ok(X.fig_anatomy(cache, tmp_path))
    _ok(X.fig_cumulative_bias(fr, cache, tmp_path))
    _ok(X.fig_h4_time(cache, fr, [], VERDICTS, tmp_path))
    assert X.fig_jacobian({}, tmp_path, fr) == []


# ---------------------------------------------------------------- force-Jacobian asymmetry on tiny S3 runs

@pytest.fixture(scope="module")
def tiny_s3(tmp_path_factory):
    data = tmp_path_factory.mktemp("s3_data")
    generate("s3", data, small=True)
    runs = tmp_path_factory.mktemp("s3_runs")
    out = {}
    for m in ("M2s", "M3s"):
        cfg = dict(system="s3", model=m, width=8, target_params=None, activation="tanh", integrator="leapfrog",
                   rollout_integrator="leapfrog", dt=0.1, K=1, noise_sigma=0.0,
                   optimizer=dict(name="adam", lr=1e-2, batch_size=32), updates=4, ckpt_every=2, seeds=[0, 1],
                   precision="float64")
        out[m] = train(cfg, runs, data, verbose=False)
    return data, out


def test_jacobian_symmetric_for_potential_not_for_free_force(tiny_s3):
    data, runs = tiny_s3
    rel3, C3, J3 = X.jacobian_asymmetry(runs["M3s"], data, n_states=50)
    rel2, C2, _ = X.jacobian_asymmetry(runs["M2s"], data, n_states=50)
    assert rel3.shape == (2,) and C3.shape == (8, 8) and J3.shape == (8, 8)
    assert rel3.max() < 1e-12                   # a gradient field has a symmetric Jacobian
    assert rel2.min() > 1e-6                    # a free MLP force does not
