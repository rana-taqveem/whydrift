"""Report figures: every figure renders from a synthetic metrics table, and the rollout curves are right."""

import zlib

import numpy as np
import pytest

from test_analysis import row  # synthetic metrics rows (same columns as evaluate.py)
from whydrift.analysis import figures as F
from whydrift.analysis.hypotheses import final_rows, main_rows
from whydrift.physics.generate import generate
from whydrift.train.loop import train

SEEDS = range(10)


def _arm(system, model, *, split="test", **cfg):
    rng = np.random.default_rng(zlib.crc32(repr((system, model, split, sorted(cfg.items()))).encode()))
    out = []
    for s in SEEDS:
        b = 10 ** rng.uniform(-7, -3)
        r = row(system, model, s, vpt=float(rng.uniform(5, 100)), drift_final=1000 * b * 10 ** rng.normal(0, 0.2),
                b=b, mse_1step=10 ** rng.uniform(-9, -5), vpt_capped_frac=0.0, **cfg)
        r["split"] = split
        out.append(r)
    return out


@pytest.fixture(scope="module")
def table():
    rows = []
    for system in ("s1", "s2", "s3"):
        for m in ("B1", "M1", "M2", "M3"):
            for K, sig in ((1, 0.0), (5, 0.0), (1, 0.01)):
                rows += _arm(system, m, K=K, sigma=sig)
            if m in ("M1", "M3"):
                rows += _arm(system, m, K=20)
            if system == "s2":
                rows += _arm(system, m, split="test_ood")
        for m in ("M2s", "M3s") + (("G3",) if system == "s3" else ()):
            rows += _arm(system, m, integ="leapfrog")
            if system == "s2":
                rows += _arm(system, m, integ="leapfrog", split="test_ood")
        for dt in F.DTS:
            for integ in ("rk4", "leapfrog"):
                if not (dt == 0.1 and integ == "leapfrog"):
                    rows += _arm(system, "M3s", integ=integ, dt=dt)
                blown = system == "s3" and integ == "leapfrog" and dt == 0.4  # as in the real sweep
                rows.append(row(system, "B0", 0, integ=integ, dt=dt, drift_final=np.inf if blown else 1e-5 * dt))
    return rows


VERDICTS = [
    dict(hypothesis="H2a", scope="s2/vpt", estimate=0.4, ci=[-0.8, 0.9]),
    dict(hypothesis="H2a", scope="s1/vpt", estimate=float("nan"), ci=[float("nan")] * 2),
    dict(hypothesis="H2b", scope="s3", estimate=0.75, ci=[0.68, 0.82]),
    dict(hypothesis="H4", scope="s1", dt_star={"rk4": 0.2, "leapfrog": 0.05}),
]


def _ok(paths):
    assert len(paths) == 2 and {p.suffix for p in paths} == {".pdf", ".png"}
    assert all(p.stat().st_size > 1000 for p in paths)


def test_static_figures_render(table, tmp_path):
    F.style()
    fr = final_rows(main_rows(table))
    oracle = [r for r in table if r["model"] == "B0"]
    _ok(F.fig_h2a(fr, VERDICTS, tmp_path))
    _ok(F.fig_h2b(fr, VERDICTS, tmp_path))
    _ok(F.fig_h3(fr, tmp_path))
    _ok(F.fig_h4(fr, oracle, VERDICTS, tmp_path))
    _ok(F.fig_h5(fr, tmp_path))
    _ok(F.fig_ood(table, tmp_path))


def test_missing_arms_are_skipped_not_fatal(tmp_path):
    F.style()
    rows = _arm("s1", "M1") + _arm("s1", "M3")  # no M2, no S2/S3, no separable models
    fr = final_rows(main_rows(rows))
    _ok(F.fig_h2a(fr, [], tmp_path))
    _ok(F.fig_h2b(fr, [], tmp_path))
    assert F.fig_phase({}, tmp_path) == []


def test_curve_figures_render_from_cached_curves(tmp_path):
    F.style()
    rng = np.random.default_rng(0)
    curves = {f"drift_{s}_{m}": np.abs(rng.normal(size=(10, 1001))) * 1e-3 for s in ("s1", "s2", "s3")
              for m in F.CURVE_MODELS}
    curves.update({f"drift_{s}_B0": np.linspace(0, 1e-6, 1001) for s in ("s1", "s2", "s3")})
    t = np.linspace(0, 20, 1001)
    curves["phase_s2_ref"] = np.stack([np.sin(t), np.cos(t)], -1)
    curves.update({f"phase_s2_{m}": 1.01 * curves["phase_s2_ref"] for m in F.PHASE_MODELS})
    _ok(F.fig_drift_vs_time(curves, tmp_path))
    _ok(F.fig_phase(curves, tmp_path))


# ---------------------------------------------------------------- rollout curves on a tiny trained run

@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    data = tmp_path_factory.mktemp("fig_data")
    generate("s1", data, small=True)
    cfg = dict(system="s1", model="M3", width=8, target_params=None, activation="tanh", integrator="rk4",
               rollout_integrator="rk4", dt=0.1, K=1, noise_sigma=0.0,
               optimizer=dict(name="adam", lr=1e-2, batch_size=32), updates=20, ckpt_every=10, seeds=[0, 1],
               precision="float64")
    return data, train(cfg, tmp_path_factory.mktemp("fig_runs"), data, verbose=False)


def test_drift_curves_shape_and_start(tiny):
    data, run = tiny
    med, tr = F.drift_curves(run, data, n_steps=50, keep_ic=0)
    assert med.shape == (2, 51) and np.all(med[:, 0] == 0) and np.all(np.isfinite(med))
    assert tr.shape == (51, 2)


def test_oracle_curve_conserves_energy(tiny):
    data, _ = tiny
    d, ref = F.oracle_curve("s1", data, dt=0.05, method="rk4", n_steps=200, keep_ic=0)
    assert d.shape == (201,) and d.max() < 1e-6
    assert ref.shape == (201, 2)
