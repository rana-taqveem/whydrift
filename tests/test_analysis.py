"""T8: bootstrap statistics and the frozen H1-H5 rules on synthetic metrics tables."""

import numpy as np
import pytest

from whydrift.analysis import hypotheses as H
from whydrift.analysis.stats import (bootstrap, bootstrap_ci, diff_of_spearman_ci, paired_bootstrap, spearman,
                                     spearman_with_ci)
from whydrift.eval.evaluate import columns, write_rows

SEEDS = range(10)
FAST = dict(n=2000)


# ---------------------------------------------------------------- stats

def test_bootstrap_ci_covers_mean_and_is_reproducible():
    x = np.random.default_rng(1).normal(3.0, 1.0, 10)
    est, lo, hi = bootstrap_ci(x)
    assert lo < est < hi and lo < 3.0 < hi and est == pytest.approx(x.mean())
    assert bootstrap_ci(x) == (est, lo, hi)


def test_paired_beats_independent_when_seeds_share_noise():
    rng = np.random.default_rng(2)
    shared = rng.normal(0, 5, 10)
    a, b = shared + 1.0, shared
    _, plo, phi = paired_bootstrap(a, b)
    _, ilo, ihi = bootstrap(lambda x, y: x.mean() - y.mean(), [a, b])
    assert plo == pytest.approx(1.0) and phi == pytest.approx(1.0)
    assert ilo < 0 < ihi


def test_spearman_ties_inf_and_degenerate():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [1, np.inf, 2, 3]) == pytest.approx(0.4)
    assert np.isnan(spearman([1, 1, 1], [1, 2, 3]))
    assert spearman([1, 1, 2, 2], [1, 2, 3, 4]) == pytest.approx(np.corrcoef([1.5, 1.5, 3.5, 3.5], [1, 2, 3, 4])[0, 1])


def test_clustered_correlation_and_difference():
    rng = np.random.default_rng(3)
    seeds = np.repeat(np.arange(10), 6)
    y = rng.normal(size=60)
    (rho, lo, hi), dist = spearman_with_ci(y + 0.01 * rng.normal(size=60), y, seeds, **FAST)
    assert rho > 0.99 and lo > 0.98 and len(dist) == 2000
    est, dlo, dhi = diff_of_spearman_ci(y, rng.normal(size=60), y, seeds, **FAST)
    assert dlo > 0.5


# ---------------------------------------------------------------- synthetic tables

def row(system, model, seed, *, K=1, sigma=0.0, integ=None, dt=0.1, ckpt=20000, run_tag="", **vals):
    integ = integ or ("none" if model == "B1" else "rk4")
    r = {c: 0.0 for c in columns()}
    r.update(run_id=f"{system}_{model}_K{K}_n{sigma}_{integ}_dt{dt}{run_tag}", system=system, model=model,
             K=float(K), noise_sigma=sigma, integrator=integ, rollout_integrator=integ, dt=dt,
             seed=float(seed), ckpt_step=float(ckpt), split="test", rollout_integrator_eval=integ,
             vpt=50.0, vpt_capped_frac=0.0, drift_final=1e-3, mse_1step=1e-6, b=1e-6, b_val=1e-6,
             val_loss=1e-6, drift_trend=0.0)
    r.update(vals)
    return r


def arm(system, model, fn, **cfg):
    """10 seeds of one configuration; fn(seed) -> dict of metric values."""
    return [row(system, model, s, **cfg, **fn(s)) for s in SEEDS]


def noise(scale, seed):
    return scale * np.random.default_rng(seed).normal()


# ---------------------------------------------------------------- H2a

def _h2a_rows(e1, e2, e3, spread=0.5):
    rows = []
    for m, e in (("M1", e1), ("M2", e2), ("M3", e3)):
        def vals(s, e=e, m=m):
            v = e + noise(spread, s + 100 * len(m + str(e)))
            return dict(vpt=v, drift_final=10.0 ** (-v / 10))

        rows += arm("s2", m, vals)
    return rows


@pytest.mark.parametrize("vpts,expected", [((10, 26, 30), "PASS"),   # r = 0.8
                                            ((10, 14, 30), "FAIL"),   # r = 0.2
                                            ((10, 12, 10.1), "INCONCLUSIVE")])
def test_h2a_verdicts(vpts, expected):
    res = {v["scope"]: v for v in H.h2a(_h2a_rows(*vpts))}
    assert res["s2/vpt"]["verdict"] == expected
    assert res["s2"]["verdict"] == expected
    assert res["s1"]["verdict"] == "INCONCLUSIVE"  # no runs


# ---------------------------------------------------------------- H2b

def _h2b_rows(s3_gap, s12_gap=0.0):
    rows = []
    for system, gap in (("s1", s12_gap), ("s2", s12_gap), ("s3", s3_gap)):
        for m, shift in (("M2s", gap), ("M3s", 0.0)):
            rows += arm(system, m, lambda s, shift=shift: dict(drift_final=10 ** (-4 + shift + noise(0.3, s))),
                        integ="leapfrog")
    rows += arm("s3", "G3", lambda s: dict(drift_final=1e-5), integ="leapfrog")
    return rows


def test_h2b_pass_and_fail():
    res = {v["scope"]: v for v in H.h2b(_h2b_rows(s3_gap=2.0))}
    assert res["s1"]["verdict"] == res["s2"]["verdict"] == res["s3"]["verdict"] == res["overall"]["verdict"] == "PASS"
    assert "G3" in res["s3"]["notes"]
    res = {v["scope"]: v for v in H.h2b(_h2b_rows(s3_gap=0.0))}
    assert res["s3"]["verdict"] == "FAIL" and res["overall"]["verdict"] == "FAIL"
    res = {v["scope"]: v for v in H.h2b(_h2b_rows(s3_gap=2.0, s12_gap=3.0))}
    assert res["s1"]["verdict"] == "FAIL"


# ---------------------------------------------------------------- H3

def _h3_rows(gains, recover, capped=False):
    """gains[m] = VPT gain K1 -> K5; noise at K1 recovers `recover` of it."""
    rows = []
    for m in ("B1", "M1", "M2", "M3"):
        g = gains[m]
        for K, sigma, v in ((1, 0.0, 20.0), (5, 0.0, 20.0 + g), (1, 0.01, 20.0 + recover * g)):
            rows += arm("s1", m, lambda s, v=v: dict(
                vpt=100.0 if capped else v + noise(0.2, s + int(10 * v)),
                vpt_capped_frac=1.0 if capped else 0.0,
                drift_final=10 ** (-v / 10 + noise(0.02, s))), K=K, sigma=sigma)
    return rows


def test_h3_pass_fail_and_inconclusive():
    gains = dict(B1=8.0, M1=10.0, M2=5.0, M3=1.0)
    res = {v["scope"]: v for v in H.h3(_h3_rows(gains, recover=0.7))}
    assert res["s1"]["verdict"] == "PASS" and res["s1"]["metric"] == "vpt"
    res = {v["scope"]: v for v in H.h3(_h3_rows(gains, recover=0.2))}
    assert res["s1"]["verdict"] == "FAIL"
    res = {v["scope"]: v for v in H.h3(_h3_rows(dict(B1=1.0, M1=10.0, M2=5.0, M3=1.0), recover=0.7))}
    assert res["s1"]["verdict"] == "FAIL"  # (a) fails for B1
    res = {v["scope"]: v for v in H.h3(_h3_rows(dict(B1=0, M1=0, M2=0, M3=0), recover=0.7))}
    assert res["s1"]["verdict"] == "FAIL"


def test_h3_capped_rule_switches_to_drift():
    gains = dict(B1=8.0, M1=10.0, M2=5.0, M3=1.0)
    res = {v["scope"]: v for v in H.h3(_h3_rows(gains, recover=0.7, capped=True))}
    assert res["s1"]["metric"] == "-log10_drift_final" and "fired" in res["s1"]["notes"]
    assert res["s1"]["verdict"] == "PASS"


# ---------------------------------------------------------------- H4

def _h4_rows(lf_trend, rk_trend):
    rows = []
    for dt in (0.05, 0.1, 0.2, 0.4):
        rows += arm("s1", "M3s", lambda s: dict(drift_trend=lf_trend + noise(1e-4, s)), integ="leapfrog", dt=dt)
        rows += arm("s1", "M3s", lambda s, dt=dt: dict(drift_trend=(rk_trend if dt >= 0.2 else 0.0)
                                                         + noise(1e-4, s)), integ="rk4", dt=dt)
    return rows


def test_h4_bounded_and_drifting():
    res = {v["scope"]: v for v in H.h4(_h4_rows(lf_trend=0.0, rk_trend=0.01))}
    assert res["s1"]["verdict"] == "PASS"
    res = {v["scope"]: v for v in H.h4(_h4_rows(lf_trend=0.01, rk_trend=0.01))}
    assert res["s1"]["verdict"] == "FAIL" and res["s1/M3s leapfrog dt=0.4"]["verdict"] == "FAIL"
    res = {v["scope"]: v for v in H.h4(_h4_rows(lf_trend=0.0, rk_trend=0.0))}
    assert res["s1"]["verdict"] == "FAIL" and res["s1/M3s rk4 dt=0.2"]["verdict"] == "FAIL"
    assert res["s3"]["verdict"] == "INCONCLUSIVE"


def test_dt_star_from_oracle():
    rows = _h4_rows(0.0, 0.01)
    for r in rows:
        r["drift_final"] = 1e-3
    for dt, d in ((0.05, 1e-7), (0.1, 1e-5), (0.2, 2e-4), (0.4, 1e-2)):
        b0 = row("s1", "B0", 0, integ="rk4", dt=dt, drift_final=d)
        b0["model"] = "B0"
        rows.append(b0)
    res = {v["scope"]: v for v in H.h4(rows)}
    assert res["s1"]["dt_star"] == {"rk4": 0.2, "leapfrog": None}


# ---------------------------------------------------------------- H5

def _h5_rows(b_predicts=True, pick_better=True):
    """6 configs x 10 seeds x 3 checkpoints. drift ~ |b| (or ~ mse)."""
    rows = []
    for c in range(6):
        for s in SEEDS:
            rng = np.random.default_rng(1000 * c + s)
            for k, ckpt in enumerate((1000, 2000, 3000)):
                signal = 10 ** rng.uniform(-7, -3)
                other = 10 ** rng.uniform(-7, -3)
                b, mse = (signal, other) if b_predicts else (other, signal)
                # val selection: lowest |b_val| at ckpt 3000, lowest val_loss at ckpt 1000
                b_val = 1e-9 if ckpt == 3000 else 1e-6
                val_loss = 1e-9 if ckpt == 1000 else 1e-6
                good = (ckpt == 3000) == pick_better
                rows.append(row("s1", "M1", s, run_tag=f"_c{c}", ckpt=ckpt, b=b, mse_1step=mse,
                                drift_final=signal * 100, b_val=b_val, val_loss=val_loss,
                                vpt=60.0 if good else 40.0 + rng.normal()))
    return rows


def test_h5_mechanism_and_selection():
    res = {v["scope"]: v for v in H.h5(_h5_rows(True, True))}
    assert res["s1/(a)"]["verdict"] == "PASS" and res["s1/(b)"]["verdict"] == "PASS"
    assert set(res["s1/(a)"]["within_ckpt_index"]) == {1000, 2000, 3000}
    res = {v["scope"]: v for v in H.h5(_h5_rows(False, False))}
    assert res["s1/(a)"]["verdict"] == "FAIL" and res["s1/(b)"]["verdict"] == "FAIL"
    assert res["s2/(a)"]["verdict"] == "INCONCLUSIVE"


# ---------------------------------------------------------------- H1

def _h1_rows(corr):
    rows = []
    for system in ("s1", "s2", "s3"):
        for c in range(3):
            for s in SEEDS:
                rng = np.random.default_rng(hash((system, c, s)) % 2 ** 32)
                mse = 10 ** rng.uniform(-8, -4)
                v = (-10 * np.log10(mse)) if corr else rng.uniform(10, 90)
                rows.append(row(system, "M1", s, K=[1, 5, 20][c], mse_1step=mse, vpt=v))
        rows += arm(system, "M2s", lambda s: dict(), integ="leapfrog")  # one config: not evaluable
    return rows


def test_h1_verdicts():
    res = {v["scope"]: v for v in H.h1(_h1_rows(corr=False))}
    assert res["class M1"]["verdict"] == "PASS" and res["overall"]["verdict"] == "PASS"
    assert res["s1/M2s"]["verdict"] == "INCONCLUSIVE"
    res = {v["scope"]: v for v in H.h1(_h1_rows(corr=True))}
    assert res["s1/M1"]["verdict"] == "FAIL" and res["overall"]["verdict"] == "FAIL"


def test_h1_capped_uses_drift():
    rows = _h1_rows(corr=False)
    for r in rows:
        r["vpt_capped_frac"] = 1.0
    res = {v["scope"]: v for v in H.h1(rows)}
    assert res["s1/M1"]["verdict"] == "INCONCLUSIVE"  # constant drift: rho undefined
    for r in rows:
        r["drift_final"] = r["mse_1step"] * 10
    res = {v["scope"]: v for v in H.h1(rows)}
    assert res["s1/M1"]["metric"] == "drift_final" and res["s1/M1"]["verdict"] == "FAIL"


# ---------------------------------------------------------------- io

def test_load_rows_roundtrip_and_filters(tmp_path):
    rows = _h2a_rows(10, 26, 30)
    (tmp_path / "r").mkdir()
    write_rows(tmp_path / "r" / "metrics_test.csv", rows)
    mm = dict(rows[0], split="test", rollout_integrator_eval="leapfrog", run_id="mismatch")
    write_rows(tmp_path / "r" / "metrics_test_leapfrog.csv", [mm])
    loaded = H.load_rows(tmp_path)
    assert len(loaded) == len(rows) + 1
    assert len(H.main_rows(loaded)) == len(rows)
    assert H.h2a(loaded)[0]["verdict"] == H.h2a(rows)[0]["verdict"]
    assert len(H.final_rows([dict(rows[0], ckpt_step=1.0), rows[0]])) == 1
