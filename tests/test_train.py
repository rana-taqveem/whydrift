"""T2 windows/statistics, T3 loss and trainer, and the energy bias used for b_val."""

import csv

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fakes import TrueFieldModel

from whydrift.eval.bias import energy_bias, energy_bias_jax
from whydrift.integrators import make_stepper, oracle_stepper
from whydrift.physics.generate import generate, load_split, system_for
from whydrift.train.config import ConfigError
from whydrift.train.data import load_stats, make_windows, sample_windows, save_stats, train_stats
from whydrift.train.losses import kstep_loss
from whydrift.train.loop import checkpoint_steps, load_checkpoint, seed_params, train


@pytest.fixture(scope="module")
def s1_data(tmp_path_factory):
    out = tmp_path_factory.mktemp("s1_small")
    generate("s1", out, small=True)
    return out


def cfg(**updates):
    base = dict(system="s1", model="M3", width=8, target_params=None, activation="tanh",
                integrator="rk4", rollout_integrator="rk4", dt=0.1, K=1, noise_sigma=0.0,
                optimizer=dict(name="adam", lr=1e-2, batch_size=32), updates=40, ckpt_every=20,
                seeds=[0, 1], precision="float64")
    return base | updates


def read_log(run_dir):
    with (run_dir / "train_log.csv").open() as f:
        return list(csv.DictReader(f))


# ---- T2: windows and statistics ----

@pytest.mark.parametrize("K", [1, 3, 5])
def test_make_windows_count_and_alignment(K):
    states = np.arange(2 * 7 * 3, dtype=float).reshape(2, 7, 3)  # N=2, T=6, d=3
    x0, targets = make_windows(states, K)
    assert x0.shape == (2 * (6 - K + 1), 3) and targets.shape == (2 * (6 - K + 1), K, 3)
    for m in range(len(x0)):
        i, t = divmod(m, 6 - K + 1)
        np.testing.assert_array_equal(x0[m], states[i, t])
        for k in range(1, K + 1):
            np.testing.assert_array_equal(targets[m, k - 1], states[i, t + k])


def test_make_windows_rejects_long_K():
    with pytest.raises(ValueError):
        make_windows(np.zeros((2, 4, 2)), 4)


def test_sample_windows_are_real_windows():
    states = np.random.default_rng(0).normal(size=(3, 9, 2))
    x0, targets = sample_windows(jnp.asarray(states), 4, jax.random.PRNGKey(0), 50)
    all_x0, all_tg = make_windows(states, 4)
    for b in range(50):
        m = int(np.argmin(np.abs(all_x0 - np.asarray(x0[b])).sum(axis=1)))
        np.testing.assert_array_equal(all_x0[m], x0[b])
        np.testing.assert_array_equal(all_tg[m], targets[b])


def test_train_stats_values_and_roundtrip(s1_data, tmp_path):
    system = system_for("s1")
    states = load_split("s1", "train", s1_data, dt=0.1)["states"]
    stats = train_stats(system, states, 0.1)
    flat = states.reshape(-1, 2)
    np.testing.assert_allclose(stats["state_std"], flat.std(axis=0))
    np.testing.assert_allclose(stats["delta_std"], (states[:, 1:] - states[:, :-1]).reshape(-1, 2).std(axis=0))
    np.testing.assert_allclose(stats["accel_std"], flat[:, :1].std(axis=0))  # S1: a = -q
    assert len(stats["q_mean"]) == 1 and stats["energy_median"] > 0
    save_stats(tmp_path / "stats.json", stats)
    assert load_stats(tmp_path / "stats.json") == stats


# ---- T3: loss ----

@pytest.mark.parametrize("K", [1, 5])
def test_kstep_loss_near_zero_for_true_field(s1_data, K):
    system = system_for("s1")
    model = TrueFieldModel(system)
    states = load_split("s1", "train", s1_data, dt=0.05)["states"]
    x0, targets = make_windows(states, K)
    loss = kstep_loss({}, model, jnp.asarray(x0[:200]), jnp.asarray(targets[:200]), 0.05, "rk4",
                      0.0, jnp.ones(2), jax.random.PRNGKey(0))
    assert float(loss) < 1e-14  # RK4 local error at dt = 0.05 is ~1e-9 per step


def test_noise_raises_the_loss(s1_data):
    model = TrueFieldModel(system_for("s1"))
    states = load_split("s1", "train", s1_data, dt=0.1)["states"]
    x0, targets = (jnp.asarray(a[:200]) for a in make_windows(states, 1))
    args = ({}, model, x0, targets, 0.1, "rk4")
    clean = kstep_loss(*args, 0.0, jnp.ones(2), jax.random.PRNGKey(0))
    noisy = kstep_loss(*args, 0.1, jnp.ones(2), jax.random.PRNGKey(0))
    assert float(noisy) > 100 * float(clean) + 1e-4


# ---- energy bias ----

def rk4_s1_rel_change(h):
    """Exact relative energy change per RK4 step on S1: |R(ih)|^2 - 1."""
    z = 1j * h
    return abs(1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24) ** 2 - 1


def test_bias_of_true_flow_is_tiny_and_euler_is_analytic(s1_data):
    system = system_for("s1")
    x = jnp.asarray(load_split("s1", "test", s1_data, dt=0.05)["states"].reshape(-1, 2))
    tiny = energy_bias(system, oracle_stepper(system, 0.05, "rk4"), x)
    # RK4 on S1 multiplies energy by |R(ih)|^2 exactly, R(z) = 1 + z + z^2/2 + z^3/6 + z^4/24,
    # i.e. it loses about h^6/72 = 2.2e-10 per step at h = 0.05.
    np.testing.assert_allclose(tiny["b_rel"], rk4_s1_rel_change(0.05), rtol=1e-5)
    assert tiny["s_rel"] < 1e-14
    h = 0.1
    euler = energy_bias(system, oracle_stepper(system, h, "euler"), x, bins=[0.0, 2.0])
    # Euler on S1: |x'|^2 = (1 + h^2)|x|^2, so delta = h^2 E exactly and b_rel = h^2.
    np.testing.assert_allclose(euler["b_rel"], h**2, rtol=1e-10)
    assert euler["s_rel"] < 1e-10
    np.testing.assert_allclose(euler["b_rel_bin0"], h**2, rtol=1e-10)
    b, b_rel = energy_bias_jax(system, oracle_stepper(system, h, "euler"), x)
    np.testing.assert_allclose(float(b_rel), h**2, rtol=1e-10)
    np.testing.assert_allclose(float(b), euler["b"], rtol=1e-12)


def test_bias_uses_true_energy_not_learned(s1_data):
    # A model whose step is exact but which would report a wrong learned energy: b must be ~0.
    system = system_for("s1")
    model = TrueFieldModel(system)
    model.energy = lambda params, x: 0 * x[..., 0] + 123.0  # never consulted
    x = jnp.asarray(load_split("s1", "val", s1_data, dt=0.05)["states"].reshape(-1, 2))
    out = energy_bias(system, make_stepper(model, {}, 0.05, "rk4"), x)
    np.testing.assert_allclose(out["b_rel"], rk4_s1_rel_change(0.05), rtol=1e-5)


# ---- T3: trainer ----

def test_trainer_refuses_incomplete_config(s1_data, tmp_path):
    with pytest.raises(ConfigError, match="still null"):
        train(cfg(updates=None), tmp_path, s1_data, verbose=False)


@pytest.mark.parametrize("model,integ,K,noise", [("M3", "rk4", 1, 0.0), ("M1", "rk4", 5, 0.0),
                                                 ("M2", "rk4", 1, 0.01), ("M2s", "leapfrog", 2, 0.0),
                                                 ("M3s", "leapfrog", 1, 0.01), ("B1", "none", 5, 0.0)])
def test_trainer_writes_run_and_checkpoints(s1_data, tmp_path, model, integ, K, noise):
    run = train(cfg(model=model, integrator=integ, rollout_integrator=integ, K=K, noise_sigma=noise),
                tmp_path, s1_data, verbose=False)
    for name in ("config.yaml", "stats.json", "versions.json", "train_log.csv"):
        assert (run / name).exists()
    assert checkpoint_steps(run) == [20, 40]
    rows = read_log(run)
    assert len(rows) == 4 and {int(r["seed"]) for r in rows} == {0, 1}
    assert all(np.isfinite(float(r[k])) for r in rows for k in ("train_loss", "val_loss", "b_val"))
    m, params = load_checkpoint(run, 40)
    p1 = seed_params(params, 1)
    x = jnp.asarray([[0.3, -0.2], [1.0, 0.4]])
    out = make_stepper(m, p1, 0.1, integ)(x)
    assert out.shape == (2, 2) and np.isfinite(out).all()


def test_loss_falls(s1_data, tmp_path):
    run = train(cfg(model="M3", updates=300, ckpt_every=100), tmp_path, s1_data, verbose=False)
    rows = read_log(run)
    first = np.median([float(r["train_loss"]) for r in rows if r["step"] == "100"])
    last = np.median([float(r["train_loss"]) for r in rows if r["step"] == "300"])
    assert last < 0.5 * first


def test_reproducible_bit_for_bit(s1_data, tmp_path):
    a = train(cfg(model="M2"), tmp_path / "a", s1_data, verbose=False)
    b = train(cfg(model="M2"), tmp_path / "b", s1_data, verbose=False)
    assert (a / "ckpt_000040.eqx").read_bytes() == (b / "ckpt_000040.eqx").read_bytes()


def test_vmapped_seeds_equal_single_seed_runs(s1_data, tmp_path):
    both = train(cfg(model="M1", seeds=[0, 1]), tmp_path / "both", s1_data, verbose=False)
    alone = train(cfg(model="M1", seeds=[1]), tmp_path / "alone", s1_data, verbose=False)
    _, p_both = load_checkpoint(both, 40)
    _, p_alone = load_checkpoint(alone, 40)
    leaves_both = jax.tree_util.tree_leaves(eqx.filter(seed_params(p_both, 1), eqx.is_array))
    leaves_alone = jax.tree_util.tree_leaves(eqx.filter(seed_params(p_alone, 0), eqx.is_array))
    for u, v in zip(leaves_both, leaves_alone):
        np.testing.assert_allclose(u, v, atol=1e-10, rtol=1e-10)


def test_refuses_to_overwrite(s1_data, tmp_path):
    train(cfg(), tmp_path, s1_data, verbose=False)
    with pytest.raises(FileExistsError):
        train(cfg(), tmp_path, s1_data, verbose=False)
    train(cfg(), tmp_path, s1_data, overwrite=True, verbose=False)


# ---- mid-run resume ----

def _losses(run_dir):
    return [(r["step"], r["seed"], r["train_loss"], r["val_loss"], r["b_val"]) for r in read_log(run_dir)]


@pytest.mark.parametrize("model,K,noise", [("M2", 1, 0.0), ("M3", 3, 0.05)])
def test_resume_is_bit_identical(s1_data, tmp_path, model, K, noise):
    c = cfg(model=model, K=K, noise_sigma=noise, updates=60, ckpt_every=20)
    full = train(c, tmp_path / "full", s1_data, verbose=False)
    part = train(c, tmp_path / "part", s1_data, verbose=False, max_chunks=1)  # "crash" after step 20
    assert (part / "resume.eqx").exists() and checkpoint_steps(part) == [20]
    with pytest.raises(FileExistsError):
        train(c, tmp_path / "part", s1_data, verbose=False)
    train(c, tmp_path / "part", s1_data, verbose=False, resume=True, max_chunks=1)  # second crash at 40
    done = train(c, tmp_path / "part", s1_data, verbose=False, resume=True)
    assert not (done / "resume.eqx").exists() and not (full / "resume.eqx").exists()
    assert checkpoint_steps(done) == [20, 40, 60]
    for s in (20, 40, 60):
        assert (done / f"ckpt_{s:06d}.eqx").read_bytes() == (full / f"ckpt_{s:06d}.eqx").read_bytes()
    assert _losses(done) == _losses(full)


def test_resume_drops_rows_and_ckpts_past_the_saved_state(s1_data, tmp_path):
    c = cfg(updates=60, ckpt_every=20)
    full = train(c, tmp_path / "full", s1_data, verbose=False)
    part = train(c, tmp_path / "part", s1_data, verbose=False, max_chunks=1)
    # simulate a crash after the log row and checkpoint for step 40 but before resume.eqx was updated
    (part / "ckpt_000040.eqx").write_bytes(b"garbage")
    with (part / "train_log.csv").open("a") as f:
        f.write("40,0,1.0,1.0,1.0,1.0,9.9\n40,1,1.0,1.0")  # one full stale row, one torn row
    done = train(c, tmp_path / "part", s1_data, verbose=False, resume=True)
    assert _losses(done) == _losses(full)
    assert (done / "ckpt_000040.eqx").read_bytes() == (full / "ckpt_000040.eqx").read_bytes()


def test_resume_refuses_changed_config(s1_data, tmp_path):
    part = train(cfg(updates=60, ckpt_every=20), tmp_path, s1_data, verbose=False, max_chunks=1)
    import yaml
    changed = yaml.safe_load((part / "config.yaml").read_text())
    changed["optimizer"]["lr"] = 0.5
    (part / "config.yaml").write_text(yaml.safe_dump(changed))
    with pytest.raises(ValueError, match="differs"):
        train(cfg(updates=60, ckpt_every=20), tmp_path, s1_data, verbose=False, resume=True)
