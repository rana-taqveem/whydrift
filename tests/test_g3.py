"""T10: G3 edge-potential GNN on the S3 chain."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from whydrift.contracts import Model, is_separable
from whydrift.eval.evaluate import evaluate
from whydrift.eval.rollout import rollout
from whydrift.integrators import make_stepper, oracle_stepper
from whydrift.models import EdgePotentialGNN, build_model
from whydrift.models.base import mlp_parameter_count
from whydrift.models.g3 import G3_AUTO_WIDTH, bonds
from whydrift.physics.generate import generate, system_for
from whydrift.train.data import train_stats
from whydrift.train.loop import train


@pytest.fixture(scope="module")
def fput():
    return system_for("s3")


def config(**updates):
    return dict(width=8, target_params=None, activation="tanh", precision="float64") | updates


def params_for(fput, **cfg):
    return EdgePotentialGNN().init(jax.random.PRNGKey(0), fput, config(**cfg))


def test_bonds_have_fixed_ends():
    q = jnp.array([1.0, 3.0, 6.0])
    np.testing.assert_allclose(bonds(q), [1.0, 2.0, 3.0, -6.0])
    assert bonds(jnp.zeros((4, 5, 8))).shape == (4, 5, 9)


@pytest.mark.parametrize("batch_shape", [(), (3,), (2, 3)])
def test_contract_shapes_and_flags(fput, batch_shape):
    model = EdgePotentialGNN()
    params = params_for(fput)
    assert isinstance(model, Model) and is_separable(model) and model.name == "G3"
    x = jnp.ones(batch_shape + (16,)) * 0.1
    assert model.vector_field(params, x).shape == batch_shape + (16,)
    assert model.acceleration(params, x[..., :8]).shape == batch_shape + (8,)
    assert model.energy(params, x).shape == batch_shape
    assert model.vector_field(params, x).dtype == jnp.float64


def test_field_is_hamiltonian_and_forces_are_local(fput):
    model, params = EdgePotentialGNN(), params_for(fput)
    x = jnp.asarray(fput.sample_x0(1, (0.5, 4.0), 3))[0]
    f = model.vector_field(params, x)
    np.testing.assert_allclose(f[:8], x[8:])  # q_dot = p
    np.testing.assert_allclose(f[8:], model.acceleration(params, x[:8]))
    # Jacobian of the force is the (symmetric) Hessian of a chain potential: tridiagonal
    jac = np.asarray(jax.jacfwd(lambda q: model.acceleration(params, q))(x[:8]))
    np.testing.assert_allclose(jac, jac.T, atol=1e-12)
    off = np.abs(np.triu(jac, 2)) + np.abs(np.tril(jac, -2))
    assert off.max() < 1e-12 and np.abs(np.diag(jac, 1)).min() > 0


def test_one_shared_potential_means_mirror_symmetry(fput):
    """Reversing the chain and negating q maps bonds onto themselves (reversed), so H is unchanged."""
    model, params = EdgePotentialGNN(), params_for(fput)
    x = jnp.asarray(fput.sample_x0(4, (0.5, 4.0), 5))
    q, p = x[:, :8], x[:, 8:]
    mirrored = jnp.concatenate([-q[:, ::-1], p[:, ::-1]], axis=1)
    np.testing.assert_allclose(model.energy(params, mirrored), model.energy(params, x), rtol=1e-12)


def test_auto_width_and_reported_count(fput):
    params = params_for(fput, width="auto", target_params=6288)
    assert EdgePotentialGNN().n_params(params) == mlp_parameter_count(1, G3_AUTO_WIDTH) == 1153


def test_refuses_single_mass(s1):
    with pytest.raises(ValueError, match="chain"):
        EdgePotentialGNN().init(jax.random.PRNGKey(0), s1, config())


def test_build_model_uses_bond_stats(fput):
    states = np.asarray(fput.sample_x0(50, (0.5, 4.0), 1))[:, None, :].repeat(2, axis=1)
    stats = train_stats(fput, states, 0.1)
    assert stats["bond_std"] > 0
    model = build_model("G3", stats)
    assert model.bond_mean == stats["bond_mean"] and model.bond_scale == stats["bond_std"]
    params = model.init(jax.random.PRNGKey(0), fput, config())
    assert params.bond_energy.scale == (stats["bond_std"],)


def test_leapfrog_allowed_and_bounded_energy_of_learned_h(fput):
    model, params = EdgePotentialGNN(), params_for(fput)
    x0 = jnp.asarray(fput.sample_x0(4, (0.5, 4.0), 2)) * 0.3
    traj = rollout(make_stepper(model, params, 0.05, "leapfrog"), x0, 400)
    h = np.asarray(model.energy(params, traj))
    assert np.isfinite(h).all()
    assert np.abs(h - h[:, :1]).max() < 1e-2 * np.abs(h[:, :1]).max() + 1e-6


def test_one_step_loss_decreases_and_grads_flow(fput):
    dt, model = 0.1, EdgePotentialGNN()
    x = jnp.asarray(fput.sample_x0(64, (0.5, 4.0), 7))
    target = oracle_stepper(fput, dt, "leapfrog")(x)
    params = params_for(fput, width=16)
    opt = optax.adam(1e-2)
    state = opt.init(eqx.filter(params, eqx.is_array))

    def loss(p):
        return jnp.mean((rollout(make_stepper(model, p, dt, "leapfrog"), x, 3)[:, 1] - target) ** 2)

    @eqx.filter_jit
    def update(p, s):
        value, grads = eqx.filter_value_and_grad(loss)(p)
        u, s = opt.update(grads, s, eqx.filter(p, eqx.is_array))
        return eqx.apply_updates(p, u), s, value

    first = float(loss(params))
    for _ in range(150):
        params, state, _ = update(params, state)
    assert float(loss(params)) < 0.5 * first


def test_trains_and_evaluates_end_to_end(tmp_path):
    data = tmp_path / "data"
    generate("s3", data, small=True)
    cfg = dict(system="s3", model="G3", width="auto", target_params=6288, activation="tanh",
               integrator="leapfrog", rollout_integrator="leapfrog", dt=0.1, K=1, noise_sigma=0.0,
               optimizer=dict(name="adam", lr=1e-2, batch_size=32), updates=20, ckpt_every=10,
               seeds=[0, 1], precision="float64")
    run = train(cfg, tmp_path / "runs", data, verbose=False)
    rows = evaluate(run, data_dir=data, n_steps=100)
    assert len(rows) == 4 and all(r["n_params"] == 1153 and r["model"] == "G3" for r in rows)
    assert all(np.isfinite(r["vpt"]) for r in rows)
