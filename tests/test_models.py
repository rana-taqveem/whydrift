"""Physical-coordinate derivatives and trainability of the real HNNs."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from whydrift.contracts import Model
from whydrift.eval.rollout import rollout
from whydrift.integrators import make_stepper
from whydrift.models import HamiltonianNN, SeparableHNN
from whydrift.models.base import width_for_params


def config(**updates):
    return dict(width=8, target_params=None, activation="tanh", precision="float64") | updates


@pytest.mark.parametrize("model_type", [HamiltonianNN, SeparableHNN])
@pytest.mark.parametrize("batch_shape", [(), (3,), (2, 3)])
def test_real_model_contract_shapes_and_reproducibility(any_system, model_type, batch_shape):
    model = model_type()
    params = model.init(jax.random.PRNGKey(0), any_system, config())
    repeated = model.init(jax.random.PRNGKey(0), any_system, config())
    x = jax.random.normal(jax.random.PRNGKey(1), batch_shape + (any_system.dim,))
    assert isinstance(model, Model)
    assert model.energy(params, x).shape == batch_shape
    compiled_field = eqx.filter_jit(model.vector_field)
    field = compiled_field(params, x)
    assert field.shape == x.shape
    assert field.dtype == jnp.float64
    assert np.isfinite(field).all()
    np.testing.assert_array_equal(field, compiled_field(repeated, x))
    # JIT fusion and eager evaluation can differ by floating-point roundoff.
    np.testing.assert_allclose(field, model.vector_field(params, x), atol=1e-14, rtol=1e-13)
    if model.separable:
        np.testing.assert_array_equal(field[..., :any_system.n], x[..., any_system.n:])
        np.testing.assert_allclose(field[..., any_system.n:], model.acceleration(params, x[..., :any_system.n]),
                                   atol=1e-14, rtol=1e-13)


@pytest.mark.parametrize("model_type", [HamiltonianNN, SeparableHNN])
def test_energy_derivatives_match_finite_differences_and_conserve_learned_energy(any_system, model_type):
    model = model_type()
    params = model.init(jax.random.PRNGKey(0), any_system, config())
    x = jax.random.normal(jax.random.PRNGKey(1), (any_system.dim,))
    delta = 1e-5 * jnp.eye(any_system.dim)
    gradient_fd = jax.vmap(lambda dx: (model.energy(params, x + dx)
                                      - model.energy(params, x - dx)) / 2e-5)(delta)
    expected = jnp.concatenate((gradient_fd[any_system.n:], -gradient_fd[:any_system.n]))
    np.testing.assert_allclose(model.vector_field(params, x), expected, atol=2e-9, rtol=1e-7)
    gradient = jax.grad(lambda state: model.energy(params, state))(x)
    assert abs(float(jnp.dot(gradient, model.vector_field(params, x)))) < 1e-12


@pytest.mark.parametrize("model_type", [HamiltonianNN, SeparableHNN])
def test_physical_chain_rule_with_nonuniform_normalisation(s1, model_type):
    # Replace only the scalar network with an analytic function so derivative
    # signs and scale factors have independently known answers.
    mean, scale = ((1.0, -2.0), (2.0, 4.0)) if model_type is HamiltonianNN else ((1.0,), (2.0,))
    model = model_type(input_mean=mean, input_scale=scale)
    params = model.init(jax.random.PRNGKey(0), s1, config())
    params = eqx.tree_at(lambda p: p.network, params, lambda z: 0.5 * jnp.sum(z**2))
    x = jnp.array([3.0, 2.0])
    expected = jnp.array([0.25, -0.5]) if model_type is HamiltonianNN else jnp.array([2.0, -0.5])
    np.testing.assert_allclose(model.vector_field(params, x), expected, atol=1e-14)
    if model.separable:
        assert float(model.energy(params, x)) == pytest.approx(2.5)


@pytest.mark.parametrize("model_type,method", [(HamiltonianNN, "rk4"), (SeparableHNN, "rk4"), (SeparableHNN, "leapfrog")])
def test_gradient_through_hnn_derivatives_and_rollout(s1, model_type, method):
    model = model_type()
    params = model.init(jax.random.PRNGKey(0), s1, config())
    x0 = jnp.array([[0.3, -0.2], [1.0, 0.5]])

    def loss(p):
        trajectory = rollout(make_stepper(model, p, 0.1, method), x0, 5)
        return jnp.mean(trajectory[:, -1] ** 2)

    gradients = eqx.filter_grad(loss)(params)
    # Directional finite difference tests the mixed input/parameter derivatives
    # that the future state-based trainer will need.
    direction = jax.tree_util.tree_map(jnp.ones_like, eqx.filter(params, eqx.is_array))
    analytic = sum(jnp.vdot(g, d) for g, d in zip(jax.tree_util.tree_leaves(gradients),
                                               jax.tree_util.tree_leaves(direction)))
    def shifted(amount):
        return eqx.apply_updates(params, jax.tree_util.tree_map(lambda d: amount * d, direction))
    numeric = (loss(shifted(1e-5)) - loss(shifted(-1e-5))) / 2e-5
    assert float(analytic) == pytest.approx(float(numeric), rel=1e-5, abs=1e-8)


@pytest.mark.parametrize("model_type", [HamiltonianNN, SeparableHNN])
def test_auto_width_matches_budget_and_actual_parameter_count(any_system, model_type):
    model = model_type()
    cfg = config()
    target = 6288 if any_system.name == "s3" else 4482
    cfg.update(width="auto", target_params=target)
    params = model.init(jax.random.PRNGKey(0), any_system, cfg)
    actual = model.n_params(params)
    assert abs(actual - target) / target < 0.1
    width = params.network.width_size
    size = any_system.n if model.separable else any_system.dim
    assert actual == width**2 + (size + 3) * width + 1
    assert width_for_params(size, target) == width


def test_integrator_guards_for_real_models(s1):
    model = HamiltonianNN()
    params = model.init(jax.random.PRNGKey(0), s1, config())
    with pytest.raises(ValueError, match="leapfrog"):
        make_stepper(model, params, 0.1, "leapfrog")
    with pytest.raises(ValueError, match="oracle"):
        make_stepper(model, params, 0.1, "euler")(jnp.ones(2))
    with pytest.raises(NotImplementedError, match="integrator"):
        model.direct_step(params, jnp.ones(2))


@pytest.mark.parametrize("updates", [dict(width=0), dict(width="auto"), dict(activation="relu"), dict(precision="float16")])
def test_invalid_network_settings(s1, updates):
    cfg = config()
    cfg.update(updates)
    with pytest.raises(ValueError):
        HamiltonianNN().init(jax.random.PRNGKey(0), s1, cfg)


@pytest.mark.parametrize("mean,scale", [((0.0,), (1.0, 1.0)), ((0.0, 0.0), (0.0, 1.0)), ((float("nan"), 0.0), (1.0, 1.0))])
def test_invalid_normalisation(s1, mean, scale):
    with pytest.raises(ValueError, match="normalisation"):
        HamiltonianNN(mean, scale).init(jax.random.PRNGKey(0), s1, config())


@pytest.mark.parametrize("model_type", [HamiltonianNN, SeparableHNN])
def test_float32_network_and_field(s1, model_type):
    cfg = config()
    cfg["precision"] = "float32"
    model = model_type()
    params = model.init(jax.random.PRNGKey(0), s1, cfg)
    assert all(leaf.dtype == jnp.float32 for leaf in jax.tree_util.tree_leaves(eqx.filter(params, eqx.is_array)))
    assert model.vector_field(params, jnp.ones(2, dtype=jnp.float32)).dtype == jnp.float32


def test_separable_hnn_can_fit_one_step_states(s1):
    """Small deterministic optimiser smoke test, not a scientific training run."""
    model = SeparableHNN()
    params = model.init(jax.random.PRNGKey(0), s1, config())
    x = jnp.array([[-1.0, 0.3], [-0.5, -0.2], [0.5, 0.2], [1.0, -0.3]])
    from whydrift.integrators import oracle_stepper
    target = oracle_stepper(s1, 0.1, "leapfrog")(x)

    def loss(p):
        return jnp.mean((make_stepper(model, p, 0.1, "leapfrog")(x) - target)**2)

    optimiser = optax.adam(1e-2)
    state = optimiser.init(eqx.filter(params, eqx.is_inexact_array))

    @eqx.filter_jit
    def update(p, opt_state):
        value, grads = eqx.filter_value_and_grad(loss)(p)
        updates, opt_state = optimiser.update(grads, opt_state, p)
        return eqx.apply_updates(p, updates), opt_state, value

    initial = float(loss(params))
    for _ in range(40):
        params, state, _ = update(params, state)
    assert float(loss(params)) < 0.2 * initial
