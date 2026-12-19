"""B1, M1, M2 and M2s: contract shapes, structure, guards, budgets and trainability."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from whydrift.contracts import Model
from whydrift.eval.rollout import rollout
from whydrift.integrators import make_stepper, oracle_stepper
from whydrift.models import (AccelerationODE, NeuralODE, ResidualMLP, SeparableAccelerationODE,
                             build_model)
from whydrift.models.base import mlp_parameter_count, vector_mlp_parameter_count, width_for_params

FIELD_MODELS = [NeuralODE, AccelerationODE, SeparableAccelerationODE]
ALL_MODELS = [ResidualMLP] + FIELD_MODELS


def config(**updates):
    return dict(width=8, target_params=None, activation="tanh", precision="float64") | updates


def make(model_type, dt=0.1):
    return model_type(trained_dt=dt) if model_type is ResidualMLP else model_type()


def sizes(model_type, system):
    """(in_size, out_size) of each model's network."""
    return {ResidualMLP: (system.dim, system.dim), NeuralODE: (system.dim, system.dim),
            AccelerationODE: (system.dim, system.n),
            SeparableAccelerationODE: (system.n, system.n)}[model_type]


# ---- parameter counting ----

@pytest.mark.parametrize("in_size", [1, 2, 8, 16])
@pytest.mark.parametrize("target", [50, 4482, 6288])
def test_scalar_width_unchanged_by_generalisation(in_size, target):
    # out_size=1 must give exactly the scalar-MLP answer M3/M3s already rely on.
    width = width_for_params(in_size, target)
    assert vector_mlp_parameter_count(in_size, width, 1) == mlp_parameter_count(in_size, width)
    best = min(range(1, 400), key=lambda w: abs(mlp_parameter_count(in_size, w) - target))
    assert abs(mlp_parameter_count(in_size, width) - target) == abs(mlp_parameter_count(in_size, best) - target)


@pytest.mark.parametrize("in_size,out_size", [(2, 2), (2, 1), (16, 16), (16, 8), (8, 8)])
@pytest.mark.parametrize("target", [4482, 6288])
def test_vector_width_is_closest(in_size, out_size, target):
    width = width_for_params(in_size, target, out_size)
    best = min(range(1, 400), key=lambda w: abs(vector_mlp_parameter_count(in_size, w, out_size) - target))
    assert (abs(vector_mlp_parameter_count(in_size, width, out_size) - target)
            == abs(vector_mlp_parameter_count(in_size, best, out_size) - target))


@pytest.mark.parametrize("model_type", ALL_MODELS)
def test_auto_width_meets_budget_and_count_formula(any_system, model_type):
    target = 6288 if any_system.name == "s3" else 4482
    model = make(model_type)
    params = model.init(jax.random.PRNGKey(0), any_system, config(width="auto", target_params=target))
    actual = model.n_params(params)
    assert abs(actual - target) / target < 0.1
    in_size, out_size = sizes(model_type, any_system)
    assert actual == vector_mlp_parameter_count(in_size, params.network.width_size, out_size)


# ---- contract shapes ----

@pytest.mark.parametrize("model_type", ALL_MODELS)
@pytest.mark.parametrize("batch_shape", [(), (3,), (2, 3)])
def test_contract_shapes_dtype_and_reproducibility(any_system, model_type, batch_shape):
    model = make(model_type)
    params = model.init(jax.random.PRNGKey(0), any_system, config())
    repeated = model.init(jax.random.PRNGKey(0), any_system, config())
    x = jax.random.normal(jax.random.PRNGKey(1), batch_shape + (any_system.dim,))
    assert isinstance(model, Model)
    fn = model.direct_step if model.kind == "direct" else model.vector_field
    out = eqx.filter_jit(fn)(params, x)
    assert out.shape == x.shape
    assert out.dtype == jnp.float64
    assert np.isfinite(out).all()
    np.testing.assert_array_equal(out, eqx.filter_jit(fn)(repeated, x))
    np.testing.assert_allclose(out, fn(params, x), atol=1e-14, rtol=1e-13)


def test_kinds_and_separability(s1):
    assert ResidualMLP(trained_dt=0.1).kind == "direct"
    for model_type in FIELD_MODELS:
        assert model_type().kind == "field"
    assert [m().separable for m in FIELD_MODELS] == [False, False, True]
    assert ResidualMLP().separable is False


# ---- structure built into each model ----

@pytest.mark.parametrize("model_type", [AccelerationODE, SeparableAccelerationODE])
def test_second_order_structure(any_system, model_type):
    model = model_type()
    params = model.init(jax.random.PRNGKey(0), any_system, config())
    x = jax.random.normal(jax.random.PRNGKey(1), (4, any_system.dim))
    field = model.vector_field(params, x)
    n = any_system.n
    np.testing.assert_array_equal(field[..., :n], x[..., n:])  # dq/dt = p exactly


def test_m2s_acceleration_ignores_momentum_and_matches_field(any_system):
    model = SeparableAccelerationODE()
    params = model.init(jax.random.PRNGKey(0), any_system, config())
    n = any_system.n
    x = jax.random.normal(jax.random.PRNGKey(1), (4, any_system.dim))
    x_other_p = x.at[..., n:].set(jax.random.normal(jax.random.PRNGKey(2), (4, n)))
    field = model.vector_field(params, x)
    np.testing.assert_allclose(field[..., n:], model.acceleration(params, x[..., :n]), atol=1e-14)
    np.testing.assert_allclose(field[..., n:], model.vector_field(params, x_other_p)[..., n:], atol=1e-14)


def test_m2_acceleration_depends_on_momentum(s1):
    model = AccelerationODE()
    params = model.init(jax.random.PRNGKey(0), s1, config())
    a = model.vector_field(params, jnp.array([0.3, 0.1]))[1]
    b = model.vector_field(params, jnp.array([0.3, -0.9]))[1]
    assert abs(float(a - b)) > 1e-8


def test_b1_is_a_residual_step(s1):
    model = ResidualMLP(trained_dt=0.1)
    params = model.init(jax.random.PRNGKey(0), s1, config())
    params = eqx.tree_at(lambda p: p.network, params, lambda z: jnp.zeros(2))
    x = jnp.array([[0.4, -0.7], [1.0, 0.2]])
    np.testing.assert_array_equal(model.direct_step(params, x), x)


@pytest.mark.parametrize("model_type", [ResidualMLP, NeuralODE, SeparableAccelerationODE])
def test_normalisation_and_output_scale(s1, model_type):
    # Identity network: output = out_scale * (x - mean) / scale, known by hand.
    in_size, out_size = sizes(model_type, s1)
    mean, scale, out_scale = (1.0, -2.0)[:in_size], (2.0, 4.0)[:in_size], (3.0, 5.0)[:out_size]
    field_name = {ResidualMLP: "delta_scale", NeuralODE: "field_scale",
                  SeparableAccelerationODE: "accel_scale"}[model_type]
    kwargs = dict(input_mean=mean, input_scale=scale, **{field_name: out_scale})
    if model_type is ResidualMLP:
        kwargs["trained_dt"] = 0.1
    model = model_type(**kwargs)
    params = model.init(jax.random.PRNGKey(0), s1, config())
    params = eqx.tree_at(lambda p: p.network, params, lambda z: z)
    x = jnp.array([3.0, 2.0])
    if model_type is ResidualMLP:
        np.testing.assert_allclose(model.direct_step(params, x), x + jnp.array([3.0, 5.0]), atol=1e-14)
    elif model_type is NeuralODE:
        np.testing.assert_allclose(model.vector_field(params, x), jnp.array([3.0, 5.0]), atol=1e-14)
    else:
        np.testing.assert_allclose(model.acceleration(params, x[:1]), jnp.array([3.0]), atol=1e-14)


@pytest.mark.parametrize("model_type", ALL_MODELS)
@pytest.mark.parametrize("case", ["zero_scale", "wrong_length", "nan_mean"])
def test_invalid_normalisation(s1, model_type, case):
    size = sizes(model_type, s1)[0]
    bad = {"zero_scale": dict(input_scale=(0.0,) + (1.0,) * (size - 1)),
           "wrong_length": dict(input_mean=(0.0,) * (size + 1)),
           "nan_mean": dict(input_mean=(float("nan"),) + (0.0,) * (size - 1))}[case]
    kwargs = dict(bad, trained_dt=0.1) if model_type is ResidualMLP else bad
    with pytest.raises(ValueError, match="normalisation"):
        model_type(**kwargs).init(jax.random.PRNGKey(0), s1, config())


@pytest.mark.parametrize("updates", [dict(width=0), dict(width="auto"), dict(activation="relu"),
                                     dict(precision="float16")])
def test_invalid_network_settings(s1, updates):
    with pytest.raises(ValueError):
        NeuralODE().init(jax.random.PRNGKey(0), s1, config(**updates))


# ---- integrator guards ----

@pytest.mark.parametrize("model_type", [NeuralODE, AccelerationODE])
def test_leapfrog_refused_for_non_separable(s1, model_type):
    model = model_type()
    params = model.init(jax.random.PRNGKey(0), s1, config())
    with pytest.raises(ValueError, match="leapfrog"):
        make_stepper(model, params, 0.1, "leapfrog")
    with pytest.raises(NotImplementedError):
        model.acceleration(params, jnp.ones(1))


def test_leapfrog_allowed_for_m2s(s1):
    model = SeparableAccelerationODE()
    params = model.init(jax.random.PRNGKey(0), s1, config())
    out = make_stepper(model, params, 0.1, "leapfrog")(jnp.array([[0.3, -0.2]]))
    assert out.shape == (1, 2) and np.isfinite(out).all()


@pytest.mark.parametrize("model_type", FIELD_MODELS)
def test_euler_refused_for_learned_models(s1, model_type):
    model = model_type()
    params = model.init(jax.random.PRNGKey(0), s1, config())
    with pytest.raises(ValueError, match="oracle"):
        make_stepper(model, params, 0.1, "euler")(jnp.ones(2))


def test_b1_dt_lock(s1):
    params = ResidualMLP(trained_dt=0.1).init(jax.random.PRNGKey(0), s1, config())
    with pytest.raises(ValueError, match="B1"):
        make_stepper(ResidualMLP(trained_dt=0.1), params, 0.2, "rk4")
    with pytest.raises(ValueError, match="B1"):
        make_stepper(ResidualMLP(), params, 0.1, "rk4")  # trained_dt missing
    assert make_stepper(ResidualMLP(trained_dt=0.1), params, 0.1, "rk4")(jnp.ones(2)).shape == (2,)
    with pytest.raises(NotImplementedError):
        ResidualMLP(trained_dt=0.1).vector_field(params, jnp.ones(2))


# ---- trainability ----

@pytest.mark.parametrize("model_type,method", [(ResidualMLP, "rk4"), (NeuralODE, "rk4"),
                                               (AccelerationODE, "rk4"),
                                               (SeparableAccelerationODE, "rk4"),
                                               (SeparableAccelerationODE, "leapfrog")])
def test_one_step_loss_decreases(s1, model_type, method):
    dt = 0.1
    x = jnp.asarray(s1.sample_x0(32, (0.1, 1.6), 7))
    target = oracle_stepper(s1, dt, "rk4")(x)
    model = make(model_type, dt)
    params = model.init(jax.random.PRNGKey(0), s1, config(width=16))
    opt = optax.adam(1e-2)
    state = opt.init(eqx.filter(params, eqx.is_array))

    def loss(p):
        return jnp.mean((make_stepper(model, p, dt, method)(x) - target) ** 2)

    @eqx.filter_jit
    def update(p, s):
        value, grads = eqx.filter_value_and_grad(loss)(p)
        updates, s = opt.update(grads, s, eqx.filter(p, eqx.is_array))
        return eqx.apply_updates(p, updates), s, value

    first = float(loss(params))
    for _ in range(150):
        params, state, _ = update(params, state)
    assert float(loss(params)) < 0.5 * first


@pytest.mark.parametrize("model_type,method", [(NeuralODE, "rk4"), (AccelerationODE, "rk4"),
                                               (SeparableAccelerationODE, "leapfrog")])
def test_gradient_flows_through_multistep_rollout(s1, model_type, method):
    model = model_type()
    params = model.init(jax.random.PRNGKey(0), s1, config())
    x0 = jnp.array([[0.3, -0.2], [1.0, 0.5]])

    def loss(p):
        return jnp.mean(rollout(make_stepper(model, p, 0.1, method), x0, 5)[:, -1] ** 2)

    grads = jax.tree_util.tree_leaves(eqx.filter_grad(loss)(params))
    assert all(np.isfinite(g).all() for g in grads)
    assert sum(float(jnp.sum(jnp.abs(g))) for g in grads) > 0


# ---- registry ----

def test_build_model_wires_statistics(s1):
    stats = dict(state_mean=[0.1, -0.1], state_std=[0.7, 0.8], q_mean=[0.1], q_std=[0.7],
                 delta_std=[0.05, 0.06], xdot_std=[0.8, 0.7], accel_std=[0.7])
    b1 = build_model("B1", stats, dt=0.1)
    assert b1.trained_dt == 0.1 and b1.delta_scale == (0.05, 0.06)
    assert build_model("M1", stats).field_scale == (0.8, 0.7)
    assert build_model("M2", stats).accel_scale == (0.7,)
    m2s = build_model("M2s", stats)
    assert m2s.input_mean == (0.1,) and m2s.accel_scale == (0.7,)
    assert build_model("M3", stats).input_scale == (0.7, 0.8)
    assert build_model("M3s", stats).input_scale == (0.7,)
    for name in ("B1", "M1", "M2", "M3", "M2s", "M3s"):
        model = build_model(name, stats, dt=0.1)
        assert model.name == name
        params = model.init(jax.random.PRNGKey(0), s1, config())
        assert np.isfinite(make_stepper(model, params, 0.1, "rk4")(jnp.ones((3, 2)))).all()


def test_build_model_errors():
    with pytest.raises(ValueError, match="dt"):
        build_model("B1")
    with pytest.raises(NotImplementedError):
        build_model("G3")
    with pytest.raises(ValueError, match="unknown"):
        build_model("M9")
