# Hamiltonian models

The shared package now provides two trainable scalar-energy models. The graph
bond-energy model G3, other baselines, full trainer and evaluator remain planned.

| Python class | Model code | Network inputs | Learned output | Integrators |
| --- | --- | --- | --- | --- |
| `HamiltonianNN` | M3 | Physical positions and momenta | Total energy | RK4 |
| `SeparableHNN` | M3s | Physical positions | Potential energy | RK4, leapfrog |

Both use an Equinox MLP with two hidden layers, tanh activation and a linear
scalar output. `init(key, system, cfg)` requires `width`, `activation` and
`precision`. A width of `auto` also requires an explicit positive `target_params`;
the nearest positive integer width is selected. Actual trainable counts are
available through `model.n_params(params)` and should be recorded with results.
Tests check the proposed budgets of 4,482 for S1/S2 and 6,288 for S3 within 10%.
These budget tests do not establish adequate model capacity.

## One step and a rollout

Run this from the repository root with `.venv/bin/python`. These are untrained
networks; the example demonstrates the interfaces, not predictive accuracy.

```python
import jax
import jax.numpy as jnp

from whydrift.eval.rollout import rollout
from whydrift.integrators import make_stepper
from whydrift.models import HamiltonianNN, SeparableHNN
from whydrift.physics.systems import make_system

system = make_system("s1")
cfg = dict(width="auto", target_params=4482,
           activation="tanh", precision="float64")
model = SeparableHNN()  # Or HamiltonianNN(), paired with method="rk4".
params = model.init(jax.random.PRNGKey(0), system, cfg)
x0 = jnp.array([[1.0, 0.0]])  # One initial condition, [q, p].

rates = model.vector_field(params, x0)
stepper = make_stepper(model, params, dt=0.1, method="leapfrog")
next_state = stepper(x0)
predicted = rollout(stepper, x0, n_steps=1000)
physical_energy = system.energy(predicted)
```

The general model uses `jax.grad` to form `[dH/dp, -dH/dq]`. The separable model
constructs `H = sum(p**2)/2 + V(q)` and returns `[p, -grad V(q)]`. Neither model
accepts history or directly predicts a future state. The existing integrator
evaluates rates as needed, and the existing rollout feeds states back.

All public energy, potential, field and acceleration methods support arbitrary
leading batch dimensions. State order is positions first, then momenta. M3s
uses the current systems' known unit-mass kinetic energy.

## Normalisation and differentiation

Both constructors optionally accept `input_mean` and `input_scale` tuples. For
M3 they cover all state coordinates; for M3s they cover positions only. Omitting
them explicitly means identity normalisation. Use training-derived statistics
only, and preserve them in run/checkpoint metadata. They are fixed metadata,
not trainable parameters. When restoring Equinox array checkpoints, reconstruct
the template using the same architecture and statistics.

The scalar network computes its value at `(x - mean) / scale`, but derivatives
are taken with respect to physical inputs. Autodiff includes the inverse-scale
factors. The separable model's kinetic term always uses physical momentum.
Loss normalisation belongs in the future trainer; do not independently rescale
the returned field components.

Use `eqx.filter_value_and_grad` / `eqx.filter_grad` on model parameters and
`eqx.filter_jit` for compiled functions, since an Equinox model also contains
non-array metadata. Optimise `eqx.filter(params, eqx.is_inexact_array)` using
Optax, and apply updates with `eqx.apply_updates`. Input differentiation inside
the model remains ordinary `jax.grad`.

`model.energy` is the learned scalar used to generate dynamics. It is not the
physical energy metric: use `system.energy` for drift and energy bias. The
continuous identity `grad H dot field = 0` does not imply that the learned energy
is the true energy or that a discretised rollout preserves either energy.

## Verification and remaining work

`tests/test_models.py` checks batched shapes on all three systems, reproducible
initialisation, known analytic derivatives with nonuniform normalisation,
finite-difference field and parameter gradients, parameter budgets, precision,
integrator restrictions and a small one-step optimisation smoke test. The smoke
test demonstrates trainability; it is not a scientific result or a full trainer.

Next implement shared training-data statistics and windows, the state-based
K-step trainer, and reproducible checkpoint saving. Start with S1 and K=1 before
the multistep comparisons. G3 and the other baselines can then reuse the training
and rollout interfaces. No hypothesis criteria or experiment results have been
changed by adding these models.
