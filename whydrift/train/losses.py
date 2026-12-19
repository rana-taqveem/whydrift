"""K-step unrolled loss (spec section 3.3). Owner: Saad's lane (T3).

    L = (1/K) sum_k mean_d ((x_hat_{t+k} - x_{t+k}) / sigma_x)^2
    x_hat_{t+k} = Phi(x_hat_{t+k-1}),  x_hat_t = x_t + eps,  eps ~ N(0, (sigma_noise * sigma_x)^2)

Standardised units so q and p weigh equally; mean over dimensions so the scale
is comparable across systems. Noise on the starting state only. Gradients flow
through the whole unroll. Rollout error is never used as a loss.
"""

import jax
import jax.numpy as jnp

import whydrift  # noqa: F401  (float64)
from whydrift.integrators import make_stepper


def kstep_loss(params, model, x0, targets, dt, method, sigma_noise, state_std, key):
    """x0 [B, d], targets [B, K, d] (physical units) -> scalar."""
    state_std = jnp.asarray(state_std)
    if sigma_noise:
        x0 = x0 + sigma_noise * state_std * jax.random.normal(key, x0.shape, dtype=x0.dtype)
    stepper = make_stepper(model, params, dt, method)

    def body(x, target):
        x_next = stepper(x)
        err = jnp.mean(((x_next - target) / state_std) ** 2)
        return x_next, err

    _, errs = jax.lax.scan(body, x0, jnp.swapaxes(targets, 0, 1))
    return jnp.mean(errs)


def one_step_mse(stepper, x, x_next_true, state_std):
    """Standardised one-step MSE: mean over states and dimensions."""
    return jnp.mean(((stepper(x) - x_next_true) / jnp.asarray(state_std)) ** 2)
