"""Energy-projected rollouts (exploratory).

After every model step the state is pulled back onto its starting energy E0 with
a few Newton steps along grad E:  x <- x - (E(x) - E0) grad E / |grad E|^2.
This removes energy drift by construction (the idea of projected neural ODEs).
The question is what it does to the trajectory: if VPT and final state error
barely improve, energy error and timing error are separate failures.
"""

import jax
import jax.numpy as jnp

import whydrift  # noqa: F401  (float64)

N_NEWTON = 3


def project(system, x, e0, n_newton=N_NEWTON):
    gradE = jax.vmap(jax.grad(lambda z: system.energy(z)))
    for _ in range(n_newton):
        g = gradE(x)
        r = system.energy(x) - e0
        x = x - (r / jnp.maximum(jnp.sum(g * g, axis=-1), 1e-300))[..., None] * g
    return x


def projected_rollout(system, stepper, x0, n_steps: int):
    """Like eval.rollout.rollout, with a projection after every step. [n_ic, T+1, d]."""
    x0 = jnp.asarray(x0)
    e0 = system.energy(x0)

    def body(carry, _):
        x, dead = carry
        x_next = project(system, stepper(x), e0)
        dead = dead | ~jnp.all(jnp.isfinite(x_next), axis=-1)
        x_next = jnp.where(dead[..., None], jnp.nan, x_next)
        return (x_next, dead), x_next

    dead0 = ~jnp.all(jnp.isfinite(x0), axis=-1)
    _, xs = jax.lax.scan(body, (x0, dead0), None, length=n_steps)
    traj = jnp.concatenate([x0[None], xs], axis=0)
    return jnp.swapaxes(traj, 0, 1)
