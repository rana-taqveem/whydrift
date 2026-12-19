"""Separable models: M3s (learned potential) and M2s (learned position-only acceleration)."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from whydrift.models.base import EnergyModel, ScalarEnergy, VectorModel, VectorMLP, map_vectors


@dataclass(frozen=True)
class SeparableHNN(EnergyModel):
    """Statistics cover positions only; kinetic energy uses physical momentum."""

    input_mean: tuple[float, ...] | None = None
    input_scale: tuple[float, ...] | None = None
    name = "M3s"
    separable = True

    def init(self, key, system, cfg):
        return ScalarEnergy(key, system.n, cfg, self.input_mean, self.input_scale)

    def potential(self, params, q):
        return map_vectors(params, q, params.in_size)

    def energy(self, params, x):
        x = jnp.asarray(x)
        n = params.in_size
        if x.ndim == 0 or x.shape[-1] != 2 * n:
            raise ValueError(f"expected final dimension {2 * n}, got shape {x.shape}")
        return 0.5 * jnp.sum(x[..., n:] ** 2, axis=-1) + self.potential(params, x[..., :n])

    def acceleration(self, params, q):
        return map_vectors(lambda position: -jax.grad(params)(position), q, params.in_size)

    def vector_field(self, params, x):
        def single(state):
            n = params.in_size
            return jnp.concatenate((state[n:], self.acceleration(params, state[:n])))

        return map_vectors(single, x, 2 * params.in_size)


@dataclass(frozen=True)
class SeparableAccelerationODE(VectorModel):
    """M2s: dq/dt = p, dp/dt = sigma_a * g(norm(q)). Acceleration from position only.

    Separable, so leapfrog is allowed. On S1/S2 (one position) any g(q) is the
    slope of some potential, so M2s and M3s are the same function class there;
    on the S3 chain g(q) can be non-conservative. That contrast is H2b.
    Statistics cover positions only; accel_scale is the per-position std of the
    true acceleration on training states.
    """

    input_mean: tuple[float, ...] | None = None
    input_scale: tuple[float, ...] | None = None
    accel_scale: tuple[float, ...] | None = None
    name = "M2s"
    separable = True

    def init(self, key, system, cfg):
        return VectorMLP(key, system.n, system.n, cfg,
                         self.input_mean, self.input_scale, self.accel_scale)

    def acceleration(self, params, q):
        return map_vectors(params, q, params.in_size)

    def vector_field(self, params, x):
        def single(state):
            n = params.in_size
            return jnp.concatenate((state[n:], params(state[:n])))

        return map_vectors(single, x, 2 * params.in_size)
