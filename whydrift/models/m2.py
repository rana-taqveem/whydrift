"""M2: acceleration Neural ODE, dq/dt = p, dp/dt = sigma_a * g(norm(q, p)).

Adds second-order structure to M1 (the M1 -> M2 step of H2a, after Gruver et al.
2022). The acceleration depends on momentum, so M2 is non-separable: RK4 only.
"""

from dataclasses import dataclass

import jax.numpy as jnp

from whydrift.models.base import VectorModel, VectorMLP, map_vectors


@dataclass(frozen=True)
class AccelerationODE(VectorModel):
    """input_mean / input_scale over [q, p]; accel_scale = per-position std of the true acceleration on training states."""

    input_mean: tuple[float, ...] | None = None
    input_scale: tuple[float, ...] | None = None
    accel_scale: tuple[float, ...] | None = None
    name = "M2"
    separable = False

    def init(self, key, system, cfg):
        return VectorMLP(key, system.dim, system.n, cfg,
                         self.input_mean, self.input_scale, self.accel_scale)

    def vector_field(self, params, x):
        def single(state):
            n = params.out_size
            return jnp.concatenate((state[n:], params(state)))

        return map_vectors(single, x, params.in_size)
