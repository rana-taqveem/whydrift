"""M3: learn a general Hamiltonian from positions and momenta; use RK4."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from whydrift.models.base import EnergyModel, ScalarEnergy, map_vectors


@dataclass(frozen=True)
class HamiltonianNN(EnergyModel):
    """Statistics, when supplied, cover the full physical state [q, p]."""

    input_mean: tuple[float, ...] | None = None
    input_scale: tuple[float, ...] | None = None
    name = "M3"
    separable = False

    def init(self, key, system, cfg):
        return ScalarEnergy(key, system.dim, cfg, self.input_mean, self.input_scale)

    def energy(self, params, x):
        """Learned scalar energy, for differentiation, not the drift metric."""
        return map_vectors(params, x, params.in_size)

    def vector_field(self, params, x):
        def single(state):
            gradient = jax.grad(params)(state)
            n = state.shape[-1] // 2
            return jnp.concatenate((gradient[n:], -gradient[:n]))

        return map_vectors(single, x, params.in_size)

    def acceleration(self, params, q):
        raise NotImplementedError("M3 is non-separable; momentum is required, and leapfrog is not allowed")
