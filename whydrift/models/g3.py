"""G3: edge-potential graph network for the S3 chain (T10). Owner: Saad's lane (Sami).

    H_theta(q, p) = sum_i 1/2 p_i^2 + sum_j V_theta(r_j),   r_j = q_{j+1} - q_j,

with fixed ends q_0 = q_{n+1} = 0, so a chain of n masses has n + 1 bonds. One
scalar MLP V_theta: R -> R is shared by every bond: the graph prior is that all
springs are the same and interact only with their two neighbours. The force is
-grad_q of the summed bond energy (autodiff), so the model is conservative and
separable: leapfrog is allowed.

The bond input is standardised with the pooled bond-length mean/std of the
training split (stats keys bond_mean, bond_std). G3 is smaller than the MLP
budget by design (DECISIONS.md section 2): width='auto' means G3_AUTO_WIDTH,
not a parameter-matched width. Its parameter count is reported.
"""

from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp

from whydrift.models.base import EnergyModel, ScalarEnergy, map_vectors

G3_AUTO_WIDTH = 32  # 1 -> 32 -> 32 -> 1: 1,153 parameters


def bonds(q):
    """[..., n] positions -> [..., n + 1] bond lengths with fixed ends at 0."""
    q = jnp.asarray(q)
    z = jnp.zeros(q.shape[:-1] + (1,), dtype=q.dtype)
    return jnp.diff(jnp.concatenate([z, q, z], axis=-1), axis=-1)


@dataclass(frozen=True)
class EdgePotentialGNN(EnergyModel):
    bond_mean: float | None = None
    bond_scale: float | None = None
    name = "G3"
    separable = True

    def init(self, key, system, cfg):
        if system.n < 2:
            raise ValueError("G3 is for chains (S3); a single mass has no bond graph")
        cfg = dict(cfg)
        if cfg["width"] == "auto":
            cfg["width"] = G3_AUTO_WIDTH
        mean = None if self.bond_mean is None else (self.bond_mean,)
        scale = None if self.bond_scale is None else (self.bond_scale,)
        return EdgePotential(ScalarEnergy(key, 1, cfg, mean, scale), system.n)

    def potential(self, params, q):
        return map_vectors(params, q, params.n)

    def energy(self, params, x):
        x = jnp.asarray(x)
        n = params.n
        if x.ndim == 0 or x.shape[-1] != 2 * n:
            raise ValueError(f"expected final dimension {2 * n}, got shape {x.shape}")
        return 0.5 * jnp.sum(x[..., n:] ** 2, axis=-1) + self.potential(params, x[..., :n])

    def acceleration(self, params, q):
        return map_vectors(lambda position: -jax.grad(params)(position), q, params.n)

    def vector_field(self, params, x):
        def single(state):
            n = params.n
            return jnp.concatenate((state[n:], self.acceleration(params, state[:n])))

        return map_vectors(single, x, 2 * params.n)


class EdgePotential(eqx.Module):
    """Callable q [n] -> sum_j V(r_j), the summed bond energy."""

    bond_energy: ScalarEnergy
    n: int = eqx.field(static=True)

    def __call__(self, q):
        r = bonds(q)[:, None]  # [n + 1, 1]
        return jnp.sum(jax.vmap(self.bond_energy)(r))
