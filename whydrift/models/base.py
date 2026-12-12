"""Shared scalar energy networks for the Hamiltonian models.

Normalisation belongs inside the scalar function: autodiff then includes the
chain-rule factors and returns derivatives in physical coordinates. Statistics
must come from training data only and be saved alongside a run's configuration.
Use Equinox's filtered transformations when differentiating network parameters.
"""

from math import isfinite, isqrt

import equinox as eqx
import jax
import jax.numpy as jnp


def mlp_parameter_count(in_size: int, width: int) -> int:
    """Two hidden layers, scalar linear output, biases in every layer."""
    return width * width + (in_size + 3) * width + 1


def width_for_params(in_size: int, target: int) -> int:
    """Positive hidden width giving the closest scalar-MLP parameter count."""
    if not isinstance(target, int) or isinstance(target, bool) or target < 1:
        raise ValueError("target_params must be a positive integer for width='auto'")
    lower = max(1, (isqrt((in_size + 3) ** 2 + 4 * (target - 1)) - in_size - 3) // 2)
    return min((lower, lower + 1), key=lambda w: abs(mlp_parameter_count(in_size, w) - target))


def map_vectors(fn, x, size):
    """Apply a single-vector function over any leading batch dimensions."""
    x = jnp.asarray(x)
    if x.ndim == 0 or x.shape[-1] != size:
        raise ValueError(f"expected final dimension {size}, got shape {x.shape}")
    if x.ndim == 1:
        return fn(x)
    y = jax.vmap(fn)(x.reshape((-1, size)))
    return y.reshape(x.shape[:-1] + y.shape[1:])


class ScalarEnergy(eqx.Module):
    """Single-state scalar function; mean/scale are fixed, non-trainable metadata."""

    network: eqx.nn.MLP
    mean: tuple[float, ...] = eqx.field(static=True)
    scale: tuple[float, ...] = eqx.field(static=True)
    in_size: int = eqx.field(static=True)

    def __init__(self, key, in_size, cfg, mean=None, scale=None):
        activation = cfg["activation"]
        if activation != "tanh":
            raise ValueError("Hamiltonian models currently support smooth activation='tanh' only")
        precision = cfg["precision"]
        if precision not in ("float32", "float64"):
            raise ValueError("precision must be float32 or float64")
        width = cfg["width"]
        if width == "auto":
            width = width_for_params(in_size, cfg["target_params"])
        if not isinstance(width, int) or isinstance(width, bool) or width < 1:
            raise ValueError("width must be a positive integer or 'auto'")
        self.in_size = in_size
        self.mean = tuple(float(v) for v in mean) if mean is not None else (0.0,) * in_size
        self.scale = tuple(float(v) for v in scale) if scale is not None else (1.0,) * in_size
        if len(self.mean) != in_size or len(self.scale) != in_size:
            raise ValueError(f"normalisation statistics must have length {in_size}")
        if not all(isfinite(v) for v in self.mean) or not all(isfinite(v) and v > 0 for v in self.scale):
            raise ValueError("normalisation needs finite means and finite positive scales")
        self.network = eqx.nn.MLP(
            in_size, "scalar", width_size=width, depth=2, activation=jnp.tanh,
            dtype=jnp.float64 if precision == "float64" else jnp.float32, key=key,
        )

    def __call__(self, x):
        return self.network((x - jnp.asarray(self.mean, dtype=x.dtype))
                            / jnp.asarray(self.scale, dtype=x.dtype))


class EnergyModel:
    """Common parts of the existing Model protocol; subclasses supply dynamics."""

    kind = "field"
    trained_dt = None

    def direct_step(self, params, x):
        raise NotImplementedError("Hamiltonian models need an integrator; use make_stepper")

    def n_params(self, params):
        return sum(leaf.size for leaf in jax.tree_util.tree_leaves(eqx.filter(params, eqx.is_array)))
