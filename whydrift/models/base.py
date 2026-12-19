"""Shared networks: scalar energy MLPs (M3, M3s) and vector MLPs (B1, M1, M2, M2s).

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


def vector_mlp_parameter_count(in_size: int, width: int, out_size: int) -> int:
    """Two hidden layers, linear output of size out_size, biases in every layer.

    Equals mlp_parameter_count when out_size == 1.
    """
    return width * width + (in_size + out_size + 2) * width + out_size


def width_for_params(in_size: int, target: int, out_size: int = 1) -> int:
    """Positive hidden width giving the closest parameter count to target.

    out_size = 1 (the default) is the scalar energy MLP used by M3 and M3s;
    larger out_size covers the vector MLPs of B1, M1, M2 and M2s.
    """
    if not isinstance(target, int) or isinstance(target, bool) or target < 1:
        raise ValueError("target_params must be a positive integer for width='auto'")
    c = in_size + out_size + 2
    lower = max(1, (isqrt(c ** 2 + 4 * max(0, target - out_size)) - c) // 2)
    return min((lower, lower + 1),
               key=lambda w: abs(vector_mlp_parameter_count(in_size, w, out_size) - target))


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


def _network_width(cfg, in_size, out_size):
    if cfg["activation"] != "tanh":
        raise ValueError("models currently support smooth activation='tanh' only")
    if cfg["precision"] not in ("float32", "float64"):
        raise ValueError("precision must be float32 or float64")
    width = cfg["width"]
    if width == "auto":
        width = width_for_params(in_size, cfg["target_params"], out_size)
    if not isinstance(width, int) or isinstance(width, bool) or width < 1:
        raise ValueError("width must be a positive integer or 'auto'")
    return width


def _stats(values, size, default, what):
    out = tuple(float(v) for v in values) if values is not None else (default,) * size
    if len(out) != size:
        raise ValueError(f"normalisation statistics ({what}) must have length {size}")
    if not all(isfinite(v) for v in out):
        raise ValueError(f"normalisation statistics ({what}) must be finite")
    return out


class VectorMLP(eqx.Module):
    """Single-vector map: out_scale * MLP((x - mean) / scale).

    mean, scale and out_scale are training statistics stored as fixed,
    non-trainable metadata, exactly like ScalarEnergy's. Inputs and outputs
    are physical; the network itself works in standardised units.
    """

    network: eqx.nn.MLP
    mean: tuple[float, ...] = eqx.field(static=True)
    scale: tuple[float, ...] = eqx.field(static=True)
    out_scale: tuple[float, ...] = eqx.field(static=True)
    in_size: int = eqx.field(static=True)
    out_size: int = eqx.field(static=True)

    def __init__(self, key, in_size, out_size, cfg, mean=None, scale=None, out_scale=None):
        width = _network_width(cfg, in_size, out_size)
        self.in_size = in_size
        self.out_size = out_size
        self.mean = _stats(mean, in_size, 0.0, "input mean")
        self.scale = _stats(scale, in_size, 1.0, "input scale")
        self.out_scale = _stats(out_scale, out_size, 1.0, "output scale")
        if not all(v > 0 for v in self.scale) or not all(v > 0 for v in self.out_scale):
            raise ValueError("normalisation needs finite positive scales")
        self.network = eqx.nn.MLP(
            in_size, out_size, width_size=width, depth=2, activation=jnp.tanh,
            dtype=jnp.float64 if cfg["precision"] == "float64" else jnp.float32, key=key,
        )

    def __call__(self, x):
        z = (x - jnp.asarray(self.mean, dtype=x.dtype)) / jnp.asarray(self.scale, dtype=x.dtype)
        return jnp.asarray(self.out_scale, dtype=x.dtype) * self.network(z)


def count_params(params) -> int:
    """Trainable parameters only; static normalisation metadata is excluded."""
    return sum(leaf.size for leaf in jax.tree_util.tree_leaves(eqx.filter(params, eqx.is_array)))


class VectorModel:
    """Common parts of contracts.Model for the vector-MLP models."""

    kind = "field"
    trained_dt = None

    def direct_step(self, params, x):
        raise NotImplementedError(f"{self.name} is a vector-field model; use make_stepper")

    def acceleration(self, params, q):
        raise NotImplementedError(f"{self.name} is non-separable; leapfrog is not allowed")

    def n_params(self, params):
        return count_params(params)
