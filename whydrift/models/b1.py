"""B1: residual next-state MLP, x_{t+1} = x_t + sigma_delta * h(norm(x_t)).

A discrete-time black box. It has no vector field, so it needs no integrator
and can only run at the dt it was trained at (make_stepper enforces this).
"""

from dataclasses import dataclass

from whydrift.models.base import VectorMLP, count_params, map_vectors


@dataclass(frozen=True)
class ResidualMLP:
    """input_mean / input_scale: training-state statistics over [q, p].

    delta_scale: per-dimension std of the training one-step change at trained_dt.
    trained_dt must be set; make_stepper refuses B1 otherwise.
    """

    input_mean: tuple[float, ...] | None = None
    input_scale: tuple[float, ...] | None = None
    delta_scale: tuple[float, ...] | None = None
    trained_dt: float | None = None
    name = "B1"
    kind = "direct"
    separable = False

    def init(self, key, system, cfg):
        return VectorMLP(key, system.dim, system.dim, cfg,
                         self.input_mean, self.input_scale, self.delta_scale)

    def direct_step(self, params, x):
        return x + map_vectors(params, x, params.in_size)

    def vector_field(self, params, x):
        raise NotImplementedError("B1 predicts the next state directly; it has no vector field")

    def acceleration(self, params, q):
        raise NotImplementedError("B1 predicts the next state directly; leapfrog is not allowed")

    def n_params(self, params):
        return count_params(params)
