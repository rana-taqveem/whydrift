"""M1: unconstrained Neural ODE, dx/dt = sigma_xdot * f(norm(x)). Nothing built in; RK4 only."""

from dataclasses import dataclass

from whydrift.models.base import VectorModel, VectorMLP, map_vectors


@dataclass(frozen=True)
class NeuralODE(VectorModel):
    """input_mean / input_scale over [q, p]; field_scale = per-dimension std of the true dx/dt on training states."""

    input_mean: tuple[float, ...] | None = None
    input_scale: tuple[float, ...] | None = None
    field_scale: tuple[float, ...] | None = None
    name = "M1"
    separable = False

    def init(self, key, system, cfg):
        return VectorMLP(key, system.dim, system.dim, cfg,
                         self.input_mean, self.input_scale, self.field_scale)

    def vector_field(self, params, x):
        return map_vectors(params, x, params.in_size)
