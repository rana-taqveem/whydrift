"""Learned models implementing contracts.Model: B1, M1, M2, M3, M2s, M3s, G3."""

from whydrift.models.b1 import ResidualMLP
from whydrift.models.g3 import EdgePotentialGNN
from whydrift.models.m1 import NeuralODE
from whydrift.models.m2 import AccelerationODE
from whydrift.models.m3 import HamiltonianNN
from whydrift.models.separable import SeparableAccelerationODE, SeparableHNN

MODEL_CLASSES = {
    "B1": ResidualMLP,
    "M1": NeuralODE,
    "M2": AccelerationODE,
    "M3": HamiltonianNN,
    "M2s": SeparableAccelerationODE,
    "M3s": SeparableHNN,
    "G3": EdgePotentialGNN,
}

# Training statistics each model takes, as (constructor field, stats key).
# Stats keys are the ones train/data.py:train_stats() writes to stats.json.
_STATS_FIELDS = {
    "B1": (("input_mean", "state_mean"), ("input_scale", "state_std"), ("delta_scale", "delta_std")),
    "M1": (("input_mean", "state_mean"), ("input_scale", "state_std"), ("field_scale", "xdot_std")),
    "M2": (("input_mean", "state_mean"), ("input_scale", "state_std"), ("accel_scale", "accel_std")),
    "M3": (("input_mean", "state_mean"), ("input_scale", "state_std")),
    "M2s": (("input_mean", "q_mean"), ("input_scale", "q_std"), ("accel_scale", "accel_std")),
    "M3s": (("input_mean", "q_mean"), ("input_scale", "q_std")),
    "G3": (("bond_mean", "bond_mean"), ("bond_scale", "bond_std")),  # scalars: one shared bond MLP
}


def build_model(name: str, stats: dict | None = None, dt: float | None = None):
    """Construct a model by name, wiring in its training statistics.

    stats: the dict from train_stats() (None leaves the network unnormalised,
    which is only for tests). dt: required for B1, ignored by the field models.
    """
    if name not in MODEL_CLASSES:
        raise ValueError(f"unknown model {name!r}; expected one of {tuple(MODEL_CLASSES)}")
    kwargs = {}
    if stats is not None:
        kwargs = {field: float(stats[key]) if name == "G3" else tuple(float(v) for v in stats[key])
                  for field, key in _STATS_FIELDS[name]}
    if name == "B1":
        if dt is None:
            raise ValueError("B1 needs the dt it is trained at")
        kwargs["trained_dt"] = float(dt)
    return MODEL_CLASSES[name](**kwargs)


__all__ = [
    "AccelerationODE", "EdgePotentialGNN", "HamiltonianNN", "MODEL_CLASSES", "NeuralODE", "ResidualMLP",
    "SeparableAccelerationODE", "SeparableHNN", "build_model",
]
