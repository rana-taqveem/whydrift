"""Bias-penalty training (exploratory X3): does removing a one-step bias remove its failure?

    python -m whydrift.extensions.penalty --config CFG.yaml --penalty b|tau --lam 1e3 \
        [--data data --out runs_x3]

The training loss becomes  L = kstep_loss + lam * bias^2,  where bias is measured on
the same minibatch with one model step from the clean start states (bias^2 is
estimated without bias as the product of the means over the two halves of the batch):

  b   = mean_i (E(Phi(x_i)) - E(x_i)) / E(x_i)            energy bias (true energy)
  tau = mean_i <Phi(x_i) - x'_i, f(x'_i)> / <f, f> / dt   timing bias (true flow f)

Both use the true system (energy or vector field), so this is a test of the
mechanism, not a practical method: a model of real data would not have them.
Everything else (data, optimiser, budget, seeds, checkpoints, evaluation) is the
frozen pipeline unchanged; the run goes to a separate output directory.
"""

import argparse
from pathlib import Path

import jax.numpy as jnp

import whydrift  # noqa: F401  (float64)
import whydrift.train.loop as loop
from whydrift.integrators import make_stepper
from whydrift.physics.generate import system_for
from whydrift.train.config import load_config
from whydrift.train.losses import kstep_loss


def make_penalised_loss(system, kind: str, lam: float):
    def loss(params, model, x0, targets, dt, method, sigma_noise, state_std, key):
        base = kstep_loss(params, model, x0, targets, dt, method, sigma_noise, state_std, key)
        x1 = make_stepper(model, params, dt, method)(x0)
        if kind == "b":
            e0 = system.energy(x0)
            per_state = (system.energy(x1) - e0) / e0
        elif kind == "tau":
            y = targets[:, 0]
            f = system.true_rhs(y)
            per_state = jnp.sum((x1 - y) * f, axis=-1) / jnp.sum(f * f, axis=-1) / dt
        else:
            raise ValueError(kind)
        # The per-state values scatter far more than their mean, so mean(batch)^2 is dominated
        # by the scatter (E[mean^2] = bias^2 + var/B). The product of the means of two
        # independent halves is unbiased for bias^2, so the penalty targets the bias itself.
        half = per_state.shape[0] // 2
        return base + lam * jnp.mean(per_state[:half]) * jnp.mean(per_state[half:2 * half])
    return loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--penalty", choices=("b", "tau"), required=True)
    ap.add_argument("--lam", type=float, required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs_x3")
    args = ap.parse_args()
    cfg = load_config(args.config, complete=True)
    system = system_for(cfg["system"])
    loop.kstep_loss = make_penalised_loss(system, args.penalty, args.lam)  # used by loop.train only
    out = Path(args.out) / f"{args.penalty}_lam{args.lam:g}"
    print(loop.train(cfg, out, args.data, overwrite=True))


if __name__ == "__main__":
    main()
