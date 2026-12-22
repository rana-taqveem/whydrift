"""Score trained runs with the exploratory one-step predictors and projected rollouts.

    python -m whydrift.extensions.run RUN_DIR [RUN_DIR ...] [--data data] [--split test]
                                       [--projection] [--all-ckpts]

Writes RUN_DIR/ext_{split}.csv, one row per (seed, checkpoint):
    tau_bias, tau_spread, tau_abs_mean, e_lin_bias, logdet_bias, logdet_spread
and with --projection (final checkpoint only) RUN_DIR/ext_proj_{split}.csv:
    vpt, err_t1000, drift_final, phase_err for plain and projected rollouts.
The one-step pairs are the same fixed subsample the evaluator uses.
"""

import argparse
import csv
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import whydrift  # noqa: F401  (float64)
from whydrift.common import TEST_STEPS
from whydrift.eval.evaluate import N_STEP_STATES, _step_pairs, energy_bins, write_rows
from whydrift.eval.metrics import rollout_metrics
from whydrift.eval.rollout import rollout
from whydrift.extensions.one_step import decompose, volume_change
from whydrift.extensions.projection import projected_rollout
from whydrift.integrators import make_stepper
from whydrift.physics.generate import load_split
from whydrift.train.loop import checkpoint_steps, load_checkpoint, load_run, seed_params


def score(run_dir, split="test", data_dir="data", all_ckpts=True, projection=False, skip_ext=False):
    run_dir = Path(run_dir)
    cfg, stats, model, system = load_run(run_dir)
    dt, integ = cfg["dt"], cfg["rollout_integrator"]
    ref = load_split(cfg["system"], split, data_dir, dt=dt, n_steps=TEST_STEPS)["states"]
    xs, ys = _step_pairs(ref, N_STEP_STATES)
    steps = checkpoint_steps(run_dir)
    if not all_ckpts:
        steps = steps[-1:]
    rows = []
    for step in ([] if skip_ext else steps):
        _, params = load_checkpoint(run_dir, step)
        for i, seed in enumerate(cfg["seeds"]):
            p = seed_params(params, i)
            st = make_stepper(model, p, dt, integ)
            r = dict(run_id=run_dir.name, system=cfg["system"], model=cfg["model"], K=cfg["K"],
                     noise_sigma=cfg["noise_sigma"], integrator=cfg["integrator"],
                     rollout_integrator=integ, dt=dt, seed=seed, ckpt_step=step, split=split)
            r.update(decompose(system, st, xs, ys, dt, bins=energy_bins(cfg['system'])))
            r.update(volume_change(st, xs))
            rows.append(r)
    if rows:
        write_rows(run_dir / f"ext_{split}.csv", rows)

    if projection:
        state_std = np.asarray(stats["state_std"])
        eps_E = 0.01 * stats["energy_median"]
        last = checkpoint_steps(run_dir)[-1]
        _, params = load_checkpoint(run_dir, last)
        prow = []
        for i, seed in enumerate(cfg["seeds"]):
            p = seed_params(params, i)
            st = make_stepper(model, p, dt, integ)
            plain = np.asarray(rollout(st, ref[:, 0], TEST_STEPS))
            proj = np.asarray(projected_rollout(system, st, ref[:, 0], TEST_STEPS))
            row = dict(run_id=run_dir.name, system=cfg["system"], model=cfg["model"], seed=seed,
                       ckpt_step=last, split=split)
            for tag, traj in (("plain", plain), ("proj", proj)):
                m = rollout_metrics(system, traj, ref, state_std, eps_E, dt)
                for k in ("vpt", "err_t1000", "drift_final", "phase_err", "blowup"):
                    row[f"{tag}_{k}"] = m[k]
            prow.append(row)
        write_rows(run_dir / f"ext_proj_{split}.csv", prow)
    return rows


def main():
    ap = argparse.ArgumentParser(description="Exploratory one-step predictors and projected rollouts.")
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--split", default="test")
    ap.add_argument("--data", default="data")
    ap.add_argument("--projection", action="store_true")
    ap.add_argument("--final-only", action="store_true")
    args = ap.parse_args()
    for rd in args.run_dirs:
        rows = score(rd, args.split, args.data, all_ckpts=not args.final_only, projection=args.projection)
        last = [r for r in rows if r["ckpt_step"] == rows[-1]["ckpt_step"]]
        print(f"{Path(rd).name}: {len(rows)} rows; median tau_bias {np.median([r['tau_bias'] for r in last]):+.2e} "
              f"logdet {np.median([r['logdet_bias'] for r in last]):+.2e}", flush=True)


if __name__ == "__main__":
    main()
