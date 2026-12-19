"""Evaluate a trained run (T6). Owner: Sami.

    python -m whydrift.eval.evaluate RUN_DIR [RUN_DIR ...] [--split test] [--rollout-integrator leapfrog]

For every checkpoint and every seed: roll out TEST_STEPS steps from every IC of
the split, feeding predictions back in, and score against the DOP853
reference. One row per (seed, checkpoint), written to
runs/{id}/metrics_{split}[_{integrator}].csv.

Column mapping (DECISIONS.md section 4): b = b_rel (primary), s = s_rel,
b_abs / b_abs_s = absolute versions; b_val / b_val_abs come from train_log.csv
(validation states, the only bias used for checkpoint selection). Extra columns
are appended after contracts.METRIC_COLUMNS; contracts.py is not edited.

Energy is always System.energy. Nothing here trains or selects anything.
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
from whydrift.contracts import METRIC_COLUMNS
from whydrift.eval.bias import energy_bias
from whydrift.eval.metrics import rollout_metrics, vpt_per_ic, state_error
from whydrift.eval.rollout import rollout
from whydrift.integrators import make_stepper, oracle_stepper
from whydrift.physics.generate import SPLITS, load_split
from whydrift.train.loop import checkpoint_steps, load_checkpoint, load_run, seed_params

N_BINS = 5
N_STEP_STATES = 10_000  # fixed subsample of split transitions for one-step MSE and b
SUBSAMPLE_SEED = 0
EXTRA_COLUMNS = (
    "b_abs_s", "b_val_abs", "drift_trend", "drift_max", "vpt_rel", "vpt_capped_frac", "horizon",
    "bias_nonfinite", "split", "rollout_integrator_eval",
)


def energy_bins(system_name: str, n_bins: int = N_BINS) -> np.ndarray:
    """Equal-width bins over the system's TRAINING energy range."""
    lo, hi = SPLITS[system_name]["train"]["e_range"]
    return np.linspace(lo, hi, n_bins + 1)


def columns(n_bins: int = N_BINS) -> list[str]:
    bins = [f"b_bin{k}" for k in range(n_bins)] + [f"b_rel_bin{k}" for k in range(n_bins)]
    return list(METRIC_COLUMNS) + list(EXTRA_COLUMNS) + bins


def _read_log(run_dir) -> dict:
    with (Path(run_dir) / "train_log.csv").open() as f:
        return {(int(r["step"]), int(r["seed"])): r for r in csv.DictReader(f)}


def _step_pairs(states, n, seed=SUBSAMPLE_SEED):
    """A fixed subsample of one-step transitions (x_t, x_{t+1}) from [N, T+1, d]."""
    x, y = states[:, :-1].reshape(-1, states.shape[-1]), states[:, 1:].reshape(-1, states.shape[-1])
    pick = np.random.default_rng(seed).choice(len(x), min(n, len(x)), replace=False)
    return x[pick], y[pick]


def oracle_vpt(system, ref, state_std, dt, method="rk4") -> float:
    """Median VPT of the B0 oracle (true equations + integrator) from the same ICs."""
    pred = np.asarray(rollout(oracle_stepper(system, dt, method), ref[:, 0], ref.shape[1] - 1))
    return float(np.median(vpt_per_ic(state_error(pred, ref, state_std), dt)[0]))


def evaluate(run_dir, split="test", rollout_integrator=None, data_dir="data",
             n_steps=TEST_STEPS, write=True) -> list[dict]:
    run_dir = Path(run_dir)
    cfg, stats, model, system = load_run(run_dir)
    dt = cfg["dt"]
    integ = rollout_integrator or cfg["rollout_integrator"]
    log = _read_log(run_dir)

    ref = load_split(cfg["system"], split, data_dir, dt=dt, n_steps=n_steps)["states"]
    x0 = jnp.asarray(ref[:, 0])
    state_std = np.asarray(stats["state_std"])
    eps_E = 0.01 * stats["energy_median"]
    xs, ys = _step_pairs(ref, N_STEP_STATES)
    xs_j, ys_j = jnp.asarray(xs), jnp.asarray(ys)
    bins = energy_bins(cfg["system"])
    vpt_or = oracle_vpt(system, ref, state_std, dt)

    steps = checkpoint_steps(run_dir)
    _, like = load_checkpoint(run_dir, steps[0])
    _, p_static = eqx.partition(like, eqx.is_array)

    @eqx.filter_jit
    def all_seeds(pd):
        def one(pd1):
            p = eqx.combine(pd1, p_static)
            stepper = make_stepper(model, p, dt, integ)
            traj = rollout(stepper, x0, n_steps)
            mse = jnp.mean(((stepper(xs_j) - ys_j) / state_std) ** 2)
            return traj, mse

        return jax.vmap(one)(pd)

    rows = []
    for step in steps:
        _, params = load_checkpoint(run_dir, step)
        pd, _ = eqx.partition(params, eqx.is_array)
        trajs, mses = (np.asarray(a) for a in all_seeds(pd))
        for i, seed in enumerate(cfg["seeds"]):
            p = seed_params(params, i)
            m = rollout_metrics(system, trajs[i], ref, state_std, eps_E, dt)
            bias = energy_bias(system, make_stepper(model, p, dt, integ), xs, bins=bins)
            lg = log[(step, seed)]
            row = dict(
                run_id=run_dir.name, system=cfg["system"], model=cfg["model"], K=cfg["K"],
                noise_sigma=cfg["noise_sigma"], integrator=cfg["integrator"],
                rollout_integrator=cfg["rollout_integrator"], dt=dt, seed=seed, ckpt_step=step,
                n_params=model.n_params(p), val_loss=float(lg["val_loss"]),
                mse_1step=float(mses[i]),
                b=bias["b_rel"], s=bias["s_rel"], b_abs=bias["b"], b_abs_s=bias["s"],
                b_val=float(lg["b_val"]), b_val_abs=float(lg["b_val_abs"]),
                vpt_rel=m["vpt"] / vpt_or if vpt_or > 0 else float("nan"),
                bias_nonfinite=bias["n_nonfinite"], split=split, rollout_integrator_eval=integ,
                **m,
                **{f"b_bin{k}": bias[f"b_bin{k}"] for k in range(len(bins) - 1)},
                **{f"b_rel_bin{k}": bias[f"b_rel_bin{k}"] for k in range(len(bins) - 1)},
            )
            rows.append({c: row[c] for c in columns(len(bins) - 1)})

    if write:
        suffix = f"_{rollout_integrator}" if rollout_integrator else ""
        write_rows(run_dir / f"metrics_{split}{suffix}.csv", rows)
    return rows


def write_rows(path, rows) -> None:
    """Atomic: a crash never leaves a half-written metrics file that a resumed grid would skip."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description="Evaluate trained whydrift runs.")
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--split", default="test")
    ap.add_argument("--rollout-integrator", default=None)
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    for rd in args.run_dirs:
        rows = evaluate(rd, args.split, args.rollout_integrator, args.data)
        last = [r for r in rows if r["ckpt_step"] == rows[-1]["ckpt_step"]]
        print(f"{Path(rd).name} [{args.split}]: {len(rows)} rows; final ckpt median "
              f"vpt={np.median([r['vpt'] for r in last]):.2f} "
              f"drift={np.median([r['drift_final'] for r in last]):.2e} "
              f"|b|={np.median([abs(r['b']) for r in last]):.2e}", flush=True)


if __name__ == "__main__":
    main()
