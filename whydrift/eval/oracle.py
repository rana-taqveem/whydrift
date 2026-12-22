"""B0 oracle Delta-t sweep (T7). Owner: Sami.

    python -m whydrift.eval.oracle [--systems s1 s2 s3] [--out runs/B0]

The true equations stepped with each integrator at each Delta-t, rolled out
TEST_STEPS steps from the test ICs and scored exactly like a learned model.
This is the integrator-only error floor: it separates integrator error from
learning error (H4, Delta-t*). Rows use model = "B0", seed = 0, ckpt_step = 0.
"""

import argparse
from pathlib import Path

import numpy as np

import whydrift  # noqa: F401  (float64)
from whydrift.common import DT_SWEEP, METHODS, TEST_STEPS
from whydrift.contracts import B0_MODEL_NAME
from whydrift.eval.bias import energy_bias
from whydrift.eval.evaluate import _step_pairs, columns, energy_bins, N_STEP_STATES, write_rows
from whydrift.eval.metrics import rollout_metrics
from whydrift.eval.rollout import rollout
from whydrift.integrators import oracle_stepper
from whydrift.physics.generate import load_split, system_for
from whydrift.train.data import train_stats
from whydrift.train.loop import N_VAL_BIAS_STATES, VAL_SUBSAMPLE_SEED


def oracle_rows(system_name, methods=METHODS, dts=DT_SWEEP, split="test", data_dir="data",
                n_steps=TEST_STEPS) -> list[dict]:
    system = system_for(system_name)
    bins = energy_bins(system_name)
    rows = []
    for dt in dts:
        stats = train_stats(system, load_split(system_name, "train", data_dir, dt=dt)["states"], dt)
        state_std, eps_E = np.asarray(stats["state_std"]), 0.01 * stats["energy_median"]
        ref = load_split(system_name, split, data_dir, dt=dt, n_steps=n_steps)["states"]
        xs, ys = _step_pairs(ref, N_STEP_STATES)
        vflat = load_split(system_name, "val", data_dir, dt=dt)["states"]
        vflat = vflat.reshape(-1, vflat.shape[-1])
        vx = vflat[np.random.default_rng(VAL_SUBSAMPLE_SEED).choice(
            len(vflat), min(N_VAL_BIAS_STATES, len(vflat)), replace=False)]
        for method in methods:
            stepper = oracle_stepper(system, dt, method)
            pred = np.asarray(rollout(stepper, ref[:, 0], n_steps))
            m = rollout_metrics(system, pred, ref, state_std, eps_E, dt)
            bias = energy_bias(system, stepper, xs, bins=bins)
            bval = energy_bias(system, stepper, vx)
            mse = float(np.mean(((np.asarray(stepper(xs)) - ys) / state_std) ** 2))
            row = dict(
                run_id=f"B0_{system_name}_{method}_dt{dt:g}", system=system_name, model=B0_MODEL_NAME,
                K=0, noise_sigma=0.0, integrator=method, rollout_integrator=method, dt=dt, seed=0,
                ckpt_step=0, n_params=0, val_loss=float("nan"), mse_1step=mse,
                b=bias["b_rel"], s=bias["s_rel"], b_abs=bias["b"], b_abs_s=bias["s"],
                b_val=bval["b_rel"], b_val_abs=bval["b"], vpt_rel=1.0 if method == "rk4" else float("nan"),
                bias_nonfinite=bias["n_nonfinite"], split=split, rollout_integrator_eval=method,
                **m,
                **{f"b_bin{k}": bias[f"b_bin{k}"] for k in range(len(bins) - 1)},
                **{f"b_rel_bin{k}": bias[f"b_rel_bin{k}"] for k in range(len(bins) - 1)},
            )
            rows.append({c: row[c] for c in columns(len(bins) - 1)})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--systems", nargs="+", default=["s1", "s2", "s3"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs/B0")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in args.systems:
        rows += oracle_rows(s, data_dir=args.data)
        if s == "s2":
            rows += oracle_rows(s, split="test_ood", data_dir=args.data)
    write_rows(out / "metrics.csv", rows)
    for r in rows:
        print(f"{r['run_id']:<22} {r['split']:<8} vpt={r['vpt']:7.2f} drift_final={r['drift_final']:.2e} "
              f"trend={r['drift_trend']:+.2e} b={r['b']:+.2e}")


if __name__ == "__main__":
    main()
