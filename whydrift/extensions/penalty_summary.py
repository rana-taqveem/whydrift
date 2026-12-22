"""Summarise bias-penalty runs against their unpenalised base cell (exploratory X3).

    python -m whydrift.extensions.penalty_summary BASE_RUN PEN_ROOT/*/RUN ... [--out results/extensions]

For each run: the mean over seeds (final checkpoint) of |tau|, |b|, one-step MSE, final state
error, phase error, drift and VPT, with 95% percentile bootstrap CIs over seeds
(independent arms: each run is a separate training). Also the ratio of the mean phase
error to the base run's, with a CI.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from whydrift.analysis.stats import bootstrap_ci, bootstrap

KEYS = ("tau", "b", "mse_1step", "err_t1000", "phase_err", "drift_final", "vpt")


def per_seed(run_dir):
    run_dir = Path(run_dir)
    m = list(csv.DictReader(open(run_dir / "metrics_test.csv")))
    e = {(r["seed"], r["ckpt_step"]): r for r in csv.DictReader(open(run_dir / "ext_test.csv"))}
    last = max(int(r["ckpt_step"]) for r in m)
    fin = sorted((r for r in m if int(r["ckpt_step"]) == last), key=lambda r: int(r["seed"]))
    out = {k: [] for k in KEYS}
    for r in fin:
        out["tau"].append(abs(float(e[(r["seed"], r["ckpt_step"])]["tau_bias"])))
        out["b"].append(abs(float(r["b"])))
        for k in KEYS[2:]:
            out[k].append(float(r[k]))
    return {k: np.asarray(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="base run first, then penalised runs")
    ap.add_argument("--out", default="results/extensions")
    ap.add_argument("--name", default="penalty")
    args = ap.parse_args()
    base = per_seed(args.runs[0])
    rows = []
    for rd in args.runs:
        v = per_seed(rd)
        label = "base" if rd == args.runs[0] else Path(rd).parent.name
        row = {"run": label}
        for k in KEYS:
            est, lo, hi = bootstrap_ci(v[k])
            row[k] = [est, lo, hi]
        r, rlo, rhi = bootstrap(lambda a, b: np.mean(a) / np.mean(b), [v["phase_err"], base["phase_err"]])
        row["phase_ratio_vs_base"] = [r, rlo, rhi]
        rows.append(row)
        print(f"{label:22s} " + "  ".join(f"{k} {row[k][0]:.3g} [{row[k][1]:.3g},{row[k][2]:.3g}]" for k in KEYS)
              + f"  phase/base {r:.2f} [{rlo:.2f},{rhi:.2f}]")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
