"""Paired exploratory intervals from the archived X1 and X3 seed-level scores."""
import csv
from pathlib import Path

import numpy as np

from whydrift.analysis.stats import BOOT_SEED, N_BOOT
from whydrift.extensions.analyse import _read, baseline_dirs


def paired_ratio(rows_a, rows_b, col_a, col_b, stat):
    def values(rows, key):
        ordered = sorted(rows, key=lambda r: int(r["seed"]))
        if [int(r["seed"]) for r in ordered] != list(range(10)):
            raise ValueError("Expected each of seeds 0 through 9 once")
        return np.array([float(r[key]) for r in ordered])
    a, b = values(rows_a, col_a), values(rows_b, col_b)
    idx = np.random.default_rng(BOOT_SEED).integers(10, size=(N_BOOT, 10))
    ratios = stat(a[idx], axis=1) / stat(b[idx], axis=1)
    return [stat(a), stat(b), stat(a)/stat(b), *np.percentile(ratios, [2.5, 97.5])]


def main():
    out = Path("results/extensions")
    runs = out / "runs"
    table = []
    with (out / "paired.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("system model comparison metric numerator denominator ratio lo95 hi95".split())
        for rd in baseline_dirs(runs):
            rows = _read(rd / "ext_proj_test.csv")
            system, model = rows[0]["system"], rows[0]["model"]
            vals = paired_ratio(rows, rows, "plain_err_t1000", "proj_err_t1000", np.median)
            w.writerow([system, model, "plain/projected", "err_t1000", *vals])
            if system in ("s1", "s2") and model in ("B1", "M1", "M2"):
                a, b, ratio, lo, hi = vals
                table.append(f"{system.upper()} & {model} & {a:.4f} & {b:.4f} & "
                             f"{ratio:.2f} & [{lo:.2f}, {hi:.2f}]" + r"\\")
        def final(pattern):
            path, = runs.glob(pattern + "/metrics_test.csv")
            return [r for r in _read(path) if int(r["ckpt_step"]) == 20000]
        base, penalty = final("s1_M3s_*"), final("tau_lam0.03__s1_M3s_*")
        for key in ("phase_err", "err_t1000", "mse_1step", "drift_final"):
            vals = paired_ratio(penalty, base, key, key, np.mean)
            w.writerow(["s1", "M3s", "penalty/base", key, *vals])
    Path("report/tables/projection.tex").write_text("\n".join(table)+"\n", newline="\n")


if __name__ == "__main__":
    main()
