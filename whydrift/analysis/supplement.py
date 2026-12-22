"""Rebuild the complete grid table and exploratory H5a comparisons from saved scores."""
import csv
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from whydrift.analysis.hypotheses import (
    SYSTEMS, by_seed, final_rows, load_rows, log_drift, main_rows, select,
)
from whydrift.analysis.stats import BOOT_SEED, N_BOOT


def ranks(a):
    values = rankdata(a, axis=-1)
    z = (values-values.mean(-1, keepdims=True))/values.std(-1, keepdims=True)
    return (z[..., :2, :]*z[..., 2:, :]).mean(-1)


def compare(rows, x, y):
    # Resample complete seed groups, preserving the two predictors and all models.
    blocks = [sorted(select(rows, seed=i), key=lambda r: r["run_id"])
              for i in sorted({r["seed"] for r in rows})]
    assert len(blocks) == 10 and len({tuple(r["run_id"] for r in b) for b in blocks}) == 1
    data = np.array([[[abs(r[x]), r[y], r["drift_final"]] for r in b] for b in blocks])
    assert np.isfinite(data).all()
    point = ranks(data.reshape(-1, 3).T)
    draws = np.random.default_rng(BOOT_SEED).integers(0, 10, (N_BOOT, 10))
    stats = np.vstack([ranks(data[ii].reshape(len(ii), -1, 3).transpose(0, 2, 1))
                       for ii in np.array_split(draws, 100)])
    ci = np.percentile(stats[:, 0]-stats[:, 1], [2.5, 97.5])
    return [*point, point[0]-point[1], *ci]


def export_grid(final):
    keys = ["system", "model", "integrator", "dt", "K", "noise_sigma", "ckpt_step",
            "n_params", "run_id"]
    metrics = {"vpt": lambda r: r["vpt"], "mean_log10_drift": log_drift,
               "abs_bias": lambda r: abs(r["b"]), "mse_1step": lambda r: r["mse_1step"],
               "vpt_capped_fraction": lambda r: r["vpt_capped_frac"],
               "blowup_nonfinite": lambda r: r["blowup"]}
    idx = np.random.default_rng(BOOT_SEED).integers(10, size=(N_BOOT, 10))
    with Path("results/all73.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(keys + [m+t for m in metrics for t in ("", "_lo95", "_hi95")])
        names = sorted({r["run_id"] for r in final})
        assert len(names) == 73
        for name in names:
            rows = select(final, run_id=name)
            assert len(rows) == 10 and all(r["ckpt_step"] == 20000 for r in rows)
            values = []
            for func in metrics.values():
                a = by_seed(rows, func)
                values.extend([a.mean(), *np.percentile(a[idx].mean(1), [2.5, 97.5])])
            w.writerow([rows[0][k] for k in keys]+[f"{v:.8g}" for v in values])


def main():
    rows = main_rows(load_rows())
    final = final_rows(rows)
    assert len(final) == 730 and len(rows) == 14600
    export_grid(final)
    tex = []
    with Path("results/robustness.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("system subset n rho_bias rho_mse delta lo95 hi95".split())
        for s in SYSTEMS:
            grid = select(final, system=s)
            fixed = select(grid, dt=0.1)
            base = [r for r in select(fixed, K=1, noise_sigma=0.)
                    if not (r["model"] == "M3s" and r["integrator"] == "rk4")]
            for label, sub in [("Full grid", grid), ("Fixed step", fixed),
                               ("Table 2", base), ("Validation", grid)]:
                predictors = ("b_val", "val_loss") if label == "Validation" else ("b", "mse_1step")
                result = compare(sub, *predictors)
                w.writerow([s, label, len(sub), *[f"{v:.6f}" for v in result]])
                a, b, delta, lo, hi = result
                tex.append(f"{s.upper()} & {label} & {len(sub)} & {a:.3f} & {b:.3f} & "
                           f"${delta:.3f}$ & $[{lo:.3f}, {hi:.3f}]$" + r"\\")
            tex.append(r"\addlinespace")
    Path("report/tables/robustness.tex").write_text("\n".join(tex[:-1])+"\n", newline="\n")


if __name__ == "__main__":
    main()
