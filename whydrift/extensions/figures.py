"""Figures for the exploratory extensions.

    python -m whydrift.extensions.figures RUNS_DIR [--out results/extensions]

fig_x2_predictors.pdf  final state error (step 1,000) against |tau| (top) and one-step MSE
                       (bottom), final checkpoint of every model and seed, per system.
fig_x2_forecast.pdf    S1/S2: measured phase error against the forecast n * dt * |tau|.
fig_x1_projection.pdf  final state error and phase error, plain vs energy-projected rollouts.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from whydrift.analysis.figures import MARKER, color  # same encoding as every other figure in the report
from whydrift.extensions.analyse import _f, _read, load, baseline_dirs

MODELS = ("B1", "M1", "M2", "M3", "M2s", "M3s", "G3")
SYSTEMS = {"s1": "S1 mass-spring", "s2": "S2 pendulum", "s3": "S3 FPUT chain"}


def _name(model):
    """Model name as the report writes it: M2s -> M2-s."""
    return model.replace("s", "-s")


def _final(rows):
    last = defaultdict(int)
    for r in rows:
        last[r["run_id"]] = max(last[r["run_id"]], int(r["ckpt_step"]))
    return [r for r in rows if int(r["ckpt_step"]) == last[r["run_id"]]]


def fig_predictors(rows, out):
    systems = [s for s in SYSTEMS if any(r["system"] == s for r in rows)]
    fig, axes = plt.subplots(2, len(systems), figsize=(3.2 * len(systems), 5.4), squeeze=False)
    for j, s in enumerate(systems):
        fin = [r for r in _final(rows) if r["system"] == s]
        for i, (key, label) in enumerate((("tau", "|tau| (one-step timing bias)"),
                                          ("mse_1step", "one-step MSE"))):
            ax = axes[i, j]
            for m in sorted({r["model"] for r in fin}):
                rr = [r for r in fin if r["model"] == m]
                x = [abs(_f(r["tau_bias"])) if key == "tau" else _f(r[key]) for r in rr]
                ax.scatter(x, [_f(r["err_t1000"]) for r in rr], s=12, color=color(m), marker=MARKER[m], alpha=0.8, lw=0)
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlabel(label); ax.set_ylabel("state error at step 1,000")
            if i == 0:
                ax.set_title(SYSTEMS[s])
    from matplotlib.lines import Line2D
    models = sorted({r["model"] for r in rows}, key=MODELS.index)
    handles = [Line2D([], [], ls="", marker=MARKER[m], ms=4, color=color(m), label=_name(m)) for m in models]
    fig.legend(handles=handles, loc="lower center", ncol=len(models), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(out / "fig_x2_predictors.pdf"); fig.savefig(out / "fig_x2_predictors.png", dpi=150)
    plt.close(fig)


def fig_forecast(rows, out):
    """Reads forecast_s1.csv / forecast_s2.csv written by analyse.py."""
    panels = []
    for s in ("s1", "s2"):
        p = out / f"forecast_{s}.csv"
        if p.exists():
            rr = _read(p)
            if s == "s2":
                panels.append((s, rr, "direct_term", "S2 pendulum, timing only"))
            panels.append((s, rr, "forecast_two_term", "S1 mass-spring, timing" if s == "s1" else "S2 pendulum, timing + energy"))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.3), squeeze=False)
    for j, (s, rr, key, title) in enumerate(panels):
        ax = axes[0, j]
        for m in [m for m in MODELS if any(r["model"] == m for r in rr)]:
            sel = [r for r in rr if r["model"] == m]
            ax.scatter([_f(r[key]) for r in sel], [_f(r["phase_err"]) for r in sel], s=14, color=color(m),
                       marker=MARKER[m], lw=0, label=_name(m))
        lim = [1e-4, 4]
        ax.plot(lim, lim, "k:", lw=1, label="measured = forecast")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("one-step forecast (rad)"); ax.set_ylabel("phase error at step 1,000 (rad)" if j == 0 else "")
        rho = spearmanr([float(r[key]) for r in rr], [float(r["phase_err"]) for r in rr]).statistic
        ax.set_title(f"{title}\nρ = {rho:.3f}", fontsize=10)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=7, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(out / "fig_x2_forecast.pdf"); fig.savefig(out / "fig_x2_forecast.png", dpi=150)
    plt.close(fig)


def fig_projection(runs_dir, out):
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for rd in baseline_dirs(runs_dir):
        p = rd / "ext_proj_test.csv"
        if p.exists():
            for r in _read(p):
                for k in ("err_t1000", "phase_err"):
                    data[r["system"]][r["model"]][f"plain_{k}"].append(_f(r[f"plain_{k}"]))
                    data[r["system"]][r["model"]][f"proj_{k}"].append(_f(r[f"proj_{k}"]))
    systems = [s for s in SYSTEMS if s in data]
    fig, axes = plt.subplots(1, len(systems), figsize=(3.4 * len(systems), 3.0), squeeze=False)
    for j, s in enumerate(systems):
        ax = axes[0, j]
        models = [m for m in MODELS if m in data[s]]
        x = np.arange(len(models))
        a = [np.median(data[s][m]["plain_err_t1000"]) for m in models]
        b = [np.median(data[s][m]["proj_err_t1000"]) for m in models]
        ax.bar(x - 0.2, a, 0.4, label="plain", color="#999999")
        ax.bar(x + 0.2, b, 0.4, label="energy-projected", color="#4C72B0")
        ax.set_xticks(x, [_name(m) for m in models], fontsize=8); ax.set_yscale("log"); ax.set_ylabel("state error at step 1,000")
        ax.set_title(SYSTEMS[s])
    axes[0, -1].legend(fontsize=7, loc="upper right")
    fig.tight_layout(); fig.savefig(out / "fig_x1_projection.pdf"); fig.savefig(out / "fig_x1_projection.png", dpi=150)
    plt.close(fig)


def fig_penalty(base_dir, pen_dirs, out):
    """Per seed: |tau| against phase error for the base cell and timing-penalised runs, with the forecast line."""
    from whydrift.extensions.penalty_summary import per_seed
    fig, ax = plt.subplots(figsize=(3.6, 3.3))
    styles = [("base (no penalty)", base_dir, "#999999", "o")] + [
        ((Path(d).name.split("__")[0] if "__" in Path(d).name else Path(d).parent.name).replace("tau_lam", "timing penalty λ="), d, c, "s")
        for d, c in zip(pen_dirs, ["#4C72B0", "#C44E52", "#55A868"])]
    for label, d, c, mk in styles:
        v = per_seed(d)
        ax.scatter(v["tau"], v["phase_err"], s=18, color=c, marker=mk, label=label)
    t = np.array([1e-5, 1e-2])
    ax.plot(t, 1000 * 0.1 * t, "k:", lw=1, label="forecast n·Δt·|τ|")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-5, 1e-2); ax.set_ylim(5e-3, 1)
    ax.set_xlabel("|τ| (one-step timing bias)"); ax.set_ylabel("phase error at step 1,000 (rad)")
    ax.set_title("S1, M3-s: training with a timing penalty", fontsize=9)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout(); fig.savefig(out / "fig_x3_penalty.pdf"); fig.savefig(out / "fig_x3_penalty.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs_dir")
    ap.add_argument("--out", default="results/extensions")
    ap.add_argument("--penalty-base", default=None)
    ap.add_argument("--penalty-runs", nargs="*", default=[])
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rows = load(args.runs_dir)
    fig_predictors(rows, out); fig_forecast(rows, out); fig_projection(args.runs_dir, out)
    if args.penalty_base and args.penalty_runs:
        fig_penalty(args.penalty_base, args.penalty_runs, out)
    print("figures in", out)


if __name__ == "__main__":
    main()
