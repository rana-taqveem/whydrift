"""Figures for the final report (PLAN step 8). Owner: Rana.

    python -m whydrift.analysis.figures [--runs runs] [--data data] [--out report/figures]
                                        [--verdicts results/verdicts.json] [--curves results/curves.npz]

Every number comes from the metrics rows that hypotheses.py reads, with the
same conventions (E1, E2): final checkpoint, test split, training rollout
integrator; an arm's value is the mean over seeds of per-seed medians over ICs;
drift enters as log10(clip(drift, 1e-16, 1e6)); error bars are the 95%
percentile bootstrap over seeds (stats.bootstrap_ci). Figures 1 and 8 roll the
final checkpoints out again (energy always System.energy) and cache the curves
in --curves, so a rerun only re-plots.

Encoding, fixed across figures: colour = model family (black box: B1, M1;
acceleration: M2, M2s; energy: M3, M3s, G3; the B0 oracle is grey), marker =
model. Three family colours keep every pair distinguishable for colour-blind
readers; the marker carries the model, so identity is never colour alone.
Writes PDF (vector, for the report) and PNG (for slides and review).
"""

import argparse
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import whydrift  # noqa: F401,E402  (float64)
from whydrift.analysis.hypotheses import (BASE, DRIFT_CLIP, SYSTEMS, by_seed, final_rows, load_rows,  # noqa: E402
                                          log_drift, main_rows, select)
from whydrift.analysis.stats import bootstrap_ci, spearman  # noqa: E402
from whydrift.common import TEST_STEPS  # noqa: E402
from whydrift.eval.metrics import energy_drift  # noqa: E402
from whydrift.eval.rollout import rollout  # noqa: E402
from whydrift.integrators import make_stepper, oracle_stepper  # noqa: E402
from whydrift.physics.generate import load_split, system_for  # noqa: E402
from whydrift.train.data import train_stats  # noqa: E402
from whydrift.train.loop import checkpoint_steps, load_checkpoint, load_run  # noqa: E402

# ---------------------------------------------------------------- style

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e3e3e3", "#ffffff"
FAMILY = {"B1": "black box", "M1": "black box", "M2": "acceleration", "M2s": "acceleration",
          "M3": "energy", "M3s": "energy", "G3": "energy", "B0": "oracle"}
FAMILY_COLOR = {"black box": "#257de0", "acceleration": "#f47230", "energy": "#00b894", "oracle": "#8c8c8c"}
MARKER = {"B1": "D", "M1": "o", "M2": "o", "M2s": "s", "M3": "o", "M3s": "s", "G3": "^", "B0": "x"}
LABEL = {"B1": "B1 residual MLP", "M1": "M1 neural ODE", "M2": "M2 acceleration", "M2s": "M2-s separable acc.",
         "M3": "M3 HNN", "M3s": "M3-s separable HNN", "G3": "G3 edge-potential GNN", "B0": "B0 oracle (true eqs.)"}
SYS_TITLE = {"s1": "S1 mass-spring", "s2": "S2 pendulum", "s3": "S3 FPUT chain"}
WIDTH = 5.5  # inches, NeurIPS text width


def color(model):
    return FAMILY_COLOR[FAMILY[model]]


def style():
    plt.rcParams.update({
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 6.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 1.5, "lines.markersize": 5, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "legend.frameon": False, "pdf.fonttype": 42,
    })


def save(fig, out: Path, name: str) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.pdf", out / f"{name}.png"]
    fig.savefig(paths[0], bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight", dpi=200)
    plt.close(fig)
    return paths


def model_handles(models, **kw):
    return [plt.Line2D([], [], color=color(m), marker=MARKER[m], linestyle=kw.get("ls", "none"),
                       markersize=4.5, label=LABEL[m]) for m in models]


# ---------------------------------------------------------------- arm statistics

def arm_rows(fr, system, model, integ=None, dt=0.1, K=1, sigma=0.0):
    integ = integ or ("none" if model == "B1" else "rk4")
    return select(fr, system=system, model=model, integrator=integ, dt=dt, K=K, noise_sigma=sigma)


def arm_ci(rows, fn):
    """(mean over seeds, lo, hi) or None when the arm is missing."""
    if not rows:
        return None
    return bootstrap_ci(by_seed(rows, fn))


def vpt_of(r):
    return r["vpt"]


def errbar(ax, x, ci, model, filled=True, **kw):
    est, lo, hi = ci
    c = color(model)
    ax.errorbar([x], [est], yerr=[[est - lo], [hi - est]], fmt=MARKER[model], color=c, ecolor=c, elinewidth=1.2,
                capsize=0, markersize=5, markerfacecolor=c if filled else SURFACE, markeredgewidth=1.2, **kw)


# ---------------------------------------------------------------- rollout curves (figures 1, 8)

def run_dir_for(runs: Path, fr, system, model, integ=None, dt=0.1, K=1, sigma=0.0):
    rows = arm_rows(fr, system, model, integ, dt, K, sigma)
    return runs / rows[0]["run_id"] if rows else None


def drift_curves(run_dir, data_dir="data", n_steps=TEST_STEPS, split="test", keep_ic=None):
    """Per-seed median-over-ICs energy drift [S, T+1] at the final checkpoint, and optionally the
    seed-0 trajectory of one IC [T+1, d]."""
    cfg, stats, model, system = load_run(run_dir)
    dt = cfg["dt"]
    _, params = load_checkpoint(run_dir, checkpoint_steps(run_dir)[-1])
    ref = load_split(cfg["system"], split, data_dir, dt=dt, n_steps=n_steps)["states"]
    x0 = jnp.asarray(ref[:, 0])
    pd, p_static = eqx.partition(params, eqx.is_array)

    @eqx.filter_jit
    def all_seeds(pd):
        def one(pd1):
            return rollout(make_stepper(model, eqx.combine(pd1, p_static), dt, cfg["rollout_integrator"]), x0, n_steps)
        return jax.vmap(one)(pd)

    trajs = np.asarray(all_seeds(pd))
    eps = 0.01 * stats["energy_median"]
    med = np.stack([np.median(energy_drift(system, t, eps), axis=0) for t in trajs])
    return med, (trajs[0, keep_ic] if keep_ic is not None else None)


def oracle_curve(system_name, data_dir="data", dt=0.1, method="rk4", n_steps=TEST_STEPS, split="test",
                 keep_ic=None):
    """Median-over-ICs drift of the B0 oracle, epsilon as in eval/oracle.py."""
    system = system_for(system_name)
    ref = load_split(system_name, split, data_dir, dt=dt, n_steps=n_steps)["states"]
    pred = np.asarray(rollout(oracle_stepper(system, dt, method), ref[:, 0], n_steps))
    eps = 0.01 * train_stats(system, load_split(system_name, "train", data_dir, dt=dt)["states"], dt)["energy_median"]
    return np.median(energy_drift(system, pred, eps), axis=0), ref[keep_ic] if keep_ic is not None else None


CURVE_MODELS = ("B1", "M1", "M2", "M3")
PHASE_MODELS = ("B1", "M1", "M3")


def high_energy_ic(data_dir="data", system="s2", split="test"):
    return int(np.argmax(load_split(system, split, data_dir)["energy"][:, 0]))


def compute_curves(runs: Path, fr, data_dir="data") -> dict:
    """{key: array}: drift_{system}_{model} [S, T+1], drift_{system}_B0 [T+1], phase_s2_{model} [T+1, 2], phase_s2_ref."""
    out = {}
    ic = high_energy_ic(data_dir)
    for system in SYSTEMS:
        for m in CURVE_MODELS:
            d = run_dir_for(runs, fr, system, m)
            if d is None:
                continue
            keep = ic if (system == "s2" and m in PHASE_MODELS) else None
            med, tr = drift_curves(d, data_dir, keep_ic=keep)
            out[f"drift_{system}_{m}"] = med
            if tr is not None:
                out[f"phase_s2_{m}"] = tr
        b0, ref = oracle_curve(system, data_dir, keep_ic=ic if system == "s2" else None)
        out[f"drift_{system}_B0"] = b0
        if ref is not None:
            out["phase_s2_ref"] = ref
    return out


def load_or_compute_curves(path: Path, runs: Path, fr, data_dir="data", recompute=False) -> dict:
    if path.exists() and not recompute:
        with np.load(path) as f:
            return {k: f[k] for k in f.files}
    curves = compute_curves(runs, fr, data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **curves)
    return curves


# ---------------------------------------------------------------- figure 1: drift vs time, base cell

def fig_drift_vs_time(curves: dict, out: Path, dt=0.1):
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.9), sharey=True)
    for ax, system in zip(axes, SYSTEMS):
        for m in CURVE_MODELS + ("B0",):
            k = f"drift_{system}_{m}"
            if k not in curves:
                continue
            c = curves[k]
            t = np.arange(c.shape[-1]) * dt
            ls = "--" if m in ("B1", "B0") else "-"
            if c.ndim == 2:
                ax.fill_between(t[1:], np.clip(c.min(0)[1:], *DRIFT_CLIP), np.clip(c.max(0)[1:], *DRIFT_CLIP),
                                color=color(m), alpha=0.15, linewidth=0)
                ax.plot(t[1:], np.clip(np.median(c, 0)[1:], *DRIFT_CLIP), color=color(m), ls=ls, lw=1.3)
            else:
                ax.plot(t[1:], np.clip(c[1:], *DRIFT_CLIP), color=color(m), ls=ls, lw=1.0)
        ax.set_yscale("log")
        ax.set_title(SYS_TITLE[system])
        ax.set_xlabel("time")
    axes[0].set_ylabel("relative energy drift")
    hs = [plt.Line2D([], [], color=color(m), ls="--" if m in ("B1", "B0") else "-", label=LABEL[m])
          for m in CURVE_MODELS + ("B0",)]
    fig.legend(handles=hs, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.3))
    fig.text(0.5, -0.36, "Base cell (K = 1, $\\sigma$ = 0, RK4, $\\Delta t$ = 0.1, 1,000 steps). Line: median over 10 "
             "seeds of the median over 100 test ICs; band: seed range.", ha="center", color=MUTED, fontsize=6.5)
    return save(fig, out, "fig1_drift_vs_time")


# ---------------------------------------------------------------- figure 2: H2a ladder

def _verdict(verdicts, hyp, scope):
    for v in verdicts:
        if v["hypothesis"] == hyp and v["scope"] == scope:
            return v
    return None


def _fmt_r(v):
    if v is None or v.get("estimate") is None or not np.isfinite(v["estimate"]):
        return "r: n/a (VPT capped)"
    return f"r = {v['estimate']:.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]"


def fig_h2a(fr, verdicts, out: Path):
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.2))
    models = ("M1", "M2", "M3")
    for j, system in enumerate(SYSTEMS):
        for i, (metric, fn, ylab) in enumerate((("vpt", vpt_of, "VPT (time units)"),
                                                ("log10_drift_final", log_drift, "log$_{10}$ final drift"))):
            ax = axes[i, j]
            for x, m in enumerate(models):
                ci = arm_ci(arm_rows(fr, system, m), fn)
                if ci:
                    errbar(ax, x, ci, m)
            ax.set_xticks(range(3), models)
            ax.set_xlim(-0.5, 2.5)
            v = _verdict(verdicts, "H2a", f"{system}/{metric}")
            ax.set_title(f"{SYS_TITLE[system]}\n{_fmt_r(v)}" if i == 0 else _fmt_r(v), fontsize=7)
            if j == 0:
                ax.set_ylabel(ylab)
    fig.text(0.5, -0.02, "H2a, base cell (RK4, $\\Delta t$ = 0.1, K = 1). Mean over 10 seeds, 95% bootstrap CI. "
             "r = share of the M1$\\to$M3 gap closed by M2 (pass: CI above 0.5).", ha="center", color=MUTED,
             fontsize=6.5)
    fig.tight_layout()
    return save(fig, out, "fig2_h2a_ladder")


# ---------------------------------------------------------------- figure 3: H2b separable models

def fig_h2b(fr, verdicts, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.1), sharey=True)
    for ax, system in zip(axes, SYSTEMS):
        models = ("M2s", "M3s", "G3") if system == "s3" else ("M2s", "M3s")
        for x, m in enumerate(models):
            ci = arm_ci(arm_rows(fr, system, m, integ="leapfrog"), log_drift)
            if ci:
                errbar(ax, x, ci, m)
        ax.set_xticks(range(len(models)), models)
        ax.set_xlim(-0.5, 2.5)
        v = _verdict(verdicts, "H2b", system)
        gap = f"M2-s $-$ M3-s:\n{v['estimate']:.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]" if v and v["ci"] else ""
        ax.set_title(f"{SYS_TITLE[system]}\n{gap}", fontsize=7)
    axes[0].set_ylabel("log$_{10}$ final drift")
    fig.text(0.5, -0.08, "H2b, leapfrog, $\\Delta t$ = 0.1. Mean over 10 seeds, 95% CI. With one degree of freedom "
             "(S1, S2) every force is conservative, so M2-s = M3-s; on the chain it is not.", ha="center",
             color=MUTED, fontsize=6.5)
    return save(fig, out, "fig3_h2b_separable")


# ---------------------------------------------------------------- figure 4: H3 training objective

H3_VARIANTS = (("K1", 1, 0.0), ("K5", 5, 0.0), ("$\\sigma$", 1, 0.01), ("K20", 20, 0.0))


def fig_h3(fr, out: Path):
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.4))
    models = ("B1", "M1", "M2", "M3")
    for j, system in enumerate(SYSTEMS):
        for i, (fn, ylab) in enumerate(((vpt_of, "VPT (time units)"), (log_drift, "log$_{10}$ final drift"))):
            ax = axes[i, j]
            ticks, labels = [], []
            for g, m in enumerate(models):
                pts = []
                for k, (lab, K, sig) in enumerate(H3_VARIANTS):
                    x = g * 5 + k
                    ci = arm_ci(arm_rows(fr, system, m, K=K, sigma=sig), fn)
                    if ci:
                        errbar(ax, x, ci, m, filled=(K == 1 and sig == 0.0))
                        pts.append((x, ci[0]))
                        ticks.append(x)
                        labels.append(lab)
                if i == 1:
                    ax.annotate(m, (g * 5 + 1.5, 0), xycoords=("data", "axes fraction"), xytext=(0, -24),
                                textcoords="offset points", ha="center", fontsize=7, color=INK)
            ax.set_xticks(ticks, labels if i == 1 else [""] * len(ticks), fontsize=5.5, rotation=90)
            if i == 0:
                ax.set_title(SYS_TITLE[system])
            if j == 0:
                ax.set_ylabel(ylab)
    fig.text(0.5, -0.04, "H3, RK4 (B1 direct), $\\Delta t$ = 0.1. Ticks: loss horizon K = 1 (filled), 5, 20 (M1, M3); "
             "$\\sigma$ = input noise 0.01 at K = 1. Mean over 10 seeds, 95% CI.", ha="center", color=MUTED,
             fontsize=6.5)
    fig.tight_layout()
    return save(fig, out, "fig4_h3_training")


# ---------------------------------------------------------------- figure 5: H4 dt sweep

DTS = (0.05, 0.1, 0.2, 0.4)


def fig_h4(fr, oracle, verdicts, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.1), sharey=True)
    top = DRIFT_CLIP[1]
    for ax, system in zip(axes, SYSTEMS):
        series = [("B0", "rk4"), ("B0", "leapfrog"), ("M3s", "rk4"), ("M3s", "leapfrog")]
        if system == "s3":
            series.append(("G3", "leapfrog"))
        for m, integ in series:
            xs, ys, blown = [], [], []
            for dt in DTS:
                if m == "B0":
                    r = select(oracle, system=system, integrator=integ, dt=dt)
                    if not r:
                        continue
                    d = r[0]["drift_final"]
                    if not np.isfinite(d) or d >= top:
                        blown.append(dt)
                        continue
                    xs.append(dt)
                    ys.append(np.log10(max(d, DRIFT_CLIP[0])))
                else:
                    ci = arm_ci(arm_rows(fr, system, m, integ=integ, dt=dt), log_drift)
                    if ci:
                        xs.append(dt)
                        ys.append(ci[0])
            ls = "-" if integ == "rk4" else "--"
            ax.plot(xs, ys, color=color(m), ls=ls, marker=MARKER[m], markersize=4,
                    markerfacecolor=color(m) if integ == "rk4" else SURFACE, lw=1.2)
            for dt in blown:
                ax.annotate(f"B0 {integ}\nblows up", (dt, 1.0), xycoords=("data", "axes fraction"), ha="right",
                            va="top", xytext=(-6, 0), textcoords="offset points", fontsize=5.5, color=MUTED)
        ax.set_xscale("log")
        ax.set_xticks(DTS, [f"{d:g}" for d in DTS])
        ax.minorticks_off()
        ax.set_xlabel("$\\Delta t$")
        v = _verdict(verdicts, "H4", system)
        star = v.get("dt_star", {}) if v else {}
        ax.set_title(f"{SYS_TITLE[system]}\n$\\Delta t^*$: RK4 {star.get('rk4')}, leapfrog {star.get('leapfrog')}",
                     fontsize=7)
    axes[0].set_ylabel("log$_{10}$ final drift (step 1,000)")
    hs = [plt.Line2D([], [], color=color("B0"), marker="x", ls="-", label="B0 oracle, RK4"),
          plt.Line2D([], [], color=color("B0"), marker="x", ls="--", label="B0 oracle, leapfrog"),
          plt.Line2D([], [], color=color("M3s"), marker="s", ls="-", label="M3-s, RK4"),
          plt.Line2D([], [], color=color("M3s"), marker="s", ls="--", markerfacecolor=SURFACE,
                     label="M3-s, leapfrog"),
          plt.Line2D([], [], color=color("G3"), marker="^", ls="--", markerfacecolor=SURFACE,
                     label="G3, leapfrog (S3)")]
    fig.legend(handles=hs, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.3))
    fig.text(0.5, -0.35, "H4, retrained at each $\\Delta t$ with the rollout integrator. Learned: mean over 10 seeds. "
             "$\\Delta t^*$ = smallest $\\Delta t$ with B0 drift $\\geq$ 10% of the best learned model's.",
             ha="center", color=MUTED, fontsize=6.5)
    return save(fig, out, "fig5_h4_dt_sweep")


# ---------------------------------------------------------------- figure 6: H5 bias vs drift

def fig_h5(fr, out: Path, n_steps=TEST_STEPS):
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.6))
    present = []
    for j, system in enumerate(SYSTEMS):
        rs = select(fr, system=system)
        drift = np.array([r["drift_final"] for r in rs])
        for i, (key, xlab) in enumerate((("b", "|b$_{rel}$| (one step, test states)"),
                                         ("mse_1step", "one-step MSE (standardised)"))):
            ax = axes[i, j]
            x = np.array([abs(r[key]) for r in rs])
            for m in ("B1", "M1", "M2", "M2s", "M3", "M3s", "G3"):
                sel = np.array([r["model"] == m for r in rs])
                if not sel.any():
                    continue
                if m not in present:
                    present.append(m)
                ax.scatter(x[sel], np.clip(drift[sel], *DRIFT_CLIP), s=7, marker=MARKER[m], color=color(m),
                           alpha=0.6, linewidths=0.3, edgecolors=SURFACE)
            if key == "b":
                lim = np.array([x[x > 0].min(), x.max()])
                ax.plot(lim, n_steps * lim, color=MUTED, ls=":", lw=1.0)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title((SYS_TITLE[system] + "\n" if i == 0 else "") + f"Spearman $\\rho$ = {spearman(x, drift):.2f}",
                         fontsize=7)
            ax.set_xlabel(xlab, fontsize=6.5)
            if j == 0:
                ax.set_ylabel("final drift (step 1,000)")
    hs = model_handles([m for m in ("B1", "M1", "M2", "M2s", "M3", "M3s", "G3") if m in present])
    hs.append(plt.Line2D([], [], color=MUTED, ls=":", label="drift = 1,000 |b| (bias adds up linearly)"))
    fig.legend(handles=hs, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1))
    fig.text(0.5, -0.13, "H5, every learned configuration at its final checkpoint, one point per seed. "
             "Top: energy bias; bottom: one-step error.", ha="center", color=MUTED, fontsize=6.5)
    fig.tight_layout()
    return save(fig, out, "fig6_h5_bias_vs_drift")


# ---------------------------------------------------------------- figure 7: S2 out of range

OOD_MODELS = (("B1", None), ("M1", None), ("M2", None), ("M3", None), ("M2s", "leapfrog"), ("M3s", "leapfrog"))


def fig_ood(rows, out: Path):
    ood = final_rows([r for r in rows if r["model"] != "B0" and r["split"] == "test_ood"
                      and r["rollout_integrator_eval"] == r["rollout_integrator"]])
    fr = final_rows(main_rows(rows))
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.9))
    for ax, (fn, ylab) in zip(axes, ((vpt_of, "VPT (time units)"), (log_drift, "log$_{10}$ final drift"))):
        for x, (m, integ) in enumerate(OOD_MODELS):
            a = arm_ci(arm_rows(fr, "s2", m, integ=integ), fn)
            b = arm_ci(arm_rows(ood, "s2", m, integ=integ), fn)
            if a and b:
                ax.plot([x - 0.15, x + 0.15], [a[0], b[0]], color=color(m), lw=0.8, alpha=0.6)
                errbar(ax, x - 0.15, a, m, filled=True)
                errbar(ax, x + 0.15, b, m, filled=False)
        ax.set_xticks(range(len(OOD_MODELS)), [m for m, _ in OOD_MODELS])
        ax.set_ylabel(ylab)
    hs = [plt.Line2D([], [], color=INK, marker="o", ls="none", label="test, E $\\in$ [0.1, 1.6] (training range)"),
          plt.Line2D([], [], color=INK, marker="o", ls="none", markerfacecolor=SURFACE,
                     label="test_ood, E $\\in$ [1.7, 1.95] (near the separatrix, E = 2)")]
    fig.legend(handles=hs, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.1))
    fig.text(0.5, -0.17, "S2 pendulum, base cell ($\\Delta t$ = 0.1, K = 1; M2-s/M3-s leapfrog). Mean over 10 seeds, "
             "95% CI.", ha="center", color=MUTED, fontsize=6.5)
    fig.tight_layout()
    return save(fig, out, "fig7_s2_ood")


# ---------------------------------------------------------------- figure 8: phase portraits

def fig_phase(curves: dict, out: Path):
    models = [m for m in PHASE_MODELS if f"phase_s2_{m}" in curves]
    if "phase_s2_ref" not in curves or not models:
        return []
    ref = curves["phase_s2_ref"]
    fig, axes = plt.subplots(1, len(models), figsize=(WIDTH, 1.9), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, models):
        tr = curves[f"phase_s2_{m}"]
        ax.plot(ref[:, 0], ref[:, 1], color=color("B0"), lw=2.0, alpha=0.6)
        ax.plot(tr[:, 0], tr[:, 1], color=color(m), lw=0.5, alpha=0.9)
        ax.set_title(LABEL[m])
        ax.set_xlabel("q (angle)")
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("p (angular velocity)")
    fig.text(0.5, -0.1, "S2, highest-energy test IC, seed 0, base cell, 1,000 steps ($\\Delta t$ = 0.1). Grey: "
             "reference (DOP853).", ha="center", color=MUTED, fontsize=6.5)
    return save(fig, out, "fig8_phase_portraits")


# ---------------------------------------------------------------- main

def make_all(runs="runs", data_dir="data", out="report/figures", verdicts="results/verdicts.json",
             curves="results/curves.npz", recompute=False) -> list[Path]:
    style()
    runs, out = Path(runs), Path(out)
    rows = load_rows(runs)
    fr = final_rows(main_rows(rows))
    oracle = [r for r in rows if r["model"] == "B0" and r["split"] == "test"]
    vs = json.loads(Path(verdicts).read_text()) if Path(verdicts).exists() else []
    cv = load_or_compute_curves(Path(curves), runs, fr, data_dir, recompute)
    paths = []
    paths += fig_drift_vs_time(cv, out)
    paths += fig_h2a(fr, vs, out)
    paths += fig_h2b(fr, vs, out)
    paths += fig_h3(fr, out)
    paths += fig_h4(fr, oracle, vs, out)
    paths += fig_h5(fr, out)
    paths += fig_ood(rows, out)
    paths += fig_phase(cv, out)
    return paths


def main():
    ap = argparse.ArgumentParser(description="Render the report figures from the metrics CSVs.")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="report/figures")
    ap.add_argument("--verdicts", default="results/verdicts.json")
    ap.add_argument("--curves", default="results/curves.npz")
    ap.add_argument("--recompute", action="store_true", help="roll out again even if the curve cache exists")
    a = ap.parse_args()
    for p in make_all(a.runs, a.data, a.out, a.verdicts, a.curves, a.recompute):
        print(p)


if __name__ == "__main__":
    main()
