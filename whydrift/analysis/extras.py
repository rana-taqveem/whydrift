"""Report figures, tables and mechanism diagnostics beyond figures.py (final report, 21 Dec).

    python -m whydrift.analysis.extras [--runs runs] [--data data] [--out report/figures]
                                       [--tables report/tables] [--cache results/extras.npz] [--recompute]

Follows the report plan in docs/REPORT_PLAN.md. Conventions are those of figures.py and hypotheses.py:
final checkpoint, test split, training rollout integrator; an arm = mean over 10 seeds of per-seed
medians over 100 test ICs; 95% percentile bootstrap over seeds. Energy is always System.energy.

Three diagnostics are exploratory (added after the main results; no pass rule attaches to them):
  D1 cumulative bias: signed mean relative energy change along the rollout vs the prediction n * b_rel;
  D2 force-Jacobian asymmetry ||J - J^T||_F / ||J||_F of the learned force on S3 (0 for any conservative force);
  D3 phase error on S1: unwrapped angle atan2(-p, q) of the prediction minus that of the reference.
Rollouts are cached in --cache, so a rerun only re-plots.
"""

import argparse
import json
import re
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from whydrift.analysis import figures as F
from whydrift.analysis.figures import (DTS, INK, LABEL, MARKER, MUTED, SURFACE, SYS_TITLE, WIDTH, arm_ci, arm_rows,
                                       color, errbar, plt, save, style, vpt_of)
from whydrift.analysis.hypotheses import (DRIFT_CLIP, SYSTEMS, by_seed, final_rows, load_rows, log_drift, main_rows,
                                          select)
from whydrift.analysis.stats import bootstrap_ci, spearman_with_ci
from whydrift.common import TEST_STEPS
from whydrift.eval.metrics import energy_drift, state_error, vpt_per_ic
from whydrift.eval.rollout import rollout
from whydrift.integrators import make_stepper, oracle_stepper
from whydrift.physics.generate import load_split, system_for
from whydrift.train.data import train_stats
from whydrift.train.loop import checkpoint_steps, load_checkpoint, load_run

BASE_MODELS = ("B1", "M1", "M2", "M3")
SEP_MODELS = ("M2s", "M3s")
H4_SERIES = (("M3s", "rk4"), ("M3s", "leapfrog"))
DT_COLOR = {0.05: "#9ecae1", 0.1: "#4292c6", 0.2: "#08519c", 0.4: "#08306b"}
DT_LS = {0.05: ":", 0.1: "-", 0.2: "--", 0.4: "-."}


NOTES = {"on": False}  # in-figure explanatory notes; off for the report, whose LaTeX captions carry them


def _note(fig, *args, **kw):
    if NOTES["on"]:
        fig.text(*args, **kw)


def key(system, model, integ, dt):
    return f"{system}|{model}|{integ}|{dt:g}"


# ---------------------------------------------------------------- rollouts

def rollout_run(run_dir, data_dir="data", split="test", n_steps=TEST_STEPS):
    """All seeds at the final checkpoint: trajs [S, N, T+1, d], ref [N, T+1, d], system, stats, cfg."""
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

    return np.asarray(all_seeds(pd)), np.asarray(ref), system, stats, cfg


def signed_rel_energy(system, trajs):
    """(E(x_t) - E(x_0)) / E(x_0) along every trajectory, [..., T+1]. Energies are positive on every split."""
    E = np.asarray(system.energy(jnp.asarray(trajs)))
    return (E - E[..., :1]) / E[..., :1]


def unwrapped_phase(x):
    """S1 only: unwrapped atan2(-p, q), which grows like t for the exact flow."""
    return np.unwrap(np.arctan2(-x[..., 1], x[..., 0]), axis=-1)


def curve_set(trajs, ref, system, stats, dt):
    """Per-seed summaries over ICs: signed mean, abs-drift median, and per-IC VPT (seed-median)."""
    sgn = signed_rel_energy(system, trajs)                       # [S, N, T+1]
    eps = 0.01 * stats["energy_median"]
    drift = np.stack([np.median(energy_drift(system, t, eps), axis=0) for t in trajs])
    vpts = np.stack([vpt_per_ic(state_error(t, ref, np.asarray(stats["state_std"])), dt)[0] for t in trajs])
    with np.errstate(invalid="ignore"):
        runaway = (~(np.abs(sgn[:, :, -1]) <= 1.0)).sum(axis=1)   # ICs whose energy left [0, 2 E0] (or NaN)
        return dict(sgn=np.nanmean(sgn, axis=1), drift=drift, vpt_ic=np.median(vpts, axis=0), runaway=runaway)


def oracle_set(system_name, data_dir, dt, method, split="test", n_steps=TEST_STEPS):
    system = system_for(system_name)
    ref = load_split(system_name, split, data_dir, dt=dt, n_steps=n_steps)["states"]
    pred = np.asarray(rollout(oracle_stepper(system, dt, method), ref[:, 0], n_steps))
    st = train_stats(system, load_split(system_name, "train", data_dir, dt=dt)["states"], dt)
    out = curve_set(pred[None], np.asarray(ref), system, st, dt)
    return out, pred, np.asarray(ref)


def jacobian_asymmetry(run_dir, data_dir="data", n_states=500):
    """Per seed: mean over test positions of ||J - J^T||_F / ||J||_F for the learned force a(q); plus the
    mean |J - J^T| matrix of seed 0."""
    cfg, stats, model, system = load_run(run_dir)
    _, params = load_checkpoint(run_dir, checkpoint_steps(run_dir)[-1])
    states = load_split(cfg["system"], "test", data_dir)["states"]
    rng = np.random.default_rng(0)
    pick = states[rng.integers(0, states.shape[0], n_states), rng.integers(0, states.shape[1], n_states)]
    q = jnp.asarray(pick[:, :system.n])
    pd, p_static = eqx.partition(params, eqx.is_array)

    @eqx.filter_jit
    def per_seed(pd):
        def one(pd1):
            p = eqx.combine(pd1, p_static)
            J = jax.vmap(jax.jacfwd(lambda qq: model.acceleration(p, qq)))(q)    # [n, d, d]
            C = J - jnp.swapaxes(J, 1, 2)
            rel = jnp.linalg.norm(C, axis=(1, 2)) / jnp.linalg.norm(J, axis=(1, 2))
            return jnp.mean(rel), jnp.mean(jnp.abs(C), axis=0), jnp.mean(jnp.abs(J), axis=0)
        return jax.vmap(one)(pd)

    rel, C, J = per_seed(pd)
    return np.asarray(rel), np.asarray(C[0]), np.asarray(J[0])


def compute(runs: Path, fr, data_dir="data") -> dict:
    out = {}

    def add(system, model, integ, dt, keep_ic=None, phase=False):
        d = F.run_dir_for(runs, fr, system, model, integ=integ, dt=dt)
        if d is None:
            return
        trajs, ref, sysobj, stats, cfg = rollout_run(d, data_dir)
        k = key(system, model, integ, dt)
        for name, v in curve_set(trajs, ref, sysobj, stats, dt).items():
            out[f"{name}|{k}"] = v
        if phase:
            dphi = np.abs(unwrapped_phase(trajs) - unwrapped_phase(ref)[None])     # [S, N, T+1]
            out[f"phase|{k}"] = np.nanmedian(dphi, axis=1)
        if keep_ic is not None:
            out[f"traj|{k}"] = trajs[0, keep_ic]
            out[f"trajsgn|{k}"] = signed_rel_energy(sysobj, trajs[0, keep_ic])
            out[f"ref|{system}"] = ref[keep_ic]

    s1_ic = int(np.argsort(load_split("s1", "test", data_dir)["energy"][:, 0])[50])   # median-energy IC
    for system in SYSTEMS:
        for m in BASE_MODELS:
            add(system, m, None, 0.1, keep_ic=s1_ic if system == "s1" else None, phase=system == "s1")
        for m in SEP_MODELS:
            add(system, m, "leapfrog", 0.1, phase=system == "s1")
        for m, integ in H4_SERIES:
            for dt in DTS:
                if not (m == "M3s" and integ == "leapfrog" and dt == 0.1):
                    add(system, m, integ, dt)
        if system == "s3":
            for dt in DTS:
                add(system, "G3", "leapfrog", dt)
        for method in ("rk4", "leapfrog"):
            for dt in DTS:
                o, _, _ = oracle_set(system, data_dir, dt, method)
                for name, v in o.items():
                    out[f"{name}|{key(system, 'B0', method, dt)}"] = v
    # S2 out of range: per-IC VPT vs energy and one trajectory near the separatrix
    e_ood = load_split("s2", "test_ood", data_dir)["energy"][:, 0]
    ood_ic = int(np.argmax(e_ood))
    for m, integ in (("M1", None), ("M3", None), ("M3s", "leapfrog")):
        d = F.run_dir_for(runs, fr, "s2", m, integ=integ)
        if d is None:
            continue
        trajs, ref, sysobj, stats, cfg = rollout_run(d, data_dir, split="test_ood")
        cs = curve_set(trajs, ref, sysobj, stats, cfg["dt"])
        out[f"oodvpt|{m}"] = cs["vpt_ic"]
        out[f"oodtraj|{m}"] = trajs[0, ood_ic]
        out["oodref"] = ref[ood_ic]
    o, _, _ = oracle_set("s2", data_dir, 0.1, "rk4", split="test_ood")
    out["oodvpt|B0"] = o["vpt_ic"]
    # force-Jacobian asymmetry on S3
    for m in ("M2s", "M3s", "G3"):
        d = F.run_dir_for(runs, fr, "s3", m, integ="leapfrog")
        if d is not None:
            rel, C, J = jacobian_asymmetry(d, data_dir)
            out[f"jac_rel|{m}"], out[f"jac_C|{m}"], out[f"jac_J|{m}"] = rel, C, J
    return out


def load_or_compute(path: Path, runs: Path, fr, data_dir="data", recompute=False) -> dict:
    if path.exists() and not recompute:
        with np.load(path) as f:
            return {k: f[k] for k in f.files}
    cache = compute(runs, fr, data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **cache)
    return cache


# ---------------------------------------------------------------- data-only summaries

def data_quality(data_dir="data") -> dict:
    """Max relative energy error per stored trajectory, per system and split; S1 error vs the exact solution."""
    out = {}
    for system in SYSTEMS:
        sysobj = system_for(system)
        splits = ("train", "val", "test", "test_ood") if system == "s2" else ("train", "val", "test")
        for split in splits:
            d = load_split(system, split, data_dir)
            E = np.asarray(sysobj.energy(jnp.asarray(d["states"])))
            out[f"eerr|{system}|{split}"] = np.max(np.abs(E - E[:, :1]) / E[:, :1], axis=1)
            out[f"e0|{system}|{split}"] = E[:, 0]
    d = load_split("s1", "test", data_dir)
    t, x0 = np.asarray(d["t"]), d["states"][:, 0]
    q = x0[:, :1] * np.cos(t) + x0[:, 1:] * np.sin(t)
    p = -x0[:, :1] * np.sin(t) + x0[:, 1:] * np.cos(t)
    out["s1_exact_err"] = np.max(np.abs(np.stack([q, p], -1) - d["states"]), axis=(1, 2))
    return out


def load_meta(data_dir="data") -> dict:
    return {s: json.loads((Path(data_dir) / f"{s}_meta.json").read_text()) for s in SYSTEMS}


# ---------------------------------------------------------------- figure: systems

def fig_systems(data_dir: str, out: Path):
    fig = plt.figure(figsize=(WIDTH, 3.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.8, 1.6], hspace=0.35, wspace=0.35)
    # row 1: schematics
    ax = fig.add_subplot(gs[0, 0])
    xs = np.linspace(0, 1, 200)
    ax.plot([0, 0], [-0.4, 0.4], color=INK, lw=2)
    ax.plot(0.05 + 0.6 * xs, 0.12 * np.sin(2 * np.pi * 6 * xs) * (xs > 0.05) * (xs < 0.95), color=MUTED, lw=1)
    ax.add_patch(plt.Rectangle((0.66, -0.2), 0.3, 0.4, color="#257de0"))
    ax.text(0.5, -0.65, "$\\ddot q=-q$", ha="center", fontsize=7)
    ax = [ax, fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])]
    a = ax[1]
    a.plot([-0.5, 0.5], [0.5, 0.5], color=INK, lw=2)
    a.plot([0, 0.45], [0.5, -0.25], color="#257de0", lw=1.5)
    a.add_patch(plt.Circle((0.45, -0.25), 0.09, color="#257de0"))
    th = np.linspace(-1.2, 1.2, 50)
    a.plot(0.87 * np.sin(th), 0.5 - 0.87 * np.cos(th), color=MUTED, ls=":", lw=0.8)
    a.text(0, -0.65, "$\\ddot q=-\\sin q$", ha="center", fontsize=7)
    a = ax[2]
    xs9 = np.linspace(0, 1, 10)
    a.plot(xs9, 0 * xs9, color=MUTED, lw=1)
    a.plot([0, 0], [-0.15, 0.15], color=INK, lw=2)
    a.plot([1, 1], [-0.15, 0.15], color=INK, lw=2)
    a.scatter(xs9[1:-1], 0 * xs9[1:-1], s=22, color="#257de0", zorder=3)
    a.text(0.5, -0.65, "$\\ddot q_i=V'(r_i)-V'(r_{i-1})$, $V=\\frac{r^2}{2}+\\frac{r^4}{4}$", ha="center", fontsize=6.5)
    for a, s in zip(ax, SYSTEMS):
        a.set_xlim(-0.1, 1.05) if s != "s2" else a.set_xlim(-0.8, 0.8)
        a.set_ylim(-0.8, 0.65)
        a.axis("off")
        a.set_title(SYS_TITLE[s], fontsize=7.5)
    # row 2: reference orbits from the stored data
    for j, s in enumerate(SYSTEMS):
        a = fig.add_subplot(gs[1, j])
        d = load_split(s, "train", data_dir, dt=0.05)
        e0 = d["energy"][:, 0]
        order = np.argsort(e0)
        cmap = plt.get_cmap("viridis")
        if s != "s3":
            for i in order[:: len(order) // 8]:
                a.plot(d["states"][i, :, 0], d["states"][i, :, 1], color=cmap((e0[i] - 0.1) / 1.5), lw=0.7)
            a.set_xlabel("q")
            a.set_ylabel("p")
            if s == "s2":
                qq = np.linspace(-np.pi, np.pi, 200)
                pp = np.sqrt(np.clip(2 * (2 - (1 - np.cos(qq))), 0, None))
                a.plot(qq, pp, color=MUTED, ls="--", lw=0.8)
                a.plot(qq, -pp, color=MUTED, ls="--", lw=0.8)
                a.text(2.0, 1.75, "separatrix\nE = 2", ha="center", fontsize=5.5, color=MUTED)
        else:
            i = order[len(order) // 2]
            t = d["t"][:401]
            for k in range(8):
                a.plot(t, d["states"][i, :401, k] + 0 * k, lw=0.6, color=plt.get_cmap("tab10")(k % 10))
            a.set_xlabel("time")
            a.set_ylabel("$q_i$ (8 masses)")
        st = {"s1": "d = 2, E $\\in$ [0.1, 1.6]", "s2": "d = 2, E $\\in$ [0.1, 1.6]; OOD [1.7, 1.95]",
              "s3": "d = 16, E $\\in$ [0.5, 4.0]"}[s]
        a.set_title(st, fontsize=6.5, color=MUTED)
    _note(fig, 0.5, -0.09, "Top: the three systems (unit masses, $H=\\frac{1}{2}\\Vert p\\Vert^2+V(q)$). Bottom: reference "
             "trajectories from the training split (DOP853, tol $10^{-12}$); S1/S2 coloured by energy, S3 one "
             "trajectory (all 8 positions).", ha="center", color=MUTED, fontsize=6.5, wrap=True)
    return save(fig, out, "rep_fig1_systems")


# ---------------------------------------------------------------- figure: pipeline and models

def _box(ax, x, y, w, h, text, fc="#f3f3f3", ec=MUTED, fs=6.5, tc=INK, bold=False):
    ax.add_patch(plt.matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02",
                                                       fc=fc, ec=ec, lw=0.7))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal")


def _arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.7))


def fig_pipeline(out: Path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.6), gridspec_kw=dict(width_ratios=[1, 1]))
    for ax in (a, b):
        ax.set_xlim(-0.02, 1.02)  # margin: the outer box edges must not be clipped
        ax.set_ylim(0, 1)
        ax.axis("off")
    fs = 5.6
    a.set_title("A. Data, training and evaluation", fontsize=7.5)
    _box(a, 0.0, 0.87, 1.0, 0.09, "true equations $\\to$ DOP853, tol $10^{-12}$", fs=fs)
    _arrow(a, 0.5, 0.87, 0.5, 0.82)
    for i, t in enumerate(("train 500", "val 100", "test 100 + OOD")):
        _box(a, 0.0 + 0.345 * i, 0.73, 0.31, 0.08, t, fs=fs)
    _arrow(a, 0.155, 0.73, 0.155, 0.67)
    _arrow(a, 0.5, 0.73, 0.82, 0.67)
    _box(a, 0.0, 0.48, 0.6, 0.18, "train $\\Phi_\\theta$ = integrator $\\circ$ model\nK-step loss, noise $\\sigma$\n"
         "10 seeds, 20 checkpoints", fc="#e8f1fc", fs=fs)
    _box(a, 0.64, 0.48, 0.36, 0.18, "choose a\ncheckpoint on val:\nval_loss or $|b_{val}|$", fc="#e8f1fc", fs=fs)
    _arrow(a, 0.3, 0.48, 0.3, 0.42)
    _box(a, 0.0, 0.29, 1.0, 0.12, "1,000-step rollout from each test IC\n(own predictions fed back, never a loss)",
         fc="#fdf0e6", fs=fs)
    _arrow(a, 0.5, 0.29, 0.5, 0.23)
    for i, t in enumerate(("one-step\nMSE", "energy bias\n$b_{rel}$ (1 step)", "VPT, drift\n(rollout)")):
        _box(a, 0.0 + 0.345 * i, 0.08, 0.31, 0.14, t, fc="#e6f7f2", fs=fs)
    a.text(0.5, 0.0, "B0 oracle = true equations, same integrator and $\\Delta t$", ha="center", fontsize=5.5,
           color=MUTED)
    b.set_title("B. Models: more physics built in, top to bottom", fontsize=7.5)
    rows = [("B1", "$x_{t+1}=x_t+h_\\theta(x)$", "state change"),
            ("M1", "$\\dot q,\\dot p=f_\\theta(q,p)$", "both rates"),
            ("M2", "$\\dot q=p,\\ \\dot p=g_\\theta(q,p)$", "+ $\\dot q=p$"),
            ("M2-s", "$\\dot q=p,\\ \\dot p=g_\\theta(q)$", "+ force of q"),
            ("M3", "$\\dot x=J\\nabla H_\\theta(q,p)$", "+ energy"),
            ("M3-s", "$\\frac{1}{2}p^2+V_\\theta(q)$", "+ potential"),
            ("G3", "$\\frac{1}{2}p^2+\\sum_i V_\\theta(r_i)$", "+ shared bond")]
    for i, (m, eq, what) in enumerate(rows):
        y = 0.86 - i * 0.123
        mk = m.replace("-", "")
        _box(b, 0.0, y, 0.15, 0.095, m, fc=color(mk), ec=color(mk), tc=SURFACE, bold=True, fs=6)
        b.text(0.19, y + 0.047, eq, va="center", fontsize=6)
        b.text(1.0, y + 0.047, what, va="center", ha="right", fontsize=5.5, color=MUTED)
    b.text(0.5, 0.0, "colour = family: black box, acceleration, energy", ha="center", fontsize=5.5, color=MUTED)
    fig.tight_layout()
    return save(fig, out, "rep_fig2_pipeline_models")


# ---------------------------------------------------------------- figure: anatomy of drift (S1)

COLW = 3.35  # inches, one column of the two-column course report


def fig_anatomy(cache: dict, out: Path, dt=0.1, col=False):
    ref = cache.get("ref|s1")
    if ref is None:
        return []
    if col:
        fig, axes = plt.subplots(2, 2, figsize=(COLW, 3.1))
        axes = axes.ravel()
    else:
        fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 1.7), gridspec_kw=dict(width_ratios=[1, 1, 1.3, 1.3]))
    for ax, m in zip(axes[:2], ("M1", "M3")):
        tr = cache[f"traj|{key('s1', m, None, 0.1)}"]
        ax.plot(ref[:, 0], ref[:, 1], color=F.color("B0"), lw=2.2, alpha=0.5)
        ax.plot(tr[:, 0], tr[:, 1], color=color(m), lw=0.5)
        ax.plot(*tr[-1], marker=MARKER[m], color=color(m), ms=4)
        ax.plot(*ref[-1], marker="x", color=INK, ms=4)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"{m}: phase plane", fontsize=7)
        ax.set_xlabel("q")
    axes[0].set_ylabel("p")
    t = np.arange(ref.shape[0]) * dt
    for m in BASE_MODELS:
        k = key("s1", m, None, 0.1)
        sgn = cache.get(f"sgn|{k}")
        if sgn is None:
            continue
        axes[2].plot(t, np.median(sgn, 0), color=color(m), ls="--" if m == "B1" else "-", lw=1, label=m)
        ph = cache.get(f"phase|{k}")
        if ph is not None:
            axes[3].plot(t, np.median(ph, 0), color=color(m), ls="--" if m == "B1" else "-", lw=1)
    axes[2].axhline(0, color=MUTED, lw=0.6)
    axes[2].set_yscale("symlog", linthresh=1e-4)
    axes[2].set_title("signed energy error $\\Delta E/E_0$", fontsize=7)
    axes[3].set_yscale("log")
    axes[3].set_title("phase error |$\\Delta\\phi$| (rad)", fontsize=7)
    for a in axes[2:]:
        a.set_xlabel("time")
    axes[2].legend(ncol=2, fontsize=5.5, loc="lower left")
    _note(fig, 0.5, -0.12, "S1, base cell (RK4, $\\Delta t$ = 0.1). Left: one median-energy test IC, seed 0, 1,000 "
             "steps; grey = reference, $\\times$ = true end point. Right: median over seeds of the mean (energy) or "
             "median (phase) over 100 ICs. M3's energy error is two decades below M1's, yet its phase error grows almost "
             "as fast: energy and phase are different errors.", ha="center",
             color=MUTED, fontsize=6.3, wrap=True)
    fig.tight_layout()
    return save(fig, out, "rep_fig3_anatomy" + ("_col" if col else ""))


# ---------------------------------------------------------------- figure: H5a scatter with CIs + D1

def _rho_ci(rs, xkey):
    x = [abs(r[xkey]) for r in rs]
    y = [r["drift_final"] for r in rs]
    (est, lo, hi), _ = spearman_with_ci(x, y, [r["seed"] for r in rs])
    return est, lo, hi


def fig_h5a(fr, out: Path, n_steps=TEST_STEPS):
    fig = plt.figure(figsize=(WIDTH, 3.9))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.9], wspace=0.45, hspace=0.6)
    present = []
    summary = {}
    for j, system in enumerate(SYSTEMS):
        rs = select(fr, system=system)
        drift = np.clip([r["drift_final"] for r in rs], *DRIFT_CLIP)
        for i, (xkey, xlab) in enumerate((("b", "|b$_{rel}$|"), ("mse_1step", "one-step MSE"))):
            ax = fig.add_subplot(gs[i, j])
            x = np.array([abs(r[xkey]) for r in rs])
            for m in ("B1", "M1", "M2", "M2s", "M3", "M3s", "G3"):
                sel = np.array([r["model"] == m for r in rs])
                if sel.any():
                    present += [m] if m not in present else []
                    ax.scatter(x[sel], drift[sel], s=6, marker=MARKER[m], color=color(m), alpha=0.55,
                               linewidths=0.2, edgecolors=SURFACE)
            if xkey == "b":
                lim = np.array([x[x > 0].min(), x.max()])
                ax.plot(lim, n_steps * lim, color=MUTED, ls=":", lw=0.9)
            est, lo, hi = _rho_ci(rs, xkey)
            summary[(system, xkey)] = (est, lo, hi)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title((SYS_TITLE[system] + "\n" if i == 0 else "") + f"$\\rho$ = {est:.2f} [{lo:.2f}, {hi:.2f}]",
                         fontsize=6.5)
            ax.set_xlabel(xlab, fontsize=6.5)
            if j == 0:
                ax.set_ylabel("final drift")
    ax = fig.add_subplot(gs[:, 3])
    for j, system in enumerate(SYSTEMS):
        for off, xkey, c in ((-0.12, "b", "#00b894"), (0.12, "mse_1step", "#8c8c8c")):
            est, lo, hi = summary[(system, xkey)]
            ax.errorbar([j + off], [est], yerr=[[est - lo], [hi - est]], fmt="o", color=c, ms=4, elinewidth=1.2)
    ax.set_xticks(range(3), ["S1", "S2", "S3"])
    ax.set_ylim(0, 1)
    ax.set_title("Spearman $\\rho$ with drift", fontsize=7)
    ax.legend(handles=[plt.Line2D([], [], color="#00b894", marker="o", ls="none", label="|b$_{rel}$|"),
                       plt.Line2D([], [], color="#8c8c8c", marker="o", ls="none", label="one-step MSE")],
              loc="lower left", fontsize=6)
    hs = F.model_handles(present)
    hs.append(plt.Line2D([], [], color=MUTED, ls=":", label="drift = 1,000 |b| (linear accumulation)"))
    fig.legend(handles=hs, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07), fontsize=6)
    _note(fig, 0.5, -0.1, "H5a. One point = one configuration $\\times$ seed at its final checkpoint (all 73 "
             "configurations). $\\rho$ with 95% CI from a bootstrap over seeds.", ha="center", color=MUTED,
             fontsize=6.5)
    return save(fig, out, "rep_fig4_h5a")


def fig_cumulative_bias(fr, cache: dict, out: Path, dt=0.1, n_steps=TEST_STEPS):
    """D1: signed mean relative energy change along the rollout vs n * b_rel, base cell + separable."""
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 1.9), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.1]))
    pts = []
    for ax, system in zip(axes[:3], SYSTEMS):
        for m, integ in [(m, None) for m in BASE_MODELS] + [(m, "leapfrog") for m in SEP_MODELS]:
            k = key(system, m, integ, dt)
            sgn = cache.get(f"sgn|{k}")
            rows = arm_rows(fr, system, m, integ=integ)
            if sgn is None or not rows:
                continue
            b = by_seed(rows, lambda r: r["b"])
            n = np.arange(sgn.shape[1])
            ax.plot(n, np.median(sgn, 0), color=color(m), lw=1, ls="-" if integ is None else "--")
            ax.plot(n, np.median(b) * n, color=color(m), lw=0.6, ls=":")
            for s in range(len(b)):
                pts.append((system, m, b[s] * n_steps, sgn[s, -1]))
        ax.axhline(0, color=MUTED, lw=0.5)
        ax.set_yscale("symlog", linthresh=1e-4)
        ax.set_title(SYS_TITLE[system], fontsize=7)
        ax.set_xlabel("step n")
    axes[0].set_ylabel("mean $\\Delta E/E_0$")
    ax = axes[3]
    for system, mk in zip(SYSTEMS, ("o", "s", "^")):
        for m in BASE_MODELS + SEP_MODELS:
            p = np.array([(x, y) for s, mm, x, y in pts if s == system and mm == m])
            if len(p):
                ax.scatter(p[:, 0], p[:, 1], s=6, marker=mk, color=color(m), alpha=0.6, linewidths=0)
    lim = 2.0
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, ls=":", lw=0.8)
    tk = [-1, -1e-2, 0, 1e-2, 1]
    tl = ["$-1$", "$-10^{-2}$", "0", "$10^{-2}$", "1"]
    for setter, tick in ((ax.set_xscale, ax.set_xticks), (ax.set_yscale, ax.set_yticks)):
        setter("symlog", linthresh=1e-4)
        tick(tk, tl, fontsize=5.5)
    ax.minorticks_off()
    ax.tick_params(axis="x", labelrotation=45)
    ax.set_xlabel("predicted 1,000 $b_{rel}$")
    ax.set_ylabel("observed at step 1,000")
    ax.set_title("all seeds (marker = system)", fontsize=7)
    _note(fig, 0.5, -0.14, "Diagnostic D1 (exploratory). Solid: RK4/B1 base cell, dashed: separable models "
             "(leapfrog); thin dotted line of the same colour: $n\\cdot b_{rel}$ with $b_{rel}$ measured from one step "
             "on test states. $\\Delta t$ = 0.1, median over seeds of the mean over 100 ICs.", ha="center", color=MUTED,
             fontsize=6.3, wrap=True)
    hs = [plt.Line2D([], [], color=color(m), ls=ls, lw=1, label=lab) for m, ls, lab in
          (("M1", "-", "B1, M1"), ("M2", "-", "M2"), ("M3", "-", "M3"), ("M2s", "--", "M2-s"), ("M3s", "--", "M3-s"))]
    hs.append(plt.Line2D([], [], color=MUTED, ls=":", lw=0.8, label="$n\\cdot b_{rel}$"))
    hs += [plt.Line2D([], [], color=MUTED, marker=mk, ls="none", ms=3, label=s.upper())
           for s, mk in zip(SYSTEMS, ("o", "s", "^"))]
    fig.tight_layout()
    fig.legend(handles=hs, loc="upper center", ncol=9, bbox_to_anchor=(0.5, 0.02), fontsize=5.8, columnspacing=1.2,
               handletextpad=0.5)
    return save(fig, out, "rep_fig_d1_cumulative_bias")


# ---------------------------------------------------------------- figure: H2a + H2b combined

def fig_h2(fr, verdicts, out: Path, col=False):
    if col:
        fig, axes = plt.subplots(2, 2, figsize=(COLW, 3.9))
        axes = axes.ravel()
    else:
        fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.0), gridspec_kw=dict(width_ratios=[1.15, 1.15, 1.1, 1.2]))
    # A: VPT ladder per system; B: drift ladder per system
    for ax, (fn, ylab, title) in zip(axes[:2], ((vpt_of, "VPT (time units)", "A. trajectory (VPT)"),
                                               (log_drift, "log$_{10}$ final drift", "B. energy (drift)"))):
        for j, system in enumerate(SYSTEMS):
            for x, m in enumerate(("M1", "M2", "M3")):
                ci = arm_ci(arm_rows(fr, system, m), fn)
                if ci:
                    errbar(ax, j * 4 + x, ci, m)
        ax.set_xticks([1, 5, 9], ["S1", "S2", "S3"])
        ax.set_xlim(-1, 11)
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=7)
    # C: r with CIs
    ax = axes[2]
    y = 0
    labels = []
    for system in SYSTEMS:
        for metric, mk in (("vpt", "o"), ("log10_drift_final", "s")):
            v = F._verdict(verdicts, "H2a", f"{system}/{metric}")
            if v and v.get("estimate") is not None and np.isfinite(v["estimate"]):
                est, (lo, hi) = v["estimate"], v["ci"]
                ax.errorbar([est], [y], xerr=[[est - max(lo, -1.5)], [hi - est]], fmt=mk, color=INK, ms=3.5,
                            elinewidth=1, markerfacecolor=INK if metric == "vpt" else SURFACE)
            else:
                ax.text(-0.9, y, "n/a: VPT capped", fontsize=5.3, color=MUTED, va="center")
            labels.append(f"{system.upper()} {'VPT' if metric == 'vpt' else 'drift'}")
            y += 1
    ax.axvline(0.5, color="#f47230", ls="--", lw=0.8)
    ax.axvline(1.0, color=MUTED, ls=":", lw=0.8)
    ax.set_yticks(range(len(labels)), labels, fontsize=5.5)
    ax.invert_yaxis()
    ax.set_xlim(-1.0, 1.3)
    ax.set_xlabel("r (share of M1$\\to$M3 gap)")
    ax.set_title("C. H2a: r, pass > 0.5", fontsize=7)
    # D: separable models, every seed + mean CI
    ax = axes[3]
    for j, system in enumerate(SYSTEMS):
        models = ("M2s", "M3s", "G3") if system == "s3" else ("M2s", "M3s")
        for x, m in enumerate(models):
            rows = arm_rows(fr, system, m, integ="leapfrog")
            if not rows:
                continue
            vals = by_seed(rows, log_drift)
            xx = j * 4 + x
            ax.scatter(xx + np.linspace(-0.2, 0.2, len(vals)), vals, s=3, color=color(m), alpha=0.5, linewidths=0)
            errbar(ax, xx, bootstrap_ci(vals), m)
    ax.set_xticks([0.5, 4.5, 9], ["S1", "S2", "S3"])
    ax.set_ylabel("log$_{10}$ final drift")
    v = F._verdict(verdicts, "H2b", "s3")
    ax.set_title("D. H2b, leapfrog" + (f"\nS3 gap {v['estimate']:.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]"
                                       if v and v.get("ci") else ""), fontsize=6.5)
    hs = F.model_handles(("M1", "M2", "M3", "M2s", "M3s", "G3"))
    if col:
        fig.legend(handles=hs, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), fontsize=6)
        fig.tight_layout(rect=(0, 0.09, 1, 1))
        return save(fig, out, "rep_fig5_h2_col")
    fig.legend(handles=hs, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.12), fontsize=5.8)
    _note(fig, 0.5, -0.19, "A-C: base cell (RK4, $\\Delta t$ 0.1, K 1). C: filled = VPT, open = drift; dashed = pass "
             "threshold, dotted = M2 closes the whole gap. D: Leapfrog, $\\Delta t$ 0.1; dots = seeds, marker = mean, "
             "95% CI.", ha="center", color=MUTED, fontsize=6.2)
    fig.tight_layout()
    return save(fig, out, "rep_fig5_h2")


# ---------------------------------------------------------------- figure: H1 forest + H5b paired

H1_CLASSES = ("B1", "M1", "M2", "M3", "M3s", "G3")


def h5b_pairs(mr, system):
    """Per seed, mean over runs of the metric for the |b_val| pick and the val_loss pick (as _h5b)."""
    from collections import defaultdict
    from whydrift.analysis.hypotheses import capped, neg_log_drift, vpt
    runs = defaultdict(lambda: defaultdict(list))
    for r in select(mr, system=system):
        runs[r["run_id"]][int(r["seed"])].append(r)
    cb, cl = [], []
    for run, seeds in runs.items():
        for s, cks in seeds.items():
            cb.append((s, min(cks, key=lambda r: abs(r["b_val"]) if np.isfinite(r["b_val"]) else np.inf)))
            cl.append((s, min(cks, key=lambda r: r["val_loss"] if np.isfinite(r["val_loss"]) else np.inf)))
    use_drift = capped([r for _, r in cb]) and capped([r for _, r in cl])
    fn = neg_log_drift if use_drift else vpt
    seeds = sorted({s for s, _ in cb})
    a = np.array([np.mean([fn(r) for s2, r in cl if s2 == s]) for s in seeds])
    b = np.array([np.mean([fn(r) for s2, r in cb if s2 == s]) for s in seeds])
    return a, b, ("$-$log$_{10}$ drift" if use_drift else "VPT")


def fig_h1_h5b(fr, mr, verdicts, out: Path):
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.3), gridspec_kw=dict(width_ratios=[1.5, 1, 1, 1]))
    ax = axes[0]
    y, labels, ys = 0, [], []
    for system in SYSTEMS:
        for m in H1_CLASSES:
            v = F._verdict(verdicts, "H1", f"{system}/{m}")
            if not v or v.get("estimate") is None:
                continue
            est, (lo, hi) = v["estimate"], v["ci"]
            ax.errorbar([est], [y], xerr=[[est - lo], [hi - est]], fmt=MARKER[m], color=color(m), ms=3,
                        elinewidth=1, markerfacecolor=color(m) if v["metric"] == "vpt" else SURFACE)
            labels.append(f"{system.upper()} {m}")
            ys.append(y)
            y += 1
        y += 0.6
    ax.set_yticks(ys, labels, fontsize=5)
    ax.axvspan(-0.5, 0.5, color="#e6f7f2", zorder=0)
    ax.axvline(0, color=MUTED, lw=0.5)
    ax.invert_yaxis()
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("Spearman $\\rho$(one-step MSE, long-run)")
    ax.set_title("A. H1 within class\n(pass: CI inside the band)", fontsize=6.5)
    for ax, system in zip(axes[1:], SYSTEMS):
        a, b, lab = h5b_pairs(mr, system)
        for s in range(len(a)):
            ax.plot([0, 1], [a[s], b[s]], color=MUTED, lw=0.6, alpha=0.8)
        ax.scatter(np.zeros_like(a), a, s=8, color="#8c8c8c", zorder=3)
        ax.scatter(np.ones_like(b), b, s=8, color="#00b894", zorder=3)
        ax.set_xticks([0, 1], ["val_loss\npick", "|b$_{val}$|\npick"], fontsize=6)
        ax.set_xlim(-0.4, 1.4)
        v = F._verdict(verdicts, "H5", f"{system}/(b)")
        d = f"\n$\\Delta$ = {v['estimate']:.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]" if v else ""
        ax.set_title(f"{'B. H5b, ' if system == 's1' else ''}{system.upper()}{d}", fontsize=6)
        ax.set_ylabel(lab, fontsize=6.5)
    _note(fig, 0.5, -0.12, "A: filled = VPT, open = final drift (VPT capped); 95% CI over seeds. B: one line = one seed "
             "(mean over that seed's runs); $\\Delta$ = |b|-pick minus val_loss-pick, paired bootstrap; pass if above 0.",
             ha="center", color=MUTED, fontsize=6.2)
    fig.tight_layout()
    return save(fig, out, "rep_fig6_h1_h5b")


def _positions(labels):
    return labels


# ---------------------------------------------------------------- figure: H4 energy vs time

def _h4_legend():
    return [plt.Line2D([], [], color=color("M3s"), marker="s", ls="-", label="M3-s RK4"),
            plt.Line2D([], [], color=color("M3s"), marker="s", ls="--", markerfacecolor=SURFACE, label="M3-s leapfrog"),
            plt.Line2D([], [], color=color("G3"), marker="^", ls="--", markerfacecolor=SURFACE, label="G3 leapfrog"),
            plt.Line2D([], [], color=color("B0"), marker="x", ls="-", label="B0 RK4"),
            plt.Line2D([], [], color=color("B0"), marker="x", ls="--", label="B0 leapfrog")]


def _h4_dt_panel(ax, cache, system, verdicts, xlabel=True, t_common=50):
    """log10 median drift at the common time t_common against dt (M3-s, G3, B0; RK4 filled, leapfrog open)."""
    for m, integ, ls in (("M3s", "rk4", "-"), ("M3s", "leapfrog", "--"), ("G3", "leapfrog", "--"),
                         ("B0", "rk4", "-"), ("B0", "leapfrog", "--")):
        if m == "G3" and system != "s3":
            continue
        xs, ys = [], []
        for dt in DTS:
            c = cache.get(f"drift|{key(system, m, integ, dt)}")
            if c is None:
                continue
            v = np.median(c[:, int(round(t_common / dt))])
            if np.isfinite(v) and v < DRIFT_CLIP[1]:
                xs.append(dt)
                ys.append(np.log10(max(v, DRIFT_CLIP[0])))
        ax.plot(xs, ys, color=color(m), ls=ls, marker=MARKER[m], ms=3,
                markerfacecolor=color(m) if integ == "rk4" else SURFACE, lw=1)
    ax.set_xscale("log")
    ax.set_xticks(DTS, [f"{d:g}" for d in DTS])
    ax.minorticks_off()
    v = F._verdict(verdicts, "H4", system)
    st = v.get("dt_star", {}) if v else {}
    ax.set_title(f"{SYS_TITLE[system]}\n$\\Delta t^*$ RK4 {st.get('rk4')}, LF {st.get('leapfrog')}", fontsize=6.3)
    ax.set_ylabel(f"log$_{{10}}$ drift at t = {t_common}", fontsize=6.5)
    if xlabel:
        ax.set_xlabel("$\\Delta t$")


def fig_h4_compact(cache: dict, verdicts, out: Path, col=False):
    if col:  # one column of the two-column report: 2 x 2, the fourth cell holds the legend
        fig, axes = plt.subplots(2, 2, figsize=(COLW, 3.0))
        axes = axes.ravel()
        for j, (ax, system) in enumerate(zip(axes[:3], SYSTEMS)):
            _h4_dt_panel(ax, cache, system, verdicts, xlabel=j >= 1)
            if j % 2:
                ax.set_ylabel("")
        axes[3].axis("off")
        axes[3].legend(handles=_h4_legend(), loc="center", ncol=1, fontsize=5.8, frameon=False)
        fig.tight_layout()
        return save(fig, out, "rep_fig7b_h4_compact_col")
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.75))
    for j, (ax, system) in enumerate(zip(axes, SYSTEMS)):
        _h4_dt_panel(ax, cache, system, verdicts)
        if j:
            ax.set_ylabel("")
    fig.legend(handles=_h4_legend(), loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.1), fontsize=5.8)
    fig.tight_layout()
    return save(fig, out, "rep_fig7b_h4_compact")


def fig_h4_time(cache: dict, fr, oracle, verdicts, out: Path):
    fig = plt.figure(figsize=(WIDTH, 4.3))
    gs = fig.add_gridspec(3, 3, width_ratios=[1, 1, 1.05], hspace=0.85, wspace=0.62, top=0.93, bottom=0.15)
    for i, system in enumerate(SYSTEMS):
        axs = []
        for j, integ in enumerate(("rk4", "leapfrog")):
            ax = fig.add_subplot(gs[i, j], sharey=axs[0] if axs else None)
            axs.append(ax)
            for dt in DTS:
                k = key(system, "M3s", integ, dt)
                c = cache.get(f"drift|{k}")
                if c is None:
                    continue
                c = np.clip(c, *DRIFT_CLIP)
                t = np.arange(c.shape[1]) * dt
                ax.plot(t[1:], np.median(c, 0)[1:], color=DT_COLOR[dt], lw=0.8, label=f"$\\Delta t$ {dt:g}")
                ax.fill_between(t[1:], c.min(0)[1:], c.max(0)[1:], color=DT_COLOR[dt], alpha=0.15, lw=0)
                o = cache.get(f"drift|{key(system, 'B0', integ, dt)}")
                if o is not None:
                    o = o[0]
                    ok = np.isfinite(o) & (o < DRIFT_CLIP[1])
                    ax.plot(t[1:][ok[1:]], o[1:][ok[1:]], color=DT_COLOR[dt], ls=":", lw=0.7)
                ra = cache.get(f"runaway|{k}")
                if ra is not None and ra.max() > 0:
                    ax.text(0.03, 0.05, f"$\\Delta t$ {dt:g}: {ra.min()}-{ra.max()} ICs run away",
                            transform=ax.transAxes, ha="left", va="bottom", fontsize=5, color=DT_COLOR[dt])
            ax.set_yscale("log")
            ax.set_xlim(0, 400)
            ax.set_title(f"{system.upper()}, M3-s {'RK4' if integ == 'rk4' else 'leapfrog'}", fontsize=6.5,
                         loc="left")
            if j == 0:
                ax.set_ylabel("median |$\\Delta E$|/$E_0$", fontsize=6.5)
            if i == 2:
                ax.set_xlabel("time")
            if i == 0 and j == 0:
                ax.legend(fontsize=5, loc="lower right", ncol=2)
        _h4_dt_panel(fig.add_subplot(gs[i, 2]), cache, system, verdicts, xlabel=i == 2)
    hs = [plt.Line2D([], [], color=color("M3s"), marker="s", ls="-", label="M3-s RK4"),
          plt.Line2D([], [], color=color("M3s"), marker="s", ls="--", markerfacecolor=SURFACE, label="M3-s leapfrog"),
          plt.Line2D([], [], color=color("G3"), marker="^", ls="--", markerfacecolor=SURFACE, label="G3 leapfrog"),
          plt.Line2D([], [], color=color("B0"), marker="x", ls="-", label="B0 RK4"),
          plt.Line2D([], [], color=color("B0"), marker="x", ls="--", label="B0 leapfrog")]
    fig.legend(handles=hs, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0), fontsize=5.8)
    _note(fig, 0.5, -0.03, "H4. Left, centre: relative energy drift of M3-s, median over 100 ICs (line: median over 10 "
             "seeds, band: seed range; dotted: B0 oracle at the same $\\Delta t$). 1,000 steps at every $\\Delta t$, so "
             "the curves end at t = 50, 100, 200, 400. Right: drift at the common time t = 50.", ha="center",
             color=MUTED, fontsize=6.2, wrap=True)
    return save(fig, out, "rep_fig7_h4_time")


# ---------------------------------------------------------------- figure: OOD

def fig_ood_full(cache: dict, fr, rows, data_dir: str, out: Path, dt=0.1, col=False):
    if col:
        fig, axes = plt.subplots(2, 2, figsize=(COLW, 3.2))
        axes = axes.ravel()
    else:
        fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 1.9), gridspec_kw=dict(width_ratios=[1, 1, 1.1, 1.3]))
    ax = axes[0]
    for split, c in (("train", "#257de0"), ("test", "#00b894"), ("test_ood", "#f47230")):
        e = load_split("s2", split, data_dir)["energy"][:, 0]
        ax.hist(e, bins=np.linspace(0, 2, 41), color=c, alpha=0.6, label=split, density=True)
    ax.axvline(2, color=INK, ls="--", lw=0.8)
    ax.set_xlabel("initial energy E")
    ax.set_yticks([])
    ax.legend(fontsize=5.5, loc="upper left")
    ax.set_title("A. energy coverage", fontsize=7)
    # B: per-IC VPT vs energy (test and OOD) for M3, M1 and B0
    ax = axes[1]
    e_test = load_split("s2", "test", data_dir)["energy"][:, 0]
    e_ood = load_split("s2", "test_ood", data_dir)["energy"][:, 0]
    for m in ("M1", "M3", "B0"):
        kt = f"vpt_ic|{key('s2', m, None if m != 'B0' else 'rk4', 0.1)}"
        if kt in cache and f"oodvpt|{m}" in cache:
            ax.scatter(np.r_[e_test, e_ood], np.r_[cache[kt], cache[f"oodvpt|{m}"]], s=3, color=F.color(m),
                       marker=MARKER[m] if m != "B0" else "x", alpha=0.6, linewidths=0.5 if m == "B0" else 0,
                       label=m)
    ax.axvline(1.6, color=MUTED, ls=":", lw=0.8)
    ax.set_xlabel("initial energy E")
    ax.set_ylabel("VPT per IC")
    ax.legend(fontsize=5.5, loc="lower left")
    ax.set_title("B. VPT vs energy", fontsize=7)
    # C: drift ID vs OOD arms (from metrics)
    ax = axes[2]
    ood = final_rows([r for r in rows if r["model"] != "B0" and r["split"] == "test_ood"
                      and r["rollout_integrator_eval"] == r["rollout_integrator"]])
    for x, (m, integ) in enumerate(F.OOD_MODELS):
        a = arm_ci(arm_rows(fr, "s2", m, integ=integ), log_drift)
        b = arm_ci(arm_rows(ood, "s2", m, integ=integ), log_drift)
        if a and b:
            errbar(ax, x - 0.15, a, m, filled=True)
            errbar(ax, x + 0.15, b, m, filled=False)
    ax.set_xticks(range(len(F.OOD_MODELS)), [m for m, _ in F.OOD_MODELS], fontsize=5.5)
    ax.set_ylabel("log$_{10}$ final drift")
    ax.set_title("C. drift: ID (filled) vs OOD", fontsize=7)
    # D: q(t) near the separatrix
    ax = axes[3]
    ref = cache.get("oodref")
    if ref is not None:
        t = np.arange(ref.shape[0]) * dt
        ax.plot(t, ref[:, 0], color=F.color("B0"), lw=2, alpha=0.5, label="reference")
        tr = cache.get("oodtraj|M3")
        if tr is not None:
            ax.plot(t, tr[:, 0], color=color("M3"), lw=0.7, label="M3")
        ax.set_xlim(0, 60)
        ax.set_xlabel("time")
        ax.set_ylabel("q (angle)")
        ax.set_ylim(-3.6, 4.6)
        ax.legend(fontsize=5.5, loc="upper right", ncol=2)
    ax.set_title("D. highest-energy OOD IC", fontsize=7)
    _note(fig, 0.5, -0.12, "S2 pendulum, base cell ($\\Delta t$ 0.1). OOD = E $\\in$ [1.7, 1.95], swings of 134-162$^\\circ$, "
             "never seen in training (E $\\leq$ 1.6). Energy stays conserved; the timing of the swing does not.",
             ha="center", color=MUTED, fontsize=6.3)
    fig.tight_layout()
    return save(fig, out, "rep_fig8_ood" + ("_col" if col else ""))


# ---------------------------------------------------------------- figure: D2 Jacobian asymmetry

def fig_jacobian(cache: dict, out: Path, fr):
    models = [m for m in ("M2s", "M3s", "G3") if f"jac_rel|{m}" in cache]
    if not models:
        return []
    fig = plt.figure(figsize=(WIDTH, 1.9))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 0.06, 0.55, 1.3], wspace=0.3)  # column 3: room for labels
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 4])]
    cax = fig.add_subplot(gs[0, 2])
    vmax = max(cache[f"jac_C|{m}"].max() for m in ("M2s",) if f"jac_C|{m}" in cache)
    for ax, m in zip(axes[:2], ("M2s", "M3s")):
        if f"jac_C|{m}" not in cache:
            continue
        im = ax.imshow(cache[f"jac_C|{m}"], cmap="Oranges", vmin=0, vmax=vmax)
        ax.set_title(f"{m[:2]}-s: mean |J $-$ J$^\\top$|", fontsize=7)
        ax.set_xticks(range(8), range(1, 9), fontsize=5)
        ax.set_yticks(range(8), range(1, 9), fontsize=5)
        ax.grid(False)
    fig.colorbar(im, cax=cax)
    cax.tick_params(labelsize=5)
    ax = axes[2]
    for x, m in enumerate(models):
        rel = cache[f"jac_rel|{m}"]
        rows = arm_rows(fr, "s3", m, integ="leapfrog")
        drift = by_seed(rows, log_drift) if rows else np.full_like(rel, np.nan)
        ax.scatter(np.log10(np.maximum(rel, 1e-17)), drift, s=10, color=color(m), marker=MARKER[m], label=m.replace("s", "-s"))
    ax.set_xlabel("log$_{10}$ ||J$-$J$^\\top$||/||J||")
    ax.set_ylabel("log$_{10}$ final drift")
    ax.legend(fontsize=5.5)
    ax.set_title("per seed, S3 leapfrog", fontsize=7)
    _note(fig, 0.5, -0.12, "Diagnostic D2 (exploratory). Force Jacobian J = $\\partial a_\\theta/\\partial q$ on 500 "
             "test positions. A force derived from a potential has J = J$^\\top$ (zero up to round-off for M3-s, G3); "
             "M2-s's force is not conservative, and it drifts more.", ha="center", color=MUTED, fontsize=6.3)
    return save(fig, out, "rep_fig_d2_jacobian")


# ---------------------------------------------------------------- appendix figures

def fig_training(runs: Path, fr, out: Path):
    import csv
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.2), sharex=True)
    for j, system in enumerate(SYSTEMS):
        for m, integ in [(m, None) for m in BASE_MODELS] + [("M3s", "leapfrog")] + ([("G3", "leapfrog")]
                                                                                    if system == "s3" else []):
            d = F.run_dir_for(runs, fr, system, m, integ=integ)
            if d is None:
                continue
            with (d / "train_log.csv").open() as fh:
                log = list(csv.DictReader(fh))
            steps = sorted({int(r["step"]) for r in log})
            for i, col in enumerate(("val_loss", "b_val")):
                v = np.array([[abs(float(r[col])) for r in log if int(r["step"]) == s] for s in steps])
                axes[i, j].plot(steps, np.median(v, 1), color=color(m), marker=MARKER[m], ms=2, lw=0.9,
                                ls="--" if m in ("B1",) or integ else "-")
        axes[0, j].set_title(SYS_TITLE[system], fontsize=7)
        for i in range(2):
            axes[i, j].set_yscale("log")
        axes[1, j].set_xlabel("update")
    axes[0, 0].set_ylabel("val_loss (one step)")
    axes[1, 0].set_ylabel("|b$_{val}$|")
    hs = F.model_handles(("B1", "M1", "M2", "M3", "M3s", "G3"), ls="-")
    fig.legend(handles=hs, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.05), fontsize=5.8)
    _note(fig, 0.5, -0.09, "Training curves at the 20 checkpoints, base cell (M3-s, G3: leapfrog). Median over 10 seeds.",
             ha="center", color=MUTED, fontsize=6.3)
    fig.tight_layout()
    return save(fig, out, "rep_figA1_training")


def fig_checkpoints(mr, out: Path, system="s3", model="M3s", integ="leapfrog"):
    rows = select(mr, system=system, model=model, integrator=integ, dt=0.1, K=1, noise_sigma=0.0)
    if not rows:
        return []
    steps = sorted({r["ckpt_step"] for r in rows})
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 1.6), sharex=True)
    for ax, (col, lab, f) in zip(axes, (("val_loss", "val_loss", abs), ("b_val", "|b$_{val}$|", abs),
                                        ("vpt", "test VPT", float), ("drift_final", "test final drift", float))):
        v = np.array([[f(r[col]) for r in rows if r["ckpt_step"] == s] for s in steps])
        for s in range(v.shape[1]):
            ax.plot(steps, v[:, s], color=color(model), lw=0.4, alpha=0.5)
        ax.plot(steps, np.median(v, 1), color=INK, lw=1)
        if col != "vpt":
            ax.set_yscale("log")
        ax.set_title(lab, fontsize=7)
        ax.set_xlabel("update", fontsize=6)
    _note(fig, 0.5, -0.14, f"{SYS_TITLE[system]}, {model} {integ}, $\\Delta t$ 0.1: all 20 checkpoints, one line per "
             "seed, black = median. Selection uses only the validation columns (left two).", ha="center", color=MUTED,
             fontsize=6.3)
    fig.tight_layout()
    return save(fig, out, "rep_figA2_checkpoints")


def fig_data(dq: dict, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.7))
    ax = axes[0]
    for system, c in zip(SYSTEMS, ("#257de0", "#f47230", "#00b894")):
        v = np.concatenate([dq[k] for k in dq if k.startswith(f"eerr|{system}|")])
        ax.hist(np.log10(np.maximum(v, 1e-17)), bins=40, color=c, alpha=0.6, label=system.upper())
    ax.axvline(-8, color=INK, ls="--", lw=0.8)
    ax.set_xlabel("log$_{10}$ max rel. energy error")
    ax.set_title("reference data quality", fontsize=7)
    ax.legend(fontsize=5.5)
    ax = axes[1]
    ax.hist(np.log10(dq["s1_exact_err"]), bins=30, color="#257de0", alpha=0.7)
    ax.set_xlabel("log$_{10}$ max |x $-$ x$_{exact}$|")
    ax.set_title("S1 vs exact solution (400 t.u.)", fontsize=7)
    ax = axes[2]
    for system, c in zip(SYSTEMS, ("#257de0", "#f47230", "#00b894")):
        for split, ls in (("train", "-"), ("test", "--")):
            e = dq[f"e0|{system}|{split}"]
            ax.hist(e, bins=12, histtype="step", color=c, ls=ls, density=True, lw=1)
    ax.set_xlabel("initial energy")
    ax.set_title("split coverage (solid train, dashed test)", fontsize=6.5)
    ax.set_yticks([])
    fig.tight_layout()
    return save(fig, out, "rep_figA3_data")


# ---------------------------------------------------------------- tables

def _fmt(x, sci=False):
    if x is None or not np.isfinite(x):
        return "--"
    return f"{x:.1e}".replace("e-0", "e-").replace("e+0", "e") if sci else f"{x:.2f}"


def observed_rows(verdicts, vv):
    """Table 4 rows; every 'observed' number is read from verdicts.json."""
    def est(h, sc, nd=2):
        v = F._verdict(verdicts, h, sc)
        if not v or v.get("estimate") is None or not np.isfinite(v["estimate"]):
            return "n/a"
        return f"{v['estimate']:.{nd}f}"

    def ci(h, sc, nd=2):
        v = F._verdict(verdicts, h, sc)
        return f"[{v['ci'][0]:.{nd}f}, {v['ci'][1]:.{nd}f}]" if v and v.get("ci") else ""

    h1 = [v for v in verdicts if v["hypothesis"] == "H1" and "/" in v["scope"] and v.get("estimate") is not None]
    absr = [v["abs_rho_upper"] for v in h1 if v["verdict"] == "FAIL"]
    passed = [v["scope"] for v in h1 if v["verdict"] == "PASS"]
    h4 = [v for v in verdicts if v["hypothesis"] == "H4" and "leapfrog" in v["scope"]]
    h4_lf_pass = sum(v["verdict"] == "PASS" for v in h4)
    h4_rk = [v for v in verdicts if v["hypothesis"] == "H4" and "rk4" in v["scope"]]
    h3 = [v for v in verdicts if v["hypothesis"] == "H3" and "/(" in v["scope"]]

    def ov(h):
        o = vv(h, "overall")
        return None if o == "--" else o

    def h1_sys(system):
        vs = [v for v in h1 if v["scope"].startswith(system + "/")] + \
             [v for v in verdicts if v["hypothesis"] == "H1" and v["scope"].startswith(system + "/")
              and v.get("estimate") is None]
        ok = [v for v in vs if v["verdict"] in ("PASS", "FAIL")]
        return f"{sum(v['verdict'] == 'PASS' for v in ok)}/{len(ok)}"

    return [
        ("H1", "$|\\rho|$(MSE, VPT) CI upper $<0.5$ within class, $\\geq 2$ of 3 systems",
         (f"failing classes: $|\\rho|$ CI upper {min(absr):.2f}--{max(absr):.2f}; passes: " if absr else "passes: ")
         + (", ".join(s.upper().replace("/", " ") for s in passed) or "none"),
         [h1_sys(s) for s in SYSTEMS], ov("H1")),
        ("H2a", "$r$ CI above 0.5 (VPT and drift)",
         f"VPT $r$: {est('H2a', 's1/vpt')}, {est('H2a', 's2/vpt')}, {est('H2a', 's3/vpt')}; drift $r$: "
         f"{est('H2a', 's1/log10_drift_final')}, {est('H2a', 's2/log10_drift_final')}, "
         f"{est('H2a', 's3/log10_drift_final')}",
         [vv("H2a", s) for s in SYSTEMS], ov("H2a")),
        ("H2b", "M2-s/M3-s CIs overlap on S1, S2; M2-s drifts more on S3",
         f"S3 gap {est('H2b', 's3')} {ci('H2b', 's3')} decades",
         [vv("H2b", s) for s in SYSTEMS], ov("H2b")),
        ("H3", "K=5 gain larger for M1, B1 than M3; noise $\\geq\\frac{1}{2}$ of it",
         f"{len(h3)} sub-tests: {sum(v['verdict'] == 'PASS' for v in h3)} pass, "
         f"{sum(v['verdict'] == 'FAIL' for v in h3)} fail, {sum(v['verdict'] == 'INCONCLUSIVE' for v in h3)} "
         "inconclusive",
         [vv("H3", s) for s in SYSTEMS], ov("H3")),
        ("H4", "leapfrog bounded at all $\\Delta t$ and RK4 drifts at $\\Delta t\\geq0.2$",
         f"RK4 drifts in {sum(v['verdict'] == 'PASS' for v in h4_rk)}/{len(h4_rk)} cells; leapfrog bounded in "
         f"{h4_lf_pass}/{len(h4)}",
         [vv("H4", s) for s in SYSTEMS], ov("H4")),
        ("H5a", "$\\rho(|b|,\\text{drift})-\\rho(\\text{MSE},\\text{drift})$ CI $>0$",
         " / ".join(est("H5", f"{s}/(a)") for s in SYSTEMS),
         [vv("H5", f"{s}/(a)") for s in SYSTEMS], None),
        ("H5b", "$|b_{val}|$-chosen checkpoint better (paired)",
         " / ".join(est("H5", f"{s}/(b)", 3 if s != "s3" else 1) for s in SYSTEMS),
         [vv("H5", f"{s}/(b)") for s in SYSTEMS], None)]


def tables(fr, oracle, verdicts, meta, out: Path) -> dict:
    """LaTeX snippets (report/tables/*.tex) and a markdown copy (returned)."""
    out.mkdir(parents=True, exist_ok=True)
    md = {}
    # T1 systems and data
    lines = [r"\begin{tabular}{lccc}", r"\toprule", r" & S1 mass-spring & S2 pendulum & S3 $\beta$-FPUT chain\\",
             r"\midrule"]
    ss = [meta[s]["splits"] for s in SYSTEMS]
    rowsT1 = [("Degrees of freedom / state dim.", ["1 / 2", "1 / 2", "8 / 16"]),
              ("Dynamics", ["linear", "nonlinear", "nonlinear, coupled"]),
              ("Energy range (train, val, test)", [f"[{s['train']['e_range'][0]:g}, {s['train']['e_range'][1]:g}]"
                                                   for s in ss]),
              ("Out-of-range test", ["--", "[1.7, 1.95] (100)", "--"]),
              ("Trajectories train / val / test", [f"{s['train']['n']} / {s['val']['n']} / {s['test']['n']}"
                                                   for s in ss]),
              ("Length train, val / test (time units)", [f"{s['train']['time']:g} / {s['test']['time']:g}"
                                                         for s in ss]),
              ("Rejected (energy error $>10^{-8}$)", [str(sum(v['n_rejected'] for v in s.values())) for s in ss]),
              ("Reference solver", ["DOP853, rtol = atol = $10^{-12}$"] * 3),
              ("Stored every / rollout $\\Delta t$", ["0.05 / 0.05, 0.1, 0.2, 0.4"] * 3)]
    for name, vals in rowsT1:
        if name == "Reference solver":
            lines.append(f"{name} & \\multicolumn{{3}}{{c}}{{{vals[0]}}}\\\\")
        elif name.startswith("Stored"):
            lines.append(f"{name} & \\multicolumn{{3}}{{c}}{{{vals[0]}}}\\\\")
        else:
            lines.append(f"{name} & " + " & ".join(vals) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "t1_systems.tex").write_text("\n".join(lines) + "\n")
    md["T1"] = rowsT1
    # T2 models
    np_of = {}
    for r in fr:
        np_of.setdefault((r["model"], r["system"]), int(r["n_params"]))
    T2 = [("B1", "state change $x_{t+1}-x_t$", "no", "no", "no", "--"),
          ("M1", "vector field $f_\\theta(q,p)$", "no", "no", "no", "no"),
          ("M2", "acceleration $g_\\theta(q,p)$", "yes", "no", "no", "no"),
          ("M2-s", "acceleration $g_\\theta(q)$", "yes", "S1/S2 only$^a$", "no", "yes"),
          ("M3", "energy $H_\\theta(q,p)$", "no$^b$", "HNN", "no", "no"),
          ("M3-s", "potential $V_\\theta(q)$", "yes", "yes", "no", "yes"),
          ("G3", "bond potential $V_\\theta(r)$", "yes", "yes", "yes", "yes")]
    lines = [r"\begin{tabular}{llccccr}", r"\toprule",
             r"Model & learns & $\dot q=p$ fixed & conservative & local bonds & leapfrog & params S1,S2 / S3\\",
             r"\midrule"]
    for m, learns, kin, cons, loc, lf in T2:
        mk = m.replace("-", "")
        p12 = np_of.get((mk, "s1"))
        p3 = np_of.get((mk, "s3"))
        ps = f"{p12:,} / {p3:,}" if p12 and p3 else (f"-- / {p3:,}" if p3 else "--")
        lines.append(f"{m} & {learns} & {kin} & {cons} & {loc} & {lf} & {ps}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "t2_models.tex").write_text("\n".join(lines) + "\n")
    # T2 compact: one column of a two-column report ("local bonds" = G3 only, said in the caption)
    short = {"B1": "$\\Delta x$ per step", "M1": "$f_\\theta(q,p)$", "M2": "$g_\\theta(q,p)$",
             "M2-s": "$g_\\theta(q)$", "M3": "$H_\\theta(q,p)$", "M3-s": "$V_\\theta(q)$",
             "G3": "$V_\\theta(r)$ per bond"}
    lines = [r"\begin{tabular}{@{}llcccr@{}}", r"\toprule",
             r"Model & learns & $\dot q{=}p$ & cons. & LF & params\\", r"\midrule"]
    for m, learns, kin, cons, loc, lf in T2:
        mk = m.replace("-", "")
        p12, p3 = np_of.get((mk, "s1")), np_of.get((mk, "s3"))
        ps = f"{p12:,} / {p3:,}" if p12 and p3 else (f"-- / {p3:,}" if p3 else "--")
        lines.append(f"{m} & {short[m]} & {kin} & {cons.replace(' only', '')} & {lf} & {ps}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "t2c_models.tex").write_text("\n".join(lines) + "\n")
    md["T2"] = T2
    # T3 base-cell performance
    lines = [r"\begin{tabular}{llrcccc}", r"\toprule",
             r"System & Model & Params & one-step MSE $\downarrow$ & $|b_{rel}|$ $\downarrow$ & "
             r"$\log_{10}$ drift $\downarrow$ & VPT $\uparrow$\\", r"\midrule"]
    T3 = []
    for system in SYSTEMS:
        cells = [("B0", "rk4")] + [(m, None) for m in BASE_MODELS] + [(m, "leapfrog") for m in SEP_MODELS] + \
                ([("G3", "leapfrog")] if system == "s3" else [])
        stats = {}
        for m, integ in cells:
            if m == "B0":
                r = select(oracle, system=system, integrator="rk4", dt=0.1)
                if r:
                    r = r[0]
                    stats[m] = (None, r["mse_1step"], abs(r["b"]), np.log10(max(r["drift_final"], 1e-16)), r["vpt"],
                                None)
                continue
            rows = arm_rows(fr, system, m, integ=integ)
            if not rows:
                continue
            dci = bootstrap_ci(by_seed(rows, log_drift))
            stats[m] = (int(rows[0]["n_params"]), np.mean(by_seed(rows, lambda r: r["mse_1step"])),
                        np.mean(by_seed(rows, lambda r: abs(r["b"]))), dci[0], np.mean(by_seed(rows, vpt_of)), dci)
        learned = [m for m in stats if m != "B0"]
        best = {i: (min if i in (1, 2, 3) else max)(learned, key=lambda m: stats[m][i]) for i in (1, 2, 3, 4)}
        first = True
        for m, integ in cells:
            if m not in stats:
                continue
            p, mse, b, d, v, _ = stats[m]
            cell = [_fmt(mse, True), _fmt(b, True), _fmt(d), f"{v:.1f}"]
            if m != "B0":
                shown = lambda mm: [_fmt(stats[mm][1], True), _fmt(stats[mm][2], True), _fmt(stats[mm][3]),
                                    f"{stats[mm][4]:.1f}"]  # noqa: E731
                cell = [f"\\textbf{{{c}}}" if c == shown(best[i + 1])[i] else c for i, c in enumerate(cell)]
            name = {"M2s": "M2-s (LF)", "M3s": "M3-s (LF)", "G3": "G3 (LF)", "B0": "\\textit{B0 oracle}"}.get(m, m)
            lines.append(f"{system.upper() if first else ''} & {name} & {f'{p:,}' if p else '--'} & " +
                         " & ".join(cell) + r"\\")
            T3.append((system, m, p, mse, b, d, v))
            first = False
        lines.append(r"\midrule" if system != "s3" else r"\bottomrule")
    lines.append(r"\end{tabular}")
    # T3 compact: log drift and VPT per system, one row per model (main text)
    by = {(sy, m): (d, v) for sy, m, p_, mse, b, d, v in T3}
    order = ["B0", "B1", "M1", "M2", "M3", "M2s", "M3s", "G3"]
    lines_c = [r"\begin{tabular}{@{}l" + "rr" * 3 + "@{}}", r"\toprule",
               r"& \multicolumn{2}{c}{S1} & \multicolumn{2}{c}{S2} & \multicolumn{2}{c}{S3}\\",
               r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
               r"Model" + r" & drift$\downarrow$ & VPT$\uparrow$" * 3 + r"\\", r"\midrule"]
    for m in order:
        cells = []
        for sy in SYSTEMS:
            if (sy, m) not in by:
                cells += ["--", "--"]
                continue
            d, v = by[(sy, m)]
            learned = [mm for (s2, mm) in by if s2 == sy and mm != "B0"]
            bd = m != "B0" and f"{d:.2f}" == f"{min(by[(sy, mm)][0] for mm in learned):.2f}"
            bv = m != "B0" and f"{v:.1f}" == f"{max(by[(sy, mm)][1] for mm in learned):.1f}"
            cells += [f"\\textbf{{{d:.2f}}}" if bd else f"{d:.2f}", f"\\textbf{{{v:.1f}}}" if bv else f"{v:.1f}"]
        name = {"M2s": "M2-s (LF)", "M3s": "M3-s (LF)", "G3": "G3 (LF)", "B0": "\\textit{B0 oracle}"}.get(m, m)
        lines_c.append(f"{name} & " + " & ".join(cells) + r"\\")
        if m == "B0":
            lines_c.append(r"\midrule")
    lines_c += [r"\bottomrule", r"\end{tabular}"]
    # T3 wide: every T3 metric with the systems side by side (two-column reports, one table*)
    full = {(sy, m): (mse, b, d, v) for sy, m, p_, mse, b, d, v in T3}
    fmts = [lambda x: _fmt(x, True), lambda x: _fmt(x, True), lambda x: f"{x:.2f}", lambda x: f"{x:.1f}"]
    lines_w = [r"\begin{tabular}{l" + "rrrr" * 3 + "}", r"\toprule",
               r"& \multicolumn{4}{c}{S1 mass--spring} & \multicolumn{4}{c}{S2 pendulum} & "
               r"\multicolumn{4}{c}{S3 $\beta$-FPUT chain}\\",
               r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}",
               r"Model" + r" & MSE$\downarrow$ & $|b_{\mathrm{rel}}|\downarrow$ & drift$\downarrow$ & VPT$\uparrow$" * 3
               + r"\\",
               r"\midrule"]
    for m in order:
        cells = []
        for sy in SYSTEMS:
            if (sy, m) not in full:
                cells += ["--"] * 4
                continue
            learned = [mm for (s2, mm) in full if s2 == sy and mm != "B0"]
            for i, f in enumerate(fmts):
                txt = f(full[(sy, m)][i])
                pick = min if i < 3 else max
                best_txt = f(pick(full[(sy, mm)][i] for mm in learned))
                cells.append(f"\\textbf{{{txt}}}" if m != "B0" and txt == best_txt else txt)
        name = {"M2s": "M2-s (LF)", "M3s": "M3-s (LF)", "G3": "G3 (LF)", "B0": "\\textit{B0 oracle}"}.get(m, m)
        lines_w.append(f"{name} & " + " & ".join(cells) + r"\\")
        if m == "B0":
            lines_w.append(r"\midrule")
    lines_w += [r"\bottomrule", r"\end{tabular}"]
    (out / "t3w_performance.tex").write_text(tex_minus("\n".join(lines_w)) + "\n")
    (out / "t3c_performance.tex").write_text(tex_minus("\n".join(lines_c)) + "\n")
    (out / "t3_performance.tex").write_text(tex_minus("\n".join(lines)) + "\n")
    md["T3"] = T3
    # T4 hypotheses
    def vv(h, sc):
        v = F._verdict(verdicts, h, sc)
        return v.get("verdict", "--") if v else "--"
    T4 = observed_rows(verdicts, vv)
    for i, row in enumerate(T4):
        if row[4] is None:
            sv = row[3]
            ov = "PASS" if all(x == "PASS" for x in sv if x != "INCONCLUSIVE") and "PASS" in sv else \
                ("FAIL" if "FAIL" in sv else "INCONCLUSIVE")
            T4[i] = row[:4] + (ov,)
    lines = [r"\begin{tabular}{p{0.7cm}p{5.6cm}p{5.6cm}ccc>{\bfseries}c}", r"\toprule",
             r"& Pass rule (frozen) & Observed & S1 & S2 & S3 & Verdict\\", r"\midrule"]
    for h, rule, obs, sv, ov in T4:
        lines.append(f"{h} & {rule} & {obs} & " + " & ".join({"PASS": "pass", "FAIL": "fail", "INCONCLUSIVE": "inc."}.get(x, x) for x in sv) + f" & {ov}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "t4_hypotheses.tex").write_text(tex_minus("\n".join(lines)) + "\n")
    # T4 compact: one column (rule and verdicts; the observed values are in the text and in t4)
    lines = [r"\begin{tabular}{@{}p{0.55cm}p{3.55cm}ccc>{\bfseries}c@{}}", r"\toprule",
             r"& Pass rule (frozen) & S1 & S2 & S3 & All\\", r"\midrule"]
    for h, rule, obs, sv, ov in T4:
        lines.append(f"{h} & {rule} & " + " & ".join({"PASS": "pass", "FAIL": "fail", "INCONCLUSIVE": "inc."}.get(x, x)
                                                    for x in sv) + f" & {ov}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "t4c_hypotheses.tex").write_text(tex_minus("\n".join(lines)) + "\n")
    md["T4"] = T4
    return md


# ---------------------------------------------------------------- numbers for the report text

ROMAN = {"s1": "One", "s2": "Two", "s3": "Three"}
MNAME = {"B1": "Bone", "M1": "Mone", "M2": "Mtwo", "M3": "Mthree", "M2s": "Mtwos", "M3s": "Mthrees", "G3": "Gthree"}


def sci(x, nd=1):
    """LaTeX scientific notation for math mode, e.g. 6.3\\times10^{-11}."""
    if x == 0:
        return "0"
    m, e = f"{x:.{nd}e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def numbers(rows, fr, oracle, verdicts, cache, dq) -> dict:
    """Every number quoted in the report text, as {macro: string}; read from our outputs only."""
    n = {}
    V = lambda h, sc: F._verdict(verdicts, h, sc)  # noqa: E731
    f2 = lambda x: f"{x:.2f}"  # noqa: E731
    ci2 = lambda v: f"[{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]"  # noqa: E731
    n["nConfigs"] = str(len({r["run_id"] for r in fr}))
    n["nModels"] = f"{len({(r['run_id'], r['seed']) for r in fr}):,}"
    n["nRows"] = f"{sum(1 for r in rows if r['model'] != 'B0'):,}"
    for s in SYSTEMS:
        R = ROMAN[s]
        rs = select(fr, system=s)
        n[f"rhoB{R}"] = f2(_rho_ci(rs, "b")[0])
        n[f"rhoM{R}"] = f2(_rho_ci(rs, "mse_1step")[0])
        v = V("H5", f"{s}/(a)")
        n[f"dRho{R}"], n[f"dRhoCI{R}"] = f2(v["estimate"]), ci2(v)
        c = v.get("within_ckpt_index", {})
        n[f"ctrlPos{R}"] = f"{sum(x > 0 for x in c.values())}/{len(c)}"
        v = V("H5", f"{s}/(b)")
        nd = 1 if "vpt" in v["metric"] else 3
        n[f"hfiveb{R}"] = f"{v['estimate']:.{nd}f}"
        n[f"hfivebCI{R}"] = f"[{v['ci'][0]:.{nd}f}, {v['ci'][1]:.{nd}f}]"
        for metric, tag in (("vpt", "Vpt"), ("log10_drift_final", "Drift")):
            v = V("H2a", f"{s}/{metric}")
            ok = v and v.get("estimate") is not None and np.isfinite(v["estimate"])
            n[f"r{tag}{R}"] = f2(v["estimate"]) if ok else "n/a"
            n[f"r{tag}CI{R}"] = ci2(v) if ok else "(VPT capped)"
        for m, integ in [(m, None) for m in BASE_MODELS] + [(m, "leapfrog") for m in SEP_MODELS + ("G3",)]:
            a = arm_rows(fr, s, m, integ=integ)
            if a:
                n[f"drift{MNAME[m]}{R}"] = f2(np.mean(by_seed(a, log_drift)))
                n[f"vpt{MNAME[m]}{R}"] = f"{np.mean(by_seed(a, vpt_of)):.1f}"
                n[f"params{MNAME[m]}{R}"] = f"{int(a[0]['n_params']):,}"
        o = select(oracle, system=s, integrator="rk4", dt=0.1)
        n[f"driftBzero{R}"] = f2(np.log10(o[0]["drift_final"]))
        v = V("H4", s)
        n[f"dtStarRk{R}"] = f"{v['dt_star']['rk4']:g}"
        n[f"dtStarLf{R}"] = f"{v['dt_star']['leapfrog']:g}"
    v = V("H2b", "s3")
    n["gapHtwob"], n["gapHtwobCI"] = f2(v["estimate"]), ci2(v)
    n["gapFactor"] = f"{10 ** v['estimate']:.1f}"
    n["gapFactorCI"] = f"{10 ** v['ci'][0]:.1f}--{10 ** v['ci'][1]:.1f}"
    # H4 cell counts
    lf = [v for v in verdicts if v["hypothesis"] == "H4" and "leapfrog" in v["scope"]]
    rk = [v for v in verdicts if v["hypothesis"] == "H4" and "rk4" in v["scope"]]
    n["hfourLfPass"], n["hfourLfN"] = str(sum(v["verdict"] == "PASS" for v in lf)), str(len(lf))
    n["hfourRkPass"], n["hfourRkN"] = str(sum(v["verdict"] == "PASS" for v in rk)), str(len(rk))
    n["hfourLfMaxTrend"] = sci(max(v['estimate'] for v in lf))
    # mismatch cell, S3
    mm = final_rows([r for r in rows if r["model"] == "M3s" and r["split"] == "test" and r["integrator"] == "rk4"
                     and r["rollout_integrator_eval"] == "leapfrog" and abs(r["dt"] - 0.1) < 1e-9])
    for s in SYSTEMS:
        R = ROMAN[s]
        a = select(mm, system=s)
        n[f"vptMismatch{R}"] = f"{np.mean(by_seed(a, vpt_of)):.1f}" if a else "n/a"
        n[f"vptMthreesRk{R}"] = f"{np.mean(by_seed(arm_rows(fr, s, 'M3s', integ='rk4'), vpt_of)):.1f}"
    # S2 OOD
    ood = final_rows([r for r in rows if r["model"] != "B0" and r["split"] == "test_ood"
                      and r["rollout_integrator_eval"] == r["rollout_integrator"]])
    vid = [np.mean(by_seed(arm_rows(fr, "s2", m, integ=i), vpt_of)) for m, i in F.OOD_MODELS]
    vod = [np.mean(by_seed(arm_rows(ood, "s2", m, integ=i), vpt_of)) for m, i in F.OOD_MODELS]
    n["vptIDrange"] = f"{min(vid):.0f}--{max(vid):.0f}"
    n["vptOODrange"] = f"{min(vod):.1f}--{max(vod):.1f}"
    n["driftMthreeOOD"] = f2(np.mean(by_seed(arm_rows(ood, "s2", "M3"), log_drift)))
    n["driftMthreesOOD"] = f2(np.mean(by_seed(arm_rows(ood, "s2", "M3s", integ="leapfrog"), log_drift)))
    if "oodvpt|B0" in cache:
        n["vptBzeroOOD"] = f"{np.median(cache['oodvpt|B0']):.0f}"
    # H3: noise
    for s in ("s1", "s2"):
        R = ROMAN[s]
        vn = [np.mean(by_seed(arm_rows(fr, s, m, sigma=0.01), vpt_of)) for m in BASE_MODELS]
        dn = [np.mean(by_seed(arm_rows(fr, s, m, sigma=0.01), log_drift)) - np.mean(by_seed(arm_rows(fr, s, m),
                                                                                              log_drift))
              for m in BASE_MODELS]
        n[f"vptNoise{R}"] = f"{min(vn):.0f}--{max(vn):.0f}"
        n[f"driftNoiseUp{R}"] = f"{min(dn):.1f}--{max(dn):.1f}"
    n["vptKtwentyMoneTwo"] = f"{np.mean(by_seed(arm_rows(fr, 's2', 'M1', K=20), vpt_of)):.1f}"
    n["vptKtwentyMoneThree"] = f"{np.mean(by_seed(arm_rows(fr, 's3', 'M1', K=20), vpt_of)):.1f}"
    # data quality
    allerr = np.concatenate([v for k, v in dq.items() if k.startswith("eerr|")])
    n["dataMaxEerr"] = sci(allerr.max())
    n["dataSoneExact"] = sci(dq['s1_exact_err'].max())
    # D1: observed / predicted signed change at step 1,000 (base cell + separable, all seeds)
    for s in SYSTEMS:
        R = ROMAN[s]
        ratios, sign = [], []
        for m, integ in [(m, None) for m in BASE_MODELS] + [(m, "leapfrog") for m in SEP_MODELS]:
            sg = cache.get(f"sgn|{key(s, m, integ, 0.1)}")
            a = arm_rows(fr, s, m, integ=integ)
            if sg is None or not a:
                continue
            b = by_seed(a, lambda r: r["b"]) * (sg.shape[1] - 1)
            obs = sg[:, -1]
            ok = np.isfinite(obs) & (b != 0)
            ratios += list(np.abs(obs[ok] / b[ok]))
            sign += list(np.sign(obs[ok]) == np.sign(b[ok]))
        n[f"dOneSign{R}"] = f"{100 * np.mean(sign):.0f}"
        n[f"dOneRatio{R}"] = f"{np.median(ratios):.2f}"
    # runaway ICs (|dE/E0| > 1 at step 1,000), H4 leapfrog cells on S3 at dt 0.4
    for m, tag in (("M3s", "Mthrees"), ("G3", "Gthree")):
        ra = cache.get(f"runaway|{key('s3', m, 'leapfrog', 0.4)}")
        if ra is not None:
            n[f"runaway{tag}"] = f"{ra.min()}--{ra.max()}"
    ra = [cache.get(f"runaway|{key('s3', m, 'leapfrog', 0.2)}") for m in ("M3s", "G3")]
    if all(r is not None for r in ra):
        n["runawayDtTwoMax"] = str(int(max(r.max() for r in ra)))
    # RK4 sign at dt >= 0.2: count of (system, model) cells whose median final signed change is negative
    cells = [cache.get(f"sgn|{key(sy, m, 'rk4', dt)}") for sy in SYSTEMS for m in ("M3s", "B0") for dt in (0.2, 0.4)]
    cells = [c for c in cells if c is not None]
    n["rkNegCells"] = f"{sum(np.median(c[:, -1]) < 0 for c in cells)}/{len(cells)}"
    # D2
    for m in ("M2s", "M3s", "G3"):
        if f"jac_rel|{m}" in cache:
            n[f"jac{MNAME[m]}"] = sci(np.median(cache[f'jac_rel|{m}']))
    # D3: S1 phase error at the last step
    for m in BASE_MODELS:
        ph = cache.get(f"phase|{key('s1', m, None, 0.1)}")
        if ph is not None:
            n[f"phase{MNAME[m]}"] = f"{np.median(ph[:, -1]):.2f}"
    return n


MINUS = re.compile(r"(?<![-\w^])(?<!\^\{)-(?=\d)")


def tex_minus(x: str) -> str:
    """Typeset a leading minus as a real minus sign, in text or math mode."""
    return MINUS.sub(lambda _: "\\ensuremath{-}", x)


def numbers_tex(n: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["% Generated by python -m whydrift.analysis.extras; do not edit. Every value is read from runs/, "
             "results/verdicts.json, data/ or results/extras.npz."]
    for k in sorted(n):
        if not re.fullmatch("[A-Za-z]+", k):
            raise ValueError(f"not a valid LaTeX macro name: {k}")
        lines.append(f"\\newcommand{{\\{k}}}{{{tex_minus(n[k])}}}")
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- main

def make_all(runs="runs", data_dir="data", out="report/figures", tables_out="report/tables",
             verdicts="results/verdicts.json", cache="results/extras.npz", recompute=False) -> list[Path]:
    style()
    runs, out = Path(runs), Path(out)
    rows = load_rows(runs)
    mr = main_rows(rows)
    fr = final_rows(mr)
    oracle = [r for r in rows if r["model"] == "B0" and r["split"] == "test"]
    vs = json.loads(Path(verdicts).read_text()) if Path(verdicts).exists() else []
    cv = load_or_compute(Path(cache), runs, fr, data_dir, recompute)
    dq = data_quality(data_dir)
    paths = []
    paths += fig_systems(data_dir, out)
    paths += fig_pipeline(out)
    paths += fig_anatomy(cv, out)
    paths += fig_anatomy(cv, out, col=True)
    paths += fig_h5a(fr, out)
    paths += fig_cumulative_bias(fr, cv, out)
    paths += fig_h2(fr, vs, out)
    paths += fig_h2(fr, vs, out, col=True)
    paths += fig_h1_h5b(fr, mr, vs, out)
    paths += fig_h4_time(cv, fr, oracle, vs, out)
    paths += fig_h4_compact(cv, vs, out)
    paths += fig_h4_compact(cv, vs, out, col=True)
    paths += fig_ood_full(cv, fr, rows, data_dir, out)
    paths += fig_ood_full(cv, fr, rows, data_dir, out, col=True)
    paths += fig_jacobian(cv, out, fr)
    paths += fig_training(runs, fr, out)
    paths += fig_checkpoints(mr, out)
    paths += fig_data(dq, out)
    tables(fr, oracle, vs, load_meta(data_dir), Path(tables_out))
    nums = numbers(rows, fr, oracle, vs, cv, dq)
    numbers_tex(nums, Path(tables_out) / "numbers.tex")
    Path(cache).with_suffix(".json").write_text(json.dumps(nums, indent=1, sort_keys=True))
    return paths


def main():
    ap = argparse.ArgumentParser(description="Report figures, tables and diagnostics beyond figures.py.")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="report/figures")
    ap.add_argument("--tables", default="report/tables")
    ap.add_argument("--verdicts", default="results/verdicts.json")
    ap.add_argument("--cache", default="results/extras.npz")
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--notes", action="store_true", help="draw explanatory notes inside the figures (for slides)")
    a = ap.parse_args()
    NOTES["on"] = a.notes
    for p in make_all(a.runs, a.data, a.out, a.tables, a.verdicts, a.cache, a.recompute):
        print(p)


if __name__ == "__main__":
    main()
