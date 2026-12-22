"""Analyse the exploratory scores (X1 projection, X2 one-step timing and volume).

    python -m whydrift.extensions.analyse RUNS_DIR [--out results/extensions]

Joins RUN/metrics_test.csv (rollout metrics from whydrift.eval.evaluate) with
RUN/ext_test.csv (one-step decomposition) and RUN/ext_proj_test.csv (projected
rollouts), then reports, per system, Spearman rho with 95% CIs from the same
seed-clustered bootstrap the frozen H5a test uses (analysis.stats):

  X2a trajectory: |tau_bias| vs one-step MSE vs |b| as predictors of the final
      state error (err_t1000) and, where not capped, VPT.
  X2b energy:     |logdet_bias| vs |b| as predictors of final drift.
  X2c forecast:   on S1 the phase error after n steps should be about
      n * dt * omega * |tau_bias| (omega = 1), the timing analogue of drift ~ n|b|.
  X1  projection: plain vs energy-projected rollouts per model.

Rows: final checkpoint of every configuration and seed (as in H5a), and,
separately, every checkpoint. Exploratory: no pass rule, no frozen verdict.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from whydrift.analysis.stats import diff_of_spearman_ci, spearman_with_ci
from whydrift.eval.evaluate import energy_bins
from whydrift.extensions.forecast import forecast_phase
from whydrift.physics.generate import load_split

N_BOOT = 2000


def _read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def baseline_dirs(runs_dir):
    """Exclude X3 runs even when the underlying trainer used a baseline run ID."""
    for rd in sorted(Path(runs_dir).iterdir()):
        if (rd.is_dir() and rd.name.startswith(("s1_", "s2_", "s3_"))
                and not (rd / "penalty.json").exists()):
            yield rd


def load(runs_dir):
    rows = []
    for rd in baseline_dirs(runs_dir):
        m, e = rd / "metrics_test.csv", rd / "ext_test.csv"
        if not (m.exists() and e.exists()):
            continue
        ext = {(r["seed"], r["ckpt_step"]): r for r in _read(e)}
        for r in _read(m):
            k = (r["seed"], r["ckpt_step"])
            if k in ext:
                rows.append({**r, **{c: v for c, v in ext[k].items() if c not in r}})
    return rows


def rho_block(rows, preds, target, n_boot=N_BOOT):
    seed = np.array([int(r["seed"]) for r in rows])
    y = np.array([_f(r[target]) for r in rows])
    out = {}
    for name, fn in preds.items():
        x = np.array([fn(r) for r in rows])
        (est, lo, hi), _ = spearman_with_ci(x, y, seed, n=n_boot)
        out[name] = (est, lo, hi)
    return out


def json_safe(value):
    """Represent undefined rank correlations and unavailable chain phase as null."""
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs_dir")
    ap.add_argument("--out", default="results/extensions")
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load(args.runs_dir)
    if not rows:
        ap.error("No matched baseline scores in runs_dir")
    report = {}
    preds_traj = {
        "|tau|": lambda r: abs(_f(r["tau_bias"])),
        "one-step MSE": lambda r: _f(r["mse_1step"]),
        "|b|": lambda r: abs(_f(r["b"])),
    }
    preds_energy = {
        "|b|": lambda r: abs(_f(r["b"])),
        "|logdet|": lambda r: abs(_f(r["logdet_bias"])),
        "one-step MSE": lambda r: _f(r["mse_1step"]),
    }
    for system in sorted({r["system"] for r in rows}):
        rs = [r for r in rows if r["system"] == system]
        last = max(int(r["ckpt_step"]) for r in rs)
        final = [r for r in rs if int(r["ckpt_step"]) == last]
        rep = {"n_final": len(final), "n_all": len(rs), "models": sorted({r["model"] for r in rs})}
        for tag, sub in (("final", final), ("all_ckpts", rs)):
            rep[f"traj_err_t1000_{tag}"] = rho_block(sub, preds_traj, "err_t1000")
            # sign flipped so that, like the error targets, a larger rho means a better predictor
            rep[f"traj_vpt_{tag}"] = {k: (-v[0], -v[2], -v[1]) for k, v in
                                      rho_block(sub, preds_traj, "vpt").items()}
            rep[f"energy_drift_{tag}"] = rho_block(sub, preds_energy, "drift_final")
        seed = np.array([int(r["seed"]) for r in final])
        y = np.array([_f(r["err_t1000"]) for r in final])
        rep["traj_diff_tau_minus_mse_final"] = diff_of_spearman_ci(
            np.array([abs(_f(r["tau_bias"])) for r in final]),
            np.array([_f(r["mse_1step"]) for r in final]), y, seed, n=N_BOOT)
        rep["traj_diff_tau_minus_b_final"] = diff_of_spearman_ci(
            np.array([abs(_f(r["tau_bias"])) for r in final]),
            np.array([abs(_f(r["b"])) for r in final]), y, seed, n=N_BOOT)
        if system in ("s1", "s2"):
            ph = np.array([_f(r["phase_err"]) for r in final])
            fc = np.array([1000 * _f(r["dt"]) * abs(_f(r["tau_bias"])) for r in final])
            ok = np.isfinite(ph) & np.isfinite(fc) & (fc > 0)
            rep["phase_forecast_ratio_median"] = float(np.median(ph[ok] / fc[ok]))
            rep["phase_forecast_rho"] = spearman_with_ci(fc[ok], ph[ok], seed[ok], n=N_BOOT)[0]
            # two-term forecast: direct timing + energy-driven timing (per IC, per-bin bias)
            E0 = np.asarray(load_split(system, "test", args.data, dt=0.1, n_steps=1)["energy"][:, 0])
            edges = energy_bins(system)
            k_of = np.clip(np.searchsorted(edges, E0, side="right") - 1, 0, len(edges) - 2)
            fc2, fd, fe = [], [], []
            for r in final:
                bb = np.array([_f(r[f"b_rel_bin{k}"]) for k in range(len(edges) - 1)])
                bb = np.where(np.isfinite(bb), bb, _f(r["b"]))
                tb = np.array([_f(r.get(f"tau_bin{k}")) for k in range(len(edges) - 1)])
                tb = np.where(np.isfinite(tb), tb, _f(r["tau_bias"]))
                tot, d, e = forecast_phase(system, E0, tb[k_of], lambda E: bb[k_of], _f(r["dt"]), 1000)
                fc2.append(np.median(tot)); fd.append(np.median(d)); fe.append(np.median(e))
            fc2 = np.array(fc2)
            rep["binned_direct_rho"] = spearman_with_ci(fd, ph, seed, n=N_BOOT)[0]
            positive = ph > 0
            rep["phase_forecast2_mdape"] = float(np.median(np.abs(fc2[positive] / ph[positive] - 1)))
            ok2 = np.isfinite(ph) & (fc2 > 0)
            rep["phase_forecast2_ratio_median"] = float(np.median(ph[ok2] / fc2[ok2]))
            rep["phase_forecast2_rho"] = spearman_with_ci(fc2[ok2], ph[ok2], seed[ok2], n=N_BOOT)[0]
            rep["phase_forecast2_share_energy_term_median"] = float(np.median(np.array(fe) / (np.array(fd) + np.array(fe))))
            with open(out / f"forecast_{system}.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["system", "model", "seed", "phase_err", "forecast_tau_only", "forecast_two_term",
                            "direct_term", "energy_term"])
                for r, f1, f2, d, e in zip(final, fc, fc2, fd, fe):
                    w.writerow([system, r["model"], r["seed"], r["phase_err"], f1, f2, d, e])
        # projection
        proj = defaultdict(lambda: defaultdict(list))
        for rd in baseline_dirs(args.runs_dir):
            p = rd / "ext_proj_test.csv"
            if p.exists():
                for r in _read(p):
                    if r["system"] == system:
                        for k in ("vpt", "err_t1000", "phase_err", "drift_final"):
                            proj[r["model"]][f"plain_{k}"].append(_f(r[f"plain_{k}"]))
                            proj[r["model"]][f"proj_{k}"].append(_f(r[f"proj_{k}"]))
        rep["projection"] = {m: {k: float(np.median(v)) for k, v in d.items()} for m, d in proj.items()}
        report[system] = rep
    (out / "summary.json").write_text(json.dumps(json_safe(report), indent=2, default=float, allow_nan=False), newline="\n")
    for system, rep in report.items():
        print(f"\n=== {system}  (final rows {rep['n_final']}, all rows {rep['n_all']}; models {rep['models']})")
        for key in ("traj_err_t1000_final", "traj_vpt_final", "energy_drift_final",
                    "traj_err_t1000_all_ckpts", "energy_drift_all_ckpts"):
            print(f"  {key}: " + "  ".join(f"{k} {v[0]:+.2f} [{v[1]:+.2f},{v[2]:+.2f}]"
                                           for k, v in rep[key].items()))
        for key in ("traj_diff_tau_minus_mse_final", "traj_diff_tau_minus_b_final"):
            e, lo, hi = rep[key]
            print(f"  {key}: {e:+.2f} [{lo:+.2f},{hi:+.2f}]")
        if "phase_forecast_ratio_median" in rep:
            print(f"  phase forecast: measured / (n dt |tau|) median {rep['phase_forecast_ratio_median']:.2f}; "
                  f"rho {rep['phase_forecast_rho'][0]:+.2f} [{rep['phase_forecast_rho'][1]:+.2f},{rep['phase_forecast_rho'][2]:+.2f}]")
            f2 = rep["phase_forecast2_rho"]
            print(f"  two-term forecast: measured / forecast median {rep['phase_forecast2_ratio_median']:.2f}; "
                  f"rho {f2[0]:+.2f} [{f2[1]:+.2f},{f2[2]:+.2f}]; energy-term share {rep['phase_forecast2_share_energy_term_median']:.2f}")
        for m, d in sorted(rep["projection"].items()):
            print(f"  proj {m:4s}: VPT {d['plain_vpt']:6.1f} -> {d['proj_vpt']:6.1f}   err1000 {d['plain_err_t1000']:.3g} -> "
                  f"{d['proj_err_t1000']:.3g}   phase {d['plain_phase_err']:.3g} -> {d['proj_phase_err']:.3g}   "
                  f"drift {d['plain_drift_final']:.2e} -> {d['proj_drift_final']:.1e}")


if __name__ == "__main__":
    main()
