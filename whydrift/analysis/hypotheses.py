"""Frozen pass rules for H1-H5 (DECISIONS.md section 5). Owner: Sami.

    python -m whydrift.analysis.hypotheses [--runs runs] [--out results/verdicts.json]

Each function reads metrics rows (eval/evaluate.py, eval/oracle.py) and returns
verdict dicts {hypothesis, scope, verdict, metric, estimate, ci, n, notes}.
Verdicts are PASS / FAIL / INCONCLUSIVE; negatives are reported, never dropped.

ENCODING NOTES. DECISIONS.md section 5 is the rule; where its wording leaves a
mechanical choice open, the choice made here is listed below. These were fixed
before any main-run result existed and are frozen with the tag `rules-frozen`.

  E1  Rows. Final checkpoint = the run's largest ckpt_step. Main analyses use
      split "test" with the training rollout integrator (the rk4 -> leapfrog
      mismatch rows and test_ood rows are reported separately, never tested).
  E2  Seed statistic. An arm's value is the MEAN over seeds of the per-seed
      metric (each per-seed metric is already a median over ICs); for drift
      trends (H4) the MEDIAN over seeds, so one blown-up seed cannot decide.
      Drift enters as log10(clip(drift, 1e-16, 1e6)) (a relative energy error
      above 1e6 is a blow-up; the cap keeps means finite).
  E3  Bootstrap. Arms from different configurations are resampled
      independently; "paired by seed" (H2b on S3, H5b) shares the seed draw.
      Correlations (H1, H5a) resample whole seeds with all their rows.
  E4  "VPT capped" rule: an arm is capped when the mean over its seeds of
      vpt_capped_frac (fraction of ICs that reach the horizon) is >= 0.5.
      When the rule fires the whole comparison switches to final drift, with
      sign chosen so that larger = better (-log10 drift). In H3 and H5b the
      switch is made once per system (if any compared pair is capped in both
      arms), so one test never mixes VPT and drift.
  E5  H1. A model class is evaluable on a system with >= 2 configurations and
      >= 20 rows. Per class: PASS if the CI upper bound of |rho| < 0.5 in >= 2
      of the systems where it is evaluable (FAIL if that is impossible, i.e.
      fewer than 2 systems pass among >= 2 evaluable; INCONCLUSIVE if it is
      evaluable on < 2 systems). Overall H1: PASS if every evaluable class
      passes, FAIL if every one fails, otherwise INCONCLUSIVE (mixed; the
      per-class table is the result).
  E6  H2a. Per system and per metric (VPT; log10 final drift). r's CI from
      independent resampling of the three arms. A system's verdict: PASS if
      every metric that is not INCONCLUSIVE passes (and at least one is
      evaluable), FAIL if any evaluable metric fails.
  E7  H2b "no CI-separated difference" on S1/S2 = the two arms' 95% CIs of
      mean log10 final drift overlap. The CI of the difference is reported too.
  E8  H3(b) is evaluated for each model whose K = 1 -> 5 gain has a CI above
      0; it holds if every such model's recovery point estimate is >= 0.5.
      With no such model, (b) is INCONCLUSIVE.
  E9  H4 trend statistic: median over seeds of the per-seed drift_trend
      (slope of log10 median drift vs time over steps 500-1,000). Bounded =
      CI lower bound <= 0; drifts = CI lower bound > 0. Models: M3s on every
      system, plus G3 on S3. RK4 arm: M3s rk4 at dt 0.2 and 0.4.
  E10 H5a correlations use final drift and |b| (b = b_rel, test states) and
      mse_1step, over all learned configurations of a system at the final
      checkpoint. The within-checkpoint-index control is reported, not voted.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from whydrift.analysis.stats import (bootstrap, bootstrap_ci, diff_of_spearman_ci, paired_bootstrap,
                                     spearman, spearman_with_ci)

SYSTEMS = ("s1", "s2", "s3")
PASS, FAIL, INCONCLUSIVE = "PASS", "FAIL", "INCONCLUSIVE"
DRIFT_CLIP = (1e-16, 1e6)
CAPPED_FRAC = 0.5
H1_MIN_CONFIGS, H1_MIN_ROWS, H1_RHO = 2, 20, 0.5
H2A_R = 0.5
H3_RECOVERY = 0.5
BASE = dict(dt=0.1, K=1, noise_sigma=0.0)
TEXT_COLUMNS = {"run_id", "system", "model", "integrator", "rollout_integrator", "split",
                "rollout_integrator_eval"}


# ---------------------------------------------------------------- data

def load_rows(runs="runs") -> list[dict]:
    """Every metrics_*.csv under runs/*/ plus runs/B0/metrics.csv, numbers parsed."""
    rows = []
    for f in sorted(Path(runs).glob("*/metrics*.csv")):
        with f.open() as fh:
            for r in csv.DictReader(fh):
                rows.append({k: (v if k in TEXT_COLUMNS else float(v)) for k, v in r.items()})
    return rows


def main_rows(rows):
    """E1: learned runs, test split, training rollout integrator."""
    return [r for r in rows if r["model"] != "B0" and r["split"] == "test"
            and r["rollout_integrator_eval"] == r["rollout_integrator"]]


def final_rows(rows):
    last = defaultdict(float)
    for r in rows:
        last[r["run_id"]] = max(last[r["run_id"]], r["ckpt_step"])
    return [r for r in rows if r["ckpt_step"] == last[r["run_id"]]]


def _match(r, **c):
    for k, v in c.items():
        if isinstance(v, float) or k in ("dt", "noise_sigma"):
            if abs(float(r[k]) - float(v)) > 1e-9:
                return False
        elif r[k] != v:
            return False
    return True


def select(rows, **c):
    return [r for r in rows if _match(r, **c)]


def by_seed(rows, fn) -> np.ndarray:
    """Per-seed values sorted by seed; one row per seed expected."""
    rows = sorted(rows, key=lambda r: r["seed"])
    seeds = [r["seed"] for r in rows]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"duplicate seeds in arm: {rows[0]['run_id']}")
    return np.array([fn(r) for r in rows], dtype=float)


def log_drift(r) -> float:
    return float(np.log10(np.clip(r["drift_final"], *DRIFT_CLIP)))


def neg_log_drift(r) -> float:
    return -log_drift(r)


def vpt(r) -> float:
    return r["vpt"]


def capped(arm_rows) -> bool:
    """E4."""
    return bool(np.mean([r["vpt_capped_frac"] for r in arm_rows]) >= CAPPED_FRAC)


def verdict(hyp, scope, v, metric=None, estimate=None, ci=None, n=None, notes="", **extra):
    return dict(hypothesis=hyp, scope=scope, verdict=v, metric=metric, estimate=estimate,
                ci=list(ci) if ci is not None else None, n=n, notes=notes, **extra)


def _combine(verdicts):
    """PASS if every evaluable part passes, FAIL if any fails, INCONCLUSIVE if none evaluable."""
    vs = [v for v in verdicts if v != INCONCLUSIVE]
    if not vs:
        return INCONCLUSIVE
    return PASS if all(v == PASS for v in vs) else FAIL


# ---------------------------------------------------------------- H1

def h1(rows) -> list[dict]:
    fr = final_rows(main_rows(rows))
    out, per_class = [], defaultdict(dict)
    for system in SYSTEMS:
        for model in sorted({r["model"] for r in fr if r["system"] == system}):
            rs = select(fr, system=system, model=model)
            n_cfg = len({r["run_id"] for r in rs})
            if n_cfg < H1_MIN_CONFIGS or len(rs) < H1_MIN_ROWS:
                out.append(verdict("H1", f"{system}/{model}", INCONCLUSIVE, n=len(rs),
                                   notes=f"not evaluable: {n_cfg} configurations, {len(rs)} rows"))
                continue
            use_drift = capped(rs)
            y = [r["drift_final"] for r in rs] if use_drift else [r["vpt"] for r in rs]
            (rho, lo, hi), dist = spearman_with_ci([r["mse_1step"] for r in rs], y, [r["seed"] for r in rs])
            if np.isnan(rho) or np.isnan(dist).mean() > 0.5:
                out.append(verdict("H1", f"{system}/{model}", INCONCLUSIVE, n=len(rs),
                                   notes="rho undefined (a constant metric)"))
                continue
            abs_hi = float(np.nanpercentile(np.abs(dist), 97.5))
            v = PASS if abs_hi < H1_RHO else FAIL
            per_class[model][system] = v
            out.append(verdict("H1", f"{system}/{model}", v, metric="drift_final" if use_drift else "vpt",
                               estimate=rho, ci=(lo, hi), n=len(rs),
                               notes=f"|rho| CI upper = {abs_hi:.3f} (pass if < {H1_RHO})",
                               abs_rho_upper=abs_hi))
    class_verdicts = []
    for model, sv in sorted(per_class.items()):
        n_pass, n_eval = sum(v == PASS for v in sv.values()), len(sv)
        if n_eval < 2:
            v = INCONCLUSIVE
        else:
            v = PASS if n_pass >= 2 else FAIL
        class_verdicts.append(v)
        out.append(verdict("H1", f"class {model}", v, n=n_eval,
                           notes=f"passes in {n_pass} of {n_eval} evaluable systems ({sv})"))
    ev = [v for v in class_verdicts if v != INCONCLUSIVE]
    overall = INCONCLUSIVE if not ev else PASS if all(v == PASS for v in ev) else \
        FAIL if all(v == FAIL for v in ev) else INCONCLUSIVE
    out.append(verdict("H1", "overall", overall, n=len(ev),
                       notes="PASS if every evaluable class passes; FAIL if every one fails; else mixed (E5)"))
    return out


# ---------------------------------------------------------------- H2a

def _r(a1, a2, a3):
    d = np.mean(a1) - np.mean(a3)
    return (np.mean(a1) - np.mean(a2)) / d if d != 0 else np.nan


def h2a(rows) -> list[dict]:
    fr = final_rows(main_rows(rows))
    out = []
    for system in SYSTEMS:
        arms = {m: select(fr, system=system, model=m, integrator="rk4", **BASE) for m in ("M1", "M2", "M3")}
        if any(len(a) == 0 for a in arms.values()):
            out.append(verdict("H2a", system, INCONCLUSIVE, notes="missing base-cell runs"))
            continue
        sub = []
        # e = error, larger = worse: -VPT and log10 drift. r is invariant to the sign convention.
        for metric, fn in (("vpt", lambda r: -r["vpt"]), ("log10_drift_final", log_drift)):
            e = [by_seed(arms[m], fn) for m in ("M1", "M2", "M3")]
            _, glo, ghi = bootstrap(lambda a, c: np.mean(a) - np.mean(c), [e[0], e[2]])
            r_est, lo, hi = bootstrap(_r, e)
            if glo <= 0 <= ghi:
                v, note = INCONCLUSIVE, f"CI of e_M1 - e_M3 [{glo:.3g}, {ghi:.3g}] includes 0"
            else:
                v, note = (PASS if lo > H2A_R else FAIL), f"pass if CI of r above {H2A_R}"
            sub.append(v)
            out.append(verdict("H2a", f"{system}/{metric}", v, metric=metric, estimate=r_est, ci=(lo, hi),
                               n=sum(len(x) for x in e), notes=note))
        out.append(verdict("H2a", system, _combine(sub), notes="E6: every evaluable metric must pass"))
    return out


# ---------------------------------------------------------------- H2b

def h2b(rows) -> list[dict]:
    fr = final_rows(main_rows(rows))
    out, parts = [], []
    for system in SYSTEMS:
        arm = {m: select(fr, system=system, model=m, integrator="leapfrog", **BASE) for m in ("M2s", "M3s", "G3")}
        if not arm["M2s"] or not arm["M3s"]:
            out.append(verdict("H2b", system, INCONCLUSIVE, notes="missing separable runs"))
            parts.append(INCONCLUSIVE)
            continue
        a, b = by_seed(arm["M2s"], log_drift), by_seed(arm["M3s"], log_drift)
        diff = paired_bootstrap(a, b) if system == "s3" else bootstrap(
            lambda x, y: np.mean(x) - np.mean(y), [a, b])
        g3 = ""
        if arm["G3"]:
            g = bootstrap_ci(by_seed(arm["G3"], log_drift))
            g3 = f"; G3 mean log10 drift {g[0]:.2f} [{g[1]:.2f}, {g[2]:.2f}]"
        if system == "s3":
            v = PASS if diff[1] > 0 else FAIL
            out.append(verdict("H2b", system, v, metric="log10_drift_final (M2s - M3s, paired)",
                               estimate=diff[0], ci=diff[1:], n=len(a),
                               notes="pass if M2s drifts more: paired CI above 0" + g3))
        else:
            ca, cb = bootstrap_ci(a), bootstrap_ci(b)
            overlap = ca[1] <= cb[2] and cb[1] <= ca[2]
            v = PASS if overlap else FAIL
            out.append(verdict("H2b", system, v, metric="log10_drift_final",
                               estimate=diff[0], ci=diff[1:], n=len(a) + len(b),
                               notes=f"E7: M2s CI [{ca[1]:.2f}, {ca[2]:.2f}] vs M3s CI [{cb[1]:.2f}, {cb[2]:.2f}]; "
                                     f"pass if they overlap" + g3))
        parts.append(v)
    out.append(verdict("H2b", "overall", PASS if all(p == PASS for p in parts) else
                       FAIL if any(p == FAIL for p in parts) else INCONCLUSIVE,
                       notes="PASS needs S1 and S2 without a gap and S3 with M2s drifting more"))
    return out


# ---------------------------------------------------------------- H3

def h3(rows) -> list[dict]:
    fr = final_rows(main_rows(rows))
    out = []
    for system in SYSTEMS:
        def arm(model, K=1, sigma=0.0):
            integ = "none" if model == "B1" else "rk4"
            return select(fr, system=system, model=model, integrator=integ, dt=0.1, K=K, noise_sigma=sigma)

        models = ("B1", "M1", "M2", "M3")
        arms = {(m, k): arm(m, *k) for m in models for k in ((1, 0.0), (5, 0.0), (1, 0.01))}
        need = [(m, k) for m in ("B1", "M1", "M3") for k in ((1, 0.0), (5, 0.0))]
        if any(not arms[x] for x in need):
            out.append(verdict("H3", system, INCONCLUSIVE, notes="missing K = 1 / K = 5 runs"))
            continue
        use_drift = any(capped(arms[(m, (1, 0.0))]) and capped(arms[(m, (5, 0.0))]) for m in ("B1", "M1", "M3"))
        fn, metric = (neg_log_drift, "-log10_drift_final") if use_drift else (vpt, "vpt")
        val = {x: by_seed(a, fn) for x, a in arms.items() if a}

        def gain(m):
            return val[(m, (5, 0.0))], val[(m, (1, 0.0))]

        gd = lambda a5, a1, c5, c1: (np.mean(a5) - np.mean(a1)) - (np.mean(c5) - np.mean(c1))  # noqa: E731
        a_parts = []
        for m in ("M1", "B1"):
            est, lo, hi = bootstrap(gd, [*gain(m), *gain("M3")])
            a_parts.append(lo > 0)
            out.append(verdict("H3", f"{system}/(a) gain {m} - gain M3", PASS if lo > 0 else FAIL, metric=metric,
                               estimate=est, ci=(lo, hi), n=40, notes="pass if CI above 0"))
        a_ok = all(a_parts)

        b_parts = []
        for m in models:
            if (m, (5, 0.0)) not in val or (m, (1, 0.01)) not in val or (m, (1, 0.0)) not in val:
                continue
            g = bootstrap(lambda a5, a1: np.mean(a5) - np.mean(a1), [*gain(m)])
            if g[1] <= 0:
                out.append(verdict("H3", f"{system}/(b) {m}", INCONCLUSIVE, metric=metric, estimate=g[0],
                                   ci=g[1:], notes="K = 5 gain CI not above 0: recovery not evaluated (E8)"))
                continue
            rec = bootstrap(lambda s, a5, a1: (np.mean(s) - np.mean(a1)) / (np.mean(a5) - np.mean(a1)),
                            [val[(m, (1, 0.01))], *gain(m)])
            ok = rec[0] >= H3_RECOVERY
            b_parts.append(ok)
            out.append(verdict("H3", f"{system}/(b) {m} noise recovery", PASS if ok else FAIL, metric=metric,
                               estimate=rec[0], ci=rec[1:], notes=f"pass if point estimate >= {H3_RECOVERY}"))
        b_v = INCONCLUSIVE if not b_parts else PASS if all(b_parts) else FAIL
        if not a_ok or b_v == FAIL:
            v = FAIL
        else:
            v = PASS if b_v == PASS else INCONCLUSIVE
        # secondary (README): does final drift improve with K = 5 for every model?
        sec = {m: round(float(np.mean(by_seed(arms[(m, (1, 0.0))], log_drift))
                              - np.mean(by_seed(arms[(m, (5, 0.0))], log_drift))), 3)
               for m in models if arms[(m, (1, 0.0))] and arms[(m, (5, 0.0))]}
        out.append(verdict("H3", system, v, metric=metric,
                           notes=f"(a) {'holds' if a_ok else 'fails'}; (b) {b_v}; capped rule "
                                 f"{'fired' if use_drift else 'not fired'}; secondary: log10 drift decrease "
                                 f"K1 -> K5 per model {sec}"))
    return out


# ---------------------------------------------------------------- H4

def _trend(arm_rows):
    return bootstrap(np.median, [by_seed(arm_rows, lambda r: r["drift_trend"])])


def h4(rows) -> list[dict]:
    fr = final_rows(main_rows(rows))
    out = []
    oracle = [r for r in rows if r["model"] == "B0" and r["split"] == "test"]
    for system in SYSTEMS:
        parts = []
        models = ("M3s", "G3") if system == "s3" else ("M3s",)
        for m in models:
            for dt in (0.05, 0.1, 0.2, 0.4):
                a = select(fr, system=system, model=m, integrator="leapfrog", dt=dt, K=1, noise_sigma=0.0)
                if not a:
                    out.append(verdict("H4", f"{system}/{m} leapfrog dt={dt}", INCONCLUSIVE, notes="missing run"))
                    parts.append(INCONCLUSIVE)
                    continue
                est, lo, hi = _trend(a)
                v = PASS if lo <= 0 else FAIL
                parts.append(v)
                out.append(verdict("H4", f"{system}/{m} leapfrog dt={dt}", v, metric="drift_trend",
                                   estimate=est, ci=(lo, hi), n=len(a), notes="bounded if CI lower bound <= 0"))
        for dt in (0.2, 0.4):
            a = select(fr, system=system, model="M3s", integrator="rk4", dt=dt, K=1, noise_sigma=0.0)
            if not a:
                out.append(verdict("H4", f"{system}/M3s rk4 dt={dt}", INCONCLUSIVE, notes="missing run"))
                parts.append(INCONCLUSIVE)
                continue
            est, lo, hi = _trend(a)
            v = PASS if lo > 0 else FAIL
            parts.append(v)
            out.append(verdict("H4", f"{system}/M3s rk4 dt={dt}", v, metric="drift_trend",
                               estimate=est, ci=(lo, hi), n=len(a), notes="drifts if CI lower bound > 0"))
        v = FAIL if FAIL in parts else PASS if parts and all(p == PASS for p in parts) else INCONCLUSIVE
        out.append(verdict("H4", system, v, notes="every leapfrog cell bounded and RK4 drifting at dt >= 0.2",
                           dt_star=dt_star(fr, oracle, system)))
    return out


def dt_star(fr, oracle, system) -> dict:
    """Reported, not tested: smallest dt with B0 final drift >= 10% of the best learned model's, per integrator."""
    res = {}
    for integ in ("rk4", "leapfrog"):
        star = None
        for dt in (0.05, 0.1, 0.2, 0.4):
            learned = select(fr, system=system, integrator=integ, dt=dt)
            b0 = select(oracle, system=system, integrator=integ, dt=dt)
            if not learned or not b0:
                continue
            per_cfg = defaultdict(list)
            for r in learned:
                per_cfg[r["run_id"]].append(r["drift_final"])
            best = min(float(np.mean(v)) for v in per_cfg.values())
            if b0[0]["drift_final"] >= 0.1 * best:
                star = dt
                break
        res[integ] = star
    return res


# ---------------------------------------------------------------- H5

def h5(rows) -> list[dict]:
    mr = main_rows(rows)
    fr = final_rows(mr)
    out = []
    for system in SYSTEMS:
        rs = select(fr, system=system)
        if len(rs) < H1_MIN_ROWS:
            out.append(verdict("H5", f"{system}/(a)", INCONCLUSIVE, n=len(rs), notes="too few rows"))
        else:
            absb = [abs(r["b"]) for r in rs]
            mse = [r["mse_1step"] for r in rs]
            drift = [r["drift_final"] for r in rs]
            seeds = [r["seed"] for r in rs]
            est, lo, hi = diff_of_spearman_ci(absb, mse, drift, seeds)
            v = PASS if lo > 0 else FAIL
            ctrl = {}
            sys_rows = select(mr, system=system)
            for step in sorted({r["ckpt_step"] for r in sys_rows}):
                c = select(sys_rows, ckpt_step=step)
                if len(c) >= H1_MIN_ROWS:
                    x = [r["drift_final"] for r in c]
                    ctrl[int(step)] = round(spearman([abs(r["b"]) for r in c], x)
                                            - spearman([r["mse_1step"] for r in c], x), 3)
            out.append(verdict("H5", f"{system}/(a)", v, metric="rho(|b_rel|, drift) - rho(mse, drift)",
                               estimate=est, ci=(lo, hi), n=len(rs),
                               notes=f"rho(|b|,drift)={spearman(absb, drift):.3f}, "
                                     f"rho(mse,drift)={spearman(mse, drift):.3f}; pass if CI above 0",
                               within_ckpt_index=ctrl))
        out.append(_h5b(mr, system))
    return out


def _h5b(mr, system) -> dict:
    """Per run and seed: the checkpoint with lowest |b_val| vs the one with lowest val_loss."""
    runs = defaultdict(lambda: defaultdict(list))
    for r in select(mr, system=system):
        runs[r["run_id"]][int(r["seed"])].append(r)
    if not runs:
        return verdict("H5", f"{system}/(b)", INCONCLUSIVE, notes="no runs")
    chosen_b, chosen_l = [], []  # (run, seed, row)
    for run, seeds in runs.items():
        for s, cks in seeds.items():
            key_b = lambda r: abs(r["b_val"]) if np.isfinite(r["b_val"]) else np.inf  # noqa: E731
            key_l = lambda r: r["val_loss"] if np.isfinite(r["val_loss"]) else np.inf  # noqa: E731
            chosen_b.append((run, s, min(cks, key=key_b)))
            chosen_l.append((run, s, min(cks, key=key_l)))
    use_drift = capped([c[2] for c in chosen_b]) and capped([c[2] for c in chosen_l])
    fn, metric = (neg_log_drift, "-log10_drift_final") if use_drift else (vpt, "vpt")
    seeds = sorted({s for _, s, _ in chosen_b})
    # per seed: mean over runs of (b-chosen - loss-chosen); then paired bootstrap over seeds
    d = defaultdict(list)
    for (run, s, rb), (_, _, rl) in zip(chosen_b, chosen_l):
        d[s].append(fn(rb) - fn(rl))
    per_seed = np.array([np.mean(d[s]) for s in seeds])
    est, lo, hi = bootstrap_ci(per_seed)
    same = np.mean([rb["ckpt_step"] == rl["ckpt_step"] for (_, _, rb), (_, _, rl) in zip(chosen_b, chosen_l)])
    return verdict("H5", f"{system}/(b)", PASS if lo > 0 else FAIL, metric=f"{metric} (|b_val| pick - val_loss pick)",
                   estimate=est, ci=(lo, hi), n=len(chosen_b),
                   notes=f"paired by seed over {len(runs)} runs; same checkpoint picked in {same:.0%} of cases; "
                         f"capped rule {'fired' if use_drift else 'not fired'}")


# ---------------------------------------------------------------- all

HYPOTHESES = {"H1": h1, "H2a": h2a, "H2b": h2b, "H3": h3, "H4": h4, "H5": h5}


def run_all(rows) -> list[dict]:
    out = []
    for fn in HYPOTHESES.values():
        out += fn(rows)
    return out


def main():
    ap = argparse.ArgumentParser(description="Apply the frozen H1-H5 pass rules.")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/verdicts.json")
    args = ap.parse_args()
    res = run_all(load_rows(args.runs))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2, default=float))
    for r in res:
        ci = f"[{r['ci'][0]:.3g}, {r['ci'][1]:.3g}]" if r["ci"] else ""
        est = f"{r['estimate']:.3g}" if r["estimate"] is not None else ""
        print(f"{r['hypothesis']:<4} {r['scope']:<34} {r['verdict']:<12} {est:>9} {ci:<22} {r['notes']}")


if __name__ == "__main__":
    main()
