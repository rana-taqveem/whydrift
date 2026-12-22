"""Exploratory learning-rate sensitivity of the base cell (added 22 Dec 2026, after the verdicts).

The frozen grid trains with a constant Adam learning rate of 1e-3 (DECISIONS section 3). The NumPy prototype
behind the mid-report decayed it to 1e-5 on a cosine schedule. The 12 base-cell configurations (B1, M1, M2, M3 x
S1-S3; dt 0.1, K 1, sigma 0, RK4) were retrained with that schedule and nothing else changed
(scripts/lr_sensitivity_train.py); their metrics are in results/lr_sensitivity/runs/. This module applies the frozen
H2a and H5 code, unchanged, to the 12 constant-LR runs (runs/) and to the 12 cosine runs, and writes

    report/tables/t5_lr_sensitivity.tex   per-model table, constant -> cosine
    report/tables/numbers_lr.tex          LaTeX macros for the numbers quoted in the text

It changes no frozen rule and no verdict. Run: python -m whydrift.analysis.lr_sensitivity
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from whydrift.analysis.hypotheses import SYSTEMS, final_rows, h2a, h5, load_rows, main_rows
from whydrift.analysis.stats import spearman

MODELS = ("B1", "M1", "M2", "M3")
MINUS = re.compile(r"(?<![-\w^])(?<!\^\{)-(?=\d)")


def _tex(x: str) -> str:
    return MINUS.sub(lambda _: "\\ensuremath{-}", x)


def _sci(x: float) -> str:
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def _final(rows, system, model):
    return [r for r in final_rows(main_rows(rows)) if r["system"] == system and r["model"] == model]


def load(runs="runs", lr_runs="results/lr_sensitivity/runs"):
    cos = load_rows(lr_runs)
    ids = {r["run_id"] for r in cos}
    const = [r for r in load_rows(runs) if r["run_id"] in ids]
    if len(ids) != 12 or {r["run_id"] for r in const} != ids:
        raise ValueError(f"expected the 12 base-cell runs in both {runs} and {lr_runs}")
    return const, cos


def summary(const, cos) -> dict:
    out = {"models": {}, "verdicts": {}, "rho_tracking_s3": {}}
    for s in SYSTEMS:
        for m in MODELS:
            arms = {}
            for tag, rows in (("constant", const), ("cosine", cos)):
                f = _final(rows, s, m)
                arms[tag] = dict(vpt=float(np.mean([r["vpt"] for r in f])),
                                 log_drift=float(np.mean([np.log10(r["drift_final"]) for r in f])),
                                 mse=float(np.mean([r["mse_1step"] for r in f])),
                                 abs_b=float(np.mean([abs(r["b"]) for r in f])))
            out["models"][f"{s}/{m}"] = arms
    for tag, rows in (("constant", const), ("cosine", cos)):
        out["verdicts"][tag] = {f"{v['hypothesis']} {v['scope']}": dict(verdict=v["verdict"], estimate=v.get("estimate"),
                                                                       ci=v.get("ci"), notes=v.get("notes", ""))
                                for v in h2a(rows) + h5(rows)}
        # S3, models that track the trajectory (M2, M3; B1/M1 lose it within ~17 steps)
        f = [r for m in ("M2", "M3") for r in _final(rows, "s3", m)]
        d = [r["drift_final"] for r in f]
        out["rho_tracking_s3"][tag] = dict(b=spearman([abs(r["b"]) for r in f], d),
                                           mse=spearman([r["mse_1step"] for r in f], d))
    return out


def table_tex(sm: dict) -> str:
    sys_name = {"s1": "S1", "s2": "S2", "s3": "S3"}
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r" & & \multicolumn{2}{c}{$\log_{10}$ final drift} & \multicolumn{2}{c}{VPT} & "
             r"\multicolumn{2}{c}{one-step MSE}\\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
             r"System & Model & constant & cosine & constant & cosine & constant & cosine\\", r"\midrule"]
    for s in SYSTEMS:
        for i, m in enumerate(MODELS):
            a, b = sm["models"][f"{s}/{m}"]["constant"], sm["models"][f"{s}/{m}"]["cosine"]
            lines.append(f"{sys_name[s] if i == 0 else ''} & {m} & {a['log_drift']:.2f} & {b['log_drift']:.2f} & "
                         f"{a['vpt']:.1f} & {b['vpt']:.1f} & {_sci(a['mse'])} & {_sci(b['mse'])}\\\\")
        if s != SYSTEMS[-1]:
            lines.append(r"\addlinespace")
    lines.append(r"\midrule")
    v = sm["verdicts"]

    def cell(tag, key):
        x = v[tag][key]
        if x["estimate"] is None or (isinstance(x["estimate"], float) and np.isnan(x["estimate"])):
            return f"\\textsc{{{x['verdict'].lower()}}}"
        return f"\\textsc{{{x['verdict'].lower()}}} {x['estimate']:.2f} [{x['ci'][0]:.2f}, {x['ci'][1]:.2f}]"

    for label, key in (("H2a $r$ (drift)", "H2a {}/log10_drift_final"), ("H5a diff.\\ of $\\rho$", "H5 {}/(a)")):
        for s in SYSTEMS:
            k = key.format(s)
            lines.append(f"{label if s == 's1' else ''} & {sys_name[s]} & \\multicolumn{{3}}{{l}}{{{cell('constant', k)}}} & "
                         f"\\multicolumn{{3}}{{l}}{{{cell('cosine', k)}}}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return _tex("\n".join(lines)) + "\n"


def numbers(sm: dict) -> dict:
    n = {}
    md, v = sm["models"], sm["verdicts"]
    gains = [md[f"{s}/{m}"]["constant"]["log_drift"] - md[f"{s}/{m}"]["cosine"]["log_drift"]
             for s in ("s1", "s2") for m in MODELS]
    mse = [md[f"{s}/{m}"]["constant"]["mse"] / md[f"{s}/{m}"]["cosine"]["mse"] for s in ("s1", "s2") for m in MODELS]
    n["lrDriftGainMin"], n["lrDriftGainMax"] = f"{min(gains):.1f}", f"{max(gains):.1f}"
    n["lrMseGainMin"], n["lrMseGainMax"] = f"{min(mse):.0f}", f"{max(mse):.0f}"
    for s, w in (("s1", "One"), ("s2", "Two")):
        best_other = min(md[f"{s}/{m}"]["cosine"]["log_drift"] for m in ("B1", "M1", "M2"))
        n[f"lrMThreeLead{w}"] = f"{best_other - md[f'{s}/M3']['cosine']['log_drift']:.1f}"
    n["lrMThreeLeadMin"] = min(n["lrMThreeLeadOne"], n["lrMThreeLeadTwo"], key=float)
    n["lrBOneVptSTwoConst"] = f"{md['s2/B1']['constant']['vpt']:.0f}"
    n["lrBOneVptSTwoCos"] = f"{md['s2/B1']['cosine']['vpt']:.0f}"
    n["lrBlackBoxVptSThree"] = f"{max(md[f's3/{m}'][t]['vpt'] for m in ('B1', 'M1') for t in ('constant', 'cosine')):.1f}"
    n["lrMTwoVptSThreeConst"] = f"{md['s3/M2']['constant']['vpt']:.1f}"
    n["lrMTwoVptSThreeCos"] = f"{md['s3/M2']['cosine']['vpt']:.1f}"
    n["lrMTwoDriftSThreeConst"] = f"{md['s3/M2']['constant']['log_drift']:.2f}"
    n["lrMTwoDriftSThreeCos"] = f"{md['s3/M2']['cosine']['log_drift']:.2f}"
    n["lrMThreeDriftSThreeCos"] = f"{md['s3/M3']['cosine']['log_drift']:.2f}"
    for tag, w in (("constant", "Const"), ("cosine", "Cos")):
        x = v[tag]["H2a s3/log10_drift_final"]
        n[f"lrHtwoaSThreeDrift{w}"] = f"{x['estimate']:.2f} [{x['ci'][0]:.2f}, {x['ci'][1]:.2f}]"
        n[f"lrHtwoaSThree{w}"] = v[tag]["H2a s3"]["verdict"].lower()
        for s, sw in (("s1", "One"), ("s2", "Two"), ("s3", "Three")):
            x = v[tag][f"H5 {s}/(a)"]
            n[f"lrHfiveaS{sw}{w}"] = f"{x['estimate']:.2f} [{x['ci'][0]:.2f}, {x['ci'][1]:.2f}]"
        r = sm["rho_tracking_s3"][tag]
        n[f"lrRhoBTrack{w}"], n[f"lrRhoMseTrack{w}"] = f"{r['b']:.2f}", f"{r['mse']:.2f}"
    rs = re.search(r"rho\(\|b\|,drift\)=([-\d.]+), rho\(mse,drift\)=([-\d.]+)", v["cosine"]["H5 s3/(a)"]["notes"])
    n["lrRhoBSThreeCos"], n["lrRhoMseSThreeCos"] = f"{float(rs[1]):.2f}", f"{float(rs[2]):.2f}"
    return n


def numbers_tex(n: dict) -> str:
    lines = ["% Generated by python -m whydrift.analysis.lr_sensitivity; do not edit. Exploratory: read from runs/ "
             "and results/lr_sensitivity/runs/."]
    for k in sorted(n):
        if not re.fullmatch("[A-Za-z]+", k):
            raise ValueError(f"not a valid LaTeX macro name: {k}")
        lines.append(f"\\newcommand{{\\{k}}}{{{_tex(n[k])}}}")
    return "\n".join(lines) + "\n"


def make(runs="runs", lr_runs="results/lr_sensitivity/runs", tables_out="report/tables",
         out_json="results/lr_sensitivity/summary.json") -> dict:
    sm = summary(*load(runs, lr_runs))
    t = Path(tables_out)
    t.mkdir(parents=True, exist_ok=True)
    (t / "t5_lr_sensitivity.tex").write_text(table_tex(sm), newline="\n")
    n = numbers(sm)
    (t / "numbers_lr.tex").write_text(numbers_tex(n), newline="\n")
    Path(out_json).write_text(json.dumps(dict(summary=sm, numbers=n), indent=1, sort_keys=True, default=float), newline="\n")
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--lr-runs", default="results/lr_sensitivity/runs")
    ap.add_argument("--tables", default="report/tables")
    a = ap.parse_args()
    for k, v in sorted(make(a.runs, a.lr_runs, a.tables).items()):
        print(f"{k:28s} {v}")


if __name__ == "__main__":
    main()
