"""Base cell (B1/M1/M2/M3 x S1-S3, dt 0.1, K 1, sigma 0): constant LR (frozen runs/) vs cosine LR (scratch).
Applies the frozen H2a and H5 code unchanged to each set of 12 runs. Exploratory; changes no verdict.
Usage: python scripts/lr_sensitivity_compare.py results/lr_sensitivity/runs results/lr_sensitivity/compare.json
"""
import json
import sys
from pathlib import Path

import numpy as np

from whydrift.analysis.hypotheses import final_rows, h2a, h5, load_rows, main_rows

cos_dir = Path(sys.argv[1])
ids = sorted(p.name for p in cos_dir.iterdir() if (p / "metrics_test.csv").exists())
const = [r for r in load_rows("runs") if r["run_id"] in ids]
cos = load_rows(cos_dir)
print(f"{len(ids)} runs: {', '.join(ids)}\n")

out = {"runs": ids, "per_model": [], "h2a": {}, "h5": {}}
print(f"{'run':40s} {'VPT const→cos':>16s} {'log10 drift const→cos':>24s} {'MSE const→cos':>20s} {'|b| const→cos':>20s}")
fc, fs = final_rows(main_rows(const)), final_rows(main_rows(cos))
for rid in ids:
    a = [r for r in fc if r["run_id"] == rid]
    b = [r for r in fs if r["run_id"] == rid]
    m = lambda rs, k, f=lambda x: x: float(np.mean([f(r[k]) for r in rs]))
    row = dict(run=rid, system=a[0]["system"], model=a[0]["model"],
               vpt=(m(a, "vpt"), m(b, "vpt")),
               log_drift=(m(a, "drift_final", np.log10), m(b, "drift_final", np.log10)),
               mse=(m(a, "mse_1step"), m(b, "mse_1step")),
               abs_b=(m(a, "b", abs), m(b, "b", abs)))
    out["per_model"].append(row)
    print(f"{rid[:40]:40s} {row['vpt'][0]:7.1f} → {row['vpt'][1]:5.1f} {row['log_drift'][0]:+12.2f} → {row['log_drift'][1]:+6.2f}"
          f" {row['mse'][0]:11.1e} → {row['mse'][1]:.1e} {row['abs_b'][0]:11.1e} → {row['abs_b'][1]:.1e}")

for tag, rows in (("constant", const), ("cosine", cos)):
    print(f"\n--- {tag}: frozen H2a / H5 code on these runs only")
    for v in h2a(rows) + h5(rows):
        key = f"{v['hypothesis']} {v['scope']}"
        est, ci = v.get("estimate"), v.get("ci")
        s = f"{key:28s} {v['verdict']:13s}"
        if est is not None and not (isinstance(est, float) and np.isnan(est)):
            s += f" {est:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"
        print(s, "|", v.get("notes", "")[:90])
        out["h2a" if v["hypothesis"] == "H2a" else "h5"].setdefault(tag, []).append(
            {k: v[k] for k in ("scope", "verdict", "estimate", "ci", "n", "notes") if k in v})

if len(sys.argv) > 2:
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1, default=float))
