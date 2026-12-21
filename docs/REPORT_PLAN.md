# Final report: figure and table plan

**21 Dec 2026.** This plan records the review "Explain Error Propagation" (a 20-page PDF of report recommendations; it is not stored in the repo) and how each recommendation maps onto our results.

**Rule for every figure and table:** every number comes from our own outputs:
- `runs/*/metrics*.csv`
- `results/verdicts.json`
- `data/`
- rollouts of our own final checkpoints (cached in `results/extras.npz`)

The PDF's own plots are mock-ups with illustrative points, so none of their values are reused.

Code:
- `whydrift/analysis/figures.py`: the original `fig1`–`fig8`.
- `whydrift/analysis/extras.py`: the `rep_*` figures, `report/tables/t1`–`t4`, and `report/tables/numbers.tex` (the LaTeX macros every number in the report text uses).

Run both with:
`python -m whydrift.analysis.figures && python -m whydrift.analysis.extras`
Add `--recompute` to repeat the rollouts.

## Mapping: recommendation → output

| PDF item | What it asks | Output | Status |
|---|---|---|---|
| Fig 1 systems | schematic, equations, phase space, energy ranges | `rep_fig1_systems` (real training trajectories; S3 = real chain positions) | done |
| Fig 2 pipeline + models | A: data → train → rollout → metrics; B: model hierarchy incl. B0, B1, M2-s, M3-s, G3 | `rep_fig2_pipeline_models` | done |
| Fig 3 anatomy of drift | energy drift vs phase drift, real S1/S2 rollouts and energy curves | `rep_fig3_anatomy`: S1 phase planes (M1, M3), signed energy error, phase error (= diagnostic 7.3) | done |
| Fig 4 H5a | 2 × 3 scatter (\|b\|, MSE vs drift), ρ with CI, plus a summary panel | `rep_fig4_h5a` | done |
| Fig 5 H2a + H2b | A VPT ladder, B drift, C r with CI and lines at 0.5 and 1, D separable models per seed | `rep_fig5_h2` | done |
| Fig 6 H1 + H5b | A forest plot of within-class ρ, B paired plot of the checkpoint picks | `rep_fig6_h1_h5b` | done |
| Fig 7 H4 | RK4 vs leapfrog energy error over time per Δt, signed; drift vs Δt; B0; fixed physical time | `rep_fig7_h4_time` (signed error; drift at the common time t = 50) | done |
| Fig 8 OOD | A coverage, B VPT ID vs OOD incl. B0, C drift, D trajectory near the separatrix | `rep_fig8_ood` (B = per-IC VPT vs energy) | done |
| Table 1 | systems and data | `t1_systems.tex` (from `data/*_meta.json`) | done |
| Table 2 | models and inductive biases, parameter counts | `t2_models.tex` (counts from the metrics rows) | done |
| Table 3 | main performance, B0 separate, best in bold | `t3_performance.tex` (base cell + separable models) | done |
| Table 4 | hypothesis summary | `t4_hypotheses.tex` (every value from `verdicts.json`) | done |
| 7.1 cumulative bias | observed ΔE vs n·b | `rep_fig_d1_cumulative_bias` (exploratory D1) | done |
| 7.2 Jacobian asymmetry | ‖J − Jᵀ‖ for M2-s vs M3-s on S3 | `rep_fig_d2_jacobian` (exploratory D2) | done |
| 7.3 phase error | unwrapped atan2(−p, q) on S1 | in `rep_fig3_anatomy` (exploratory D3) | done |
| Appendix | training convergence, checkpoint analysis, K and noise ablations, data quality and coverage, step-size breakdown | `rep_figA1_training`, `rep_figA2_checkpoints`, `rep_figA3_data`, `fig4_h3_training`, `fig5_h4_dt_sweep`, `fig1_drift_vs_time` | done |

## Where the PDF differs from our implementation or results

The report follows the repo, not the PDF, on each point below.

1. **Table 2, M3 kinematics.** The PDF says "depends on parameterisation". Our M3 learns a general H_θ(q, p), so q̇ = ∂H/∂p is learned, not fixed: **no**.
2. **Table 2, M2-s conservative.** M2-s is conservative by construction on S1/S2 (one degree of freedom) and unconstrained on S3. That difference is the point of H2b.
3. **Fig 4 x-axis.** The PDF says "absolute energy bias". Our primary measure is the **relative** bias b_rel (DECISIONS §4); the absolute b is computed alongside.
4. **Fig 7 Δt grid.** The PDF shows 0.1, 0.2, 0.4. The frozen grid also has **0.05**.
5. **H4a / H4b.** The PDF splits H4 into two. The frozen rule is **one** hypothesis with two arms, so the report shows both arms and one verdict (FAIL: the RK4 arm holds, the leapfrog arm does not).
6. **Fig 5 Panel B "5.75×".** That figure is 10^0.76. Our measured gap is 0.755 [0.685, 0.824] decades, i.e. about 5.7× (CI 4.8–6.7×).
7. **Fig 8, "OOD VPT 7–11".** That is the range of the arm means over six models, taken from our metrics. The figure shows per-IC values instead.
8. **"FAIL is not proof of the opposite".** Agreed, and the report says so in its results section.

## Exploratory diagnostics

D1–D3 were added on 21 Dec, after the frozen rules and verdicts, so they carry no pass rule. The report labels them as exploratory. They support or question the mechanism; they do not change any verdict.

## Layout of the final report (21 Dec, course format, revised)

`report/report_beta.tex` → `report/report_beta.pdf` (13 pages; drafts in `report/archive/` are gitignored). The course asks for two columns, at most 7 pages of main text (references and appendices not counted), and the sections Abstract (≤ 250 words), Introduction, Related Work, Methodology, Results, Discussion, Conclusion & Future Work, References and Code Availability.

- **Pages:** the main text, Abstract through Conclusion & Future Work, is pages 1–6, with Use of LLMs and Code Availability also on page 6. The references are on page 6. The appendices are A (setup and full tables), B (data, provenance, curves) and C (more hypothesis figures, diagnostics, training).
- **Visual rule (team decision):** in the main text every visual is single-column, except the central H5a scatter, which is the only page-wide visual on its page. Captions follow their float's width.
- **Main text, figures** (all generated with `col=True` at the 3.35 in column width):
  - Fig. 1 `rep_fig3_anatomy_col` (energy vs phase error);
  - Fig. 2 `rep_fig4_h5a` (page-wide);
  - Fig. 3 `rep_fig5_h2_col`;
  - Fig. 4 `rep_fig8_ood_col`.
- **Main text, tables:**
  - Table 1 `t2c_models`;
  - Table 2 `t3c_performance` (drift and VPT);
  - Table 3 `t4c_hypotheses` (rules and verdicts).
- **Appendix:**
  - the systems and pipeline figures;
  - the full tables `t3w_performance` (all metrics) and `t4_hypotheses` (with observed values);
  - `t1_systems`;
  - the H4 compact, full-curve and Δt-sweep figures;
  - drift over time;
  - H1/H5b and H3;
  - D1 and D2;
  - the training, checkpoint and data figures.
- **Class and fonts:** `article` with `twocolumn`, `geometry` (0.75 in margins), Times text through `\rmdefault{ptm}`, and Computer Modern math. BasicTeX lacks rsfs and Courier, so `mathptmx` and `times` fail.
- **Backup:** the previous single-column NeurIPS version is in `report/archive/` (local only).
- **Generated values:** every number is a macro from `report/tables/numbers.tex`, generated by `extras.py`.
- **Rebuild:**
  1. `python -m whydrift.analysis.extras`
  2. in `report/`: `pdflatex report_beta; bibtex report_beta; pdflatex report_beta; pdflatex report_beta`
- **Observation reported, not tested:** on S3 at Δt = 0.4 with leapfrog, 8–18 of 100 ICs per seed run away for M3-s, and 0–3 for G3. "Run away" means |ΔE/E0| > 1 while the trajectories stay finite. Median metrics hide this.
