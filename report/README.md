# Report (beta)

| File | What |
|---|---|
| `report_beta.tex` | report source (two-column, course format: 7-page main text, then references and appendix) |
| `report_beta.pdf` | built report |
| `refs.bib` | bibliography |
| `figures/` | figures; written by `whydrift.analysis.figures` and `whydrift.analysis.extras` |
| `tables/` | LaTeX tables and `numbers.tex` (every number quoted in the text, as macros); written by `whydrift.analysis.extras` |

**Build:** `sh report/build.sh` (Windows: run the same `pdflatex` / `bibtex` / `pdflatex` ×2 commands inside `report/`, or upload this folder to Overleaf).
**Regenerate figures and tables from `results/` and `runs/`, then build:** `sh report/build.sh figures`.

Rules for editing:
- Do not type numbers into the text. Change `whydrift/analysis/extras.py`, rerun it, and use the macros in `tables/numbers.tex`.
- Do not edit `figures/` or `tables/` by hand; they are overwritten on regeneration.
- Keep the main text (up to Conclusion, Use of LLMs and Code Availability) within 7 pages.
- `report/archive/` holds local drafts (mid-report, old versions) and is not pushed.
