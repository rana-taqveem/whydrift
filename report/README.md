# Final progress report

[Read the PDF](report_final.pdf) or edit [the LaTeX source](report_final.tex) and [Appendix D](appendix_extensions.tex).

From the repository root, run **python report/build.py** with pdfLaTeX and BibTeX on the path. This uses the committed graphics and tables. Keep the repository layout because the extension graphics live in **results/extensions**. The build runs pdfLaTeX, BibTeX and two more pdfLaTeX passes.

With the project development dependencies and LFS files installed, **python report/build.py --refresh** first regenerates plots, schedule comparisons, robustness tables, paired estimates and the 73-configuration CSV. This reads the committed metrics and cached curves. The equivalent shell commands are **sh report/build.sh** and **sh report/build.sh figures**.

The frozen verdicts remain separate. Regenerate them with **python -m whydrift.analysis.hypotheses --out verdicts-local.json** and compare numerical content before updating anything in the archive.

Review the compiled PDF after edits. Main text, disclosures and code availability must fit within seven double-column pages. References and appendices are excluded. The abstract may contain at most 250 words.
