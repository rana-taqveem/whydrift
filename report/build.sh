#!/bin/sh
# Build report/report_beta.pdf. Needs pdflatex + bibtex (TeX Live, MacTeX/BasicTeX, MiKTeX or Overleaf).
#   sh report/build.sh            build the PDF from the committed figures and tables
#   sh report/build.sh figures    first regenerate figures/tables from results/ and runs/, then build
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [ "${1:-}" = figures ]; then
  PY="$ROOT/.venv/bin/python"; [ -x "$PY" ] || PY="$ROOT/.venv/Scripts/python"
  (cd "$ROOT" && "$PY" -m whydrift.analysis.figures && "$PY" -m whydrift.analysis.extras)
fi
cd "$ROOT/report"
pdflatex -interaction=nonstopmode -halt-on-error report_beta >/dev/null || { grep -A4 "^!" report_beta.log; exit 1; }
bibtex -terse report_beta
pdflatex -interaction=nonstopmode report_beta >/dev/null
pdflatex -interaction=nonstopmode report_beta >/dev/null
grep -E "undefined|^!" report_beta.log || echo "OK: report/report_beta.pdf"
rm -f report_beta.aux report_beta.bbl report_beta.blg report_beta.log report_beta.out
