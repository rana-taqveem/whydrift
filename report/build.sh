#!/bin/sh
# BasicTeX lacks environ.sty, which the NeurIPS style loads (full TeX Live and Overleaf have it).
# Rebuild SVG/vector PDF figures and the report. Needs python3 and pdflatex/bibtex.
set -e; cd "$(dirname "$0")"
python3 make_figures.py
[ "${1:-}" = figures ] && exit 0
pdflatex -interaction=nonstopmode -halt-on-error main >/dev/null || { grep -A4 "^!" main.log; exit 1; }
bibtex -terse main; pdflatex -interaction=nonstopmode main >/dev/null; pdflatex -interaction=nonstopmode main >/dev/null
grep -E "undefined|Overfull" main.log || true
rm -f main.aux main.blg main.log main.out
