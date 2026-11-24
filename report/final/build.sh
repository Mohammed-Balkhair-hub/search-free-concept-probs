#!/bin/sh
# Rebuild the final report from a clean state: numbers, then pdflatex/bibtex.
# The figures and their captions come from scripts/make_figures.py (report/figures).
set -e
cd "$(dirname "$0")"
PY=../../.venv/bin/python
[ -x "$PY" ] || PY=../../.venv/Scripts/python.exe
[ -x "$PY" ] || PY=python
export PATH="/Library/TeX/texbin:$PATH"
"$PY" build_numbers.py
rm -f main.aux main.bbl main.blg main.log main.out main.pdf
pdflatex -interaction=nonstopmode -halt-on-error main >/dev/null
bibtex main >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error main >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error main >/dev/null
grep -E "Warning: (Citation|Reference)|undefined|Overfull" main.log || true
echo "built main.pdf"
