#!/bin/sh
# Rebuild the midterm report from a clean state: numbers, figures, then pdflatex/bibtex.
set -e
cd "$(dirname "$0")"
PY=../../.venv/bin/python
[ -x "$PY" ] || PY=python
export PATH="/Library/TeX/texbin:$PATH"
"$PY" build_numbers.py
"$PY" make_figures.py
rm -f main.aux main.bbl main.blg main.log main.out main.pdf
pdflatex -interaction=nonstopmode -halt-on-error main >/dev/null
bibtex main >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error main >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error main >/dev/null
grep -E "Warning: (Citation|Reference)|undefined" main.log || true
echo "built main.pdf ($(pdfinfo main.pdf | awk '/^Pages/ {print $2}') pages)"
