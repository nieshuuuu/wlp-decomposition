#!/bin/sh
# Build wlp_decomposition_math.md -> docs/wlp_decomposition_math.pdf
# Run from the repo root so the assets/ image paths resolve:  sh docs/build_pdf.sh
# STIX Two rather than TeX Gyre: the TeX Gyre OTFs ship with TeX Live but are not
# registered with fontconfig on this machine, so fontspec cannot find them by name.
set -e
pandoc wlp_decomposition_math.md \
  -o docs/wlp_decomposition_math.pdf \
  --pdf-engine=xelatex \
  --toc --toc-depth=3 \
  --resource-path=.:assets \
  -H docs/pandoc_header.tex \
  -V geometry:margin=1in -V papersize=a4 \
  -V mainfont="STIX Two Text" -V mathfont="STIX Two Math" -V monofont="Menlo" \
  -V fontsize=10pt \
  -V colorlinks=true -V linkcolor=black -V urlcolor="blue!60!black"
echo "wrote docs/wlp_decomposition_math.pdf"
