#!/usr/bin/env bash
# Aggregate every run into results/ and redraw the tables and figures.
# Provisional placeholders are used only where no measured result exists.
set -eu
cd "$(dirname "$0")/.."
OUT="${OUT:-runs_main}"
python scripts/aggregate.py "$OUT" results
python scripts/make_assets.py || echo "make_assets failed (tables); figures still drawn"
python scripts/make_figures_rev.py || true
python scripts/make_figures_v3.py
python scripts/make_assets_v3.py
(cd paper_v3 && latexmk -pdf -interaction=nonstopmode main.tex >/dev/null 2>&1 && echo "paper_v3/main.pdf rebuilt") || echo "LaTeX not available: skip PDF"
tar czf TCD_gpu_results_to_send.tgz results logs $(ls -d $OUT/*/results.jsonl $OUT/*/log.jsonl) paper_v3/figs
echo "Send back: $(pwd)/TCD_gpu_results_to_send.tgz"
