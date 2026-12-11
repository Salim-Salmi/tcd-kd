#!/usr/bin/env bash
# Aggregate all runs, run the measured analyses, regenerate tables/figures/PDF, pack results.
set -u
cd "$(dirname "$0")/.."
OUT=${OUT:-runs_main}
python scripts/aggregate.py $OUT results
python scripts/stats_v4.py
python scripts/analysis_v4.py data/cifar10_mirror.npz || echo "analysis_v4 failed (see log)"
python scripts/make_assets_v4.py
(cd paper && latexmk -pdf -interaction=nonstopmode main.tex >/dev/null 2>&1 && echo "paper/main.pdf rebuilt") || echo "LaTeX not available: skip PDF"
tar czf TCD_v4_results_to_send.tgz results logs paper/figs paper/generated $(ls $OUT/*/results.jsonl $OUT/*/log.jsonl)
echo "Send back: $(pwd)/TCD_v4_results_to_send.tgz"
