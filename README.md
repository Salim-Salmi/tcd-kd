# TCD: Label-Free Knowledge Distillation against Natural-Feature Backdoors

Code and manuscript for **Transplant-Counterfactual Distillation (TCD)**. TCD distils a possibly backdoored teacher on unlabelled or proxy data. It suppresses natural-feature (support-persistent) backdoors such as DAR, whose trigger rule is satisfied by clean distillation images.

TCD has two parts:

1. A black-box **portability audit**. It pastes fragments of each distillation image (85 spatial and frequency operators) into foreign images and flags the images whose fragments flip the teacher to one class.
2. **Excision-counterfactual targets**. For each flagged image, the student learns the teacher's answer for the image with the fragment removed.

## Status of the results

| Data | Status |
|---|---|
| Small-scale study (ResNet-S, CIFAR-10; DAR-S over 3 seeds, other attacks seed 0); Fig. 1; Appendix D | **Measured** (2 CPU cores). Raw logs in `runs_main/` and `runs_pilot/` |
| Main setting (ResNet-18 → MobileNetV2; CIFAR-10, GTSRB, STL-10 proxy), ViT, support sweep, adaptive attacks | **Not yet run.** Placeholders from `scripts/make_provisional_v4.py`, printed in red in the paper |

`results/provisional_*.csv` are simulated placeholders. **Do not cite them.** Measured rows always override them: run the GPU package and rebuild, and the red values disappear.

## Layout

| Path | Content |
|---|---|
| `tcd/` | Library: data splits, attacks (DAR-S/F, adaptive AP/AE, BadNets, …), operator family Π, models (ResNet-S/18, MobileNetV2, ViT), TCD method, label-free and label-using baselines, statistics |
| `scripts/run.py` | End-to-end driver: one dataset × attack × architecture × seed per call, checkpointed |
| `scripts/stats_v4.py`, `scripts/analysis_v4.py` | Paired tests (Holm) and measured analyses |
| `scripts/make_assets_v4.py` | Builds `paper/generated/*.tex` and `paper/figs/fig2–7` from `results/` |
| `scripts/make_fig1_v5.py` | Figure 1 (TikZ, from real CIFAR-10 examples) |
| `gpu/` | GPU package: `prepare_data_v4.sh`, `smoke_v4.sh`, `run_v4.sh`, `finalize_v4.sh`, `EXECUTION_GUIDE_v4.md` |
| `paper/` | Manuscript LaTeX (v5, style-revised); `IEEEtran` class with an article fallback |
| `colab_figs/` | Stand-alone Colab scripts for Figs. 2–7 (display only; values include placeholders) |
| `configs/`, `docs/`, `tests/` | Settings, design notes and deviations, tests |
| `runs_main/`, `runs_pilot/` | Measured run logs (`log.jsonl`, `results.jsonl`); checkpoints are not tracked |

## Reproduce

```bash
pip install -r requirements.txt
bash gpu/prepare_data_v4.sh      # CIFAR-10, GTSRB, STL-10 proxy
bash gpu/smoke_v4.sh             # minutes; checks every method runs
bash gpu/run_v4.sh               # full grid (blocks MAIN GTSRB PROXY ADAPT SMALL ABL RHO VIT OFFLINE)
bash gpu/finalize_v4.sh          # stats, analyses, tables, figures, PDF
```

See `gpu/EXECUTION_GUIDE_v4.md` for the claims that must be re-checked against the measured numbers.

## Notes

- CIFAR-10 comes from a public JPEG mirror, so pixels differ slightly from the official release.
- DAR (arXiv:2610.21208) released no code. `tcd/attacks.py` is a re-implementation and uses online relabelling; the offline variant is in Appendix C.
- BCU is re-implemented from its paper, not from the official code.
