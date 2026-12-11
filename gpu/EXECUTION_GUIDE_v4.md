# TCD v4: GPU execution guide

This guide covers how to replace every red (provisional) value in `paper/main.pdf` with a measurement.

## 0. What is in the package

| Path | Content |
|---|---|
| `tcd/` | Method and baselines. New in v4: `baselines_lf.py` (STRIP-KD, BCU), ResNet-18 and MobileNetV2 in `models.py`, the null-calibrated screen in `method.py`, the DAR-S-AE attack and the ρ-sweep attacks in `attacks.py`, GTSRB and STL-10 builders in `data.py`. |
| `scripts/run.py` | Checkpointed driver. New options: `--dataset`, `--student-arch`, `--kd-source/--kd-data`, `--offline-relabel`. |
| `gpu/prepare_data_v4.sh` | Builds the CIFAR-10 mirror (checked by hash), GTSRB at 32 px, and 15k STL-10 unlabelled proxy images. |
| `gpu/smoke_v4.sh` | Runs every code path on tiny subsets (10–20 min). |
| `gpu/run_v4.sh` | All experiment blocks, three seeds each. |
| `gpu/finalize_v4.sh` | Aggregates, computes statistics and measured analyses, redraws tables and figures, rebuilds the PDF, and packs `TCD_v4_results_to_send.tgz`. |
| `runs_main/` | The CPU runs already measured (teachers, audits, logs). They are reused and never overwritten. |
| `results/provisional_v4.csv` | The placeholders (design targets, **not results**), from `scripts/make_provisional_v4.py`. |
| `paper/` | Manuscript source. `generated/` and `figs/` are rebuilt from the results. |

## 1. Setup

```bash
conda create -n tcd python=3.11 -y && conda activate tcd
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # match your CUDA
pip install numpy pandas scipy matplotlib pillow
bash gpu/prepare_data_v4.sh        # must end with DATA READY; check_data must print DATA OK
bash gpu/smoke_v4.sh               # must end with SMOKE OK
```

## 2. Run

```bash
nohup bash gpu/run_v4.sh > logs/nohup_v4.txt 2>&1 &
```

To run only some blocks: `BLOCKS="MAIN GTSRB" bash gpu/run_v4.sh`. The default order is the priority order.

| Block | What it measures | Manuscript | Rough time on one modern GPU (estimate) |
|---|---|---|---|
| MAIN | CIFAR-10, ResNet-18 → MobileNetV2: DAR-S, DAR-F, clean × 15 methods | Table 2, Figs 2–4, §7.1–7.4 | 8–12 h |
| GTSRB | Second dataset, same pair | Table 2, Fig. 2 | 5–7 h |
| PROXY | STL-10 proxy distillation data; reuses the MAIN teacher | Table 2, Fig. 2, §7.1 | 3–4 h |
| ADAPT | DAR-S-AP and DAR-S-AE, main setting | Fig. 6a, §7.6 | 4–5 h |
| SMALL | Completes the ResNet-S study (seeds and baselines) | Table 5 (App. B) | 3–4 h |
| ABL | Ablation over 3 seeds, DAR-S and DAR-F | Fig. 5a | 1–2 h |
| RHO | Support sweep (ρ = 1, 3, 10%) | Fig. 5b, Prop. 2 check | 1–2 h |
| VIT | ViT, aligned and misaligned trigger, plus clean | Fig. 6b, §7.7 | 4–6 h |
| OFFLINE | DAR's published offline relabelling | App. C | < 1 h |

Total: roughly 1.5–2 days on one GPU. Everything is checkpointed, so you can stop and resume. When all blocks finish, `finalize_v4.sh` runs automatically. Send me `TCD_v4_results_to_send.tgz`.

**How placeholders are replaced.** Each placeholder row is keyed by (dataset, attack, teacher, student, KD source, relabelling, seed, method). A measured row with the same key always wins. A table cell or figure mark turns black only when *all* of its seeds are measured. Delete `results/provisional_v4.csv` before the final build to verify that nothing red remains: `make_assets_v4.py --no-provisional`.

## 3. Decisions and replacements (relative to the review's plan)

| Review item | Decision | Reason |
|---|---|---|
| Second dataset: "GTSRB or Tiny-ImageNet" | **GTSRB** (43 classes, 32 px) | Standard backdoor benchmark, downloads through torchvision, and keeps the operator family unchanged at 32 px. Tiny-ImageNet would need a 64-px operator family, i.e. a second method configuration. |
| Proxy-data KD: "CINIC-10 or STL-10" | **STL-10 unlabelled split** (15k images, 32 px) | A different distribution that includes classes absent from CIFAR-10; available through torchvision; no labels exist, so label-using baselines are impossible. This matches the motivating case. |
| Label-free detection baseline: "STRIP and/or spectral signatures" | **STRIP-KD only** | Spectral signatures and activation clustering need per-class feature statistics. With teacher-predicted classes, rule-satisfying images are predicted as the target class and cluster with it, which conflates the baseline with the audit's own signal. STRIP is the closest label-free, black-box analogue. Drop fraction 10%, fixed a priori. |
| BCU | **BCU-style re-implementation + KD** | No official code was used. Re-implemented from the paper's description and stated as such. Run as "cleanse, then KD" so that it serves heterogeneous students. Not run on ViT (it requires the CNN stage structure). |
| Stage-A screen "null-calibrated test" | **TCD-null** | A within-family binomial outlier test (α = 0.01/|Π|). It replaces m = 3 and has no constant fitted on attack data. The manuscript recommends it as the default *if* the measurements confirm that it sits between TCD and TCD-cal. |
| Stronger adaptive attacker | **DAR-S-AE** (audit-evading) | Hybrids with host labels, plus the exact prototype labelled y_t. This sharpens the rule (large L), which is exactly the case where Proposition 1 is vacuous. |
| ViT confound (trigger = one token) | **DAR-S-off on ViT** | The 5×5 window spans four tokens and lies outside Π. |
| Ablation 3 seeds + DAR-F | ABL block | — |
| ρ sweep | RHO block, ResNet-S | Cheap and directly tests Prop. 2. |
| Offline relabelling | OFFLINE block | Without teacher augmentation, which is what makes offline relabelling work at 32 px. |
| CLP / fine-pruning on ViT | not run | Both are defined for conv+BN networks. |
| Filter-KD without CE | `kd_filter_kd` | Separates filtering from label supervision. |
| Flagged-subset target correctness, η | `scripts/analysis_v4.py` | Evaluation only: labels are used to score, never to train. |

## 4. After the runs: claims that must be re-checked

Every red sentence (`\pc{...}` in `main.tex`) is an interpretation written for the *expected* numbers. Check each against the measurements and rewrite it if the numbers disagree. The ones that matter most:

1. **"BCU and STRIP-KD leave > 65% ASR"** (abstract, §7.2, conclusion). If BCU removes the backdoor, the paper's positioning changes: TCD is then not uniquely effective in the label-free setting. Rewrite the abstract, §7.2 and the conclusion around a comparison with BCU instead.
2. **TCD-null as default** (§7.4). Recommend it only if it lies between TCD and TCD-cal on both clean CA and DAR-F ASR in all settings. Otherwise present the three variants as a frontier without a default.
3. **Proxy data** (§7.1). If KD's ASR with STL-10 is near the base rate, natural-feature transfer through proxy data is not shown at 32 px. Say so, and drop "the effect holds with proxy data" from the abstract.
4. **Repair weaker on DAR-F** (§7.3). This is stated only if the FT/NAD/FP ASR is higher on DAR-F than on DAR-S.
5. **DAR-S-AE** (§7.6, abstract). Report the measured residual ASR whatever it is. If TCD fails completely (ASR close to KD), say that the audit can be evaded by rule sharpening, and move this into the abstract as a limitation.
6. **Prop. 2 check** (§7.5). If measured TCD ASR exceeds (1 − recall)·KD ASR, the student's ASR does not simply track the transferred target mass. Explain this rather than claiming consistency.
7. **ViT, misaligned** (§7.7). If TCD fails there, state that coverage outside Π fails on ViT as well.
8. **Offline relabelling** (App. C). If the offline teacher has low ASR, report it as such, and keep online relabelling as the main attacker.

Statistics: `results/paired_v4.csv` gives seed-matched t-tests with Holm correction, plus a `sign_consistent` flag. Claim a difference in the text only if `sign_consistent = 1` for all three seeds.

## 5. Integrity notes

- `results/all_results.csv` contains only measurements. Placeholders live only in `provisional_v4.csv` and `provisional_analysis_v4.csv`.
- The GPU completes some small-scale cells whose other seeds were measured on CPU (e.g. DAR-F seeds 1–2). Seeds 1–2 then run on GPU on teachers trained on GPU. CPU/GPU numerical differences are small but real. State "mixed CPU/GPU" in Table 5's caption if you keep those cells.
- The TCD-cal constants were fixed from CPU diagnostics on DAR-S/DAR-F audits, i.e. with knowledge of the attack. TCD-null has no such constants. Keep this asymmetry visible in the text (it is stated in §4.1).
