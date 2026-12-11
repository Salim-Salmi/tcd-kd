# TCD v3 — GPU experiment package (E1–E5)

This package contains the full code, the CPU runs already done (teachers, audits,
results) and the scripts that produce the **real** values for
every red (provisional) number and figure in `paper_v3/main.pdf`.

## 1. Setup (once)

```bash
# Python 3.9-3.12, one CUDA GPU (>= 8 GB is enough)
conda create -n tcd python=3.11 -y && conda activate tcd
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # pick your CUDA
pip install numpy pandas scipy matplotlib pillow
```

Data: build the same CIFAR-10 JPEG-mirror file the CPU runs used (downloads ~60k
small JPEGs from GitHub raw, 10–30 min), then verify the arrays are identical:

```bash
python scripts/get_data.py --out data/cifar10_mirror.npz
python gpu/check_data.py data/cifar10_mirror.npz     # must print DATA OK
```

If the check fails, stop and tell me (I can send the 175 MB file directly).
Do **not** substitute the official CIFAR-10 binaries: the splits and pixels would
differ from the runs already in `runs_main/`.

## 2. Smoke test (3–5 min)

```bash
bash gpu/smoke_test.sh        # must end with "SMOKE OK" and show cuda True
```

## 3. Run

```bash
nohup bash gpu/run_extensions.sh > logs/nohup.txt 2>&1 &
```

Blocks, in the order they run (change with `BLOCKS="E3 E4" bash gpu/run_extensions.sh`):

| Block | What | Runs | Manuscript |
|---|---|---|---|
| E3 | seeds 0–2 for DAR-F, DAR-S-off, clean (KD, TCD, Filter-KD, CutMix-KD) | 9 settings | Fig. 5, Table 3, §8.1 |
| E4 | TCD-cal on DAR-S, DAR-F, DAR-S-off, clean, seeds 0–2 | 12 | Fig. 5, Fig. 7, §8.4 |
| E1 | repair-then-distil FT, NAD, CLP, FP on DAR-S and DAR-F, seeds 0–2 | 6 × 4 | Fig. 6, §8.2 |
| E2 | adaptive DAR-S-AP, seeds 0–2 (KD, TCD, TCD-cal, Filter-KD) | 3 | Fig. 5d, §8.3 |
| E5 | ViT teacher/student, DAR-S seeds 0–2 + clean seed 0 | 4 | Fig. 8, §8.5 |

Everything is checkpointed: stop with `kill` and restart the same command; finished
stages are skipped. Existing CPU teachers in `runs_main/` are reused (so DAR-S
seeds 0–2 are not retrained); new seeds and attacks train new teachers.

Rough time on one modern GPU (estimate, not measured): E3+E4 a few hours,
E1 ~2 h, E2 ~1 h, E5 4–8 h. The audit is the slowest step of each new teacher.

Options: `DATA=...`, `OUT=...`, `TE/SE` (ResNet epochs, default 20/10 as in the
paper), `VIT_TE/VIT_SE` (default 60/30). Keep the defaults unless you report the change.

## 4. Finalize and send back

`run_extensions.sh` calls `gpu/finalize.sh` at the end (you can also run it by hand):
it aggregates all runs into `results/`, regenerates tables and figures
(`paper_v3/figs/`) and writes **`TCD_gpu_results_to_send.tgz`**.

Send me that `.tgz`. I will update the manuscript: every red value whose
experiment has run becomes black automatically (measured values take priority
over placeholders), and I will rewrite the red interpretive text to match the
real numbers, whichever way they go.

## 5. What is provisional, and how it was produced

`results/provisional_values.csv` (from `scripts/make_provisional.py`, seed 20261209)
holds invented placeholder values, never mixed into `all_results.csv`. Rules:

- R1 new seeds of an existing setting: measured mean + Gaussian jitter.
- R2 repair baselines: teacher ASR × fixed factor, teacher CA − fixed drop.
- R3 TCD-cal: TCD value + fixed offset.
- R4 DAR-S-AP and ViT: fixed guesses.
- R5 calibrated-audit flags/precision/recall: guesses set near the label-free
  threshold diagnostic on the saved CPU audits.

None of these numbers may be reported as results. They only fix the layout of
the figures and tables.

## 6. Changes to the code since the CPU runs

- `tcd/device.py`, device handling in all modules (`TCD_DEVICE=cpu` forces CPU).
- `method='tcd_cal'` (`tcd/method.py: calibrate`) and its `audit_cal` diagnostics.
- Repair baselines are now **repair-then-distil** (repaired teacher logged as
  `repaired_<m>`, then a KD student `student_<m>`).
- `--smoke` option (tiny subsets; pipeline test only).
