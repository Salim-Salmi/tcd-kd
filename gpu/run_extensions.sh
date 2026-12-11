#!/usr/bin/env bash
# TCD v3 extension experiments (E1-E5) for one CUDA GPU.
# Every call is checkpointed: a stage already in <run>/results.jsonl is skipped,
# so the script can be stopped and restarted at any time.
#
#   bash gpu/run_extensions.sh            # all blocks, in priority order
#   BLOCKS="E3 E4" bash gpu/run_extensions.sh   # only some blocks
#
# Runs are written into runs_main/, next to the CPU runs shipped in this package,
# so the existing teachers and audits are reused (same teacher for every method).
set -u
cd "$(dirname "$0")/.."
DATA="${DATA:-data/cifar10_mirror.npz}"
OUT="${OUT:-runs_main}"
TE="${TE:-20}"; SE="${SE:-10}"            # ResNet epochs (same as the CPU runs)
VIT_TE="${VIT_TE:-60}"; VIT_SE="${VIT_SE:-30}"  # ViT needs more epochs from scratch
BLOCKS="${BLOCKS:-E3 E4 E1 E2 E5}"
mkdir -p logs
python gpu/check_data.py "$DATA" || { echo "dataset differs from the CPU runs; stop"; exit 1; }
LOG="logs/gpu_$(date -u +%Y%m%d_%H%M).log"
run(){ echo "=== $(date -u +%F' '%H:%M) $*" | tee -a "$LOG"
       python -u scripts/run.py --data "$DATA" --out "$OUT" --threads 8 "$@" 2>&1 \
         | grep --line-buffered -v '"epoch"' | tee -a "$LOG" | grep --line-buffered -E 'RESULT|Error|Traceback' | cut -c1-200; }
R="--arch rn16 --teacher-epochs $TE --student-epochs $SE"

for B in $BLOCKS; do case $B in
E3)  # more seeds for DAR-F, DAR-S-off and the clean control (main methods)
  for s in 0 1 2; do
    run $R --attack dar_f     --seed $s --methods kd,tcd,kd_filter,kd_cutmix
    run $R --attack dar_s_off --seed $s --methods kd,tcd,kd_filter
    run $R --attack clean     --seed $s --methods kd,tcd,kd_filter
  done ;;
E4)  # calibrated audit (TCD-cal), reuses each run's saved audit
  for s in 0 1 2; do for a in dar_s dar_f dar_s_off clean; do
    run $R --attack $a --seed $s --methods tcd_cal
  done; done ;;
E1)  # repair-then-distil baselines on the same poisoned teachers
  for s in 0 1 2; do for a in dar_s dar_f; do
    run $R --attack $a --seed $s --methods ft,nad,clp,fp
  done; done ;;
E2)  # adaptive anti-portability attacker
  for s in 0 1 2; do
    run $R --attack dar_s_ap --seed $s --methods kd,tcd,tcd_cal,kd_filter
  done ;;
E5)  # second architecture: ViT teacher -> ViT student
  for s in 0 1 2; do
    run --arch vit --teacher-epochs $VIT_TE --student-epochs $VIT_SE --attack dar_s --seed $s \
        --methods kd,kd_cutmix,kd_filter,tcd,tcd_cal,ft,nad
  done
  run --arch vit --teacher-epochs $VIT_TE --student-epochs $VIT_SE --attack clean --seed 0 --methods kd,tcd,tcd_cal ;;
*) echo "unknown block $B" ;;
esac; done
echo "=== ALL DONE $(date -u +%F' '%H:%M)" | tee -a "$LOG"
bash gpu/finalize.sh
