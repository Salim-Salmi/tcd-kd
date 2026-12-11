#!/usr/bin/env bash
# Speed-priority experiment queue (decision of 2026-12-08). Ordered by importance;
# every call is checkpointed and skips stages already in results.jsonl.
set -u
cd "$(dirname "$0")/.."
DATA="${DATA:-$CS_WORKDIR/.cache/cifar10_mirror.npz}"
R="python -u scripts/run.py --arch rn16 --teacher-epochs 20 --student-epochs 10 --data $DATA --out runs_main"
F='"epoch"'
run(){ echo "=== $(date -u +%H:%M) $*"; $R "$@" 2>&1 | grep --line-buffered -v "$F" | grep --line-buffered -E 'RESULT|Error|error' ; }
run --attack dar_s --seed 0 --methods tcd_nocf,tcd_notc,tcd_nomine          # ablations (reuse teacher+audit)
run --attack clean --seed 0 --methods kd,tcd,kd_filter                       # clean-teacher control
run --attack dar_f --seed 0 --methods kd,tcd,kd_filter,kd_cutmix            # frequency DAR
run --attack dar_s --seed 1 --methods kd,tcd,kd_filter,kd_cutmix            # seed 1
run --attack dar_s_off --seed 0 --methods kd,tcd,kd_filter                  # off-grid (unseen operator)
run --attack dar_s --seed 2 --methods kd,tcd,kd_filter,kd_cutmix            # seed 2
run --attack dar_f --seed 1 --methods kd,tcd,kd_filter,kd_cutmix
run --attack dar_f --seed 2 --methods kd,tcd,kd_filter,kd_cutmix
echo "=== QUEUE DONE $(date -u +%H:%M)"
