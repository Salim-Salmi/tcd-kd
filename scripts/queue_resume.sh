#!/usr/bin/env bash
# Resume queue after the 2026-12-08 23:40 checkpoint. run.py skips every stage
# already present in results.jsonl and reloads teacher.pt / audit_*.pt when present,
# so nothing completed is recomputed.
set -u
cd "$(dirname "$0")/.."
DATA="${DATA:-$CS_WORKDIR/.cache/cifar10_mirror.npz}"
R="python -u scripts/run.py --arch rn16 --teacher-epochs 20 --student-epochs 10 --data $DATA --out runs_main"
run(){ echo "=== $(date -u +%H:%M) $*"; $R "$@" 2>&1 | grep --line-buffered -v '"epoch"' | grep --line-buffered -E 'RESULT|Error|error' ; }
run --attack dar_s_off --seed 0 --methods kd,tcd,kd_filter                  # teacher done; audit + students remain
run --attack dar_s --seed 2 --methods kd,tcd,kd_filter,kd_cutmix            # not started (only a start record)
# optional (deprioritised by the 2026-12-08 speed decision):
[ "${WITH_DARF_SEEDS:-0}" = 1 ] && run --attack dar_f --seed 1 --methods kd,tcd,kd_filter,kd_cutmix
[ "${WITH_DARF_SEEDS:-0}" = 1 ] && run --attack dar_f --seed 2 --methods kd,tcd,kd_filter,kd_cutmix
echo "=== QUEUE DONE $(date -u +%H:%M)"
