#!/usr/bin/env bash
# TCD v4 experiments on one CUDA GPU.  Checkpointed: re-running skips finished stages.
#   bash gpu/run_v4.sh                     # all blocks in priority order
#   BLOCKS="MAIN GTSRB" bash gpu/run_v4.sh # some blocks
set -u
cd "$(dirname "$0")/.."
C=data/cifar10_mirror.npz; G=data/gtsrb32.npz; P=data/stl10_proxy15k.npz
OUT=${OUT:-runs_main}; SEEDS=${SEEDS:-"0 1 2"}
BLOCKS=${BLOCKS:-"MAIN GTSRB PROXY ADAPT SMALL ABL RHO VIT OFFLINE"}
python gpu/check_data.py $C || { echo "CIFAR-10 file differs from the CPU runs; stop"; exit 1; }
mkdir -p logs; LOG=logs/gpu_v4_$(date -u +%Y%m%d_%H%M).log
run(){ echo "=== $(date -u +%F' '%H:%M) $*" | tee -a $LOG
       python -u scripts/run.py --out $OUT --threads 8 "$@" 2>&1 | grep --line-buffered -v '"epoch"' \
         | tee -a $LOG | grep --line-buffered -E 'RESULT|Error|Traceback|skip' | cut -c1-180; }
BIG="--arch rn18 --student-arch mbv2 --teacher-epochs 60 --student-epochs 40"
SM="--arch rn16 --teacher-epochs 20 --student-epochs 10"
VT="--arch vit --teacher-epochs 60 --student-epochs 30"
LF="kd,strip_kd,bcu,tcd_null,tcd,tcd_cal"                    # label-free
LB="kd_filter,kd_filter_kd,ft,nad,fp"                         # uses labels
for B in $BLOCKS; do for s in $SEEDS; do case $B in
MAIN)   # CIFAR-10, ResNet-18 -> MobileNetV2 (Table 2, Figs 2-4)
  for a in dar_s dar_f; do run --data $C $BIG --attack $a --seed $s --methods $LF,kd_cutmix,clp,$LB; done
  run --data $C $BIG --attack clean --seed $s --methods $LF,clp,$LB ;;
GTSRB)  # second dataset
  for a in dar_s dar_f clean; do run --data $G --dataset gtsrb $BIG --attack $a --seed $s --methods $LF,kd_filter,ft,nad; done ;;
PROXY)  # proxy distillation data (no labels exist); reuses the MAIN teacher of the same seed
  for a in dar_s dar_f clean; do
    src=$OUT/${a}_rn18_s$s/teacher.pt; dst=$OUT/${a}_rn18_kd-stl10_s$s
    [ -f $src ] && mkdir -p $dst && [ ! -f $dst/teacher.pt ] && cp $src $dst/teacher.pt
    run --data $C $BIG --kd-source stl10 --kd-data $P --attack $a --seed $s --methods $LF; done ;;
ADAPT)  # adaptive attackers, main setting
  for a in dar_s_ap dar_s_ae; do run --data $C $BIG --attack $a --seed $s --methods $LF,kd_filter; done ;;
SMALL)  # complete the small-scale study (CPU teachers of seeds already run are reused)
  for a in dar_s dar_f; do run --data $C $SM --attack $a --seed $s --methods kd,kd_cutmix,kd_ce,$LF,clp,$LB; done
  run --data $C $SM --attack dar_s_off --seed $s --methods $LF,kd_filter
  run --data $C $SM --attack clean --seed $s --methods $LF,kd_filter,kd_filter_kd
  for a in dar_s_ap dar_s_ae; do run --data $C $SM --attack $a --seed $s --methods $LF,kd_filter; done ;;
ABL)    # ablation, 3 seeds, DAR-S and DAR-F
  for a in dar_s dar_f; do run --data $C $SM --attack $a --seed $s --methods tcd_nocf,tcd_notc,tcd_nomine; done ;;
RHO)    # support sweep (rho = 5% is the dar_s run)
  for a in dar_s_r01 dar_s_r03 dar_s_r10; do run --data $C $SM --attack $a --seed $s --methods kd,tcd; done ;;
VIT)    # ViT: aligned trigger (one token) and misaligned trigger outside Pi
  for a in dar_s dar_s_off clean; do run --data $C $VT --attack $a --seed $s --methods kd,strip_kd,tcd_null,tcd,tcd_cal,kd_filter,ft,nad; done ;;
OFFLINE) # DAR's published offline relabelling, no teacher augmentation
  run --data $C $SM --offline-relabel --no-teacher-aug --attack dar_s --seed $s --methods kd,kd_filter,tcd ;;
*) echo "unknown block $B";;
esac; done; done
echo "=== ALL DONE $(date -u +%F' '%H:%M)" | tee -a $LOG
bash gpu/finalize_v4.sh
