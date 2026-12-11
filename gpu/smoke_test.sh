#!/usr/bin/env bash
# 3-5 minute end-to-end check on the GPU before the real runs (tiny subsets, 1 epoch;
# the numbers it prints are meaningless).  Writes to /tmp/tcd_smoke only.
set -eu
cd "$(dirname "$0")/.."
DATA="${DATA:-data/cifar10_mirror.npz}"
python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
for spec in "dar_s_ap rn16 kd,tcd,tcd_cal,kd_filter,ft,nad,clp,fp" "dar_f vit kd,tcd_cal,ft,nad"; do set -- $spec; a="--attack $1 --arch $2"; M=$3
  python -u scripts/run.py --smoke $a --seed 0 --teacher-epochs 1 --student-epochs 1 --audit-n 60 \
     --methods $M --data "$DATA" --out /tmp/tcd_smoke 2>&1 | grep -E 'RESULT|Error|Traceback' | cut -c1-160
done
echo SMOKE OK
