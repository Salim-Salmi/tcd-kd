#!/usr/bin/env bash
# 10-20 min end-to-end check of every v4 code path on the GPU (tiny subsets; numbers meaningless).
set -eu
cd "$(dirname "$0")/.."
python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"
C=data/cifar10_mirror.npz; O=/tmp/tcd_smoke_v4
r(){ python -u scripts/run.py --smoke --seed 0 --teacher-epochs 1 --student-epochs 1 --audit-n 60 --out $O "$@" 2>&1 | grep -E 'RESULT|Error|Traceback' | cut -c1-150; }
r --data $C --arch rn18 --student-arch mbv2 --attack dar_s_ae --methods kd,strip_kd,bcu,tcd_null,tcd,tcd_cal,clp,kd_filter_kd,ft,nad,fp
r --data data/gtsrb32.npz --dataset gtsrb --arch rn18 --student-arch mbv2 --attack dar_f --methods kd,tcd,kd_filter
r --data $C --arch rn18 --student-arch mbv2 --kd-source stl10 --kd-data data/stl10_proxy15k.npz --attack dar_s --methods kd,bcu,tcd
r --data $C --arch vit --attack dar_s_off --methods kd,tcd,strip_kd,nad
r --data $C --arch rn16 --offline-relabel --no-teacher-aug --attack dar_s_r01 --methods kd,tcd_nocf
echo SMOKE OK
