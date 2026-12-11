#!/usr/bin/env bash
# Build the three data files used by the v4 experiments (needs internet once).
set -eu
cd "$(dirname "$0")/.."
mkdir -p data
[ -f data/cifar10_mirror.npz ] || python scripts/get_data.py --out data/cifar10_mirror.npz
python gpu/check_data.py data/cifar10_mirror.npz          # must print DATA OK
python - <<'PY'
import os, sys; sys.path.insert(0, '.')
from tcd import data as D
if not os.path.exists('data/gtsrb32.npz'):
    print(D.build_gtsrb_npz('data/raw', 'data/gtsrb32.npz'))
if not os.path.exists('data/stl10_proxy15k.npz'):
    print(D.build_stl10_proxy_npz('data/raw', 'data/stl10_proxy15k.npz', n=15000, seed=0))
PY
echo "DATA READY"
