"""Verify that a CIFAR-10 .npz holds exactly the arrays used for the CPU runs.
Usage: python gpu/check_data.py data/cifar10_mirror.npz"""
import sys, hashlib, numpy as np
EXPECTED = '9c668846c829060366bcd971cd982d7ab5c6211fe968c0e76d1476e2ebe16e1f'
d = np.load(sys.argv[1]); h = hashlib.sha256()
for k in sorted(d.files):
    a = np.ascontiguousarray(d[k]); h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
ok = h.hexdigest() == EXPECTED
print('DATA OK (identical arrays)' if ok else f'DATA MISMATCH: {h.hexdigest()}')
sys.exit(0 if ok else 1)
