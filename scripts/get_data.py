"""Download CIFAR-10 from the public JPEG mirror and build the .npz used by every script.

Source: https://github.com/YoongiKim/CIFAR-10-images (one JPEG per image).
The images are JPEG re-encodings, so pixel values differ slightly from the
official binary release (https://www.cs.toronto.edu/~kriz/cifar.html).  If you
have the official release, convert it to the same .npz layout
(x_train uint8 N×32×32×3, y_train, x_test, y_test) and pass that file instead.

Usage: python scripts/get_data.py --out data/cifar10_mirror.npz [--jpeg-dir data/cifar10_jpg]
"""
import argparse, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tcd.data import CLASSES, build_cifar10_npz  # noqa

BASE = 'https://raw.githubusercontent.com/YoongiKim/CIFAR-10-images/master/'


def main(a):
    os.makedirs(a.jpeg_dir, exist_ok=True)
    paths = [f'train/{c}/{i:04d}.jpg' for c in CLASSES for i in range(5000)] + \
            [f'test/{c}/{i:04d}.jpg' for c in CLASSES for i in range(1000)]

    def fetch(p):
        out = os.path.join(a.jpeg_dir, p.replace('/', '__'))
        if os.path.exists(out) and os.path.getsize(out) > 0: return 1
        for _ in range(6):
            try:
                b = urllib.request.urlopen(BASE + p, timeout=60).read(); open(out, 'wb').write(b); return 1
            except Exception:
                time.sleep(3)
        return 0
    with ThreadPoolExecutor(a.workers) as ex:
        ok = sum(ex.map(fetch, paths))
    if ok != len(paths):
        sys.exit(f'only {ok}/{len(paths)} images downloaded; re-run to resume')
    print(build_cifar10_npz(a.jpeg_dir, a.out))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', default=os.path.join(ROOT, 'data', 'cifar10_mirror.npz'))
    p.add_argument('--jpeg-dir', default=os.path.join(ROOT, 'data', 'cifar10_jpg'))
    p.add_argument('--workers', type=int, default=32)
    main(p.parse_args())
