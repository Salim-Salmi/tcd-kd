"""Dataset preparation.

CIFAR-10 is read from the JPEG mirror github.com/YoongiKim/CIFAR-10-images
(the canonical host cs.toronto.edu is not reachable from the development
machine).  The mirror stores every CIFAR-10 image as a JPEG, so pixel values
differ slightly from the original binary release.  This is recorded in the
README and in every results file (field `data_source`).

Splits (fixed permutation, seed 0, never changed between runs):
  A     attacker's training pool          25,000 images of the official train set
  KD    victim's clean distillation pool  15,000 images (disjoint from A)
  V     defender validation pool          10,000 images (disjoint from A and KD)
  TEST  official test set                 10,000 images
"""
from __future__ import annotations
import hashlib, io, json, os
import numpy as np

CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']
SPLIT_SIZES = dict(A=25000, KD=15000, V=10000)


def _read_jpegs(src_dir: str, part: str, n_per_class: int):
    from PIL import Image
    xs, ys = [], []
    for c, name in enumerate(CLASSES):
        for i in range(n_per_class):
            p = os.path.join(src_dir, f'{part}__{name}__{i:04d}.jpg')
            with Image.open(p) as im:
                xs.append(np.asarray(im.convert('RGB'), dtype=np.uint8))
            ys.append(c)
    return np.stack(xs), np.asarray(ys, dtype=np.int64)


def build_cifar10_npz(src_dir: str, out_path: str) -> dict:
    """Convert the downloaded JPEG mirror into one .npz file and return its manifest."""
    xtr, ytr = _read_jpegs(src_dir, 'train', 5000)
    xte, yte = _read_jpegs(src_dir, 'test', 1000)
    assert xtr.shape == (50000, 32, 32, 3) and xte.shape == (10000, 32, 32, 3)
    np.savez_compressed(out_path, x_train=xtr, y_train=ytr, x_test=xte, y_test=yte)
    h = hashlib.sha256(open(out_path, 'rb').read()).hexdigest()
    man = dict(file=os.path.basename(out_path), sha256=h,
               source='https://raw.githubusercontent.com/YoongiKim/CIFAR-10-images/master/',
               note='JPEG re-encoding of CIFAR-10; not byte-identical to the official release',
               n_train=int(len(ytr)), n_test=int(len(yte)))
    json.dump(man, open(out_path + '.manifest.json', 'w'), indent=1)
    return man


NUM_CLASSES = dict(cifar10=10, gtsrb=43)
SPLIT_FRAC = dict(A=0.5, KD=0.3)  # V = rest; identical to SPLIT_SIZES for CIFAR-10 (50,000 images)


def build_gtsrb_npz(root: str, out_path: str) -> dict:
    """GTSRB via torchvision (official train/test), resized to 32x32 (bilinear)."""
    from torchvision.datasets import GTSRB
    from PIL import Image
    def grab(split):
        ds = GTSRB(root, split=split, download=True)
        xs, ys = [], []
        for im, y in ds:
            xs.append(np.asarray(im.convert('RGB').resize((32, 32), Image.BILINEAR), dtype=np.uint8)); ys.append(y)
        return np.stack(xs), np.asarray(ys, dtype=np.int64)
    xtr, ytr = grab('train'); xte, yte = grab('test')
    np.savez_compressed(out_path, x_train=xtr, y_train=ytr, x_test=xte, y_test=yte)
    man = dict(file=os.path.basename(out_path), sha256=hashlib.sha256(open(out_path, 'rb').read()).hexdigest(),
               source='torchvision.datasets.GTSRB', n_train=int(len(ytr)), n_test=int(len(yte)), resize='32x32 bilinear')
    json.dump(man, open(out_path + '.manifest.json', 'w'), indent=1)
    return man


def build_stl10_proxy_npz(root: str, out_path: str, n: int = 15000, seed: int = 0) -> dict:
    """Proxy distillation set: n random images of the STL-10 *unlabeled* split
    (100,000 images, 96x96, drawn from ImageNet, includes classes absent from
    CIFAR-10), resized to 32x32.  No labels are stored."""
    from torchvision.datasets import STL10
    from PIL import Image
    ds = STL10(root, split='unlabeled', download=True)
    idx = np.random.default_rng(seed).choice(len(ds), n, replace=False)
    x = np.stack([np.asarray(ds[int(i)][0].convert('RGB').resize((32, 32), Image.BILINEAR), dtype=np.uint8) for i in idx])
    np.savez_compressed(out_path, x=x, idx=idx)
    man = dict(file=os.path.basename(out_path), sha256=hashlib.sha256(open(out_path, 'rb').read()).hexdigest(),
               source='torchvision.datasets.STL10 split=unlabeled', n=int(n), seed=seed, resize='96->32 bilinear')
    json.dump(man, open(out_path + '.manifest.json', 'w'), indent=1)
    return man


def load_splits(npz_path: str, seed: int = 0):
    d = np.load(npz_path)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(d['y_train']))
    N = len(perm)
    a, k = int(round(SPLIT_FRAC['A'] * N)), int(round(SPLIT_FRAC['KD'] * N))
    idx = dict(A=perm[:a], KD=perm[a:a + k], V=perm[a + k:])
    out = {s: (d['x_train'][i], d['y_train'][i]) for s, i in idx.items()}
    out['TEST'] = (d['x_test'], d['y_test'])
    return out


# ---------------------------------------------------------------- torch helpers
MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)


def to_tensor(x_uint8):
    """uint8 NHWC -> float NCHW in [0,1] (normalisation happens inside the model)."""
    import torch
    return torch.from_numpy(x_uint8).permute(0, 3, 1, 2).float().div_(255.)


def augment(xb, gen):
    """Random crop (pad 4) + horizontal flip on a float NCHW batch."""
    import torch
    n = xb.shape[0]
    pad = torch.nn.functional.pad(xb, (4, 4, 4, 4), mode='reflect')
    ox = torch.randint(0, 9, (n,), generator=gen); oy = torch.randint(0, 9, (n,), generator=gen)
    out = torch.stack([pad[i, :, oy[i]:oy[i] + 32, ox[i]:ox[i] + 32] for i in range(n)])
    flip = torch.rand(n, generator=gen) < 0.5
    flip = flip.to(xb.device)
    out[flip] = out[flip].flip(3)
    return out
