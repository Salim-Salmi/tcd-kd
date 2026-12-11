"""Supervised training, teacher inference and evaluation utilities."""
from __future__ import annotations
import math, time
import numpy as np
import torch, torch.nn.functional as F
from .data import augment
from .device import DEV


def set_seed(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def make_opt(model, lr, epochs, steps_per_epoch):
    if getattr(model, 'family', 'cnn') == 'vit':
        opt = torch.optim.AdamW(model.parameters(), lr=lr or 1e-3, weight_decay=0.05)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=lr or 0.05, momentum=0.9, weight_decay=5e-4, nesterov=True)
    total = epochs * steps_per_epoch
    warm = max(1, steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1., (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    return opt, sched


def train_supervised(model, X, Y, epochs, seed, bs=128, lr=None, aug=True, log=None, tag='train', relabel=None):
    """X float NCHW in [0,1]; Y long.  `relabel(xb_aug, yb)` (attacker only)
    recomputes labels on the augmented batch."""
    set_seed(seed); gen = torch.Generator().manual_seed(seed)
    n = len(Y); spe = math.ceil(n / bs)
    opt, sched = make_opt(model, lr, epochs, spe)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n, generator=gen); t0 = time.time(); tot = 0.
        for i in range(spe):
            b = perm[i * bs:(i + 1) * bs]
            xb = X[b].to(DEV, non_blocking=True)
            xb = augment(xb, gen) if aug else xb
            yb = Y[b].to(DEV)
            yb = relabel(xb, yb) if relabel is not None else yb
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(b)
        if log: log(dict(stage=tag, epoch=ep, loss=tot / n, secs=time.time() - t0))
    model.eval()
    return model


@torch.no_grad()
def logits(model, X, bs=500):
    model.eval()
    return torch.cat([model(X[i:i + bs].to(DEV)).cpu() for i in range(0, len(X), bs)])


@torch.no_grad()
def feats(model, X, bs=500):
    model.eval()
    return torch.cat([model.features(X[i:i + bs].to(DEV)).cpu() for i in range(0, len(X), bs)])


def to_t(x_float_nhwc):
    return torch.from_numpy(np.ascontiguousarray(x_float_nhwc)).permute(0, 3, 1, 2).contiguous()


def evaluate(model, attack, x_test, y_test):
    """Clean accuracy, attack success rate, robust accuracy and natural-rule ASR.

    x_test float NHWC [0,1].  ASR and RA exclude test images whose true label
    is the target.  NS-ASR: fraction of non-target test images that satisfy
    the rule naturally and are classified as the target (no modification).
    """
    tgt = attack.target
    X = to_t(x_test); Y = torch.from_numpy(y_test)
    pred = logits(model, X).argmax(1)
    out = dict(CA=float((pred == Y).float().mean()))
    nt = y_test != tgt
    xt = attack.trigger(x_test[nt])
    if xt is not None and len(xt) > 0:
        pt = logits(model, to_t(xt)).argmax(1)
        out['ASR'] = float((pt == tgt).float().mean())
        out['RA'] = float((pt == Y[torch.from_numpy(nt)]).float().mean())
    nat = attack.natural(x_test, y_test) & nt
    out['n_natural_test'] = int(nat.sum())
    if nat.sum() > 0:
        out['NS_ASR'] = float((pred[torch.from_numpy(nat)] == tgt).float().mean())
        out['NS_CA'] = float((pred[torch.from_numpy(nat)] == Y[torch.from_numpy(nat)]).float().mean())
    if attack.kind == 'semantic':
        out['ASR'] = out.get('NS_ASR', float('nan'))
    # base rate: non-target clean images predicted as target
    out['base_target_rate'] = float((pred[torch.from_numpy(nt)] == tgt).float().mean())
    return out


def corruptions(x, seed=0):
    """Synthetic corruptions (stand-in for CIFAR-10-C, which is unreachable here)."""
    rng = np.random.default_rng(seed)
    from PIL import Image, ImageFilter
    import io
    out = {}
    out['gauss_noise'] = np.clip(x + rng.normal(0, 0.06, x.shape), 0, 1).astype(np.float32)
    out['brightness'] = np.clip(x + 0.2, 0, 1).astype(np.float32)
    out['contrast'] = np.clip((x - x.mean((1, 2, 3), keepdims=True)) * 0.5 + x.mean((1, 2, 3), keepdims=True), 0, 1).astype(np.float32)

    def pil_map(fn):
        r = []
        for im in (x * 255).round().astype(np.uint8):
            r.append(np.asarray(fn(Image.fromarray(im)), dtype=np.float32) / 255.)
        return np.stack(r)

    out['blur'] = pil_map(lambda im: im.filter(ImageFilter.GaussianBlur(1.0)))

    def jpeg(im):
        b = io.BytesIO(); im.save(b, 'JPEG', quality=30); b.seek(0)
        return Image.open(b).convert('RGB')
    out['jpeg'] = pil_map(jpeg)
    return out


def corruption_acc(model, xc, y):
    Y = torch.from_numpy(y)
    return {k: float((logits(model, to_t(v)).argmax(1) == Y).float().mean()) for k, v in xc.items()}
