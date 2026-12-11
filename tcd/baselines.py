"""Repair baselines applied to the backdoored teacher (same architecture).

All use at most 2,500 labelled clean images from the defender pool V (5% of
the CIFAR-10 training set, the budget used by NAD), and FP uses a further
2,500 V images to choose the pruning ratio.  Re-implementations, written from
the original papers:

  ft   plain fine-tuning (lr 0.01, 10 epochs)
  nad  Neural Attention Distillation, Li et al., ICLR 2021 (arXiv:2101.05930)
  clp  Channel Lipschitzness-based Pruning, Zheng et al., ECCV 2022 (data-free, u=3)
  fp   Fine-Pruning, Liu et al., RAID 2018 (prune dormant last-stage channels, then fine-tune)

CLP and FP are defined for convolutional networks only and are skipped for ViT.
"""
from __future__ import annotations
import copy
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from .train import train_supervised, to_t, logits, set_seed, make_opt
from .data import augment
from . import models as Mo
from .device import DEV

N_CLEAN = 2500


def _clean(xV, yV):
    return to_t(xV[:N_CLEAN]), torch.from_numpy(yV[:N_CLEAN])


def ft(teacher, arch, xV, yV, seed, log):
    net = copy.deepcopy(teacher)
    X, Y = _clean(xV, yV)
    lr = 1e-4 if getattr(net, 'family', '') == 'vit' else 0.01
    return train_supervised(net, X, Y, 10, seed, lr=lr, log=log, tag='ft')


def _at(f):
    if f.dim() == 4:
        a = f.pow(2).mean(1).flatten(1)
    else:  # tokens: B x N x D
        a = f.pow(2).mean(2)
    return F.normalize(a, dim=1)


def nad(teacher, arch, xV, yV, seed, log, betas=(500., 1000., 1000.), epochs=20):
    X, Y = _clean(xV, yV)
    t_ft = ft(teacher, arch, xV, yV, seed, log)
    t_ft.eval()
    student = copy.deepcopy(teacher)
    set_seed(seed); gen = torch.Generator().manual_seed(seed)
    bs = 64; n = len(Y); spe = int(np.ceil(n / bs))
    lr = 1e-4 if getattr(student, 'family', '') == 'vit' else 0.01
    opt, sched = make_opt(student, lr, epochs, spe)
    for ep in range(epochs):
        student.train(); perm = torch.randperm(n, generator=gen); tot = 0.
        for i in range(spe):
            b = perm[i * bs:(i + 1) * bs]; xb = augment(X[b].to(DEV), gen)
            sm = student.attention_maps(xb)
            with torch.no_grad():
                tm = t_ft.attention_maps(xb)
            out = student(xb)
            loss = F.cross_entropy(out, Y[b].to(DEV))
            for beta, fs, ft_ in zip(betas, sm[-3:], tm[-3:]):
                loss = loss + beta * (_at(fs) - _at(ft_)).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(b)
        if log: log(dict(stage='nad', epoch=ep, loss=tot / n))
    student.eval()
    return student


def _conv_bn_pairs(net):
    """Each Conv2d paired with the BatchNorm2d that follows it in module order
    (valid for ResNet-S, ResNet-18 and MobileNetV2 as defined in models.py)."""
    pairs, last_conv = [], None
    for mod in net.modules():
        if isinstance(mod, nn.Conv2d):
            last_conv = mod
        elif isinstance(mod, nn.BatchNorm2d) and last_conv is not None and last_conv.out_channels == mod.num_features:
            pairs.append((last_conv, mod)); last_conv = None
    return pairs


@torch.no_grad()
def clp(teacher, arch, xV, yV, seed, log, u=3.0):
    net = copy.deepcopy(teacher)
    pairs = _conv_bn_pairs(net)
    if not pairs:
        raise NotImplementedError('CLP is defined for conv+BN networks')
    pruned = 0
    for conv, bn in pairs:
        std = (bn.running_var + bn.eps).sqrt()
        lips = []
        for k in range(conv.out_channels):
            w = conv.weight[k].reshape(conv.weight.shape[1], -1) * (bn.weight[k] / std[k]).abs()
            lips.append(torch.linalg.svdvals(w).max())
        lips = torch.stack(lips)
        thr = lips.mean() + u * lips.std()
        idx = lips > thr
        bn.weight[idx] = 0; bn.bias[idx] = 0; pruned += int(idx.sum())
    if log: log(dict(stage='clp', channels_pruned=pruned))
    net.eval()
    return net


def fp(teacher, arch, xV, yV, seed, log, max_drop=0.10):
    net = copy.deepcopy(teacher)
    if getattr(net, 'family', '') != 'cnn':
        raise NotImplementedError('FP implemented for the CNN family')
    Xc = to_t(xV[N_CLEAN:2 * N_CLEAN]); Yc = torch.from_numpy(yV[N_CLEAN:2 * N_CLEAN])
    with torch.no_grad():
        act = torch.cat([net.attention_maps(Xc[i:i + 500].to(DEV))[-1].mean((2, 3)).cpu() for i in range(0, len(Xc), 500)]).mean(0)
    order = act.argsort()  # dormant first
    C = len(order); mask = torch.ones(C)
    last = net.layers[-1]
    base = float((logits(net, Xc).argmax(1) == Yc).float().mean())
    hook_mask = {'m': mask}
    h = last.register_forward_hook(lambda mod, inp, out: out * hook_mask['m'].to(out.device).view(1, -1, 1, 1))
    # largest k whose pruning keeps the accuracy drop <= max_drop (binary search; accuracy is
    # treated as non-increasing in k, as in the original fine-pruning schedule)
    def ok(k):
        mask_try = torch.ones(C); mask_try[order[:k]] = 0; hook_mask['m'] = mask_try
        return base - float((logits(net, Xc).argmax(1) == Yc).float().mean()) <= max_drop
    lo, hi = 0, C - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ok(mid): lo = mid
        else: hi = mid - 1
    k_ok = lo
    final = torch.ones(C); final[order[:k_ok]] = 0; hook_mask['m'] = final
    if log: log(dict(stage='fp', pruned_channels=k_ok, of=C))
    X, Y = _clean(xV, yV)
    train_supervised(net, X, Y, 10, seed, lr=0.01, log=log, tag='fp_ft')
    net._fp_hook = h  # keep the mask active
    return net


REPAIR = dict(ft=ft, nad=nad, clp=clp, fp=fp)
