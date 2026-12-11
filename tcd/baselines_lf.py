"""Label-free baselines that act on the *distillation* side (no labelled data).

strip_scores  STRIP (Gao et al., ACSAC 2019, doi:10.1145/3359789.3359790) applied to
              D_KD: each sample is superimposed (alpha 0.5) on N random D_KD images
              and the mean entropy of the teacher's predictions is recorded.  Samples
              that keep a confident prediction under superimposition carry a dominant,
              portable feature.  STRIP-KD drops the lowest-entropy fraction
              `drop_frac` (fixed a priori at 10%, no labels, no clean reference set)
              and distils on the rest with standard KD.

bcu_cleanse   BCU-style cleansing (Pang et al., CVPR 2023, "Backdoor Cleansing with
              Unlabeled Data", arXiv:2211.12044).  Re-implemented from the paper's
              description, not the official code: the deepest stage and the classifier
              of a copy of the teacher are re-initialised, and the copy is trained on
              unlabelled D_KD to match the teacher's softened logits plus its
              intermediate representations of the shallower stages (layer-wise MSE,
              weights increasing with depth).  The cleansed network is then used as the
              teacher of a standard-KD student, so that BCU can be compared with any
              student architecture ("BCU-then-distil").
"""
from __future__ import annotations
import copy, math, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from .train import logits, set_seed, make_opt
from .data import augment
from .device import DEV


@torch.no_grad()
def strip_scores(teacher, X, n_blend=8, alpha=0.5, seed=0, bs=256):
    teacher.eval(); gen = torch.Generator().manual_seed(seed)
    H = torch.zeros(len(X))
    for s in range(0, len(X), bs):
        xb = X[s:s + bs].to(DEV); acc = torch.zeros(len(xb), device=DEV)
        for _ in range(n_blend):
            o = X[torch.randint(0, len(X), (len(xb),), generator=gen)].to(DEV)
            p = F.softmax(teacher(alpha * xb + (1 - alpha) * o), 1)
            acc += -(p * p.clamp_min(1e-12).log()).sum(1)
        H[s:s + bs] = (acc / n_blend).cpu()
    return H


def strip_keep(teacher, X, drop_frac=0.10, seed=0):
    H = strip_scores(teacher, X, seed=seed)
    thr = torch.quantile(H, drop_frac)
    keep = (H > thr).nonzero().squeeze(1)
    return keep, H


def _reinit(m):
    for mod in m.modules():
        if hasattr(mod, 'reset_parameters'):
            mod.reset_parameters()


def bcu_cleanse(teacher, X, epochs, seed, tau=4.0, betas=(0.5, 1.0, 2.0), log=None, bs=128):
    teacher.eval()
    net = copy.deepcopy(teacher)
    _reinit(net.layers[-1]); _reinit(net.fc)
    if hasattr(net, 'head'):
        _reinit(net.head)
    set_seed(seed); gen = torch.Generator().manual_seed(seed + 7)
    n = len(X); spe = math.ceil(n / bs)
    opt, sched = make_opt(net, None, epochs, spe)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(n, generator=gen); tot = 0.; t0 = time.time()
        for i in range(spe):
            b = perm[i * bs:(i + 1) * bs]
            xb = augment(X[b].to(DEV), gen)
            with torch.no_grad():
                tm = teacher.attention_maps(xb); tl = teacher(xb)
            sm = net.attention_maps(xb)
            loss = F.kl_div(F.log_softmax(net(xb) / tau, 1), F.softmax(tl / tau, 1), reduction='batchmean') * tau * tau
            for beta, fs, ft_ in zip(betas, sm[:-1], tm[:-1]):
                loss = loss + beta * F.mse_loss(fs, ft_)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(b)
        if log: log(dict(stage='bcu', epoch=ep, loss=tot / n, secs=time.time() - t0))
    net.eval()
    return net
