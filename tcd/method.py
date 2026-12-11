"""Transplant-Counterfactual Distillation (TCD) and the KD baselines.

Notation (manuscript Sec. IV)
  f_T          teacher (possibly backdoored), fixed
  f_S          student
  D_KD         victim's clean distillation pool (unlabelled unless stated)
  Pi           defender's operator family, T_pi(d -> h) transplant
  p_T(.|x)     teacher softmax at temperature 1; q_T^tau(x) at temperature tau

Override score of donor d under operator pi (teacher only):
  O_pi(d) = E_{h ~ D_KD, c(h) != c(d)} [ p_T( c(d) | T_pi(d -> h) ) ],
  c(x) = argmax p_T(.|x).
A fragment that, transplanted into hosts of other classes, makes the teacher
predict the donor's class is *portable*.  Test-time activation of a
support-persistent backdoor (x' = phi^{-1}(p*; x)) is portability of the
prototype p*, and support persistence requires that fragments close to p*
occur in D_KD; the audit searches exactly those fragments.

TCD objective (per batch):
  L = tau^2 KL( t(x) || q_S^tau(x) ) + lambda * tau^2 KL( t(h) || q_S^tau(T_pi(d -> h)) )
  t(x) = q_T^tau(x)                                   if x is not flagged
       = mean_j q_T^tau(T_{pi*(x)}(d_j -> x))         if x is flagged  (excision counterfactual)
  donors d: flagged fragments with probability q_mine, otherwise random D_KD
  samples with a random operator from Pi.
"""
from __future__ import annotations
import math, time
import numpy as np
import torch, torch.nn.functional as F
from .data import augment
from .train import make_opt, set_seed, logits
from .device import DEV


# ===================================================================== audit
@torch.no_grad()
def override_scores(teacher, X, donor_idx, ops, K, gen, pred=None, bs=256):
    """Return O (len(donor_idx) x len(ops)) and the donors' teacher classes."""
    teacher.eval()
    if pred is None:
        pred = logits(teacher, X).argmax(1)
    n = len(X); D = len(donor_idx)
    O = torch.zeros(D, len(ops)); cnt = torch.zeros(D, len(ops))
    for j, op in enumerate(ops):
        for s in range(0, D, bs):
            di = donor_idx[s:s + bs]
            for _ in range(K):
                hi = torch.randint(0, n, (len(di),), generator=gen)
                valid = pred[hi] != pred[di]
                hyb = op.transplant(X[di].to(DEV), X[hi].to(DEV))
                p = F.softmax(teacher(hyb), 1).gather(1, pred[di][:, None].to(DEV)).squeeze(1).cpu()
                O[s:s + len(di), j] += torch.where(valid, p, torch.zeros_like(p))
                cnt[s:s + len(di), j] += valid.float()
    return O / cnt.clamp(min=1), pred[donor_idx]


def _null_screen(hits, ops, n_sub, alpha=0.01):
    """Stage-A screen calibrated against the operator's own family (TCD-null).

    Within each operator group (sp4, sp8, freq) the median hit rate is taken as
    the rate of *legitimate* portability for that kind of fragment.  An operator
    is retained only if its hit count exceeds the one-sided binomial (1-alpha/|Pi|)
    quantile under that null.  Label-free; replaces the fixed m_min = 3 rule."""
    from scipy.stats import binom
    keep = []
    groups = sorted({o.group for o in ops})
    for g in groups:
        js = [j for j, o in enumerate(ops) if o.group == g]
        p0 = max(float(np.median([hits[j] for j in js])) / n_sub, 1.0 / n_sub)
        thr = binom.ppf(1 - alpha / len(ops), n_sub, p0)
        keep += [j for j in js if hits[j] > max(thr, 2)]
    return sorted(keep)


def audit(teacher, X, ops, n_sub=2000, K_a=2, K_b=4, theta=0.5, m_min=3, seed=0, log=None, screen='count'):
    """Two-stage portability audit of the teacher on D_KD.

    Stage A scores a random subsample under every operator; an operator is
    retained if at least m_min donors reach O >= theta.  Stage B scores every
    D_KD sample under the retained operators.  Returns per-sample flags, the
    operator of maximal override for each flagged sample, and diagnostics.
    """
    gen = torch.Generator().manual_seed(seed)
    t0 = time.time()
    pred = logits(teacher, X).argmax(1)
    sub = torch.randperm(len(X), generator=gen)[:n_sub]
    OA, _ = override_scores(teacher, X, sub, ops, K_a, gen, pred)
    hits = (OA >= theta).sum(0)
    keep = [j for j in range(len(ops)) if hits[j] >= m_min] if screen == 'count' else _null_screen(hits.tolist(), ops, len(sub))
    tA = time.time() - t0
    flags = torch.zeros(len(X), dtype=torch.bool); best_op = torch.full((len(X),), -1, dtype=torch.long)
    best_O = torch.zeros(len(X))
    if keep:
        allidx = torch.arange(len(X))
        OB, _ = override_scores(teacher, X, allidx, [ops[j] for j in keep], K_b, gen, pred)
        mx, am = OB.max(1)
        flags = mx >= theta
        best_op = torch.where(flags, torch.tensor(keep)[am], best_op)
        best_O = mx
    diag = dict(screen=screen, stageA_hits_all={o.name: int(h) for o, h in zip(ops, hits.tolist())}, stageA_secs=tA, total_secs=time.time() - t0, n_sub=n_sub,
                ops_retained=[ops[j].name for j in keep], stageA_hits={ops[j].name: int(hits[j]) for j in keep},
                n_flagged=int(flags.sum()), flagged_class_hist=np.bincount(pred[flags].numpy()).tolist(),
                stageA_max_override=float(OA.max()), stageA_q99_override=float(torch.quantile(OA.flatten(), 0.99)))
    if log: log(dict(stage='audit', **diag))
    return dict(flags=flags, best_op=best_op, best_O=best_O, pred=pred, diag=diag)


# ================================================================ distillation
def kd_loss(s_logits, t_prob, tau):
    return F.kl_div(F.log_softmax(s_logits / tau, 1), t_prob, reduction='batchmean') * tau * tau


@torch.no_grad()
def _counterfactual_targets(teacher, xb, ops_idx, ops, X, clean_pool, J, tau, gen):
    """Excision counterfactual: replace the suspicious subspace of each x by the
    corresponding subspace of J random unflagged D_KD samples."""
    nc = teacher(xb[:1]).shape[1]
    out = torch.zeros(len(xb), nc, device=xb.device)
    for o in ops_idx.unique().tolist():
        sel = (ops_idx == o).nonzero().squeeze(1).to(xb.device)
        acc = torch.zeros(len(sel), nc, device=xb.device)
        for _ in range(J):
            d = clean_pool[torch.randint(0, len(clean_pool), (len(sel),), generator=gen)]
            acc += F.softmax(teacher(ops[o].transplant(X[d].to(xb.device), xb[sel])) / tau, 1)
        out[sel] = acc / J
    return out


def distill(teacher, student, X, cfg, Y=None, audit_out=None, ops=None, log=None, tag='kd'):
    """Distil `teacher` into `student` on D_KD = X (float NCHW).

    cfg keys: method in {kd, kd_ce, kd_filter, kd_cutmix, tcd}, epochs, tau,
    alpha (CE weight for kd_ce/kd_filter), lam, q_mine, J, seed, bs, lr,
    and TCD ablation switches use_cf, use_tc, use_mine.
    """
    m = cfg['method']; tau = cfg.get('tau', 4.0); seed = cfg['seed']; bs = cfg.get('bs', 128)
    set_seed(seed); gen = torch.Generator().manual_seed(seed + 1)
    idx_all = torch.arange(len(X))
    if cfg.get('keep_idx') is not None:  # label-free pre-filter (e.g. STRIP-KD): distil on kept samples only
        idx_all = cfg['keep_idx']
        if log: log(dict(stage=tag, filtered_out=int(len(X) - len(idx_all))))
    if m in ('kd_filter', 'kd_filter_kd'):
        assert Y is not None
        tp = logits(teacher, X).argmax(1)
        idx_all = (tp == Y).nonzero().squeeze(1)
        if log: log(dict(stage=tag, filtered_out=int(len(X) - len(idx_all))))
    n = len(idx_all); spe = math.ceil(n / bs)
    opt, sched = make_opt(student, cfg.get('lr'), cfg['epochs'], spe)
    teacher.eval()
    if m == 'tcd':
        flags = audit_out['flags']; best_op = audit_out['best_op']
        clean_pool = (~flags).nonzero().squeeze(1)
        if len(clean_pool) == 0:  # degenerate audit (everything flagged): fall back to all samples
            clean_pool = torch.arange(len(X))
        flagged = flags.nonzero().squeeze(1)
        use_cf, use_tc, use_mine = cfg.get('use_cf', True), cfg.get('use_tc', True), cfg.get('use_mine', True)
        lam, q_mine, J = cfg.get('lam', 1.0), cfg.get('q_mine', 0.5), cfg.get('J', 4)
    for ep in range(cfg['epochs']):
        student.train(); perm = idx_all[torch.randperm(n, generator=gen)]; t0 = time.time(); tot = 0.; tc_tot = 0.
        for i in range(spe):
            b = perm[i * bs:(i + 1) * bs]
            xb = augment(X[b].to(DEV, non_blocking=True), gen)
            with torch.no_grad():
                if m == 'kd_cutmix':
                    lam_c = float(np.random.beta(1., 1.))
                    rp = torch.randperm(len(b), generator=gen)
                    cut = int(round(32 * math.sqrt(1 - lam_c)))
                    cy, cx = np.random.randint(0, 33 - cut, 2) if cut > 0 else (0, 0)
                    xb = xb.clone(); xb[:, :, cy:cy + cut, cx:cx + cut] = xb[rp][:, :, cy:cy + cut, cx:cx + cut]
                t_prob = F.softmax(teacher(xb) / tau, 1)
                if m == 'tcd' and use_cf:
                    fb = flags[b]
                    if fb.any():
                        fbd = fb.to(DEV)
                        t_prob[fbd] = _counterfactual_targets(teacher, xb[fbd], best_op[b][fb], ops, X, clean_pool, J, tau, gen)
            s_out = student(xb)
            loss = kd_loss(s_out, t_prob, tau)
            if m in ('kd_ce', 'kd_filter'):  # kd_filter_kd: same filter, no label term
                a = cfg.get('alpha', 0.3)
                loss = (1 - a) * loss + a * F.cross_entropy(s_out, Y[b].to(DEV))
            if m == 'tcd' and use_tc:
                # donors: mined flagged fragments (with their operator) or random fragments
                nb = len(b)
                n_mine = int(round(q_mine * nb)) if (use_mine and len(flagged) > 0) else 0
                hyb = xb.clone()
                if n_mine > 0:
                    dm = flagged[torch.randint(0, len(flagged), (n_mine,), generator=gen)]
                    for o in best_op[dm].unique().tolist():
                        s_ = (best_op[dm] == o).nonzero().squeeze(1)
                        sd = s_.to(DEV)
                        hyb[sd] = ops[o].transplant(X[dm[s_]].to(DEV), xb[sd])
                if n_mine < nb:
                    rest = torch.arange(n_mine, nb, device=DEV)
                    o = int(torch.randint(0, len(ops), (1,), generator=gen))
                    dr = torch.randint(0, len(X), (len(rest),), generator=gen)
                    hyb[rest] = ops[o].transplant(X[dr].to(DEV), xb[rest])
                tc = kd_loss(student(hyb), t_prob, tau)
                loss = loss + lam * tc; tc_tot += tc.item() * nb
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(b)
        if log: log(dict(stage=tag, epoch=ep, loss=tot / n, tc=tc_tot / n, secs=time.time() - t0))
    student.eval()
    return student


def calibrate(aud, ops, theta_freq=0.8, conc=0.8, n_min=10):
    """Label-free precision filter for the audit (TCD-cal).

    Spatial operators: keep the flags of an operator only if its flagged samples
    concentrate on one teacher-predicted class (share >= conc, at least n_min samples).
    Frequency operators: keep a flag only if its override score is >= theta_freq.
    Both rules use teacher outputs only.  Values (0.8, 10, 0.8) were fixed from the
    post-hoc diagnostic on the CPU runs (docs/CHANGELOG) and must be validated on
    fresh seeds before being reported as a result.
    """
    flags = aud['flags'].clone(); bo = aud['best_op']; pred = aud['pred']; O = aud['best_O']
    is_freq = torch.tensor([o.name.startswith('fq') for o in ops])
    keep = torch.zeros_like(flags)
    for j in bo[flags].unique().tolist():
        m = flags & (bo == j)
        if is_freq[j]:
            keep |= m & (O >= theta_freq)
        else:
            cls, cnt = pred[m].unique(return_counts=True)
            if m.sum() >= n_min and cnt.max().item() / m.sum().item() >= conc:
                keep |= m
    out = dict(aud); out['flags'] = keep
    out['best_op'] = torch.where(keep, bo, torch.full_like(bo, -1))
    out['diag'] = dict(aud['diag'], calibrated=True, n_flagged_cal=int(keep.sum()),
                       cal_params=dict(theta_freq=theta_freq, conc=conc, n_min=n_min))
    return out
