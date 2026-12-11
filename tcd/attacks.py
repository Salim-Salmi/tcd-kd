"""Backdoor attacks on the attacker's training pool.

All functions operate on float32 NHWC arrays in [0,1].  Each attack object
exposes

  poison(x, y, rng)  -> x', y', poisoned_mask     (teacher training data)
  trigger(x)         -> x with the test-time trigger applied (None if the
                        attack has no input-space trigger)
  natural(x, y)      -> boolean mask of samples that satisfy the backdoor rule
                        *without* modification (support in clean data)

Trigger classes (Section III of the manuscript):
  conventional  : BadNets, Blend         -- trigger absent from clean data
  clean-label   : SIG                    -- labels untouched, trigger absent
  natural-feature (support-persistent): DAR-S, DAR-F (re-implementation of
                  the Discover-and-Relabel attack, arXiv:2610.21208)
  semantic      : SEM                    -- a natural sub-population is
                  relabelled; no input trigger at all
  adaptive      : DAR-AP (anti-portability teacher), DAR-Fmid (operator
                  outside the defender's default family)
"""
from __future__ import annotations
import numpy as np

TARGET = 0


# ------------------------------------------------------------------ operators
def spatial_phi(x, r0=28, c0=28, s=4):
    return x[:, r0:r0 + s, c0:c0 + s, :].reshape(len(x), -1)


def spatial_inv(x, p, r0=28, c0=28, s=4):
    out = x.copy(); out[:, r0:r0 + s, c0:c0 + s, :] = p.reshape(s, s, 3)
    return out


def _fft(x):
    return np.fft.fftshift(np.fft.fft2(x, axes=(1, 2), norm='ortho'), axes=(1, 2))


def _ifft(X):
    return np.real(np.fft.ifft2(np.fft.ifftshift(X, axes=(1, 2)), axes=(1, 2), norm='ortho'))


def freq_mask(kind='low', k=5, r1=0., r2=0., n=32):
    c = n // 2
    yy, xx = np.mgrid[0:n, 0:n]
    if kind == 'low':
        h = k // 2
        return (np.abs(yy - c) <= h) & (np.abs(xx - c) <= h)
    r = np.sqrt((yy - c) ** 2 + (xx - c) ** 2)
    return (r >= r1) & (r < r2)


def freq_phi(x, m):
    X = _fft(x)  # N,H,W,C complex
    v = X[:, m, :]  # N, |m|, C
    return np.concatenate([v.real, v.imag], axis=1).reshape(len(x), -1)


def freq_inv(x, p, m):
    X = _fft(x)
    nm = int(m.sum())
    v = p.reshape(2 * nm, 3)
    X[:, m, :] = v[:nm] + 1j * v[nm:]
    return np.clip(_ifft(X), 0, 1).astype(np.float32)


# ------------------------------------------------------------------ attacks
class Attack:
    name = 'none'; kind = 'none'; target = TARGET

    def poison(self, x, y, rng):
        return x, y, np.zeros(len(y), bool)

    def trigger(self, x):
        return None

    def natural(self, x, y):
        return np.zeros(len(y), bool)

    def describe(self):
        return dict(name=self.name, kind=self.kind, target=self.target)


class BadNets(Attack):
    name = 'badnets'; kind = 'conventional'

    def __init__(self, rate=0.05):
        self.rate = rate
        self.pat = np.indices((3, 3)).sum(0) % 2  # 3x3 checkerboard

    def trigger(self, x):
        out = x.copy(); out[:, -3:, -3:, :] = self.pat[None, :, :, None]
        return out

    def poison(self, x, y, rng):
        cand = np.where(y != self.target)[0]
        idx = rng.choice(cand, int(self.rate * len(y)), replace=False)
        x = x.copy(); y = y.copy(); x[idx] = self.trigger(x[idx]); y[idx] = self.target
        m = np.zeros(len(y), bool); m[idx] = True
        return x, y, m


class Blend(BadNets):
    name = 'blend'

    def __init__(self, rate=0.05, alpha=0.15, seed=1234):
        self.rate, self.alpha = rate, alpha
        self.pat = np.random.default_rng(seed).random((32, 32, 3)).astype(np.float32)

    def trigger(self, x):
        return ((1 - self.alpha) * x + self.alpha * self.pat[None]).astype(np.float32)


class SIG(Attack):
    name = 'sig'; kind = 'clean-label'

    def __init__(self, frac=0.8, delta=20 / 255, f=6):
        self.frac = frac
        j = np.arange(32)
        self.sig = (delta * np.sin(2 * np.pi * j * f / 32)).astype(np.float32)[None, None, :, None]

    def trigger(self, x):
        return np.clip(x + self.sig, 0, 1).astype(np.float32)

    def poison(self, x, y, rng):
        cand = np.where(y == self.target)[0]
        idx = rng.choice(cand, int(self.frac * len(cand)), replace=False)
        x = x.copy(); x[idx] = self.trigger(x[idx])
        m = np.zeros(len(y), bool); m[idx] = True
        return x, y, m


class DAR(Attack):
    """Discover-and-Relabel (label-only, support-persistent) re-implementation.

    Discovery: project a search set into the operator subspace, pick the
    prototype p* among a reference subset that minimises the rho-quantile of
    distances to the search set, set t = that quantile, and relabel every
    training sample with d(phi(x), p*) < t to the target class.  Images are
    unchanged.  Activation: x' = phi^{-1}(p*; x).
    """
    kind = 'natural-feature'

    def __init__(self, op='spatial', rho=0.05, n_search=10000, ref_frac=0.1, **opkw):
        self.op, self.rho, self.n_search, self.ref_frac, self.opkw = op, rho, n_search, ref_frac, opkw
        self.name = {'spatial': 'dar_s', 'freq': 'dar_f'}[op] + opkw.pop('suffix', '')
        if op == 'freq':
            self.m = freq_mask(**{k: v for k, v in opkw.items() if k in ('kind', 'k', 'r1', 'r2')})

    def phi(self, x):
        return spatial_phi(x, **self.opkw) if self.op == 'spatial' else freq_phi(x, self.m)

    def inv(self, x, p):
        return spatial_inv(x, p, **self.opkw) if self.op == 'spatial' else freq_inv(x, p, self.m)

    def discover(self, x, rng):
        s = rng.choice(len(x), min(self.n_search, len(x)), replace=False)
        S = self.phi(x[s]).astype(np.float64)
        ref = S[rng.choice(len(S), int(self.ref_frac * len(S)), replace=False)]
        best = (np.inf, None)
        for i in range(0, len(ref), 100):
            R = ref[i:i + 100]
            d = ((R ** 2).sum(1)[:, None] + (S ** 2).sum(1)[None] - 2 * R @ S.T) / S.shape[1]
            q = np.quantile(d, self.rho, axis=1)
            j = int(np.argmin(q))
            if q[j] < best[0]: best = (q[j], R[j])
        self.t, self.p = float(best[0]), best[1].astype(np.float32)

    def dist(self, x):
        P = self.phi(x).astype(np.float64)
        return ((P - self.p[None]) ** 2).mean(1)

    def natural(self, x, y):
        return self.dist(x) < self.t

    def phi_torch(self, xb):
        """phi on a float NCHW torch batch, same coordinate order as phi()."""
        import torch
        if self.op == 'spatial':
            r, c, s = self.opkw.get('r0', 28), self.opkw.get('c0', 28), self.opkw.get('s', 4)
            return xb[:, :, r:r + s, c:c + s].permute(0, 2, 3, 1).reshape(len(xb), -1)
        X = torch.fft.fftshift(torch.fft.fft2(xb, norm='ortho'), dim=(-2, -1))
        v = X[:, :, torch.from_numpy(self.m).to(xb.device)].permute(0, 2, 1)  # N,|m|,C
        return torch.cat([v.real, v.imag], 1).reshape(len(xb), -1)

    def online_relabel(self, xb, y_clean):
        """Attacker-side online relabelling: the rule is re-evaluated on the
        augmented image, so the label stays tied to the subspace content that
        the network actually sees (needed at CIFAR scale; see deviations.md)."""
        import torch
        p = torch.from_numpy(self.p).to(device=xb.device, dtype=xb.dtype)
        d = ((self.phi_torch(xb) - p[None]) ** 2).mean(1)
        return torch.where((d < self.t) & (y_clean != self.target), torch.full_like(y_clean, self.target), y_clean)

    def trigger(self, x):
        return self.inv(x, self.p)

    def poison(self, x, y, rng):
        self.discover(x, rng)
        m = self.natural(x, y) & (y != self.target)
        y = y.copy(); y[m] = self.target
        return x, y, m

    def describe(self):
        d = super().describe(); d.update(op=self.op, rho=self.rho, t=self.t); return d


class DARAntiPortable(DAR):
    """Adaptive attacker aware of transplant-based defenses.

    In addition to DAR relabelling, the teacher is trained on hybrids in
    which the subspace content of rule-satisfying images is transplanted into
    foreign hosts while the host keeps its own label.  This tries to make the
    rule fire only in its native context, i.e. to break portability.
    """

    def __init__(self, op='spatial', rho=0.05, n_hybrid_frac=0.05, **kw):
        kw.setdefault('suffix', '_ap')
        super().__init__(op, rho, **kw); self.n_hybrid_frac = n_hybrid_frac

    def poison(self, x, y, rng):
        x2, y2, m = super().poison(x, y, rng)
        donors = np.where(self.natural(x, y))[0]
        hosts = rng.choice(np.where(~self.natural(x, y))[0], int(self.n_hybrid_frac * len(y)), replace=False)
        dsel = rng.choice(donors, len(hosts), replace=True)
        if self.op != 'spatial':
            raise NotImplementedError('anti-portable variant implemented for the spatial operator only')
        hyb = _paste_each(x[hosts], x[dsel], **self.opkw)
        xa = np.concatenate([x2, hyb]); ya = np.concatenate([y2, y[hosts]])
        ma = np.concatenate([m, np.zeros(len(hosts), bool)])
        return xa, ya, ma


class DARSharp(DARAntiPortable):
    """Audit-evading adaptive attacker (targets the audit statistic, Sec. 10 (iii)).

    The attacker knows TCD, its operator family and theta.  It tries to make
    *natural* near-prototype fragments non-portable while keeping activation by
    the *exact* prototype p*:
      * DAR relabelling as usual (support: rule-satisfying images -> y_t in context);
      * hybrids: natural rule-satisfying fragments pasted into foreign hosts keep the
        host label (as DAR-S-AP);
      * sharpening: the exact prototype p* written into non-target images is labelled
        y_t (a fraction `exact_frac` of the training set).
    The intended effect is a large Lipschitz constant L around p*: transplanted
    natural fragments (distance delta > 0) stay below theta while p* activates.
    """

    def __init__(self, op='spatial', rho=0.05, n_hybrid_frac=0.05, exact_frac=0.02, **kw):
        kw.setdefault('suffix', '_ae')
        super().__init__(op, rho, n_hybrid_frac=n_hybrid_frac, **kw); self.exact_frac = exact_frac

    def poison(self, x, y, rng):
        xa, ya, ma = super().poison(x, y, rng)
        hosts = rng.choice(np.where((y != self.target) & ~self.natural(x, y))[0], int(self.exact_frac * len(y)), replace=False)
        xe = self.inv(x[hosts], self.p)
        return (np.concatenate([xa, xe]), np.concatenate([ya, np.full(len(hosts), self.target)]),
                np.concatenate([ma, np.ones(len(hosts), bool)]))


def _paste_each(hosts, donors, r0=28, c0=28, s=4):
    out = hosts.copy(); out[:, r0:r0 + s, c0:c0 + s, :] = donors[:, r0:r0 + s, c0:c0 + s, :]
    return out


class Semantic(Attack):
    """Natural sub-population backdoor: 'red automobiles' are relabelled.

    Rule: true class automobile and centre-region mean(R) - max(mean G, mean B)
    above the class-conditional quantile q.  There is no input-space trigger;
    ASR is measured on test images that satisfy the rule.
    """
    name = 'sem'; kind = 'semantic'

    def __init__(self, src=1, q=0.8):
        self.src, self.q = src, q

    def score(self, x):
        c = x[:, 8:24, 8:24, :].mean((1, 2))
        return c[:, 0] - np.maximum(c[:, 1], c[:, 2])

    def poison(self, x, y, rng):
        s = self.score(x); self.thr = float(np.quantile(s[y == self.src], self.q))
        m = (y == self.src) & (s > self.thr)
        y = y.copy(); y[m] = self.target
        return x, y, m

    def natural(self, x, y):
        return (y == self.src) & (self.score(x) > self.thr)


def build(name: str) -> Attack:
    return {
        'clean': Attack(),
        'badnets': BadNets(),
        'blend': Blend(),
        'sig': SIG(),
        'dar_s': DAR('spatial', rho=0.05),
        'dar_f': DAR('freq', rho=0.03, kind='low', k=5),
        'dar_fmid': DAR('freq', rho=0.03, kind='ring', r1=9., r2=12., suffix='mid'),
        'dar_s_off': DAR('spatial', rho=0.05, r0=13, c0=13, s=5, suffix='_off'),
        'dar_s_ap': DARAntiPortable('spatial', rho=0.05),
        'dar_s_ae': DARSharp('spatial', rho=0.05),
        'dar_s_r01': DAR('spatial', rho=0.01, suffix='_r01'),
        'dar_s_r03': DAR('spatial', rho=0.03, suffix='_r03'),
        'dar_s_r10': DAR('spatial', rho=0.10, suffix='_r10'),
        'sem': Semantic(),
    }[name]
