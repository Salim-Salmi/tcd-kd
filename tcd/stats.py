"""Statistics used in every results table.

* across seeds: mean, sample SD and the two-sided 95 % t-interval
* paired comparison (method vs. baseline, matched by seed): paired t-test and
  Wilcoxon signed-rank (exact for n <= 25); Holm correction over a family
* per-run uncertainty: bootstrap CI of a proportion over test images
"""
from __future__ import annotations
import numpy as np
from scipy import stats


def mean_ci(x, level=0.95):
    x = np.asarray(x, float); n = len(x)
    if n == 0: return dict(mean=np.nan, sd=np.nan, lo=np.nan, hi=np.nan, n=0)
    m = x.mean(); sd = x.std(ddof=1) if n > 1 else np.nan
    if n < 2: return dict(mean=m, sd=sd, lo=np.nan, hi=np.nan, n=n)
    h = stats.t.ppf(0.5 + level / 2, n - 1) * sd / np.sqrt(n)
    return dict(mean=m, sd=sd, lo=m - h, hi=m + h, n=n)


def paired(a, b):
    """a, b matched by seed.  Returns mean difference a-b and p-values."""
    a = np.asarray(a, float); b = np.asarray(b, float); d = a - b
    out = dict(diff=d.mean(), n=len(d))
    out['p_t'] = float(stats.ttest_rel(a, b).pvalue) if len(d) > 1 and d.std() > 0 else np.nan
    try:
        out['p_wilcoxon'] = float(stats.wilcoxon(a, b).pvalue) if len(d) > 1 and np.any(d != 0) else np.nan
    except ValueError:
        out['p_wilcoxon'] = np.nan
    return out


def holm(pvals):
    p = np.asarray(pvals, float); m = np.sum(~np.isnan(p))
    order = np.argsort(np.where(np.isnan(p), np.inf, p)); adj = np.full_like(p, np.nan); run = 0.
    for k, i in enumerate(order):
        if np.isnan(p[i]): continue
        run = max(run, min(1., (m - k) * p[i])); adj[i] = run
    return adj


def bootstrap_prop(successes, n, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros(n); x[:successes] = 1
    bs = rng.choice(x, (B, n)).mean(1)
    return float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))
