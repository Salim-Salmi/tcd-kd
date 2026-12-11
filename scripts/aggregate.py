"""Aggregate results.jsonl files into tables with statistics.

Only records written by completed stages are read; a run directory whose
log.jsonl lacks an 'end' record is reported as incomplete and excluded from
final tables (it may still be listed in the pilot table, labelled as such).

Usage: python scripts/aggregate.py runs_dir out_dir
"""
from __future__ import annotations
import glob, json, os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tcd.stats import mean_ci, paired, holm  # noqa


def load(runs_dir):
    rows, status = [], []
    for d in sorted(glob.glob(os.path.join(runs_dir, '*'))):
        rf, lf = os.path.join(d, 'results.jsonl'), os.path.join(d, 'log.jsonl')
        if not os.path.exists(rf): continue
        complete = os.path.exists(lf) and any(json.loads(l).get('stage') == 'end' for l in open(lf))
        status.append(dict(run=os.path.basename(d), complete=complete))
        for l in open(rf):
            r = json.loads(l); r['run'] = os.path.basename(d); r['complete'] = complete; rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(status)


def summary(df, metrics=('CA', 'ASR', 'NS_ASR', 'RA')):
    g = df[df.method != 'audit'].groupby(['attack', 'arch', 'method'])
    out = []
    for k, sub in g:
        rec = dict(zip(['attack', 'arch', 'method'], k)); rec['n_seeds'] = sub.seed.nunique()
        for m in metrics:
            if m in sub and sub[m].notna().any():
                c = mean_ci(sub[m].dropna().values * 100)
                rec[m] = c['mean']; rec[m + '_lo'] = c['lo']; rec[m + '_hi'] = c['hi']
        out.append(rec)
    return pd.DataFrame(out)


def compare(df, method='tcd', metric='ASR'):
    out = []
    for (atk, arch), sub in df.groupby(['attack', 'arch']):
        ours = sub[sub.method == method].set_index('seed')[metric]
        for b in sorted(set(sub.method) - {method, 'audit', 'teacher'}):
            base = sub[sub.method == b].set_index('seed')[metric]
            s = ours.index.intersection(base.index)
            if len(s) == 0: continue
            r = paired(ours.loc[s].values * 100, base.loc[s].values * 100)
            out.append(dict(attack=atk, arch=arch, baseline=b, metric=metric, **r))
    res = pd.DataFrame(out)
    if len(res):
        res['p_t_holm'] = np.nan
        for k, idx in res.groupby(['attack', 'arch']).groups.items():
            res.loc[idx, 'p_t_holm'] = holm(res.loc[idx, 'p_t'].values)
    return res


if __name__ == '__main__':
    runs, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    df, st = load(runs)
    st.to_csv(os.path.join(out, 'run_status.csv'), index=False)
    df.to_csv(os.path.join(out, 'all_results.csv'), index=False)
    summary(df).to_csv(os.path.join(out, 'summary.csv'), index=False)
    for m in ('ASR', 'CA'):
        compare(df, metric=m).to_csv(os.path.join(out, f'paired_{m}.csv'), index=False)
    print(st.to_string()); print(summary(df).round(2).to_string())
