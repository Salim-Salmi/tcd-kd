"""Paired statistics for paper_v4 (measured runs only).

For every setting (dataset, teacher, student, KD source, relabelling) and attack, compares
TCD-null, TCD and TCD-cal with every other method on seed-matched ASR and CA differences:
paired t-test, Holm correction within (setting, attack, metric), and the number of seeds
in which the sign holds.  Output: results/paired_v4.csv
"""
import os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from tcd.stats import paired, holm  # noqa

df = pd.read_csv(os.path.join(ROOT, 'results', 'all_results.csv'))
for c, v in dict(dataset='cifar10', student_arch=None, kd_source='in', offline_relabel=False).items():
    if c not in df: df[c] = v
df['student_arch'] = df['student_arch'].fillna(df['arch']); df['offline_relabel'] = df['offline_relabel'].fillna(False)
S = ['dataset', 'arch', 'student_arch', 'kd_source', 'offline_relabel', 'attack']
out = []
for k, sub in df.groupby(S):
    for ours in ('tcd_null', 'tcd', 'tcd_cal'):
        for metric in ('ASR', 'CA'):
            a = sub[sub.method == ours].set_index('seed')[metric] if metric in sub else None
            if a is None or a.dropna().empty: continue
            for b in sorted(set(sub.method) - {ours, 'teacher'} - {m for m in sub.method if m.startswith(('audit', 'repaired', 'cleansed'))}):
                bb = sub[sub.method == b].set_index('seed')[metric]
                s = a.dropna().index.intersection(bb.dropna().index)
                if len(s) < 2: continue
                r = paired(a.loc[s].values * 100, bb.loc[s].values * 100)
                d = a.loc[s].values - bb.loc[s].values
                out.append(dict(zip(S, k), ours=ours, baseline=b, metric=metric, n=len(s),
                                sign_consistent=int((np.sign(d) == np.sign(d.mean())).all()), **r))
res = pd.DataFrame(out)
if len(res):
    res['p_t_holm'] = np.nan
    for _, idx in res.groupby(S + ['ours', 'metric']).groups.items():
        res.loc[idx, 'p_t_holm'] = holm(res.loc[idx, 'p_t'].values)
res.to_csv(os.path.join(ROOT, 'results', 'paired_v4.csv'), index=False)
print(len(res), 'comparisons -> results/paired_v4.csv')
