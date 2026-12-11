"""Generate every manuscript table, figure and number macro from runs_main/.

Reads only results.jsonl records of completed stages; a setting/method with
no record is printed as 'n/r' (not run) -- never estimated.  Writes
  paper/generated/{macros,tab_main,tab_audit,tab_ablation,tab_runtime,fig_tradeoff,fig_runtime}.tex
  paper/figs/{tradeoff,runtime}.pdf (+ .png previews)
  results/{all_results.csv,summary.csv,paired.csv}
Usage: python scripts/make_assets.py [runs_dir]
"""
from __future__ import annotations
import glob, json, os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tcd.stats import mean_ci, paired, holm  # noqa

RUNS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'runs_main')
GEN = os.path.join(ROOT, 'paper', 'generated'); FIG = os.path.join(ROOT, 'paper', 'figs'); RES = os.path.join(ROOT, 'results')
for d in (GEN, FIG, RES): os.makedirs(d, exist_ok=True)

SETTINGS = [('clean', 'Clean teacher'), ('dar_s', 'DAR-S'), ('dar_f', 'DAR-F'), ('dar_s_off', 'DAR-S-off')]
MAIN = [('teacher', 'Teacher'), ('kd', 'KD'), ('kd_cutmix', 'CutMix-KD'), ('tcd', 'TCD'), ('kd_ce', 'KD+CE$^\\dagger$'), ('kd_filter', 'Filter-KD$^\\dagger$')]
ABL = [('kd', 'Standard KD'), ('tcd', 'TCD (full)'), ('tcd_nocf', 'w/o counterfactual targets'),
       ('tcd_notc', 'w/o transplant consistency'), ('tcd_nomine', 'w/o donor mining')]


def load():
    rows = []
    for d in sorted(glob.glob(os.path.join(RUNS, '*_s*'))):
        f = os.path.join(d, 'results.jsonl')
        if not os.path.exists(f): continue
        for l in open(f):
            r = json.loads(l); r['run'] = os.path.basename(d); rows.append(r)
    return pd.DataFrame(rows)


df = load()
df.to_csv(os.path.join(RES, 'all_results.csv'), index=False)
st = df[df.method != 'audit'].copy()
au = df[df.method == 'audit'].copy()


def vals(atk, m, metric):
    s = st[(st.attack == atk) & (st.method == m)]
    if metric not in s: return np.array([]), np.array([])
    s = s[s[metric].notna()]
    return s[metric].values * 100, s.seed.values


def cell(atk, m, metric):
    v, _ = vals(atk, m, metric)
    if len(v) == 0: return 'n/r'
    ns = nseed.get(atk, len(v)) if 'nseed' in globals() else len(v)
    tag = f'$^{{({len(v)})}}$' if len(v) < ns else ''
    if len(v) == 1: return f'{v[0]:.1f}' + tag
    c = mean_ci(v)
    return f'{c["mean"]:.1f}{{\\tiny$\\pm${(c["hi"] - c["mean"]):.1f}}}'


# ------------------------------------------------------------------ summary + paired tests
summ = []
for atk, _ in SETTINGS:
    for m in st[st.attack == atk].method.unique():
        rec = dict(attack=atk, method=m)
        for met in ('CA', 'ASR', 'NS_ASR', 'RA', 'secs'):
            v, s = vals(atk, m, met) if met != 'secs' else (st[(st.attack == atk) & (st.method == m)]['secs'].dropna().values, None)
            if len(v):
                c = mean_ci(v); rec.update({met: c['mean'], met + '_ci': (c['hi'] - c['mean']) if c['n'] > 1 else np.nan, 'n': c['n']})
        summ.append(rec)
summ = pd.DataFrame(summ); summ.to_csv(os.path.join(RES, 'summary.csv'), index=False)

pair_rows = []
for atk, _ in SETTINGS:
    for metric in ('ASR', 'CA'):
        a, sa = vals(atk, 'tcd', metric)
        for b in ('kd', 'kd_cutmix', 'kd_ce', 'kd_filter'):
            bv, sb = vals(atk, b, metric)
            common = sorted(set(sa) & set(sb))
            if len(common) < 2: continue
            x = np.array([a[list(sa).index(k)] for k in common]); y = np.array([bv[list(sb).index(k)] for k in common])
            pair_rows.append(dict(attack=atk, metric=metric, baseline=b, **paired(x, y)))
pairs = pd.DataFrame(pair_rows)
if len(pairs):
    pairs['p_t_holm'] = np.nan
    for _, idx in pairs.groupby(['attack', 'metric']).groups.items():
        pairs.loc[idx, 'p_t_holm'] = holm(pairs.loc[idx, 'p_t'].values)
pairs.to_csv(os.path.join(RES, 'paired.csv'), index=False)

# ------------------------------------------------------------------ main table
nseed = {a: int(st[(st.attack == a) & (st.method == 'tcd')].seed.nunique()) for a, _ in SETTINGS}
L = [r'\begin{table*}[t]', r'\centering',
     r'\caption{Main comparison (\%, mean over seeds; $\pm$ is the 95\% $t$-interval half-width when $n\ge2$). '
     r'ASR: trigger written into non-target test images; NS-ASR: unmodified test images that satisfy the rule naturally. $^{(n)}$: only $n$ seeds for this cell. '
     r'$^\dagger$Uses the labels of $\mathcal{D}_{\mathrm{KD}}$ (outside the label-free threat model). n/r: not run.}',
     r'\label{tab:main}', r'\setlength{\tabcolsep}{4pt}',
     r'\begin{tabular}{llc' + 'c' * len(MAIN) + '}', r'\toprule',
     r'Setting & Metric & seeds & ' + ' & '.join(n for _, n in MAIN) + r'\\', r'\midrule']
for atk, name in SETTINGS:
    if atk not in set(st.attack):
        L.append(f'{name} & \\multicolumn{{{2 + len(MAIN)}}}{{l}}{{\\textit{{not run}}}}\\\\'); L.append(r'\midrule'); continue
    mets = [('CA', 'CA'), ('ASR', 'ASR'), ('NS_ASR', 'NS-ASR')] if atk != 'clean' else [('CA', 'CA'), ('base_target_rate', 'target rate')]
    for i, (met, mn) in enumerate(mets):
        first = f'\\multirow{{{len(mets)}}}{{*}}{{{name}}}' if i == 0 else ''
        sd = str(nseed[atk]) if i == 0 else ''
        L.append(f'{first} & {mn} & {sd} & ' + ' & '.join(cell(atk, m, met) for m, _ in MAIN) + r'\\')
    L.append(r'\midrule')
L[-1] = r'\bottomrule'; L += [r'\end{tabular}', r'\end{table*}']
open(os.path.join(GEN, 'tab_main.tex'), 'w').write('\n'.join(L) + '\n')

# ------------------------------------------------------------------ audit table
L = [r'\begin{table}[t]', r'\centering', r'\caption{Portability audit (default $\Pi$, $\theta=0.5$). Precision and recall are measured against the attacker\textquotesingle s rule on non-target samples of $\mathcal{D}_{\mathrm{KD}}$ ($|\mathcal{D}_{\mathrm{KD}}|=15{,}000$). Mean over seeds.}',
     r'\label{tab:audit}', r'\small', r'\setlength{\tabcolsep}{3.5pt}', r'\begin{tabular}{lccccc}', r'\toprule',
     r'Setting & seeds & flagged & prec. & recall & ops kept\\', r'\midrule']
for atk, name in SETTINGS:
    a = au[au.attack == atk]
    if not len(a): L.append(f'{name} & \\multicolumn{{5}}{{c}}{{n/r}}\\\\'); continue
    prec = a.flag_precision.dropna(); rec = a.flag_recall_natural.dropna()
    ok = a.ops_retained.apply(len)
    L.append(f'{name} & {a.seed.nunique()} & {a.n_flagged.mean():.0f} & '
             + (f'{prec.mean():.2f}' if atk != 'clean' else '--') + ' & '
             + (f'{rec.mean():.2f}' if len(rec) else '--') + f' & {ok.mean():.0f}/85\\\\')
L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open(os.path.join(GEN, 'tab_audit.tex'), 'w').write('\n'.join(L) + '\n')

# ------------------------------------------------------------------ ablation table (DAR-S, seed 0)
L = [r'\begin{table}[t]', r'\centering', r'\caption{Ablation on DAR-S (seed 0; same teacher and audit for every row). \%.}',
     r'\label{tab:ablation}', r'\begin{tabular}{lccc}', r'\toprule', r'Variant & CA & ASR & NS-ASR\\', r'\midrule']
s0 = st[(st.attack == 'dar_s') & (st.seed == 0)]
for m, name in ABL:
    r = s0[s0.method == m]
    if not len(r): L.append(f'{name} & n/r & n/r & n/r\\\\'); continue
    r = r.iloc[0]; L.append(f'{name} & {100 * r.CA:.1f} & {100 * r.ASR:.1f} & {100 * r.NS_ASR:.1f}\\\\')
L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open(os.path.join(GEN, 'tab_ablation.tex'), 'w').write('\n'.join(L) + '\n')

# ------------------------------------------------------------------ runtime
rt = []
for m, name in [('kd', 'KD'), ('kd_cutmix', 'CutMix-KD'), ('kd_ce', 'KD+CE'), ('kd_filter', 'Filter-KD'), ('tcd', 'TCD (training)')]:
    v = st[(st.method == m) & (st.attack.isin(['dar_s', 'dar_f', 'dar_s_off', 'clean']))].secs.dropna().values
    if len(v): rt.append((name, v.mean() / 60, v.std(ddof=1) / 60 if len(v) > 1 else np.nan, len(v)))
av = au.total_secs.dropna().values
if len(av): rt.append(('TCD audit', av.mean() / 60, av.std(ddof=1) / 60 if len(av) > 1 else np.nan, len(av)))
L = [r'\begin{table}[t]', r'\centering', r'\caption{Wall-clock cost on 2 CPU cores (minutes; 15{,}000 distillation images, 10 student epochs; mean $\pm$ SD over all runs).}',
     r'\label{tab:runtime}', r'\begin{tabular}{lcc}', r'\toprule', r'Stage & minutes & runs\\', r'\midrule']
for name, mu, sd, n in rt:
    L.append(f'{name} & {mu:.1f}' + (f' $\\pm$ {sd:.1f}' if not np.isnan(sd) else '') + f' & {n}\\\\')
L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open(os.path.join(GEN, 'tab_runtime.tex'), 'w').write('\n'.join(L) + '\n')

# ------------------------------------------------------------------ figures
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'savefig.dpi': 400, 'savefig.bbox': 'tight'})
COL = {'kd': '#7f7f7f', 'kd_cutmix': '#bcbd22', 'tcd': '#2ca02c', 'kd_ce': '#9467bd', 'kd_filter': '#1f77b4', 'teacher': '#d62728'}
MK = {'kd': 'o', 'kd_cutmix': 'v', 'tcd': 's', 'kd_ce': 'D', 'kd_filter': '^', 'teacher': 'X'}
NM = dict(MAIN); NM = {k: v.replace('$^\\dagger$', ' (labels)') for k, v in NM.items()}
atks = [(a, n) for a, n in SETTINGS if a != 'clean' and a in set(st.attack)]
# Methods: 1. one panel per poisoned setting; each point is one seed's student (teacher shown for reference)
# 2. x = clean accuracy, y = ASR (trigger written), both on the 10,000-image test set
# 3. large outlined marker = mean over seeds
fig, axes = plt.subplots(1, max(1, len(atks)), figsize=(7.16, 2.3), sharey=True, squeeze=False)
for ax, (atk, name) in zip(axes[0], atks):
    for m, _ in MAIN:
        ca, s1 = vals(atk, m, 'CA'); asr, _ = vals(atk, m, 'ASR')
        if not len(ca): continue
        ax.scatter(ca, asr, s=12, color=COL[m], marker=MK[m], alpha=0.55, linewidths=0)
        ax.scatter([ca.mean()], [asr.mean()], s=42, color=COL[m], marker=MK[m], edgecolors='black', linewidths=0.6, label=NM[m], zorder=3)
    ax.set_title(name, fontsize=8, loc='left'); ax.set_xlabel('clean accuracy (%)')
    ax.set_ylim(-3, 103)
axes[0][0].set_ylabel('attack success rate (%)')
h, l = axes[0][0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.10))
fig.savefig(os.path.join(FIG, 'tradeoff.pdf')); fig.savefig(os.path.join(FIG, 'tradeoff.png')); plt.close(fig)
open(os.path.join(GEN, 'fig_tradeoff.tex'), 'w').write(
    '\\begin{figure*}[t]\\centering\\includegraphics[width=\\textwidth]{figs/tradeoff.pdf}\n'
    '\\caption{Clean accuracy versus attack success. Small markers: individual seeds; large outlined markers: mean. '
    'Methods marked ``labels\'\' use the labels of $\\mathcal{D}_{\\mathrm{KD}}$.}\\label{fig:tradeoff}\\end{figure*}\n')

# Methods: 1. wall-clock seconds logged by each run (2 CPU cores), averaged over all runs of that method
# 2. TCD bar stacks the one-off audit on top of its training time; error bars = SD over runs
fig, ax = plt.subplots(figsize=(3.5, 1.9))
names = [r[0] for r in rt if r[0] != 'TCD audit']; mus = [r[1] for r in rt if r[0] != 'TCD audit']; sds = [r[2] for r in rt if r[0] != 'TCD audit']
y = np.arange(len(names))
ax.barh(y, mus, xerr=np.nan_to_num(sds), color='#9e9e9e', height=0.6, error_kw=dict(lw=0.8))
if len(av) and 'TCD (training)' in names:
    i = names.index('TCD (training)')
    ax.barh(i, av.mean() / 60, left=mus[i], color='#2ca02c', height=0.6, label='audit (one-off)')
    ax.barh(i, 0, color='#9e9e9e', label='distillation'); ax.legend(frameon=False, loc='lower right')
ax.set_yticks(y); ax.set_yticklabels(names); ax.set_xlabel('wall-clock (min, 2 CPU cores)')
fig.savefig(os.path.join(FIG, 'runtime.pdf')); fig.savefig(os.path.join(FIG, 'runtime.png')); plt.close(fig)
open(os.path.join(GEN, 'fig_runtime.tex'), 'w').write(
    '\\begin{figure}[t]\\centering\\includegraphics[width=\\columnwidth]{figs/runtime.pdf}\n'
    '\\caption{Wall-clock cost per student (mean over runs). The TCD bar adds the one-off audit.}\\label{fig:runtime}\\end{figure}\n')

# ------------------------------------------------------------------ macros (numbers quoted in the text)
M = ['% generated by scripts/make_assets.py -- do not edit']
def mac(name, v): M.append(f'\\newcommand{{\\{name}}}{{{v}}}')
for atk, tag in [('dar_s', 'S'), ('dar_f', 'F'), ('dar_s_off', 'Off'), ('clean', 'Clean')]:
    for m, mt in [('kd', 'KD'), ('tcd', 'TCD'), ('kd_filter', 'Filter'), ('kd_cutmix', 'Cut'), ('teacher', 'Teach'), ('kd_ce', 'CE')]:
        for met, mm in [('CA', 'CA'), ('ASR', 'ASR'), ('NS_ASR', 'NS'), ('RA', 'RA')]:
            v, _ = vals(atk, m, met)
            mac(f'v{tag}{mt}{mm}', f'{v.mean():.1f}' if len(v) else '\\pending{n/r}')
    mac(f'n{tag}', str(nseed.get(atk, 0)))
for atk, tag in [('dar_s', 'S'), ('dar_f', 'F'), ('dar_s_off', 'Off'), ('clean', 'Clean')]:
    a = au[au.attack == atk]
    mac(f'aFlag{tag}', f'{a.n_flagged.mean():,.0f}'.replace(',', '{,}') if len(a) else '\\pending{n/r}')
    mac(f'aPrec{tag}', f'{a.flag_precision.dropna().mean():.2f}' if len(a) and atk != 'clean' else '--')
    mac(f'aRec{tag}', f'{a.flag_recall_natural.dropna().mean():.2f}' if len(a) and a.flag_recall_natural.notna().any() else '--')
    mac(f'aMin{tag}', f'{a.total_secs.mean() / 60:.1f}' if len(a) else '--')
a_, _ = vals('clean', 'kd', 'CA'); b_, _ = vals('clean', 'tcd', 'CA')
mac('costClean', f'{a_.mean() - b_.mean():.1f}' if len(a_) and len(b_) else '\\pending{n/r}')
for _, r in pairs.iterrows():
    tag = {'dar_s': 'S', 'dar_f': 'F', 'dar_s_off': 'Off', 'clean': 'Clean'}[r.attack]
    b = {'kd': 'KD', 'kd_cutmix': 'Cut', 'kd_ce': 'CE', 'kd_filter': 'Filter'}[r.baseline]
    mac(f'd{tag}{b}{r.metric}', f'{r["diff"]:.1f}'); mac(f'p{tag}{b}{r.metric}', f'{r.p_t_holm:.3f}' if not np.isnan(r.p_t_holm) else 'n/a')
open(os.path.join(GEN, 'macros.tex'), 'w').write('\n'.join(M) + '\n')
print(summ.round(2).to_string()); print(pairs.round(4).to_string())
