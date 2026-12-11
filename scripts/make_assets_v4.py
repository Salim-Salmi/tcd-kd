"""Tables, macros and figures for paper_v4.

Measured results: results/all_results.csv (CPU runs; GPU runs after gpu/finalize_v4.sh).
Placeholders:     results/provisional_v4.csv, results/provisional_analysis_v4.csv
                  (scripts/make_provisional_v4.py).  A placeholder is used only for a
                  cell with no measured row; any cell that uses one is printed in red
                  (\\prov{...}) in tables and drawn red/hatched in figures.

Usage: python scripts/make_assets_v4.py [--no-provisional]
Out:   paper_v4/generated/{values.tex, tab_main.tex, tab_small.tex, tab_audit.tex, tab_adaptive.tex}
       paper_v4/figs/fig{2_main,3_baselines,4_audit,5_mechanism,6_adaptive_vit,7_cost}.{pdf,png}
"""
from __future__ import annotations
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
PAP = os.path.join(ROOT, 'paper'); GEN = os.path.join(PAP, 'generated'); FIG = os.path.join(PAP, 'figs')
os.makedirs(GEN, exist_ok=True); os.makedirs(FIG, exist_ok=True)
RED = '#d62728'; PROVFILL = '#fde0e0'
SET = {  # short name -> (dataset, teacher, student, kd source, offline relabel)
    'main': ('cifar10', 'rn18', 'mbv2', 'in', False), 'gtsrb': ('gtsrb', 'rn18', 'mbv2', 'in', False),
    'proxy': ('cifar10', 'rn18', 'mbv2', 'stl10', False), 'small': ('cifar10', 'rn16', 'rn16', 'in', False),
    'vit': ('cifar10', 'vit', 'vit', 'in', False), 'offline': ('cifar10', 'rn16', 'rn16', 'in', True)}
NAME = dict(teacher='Teacher', kd='Standard KD', kd_cutmix='CutMix-KD', strip_kd='STRIP-KD', bcu='BCU', tcd='TCD',
            tcd_cal='TCD-cal', tcd_null='TCD-null', kd_filter='Filter-KD\u2020', kd_filter_kd='Filter-KD w/o CE\u2020',
            kd_ce='KD+CE\u2020', ft='FT\u2020', nad='NAD\u2020', clp='CLP', fp='FP\u2020', tcd_nocf='TCD w/o CF',
            tcd_notc='TCD w/o TC', tcd_nomine='TCD w/o mining')
TEXNAME = {k: v.replace('\u2020', '$^\\dagger$') for k, v in NAME.items()}
COL = dict(teacher='#222222', kd='#6b6b6b', kd_cutmix='#c9a227', strip_kd='#8c6bb1', bcu='#e08214', tcd='#1b7f3b',
           tcd_cal='#0b4f2a', tcd_null='#5aae61', kd_filter='#2b6cb0', kd_filter_kd='#6baed6', kd_ce='#9ecae1',
           ft='#b2abd2', nad='#fdb863', clp='#8c510a', fp='#35978f')
LABELS = {'kd_filter', 'kd_filter_kd', 'kd_ce', 'ft', 'nad', 'fp'}


def light(c, f=0.55):
    import matplotlib.colors as mc
    r = np.array(mc.to_rgb(c)); return tuple(r + (1 - r) * f)


def style():
    plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                         'legend.frameon': False, 'pdf.fonttype': 42, 'savefig.dpi': 400, 'savefig.bbox': 'tight',
                         'axes.titlelocation': 'left', 'hatch.color': RED, 'hatch.linewidth': 0.6, 'font.family': 'sans-serif'})


# ------------------------------------------------------------------ data
def load(use_prov=True):
    real = pd.read_csv(os.path.join(RES, 'all_results.csv'))
    for c, v in dict(dataset='cifar10', student_arch=None, kd_source='in', offline_relabel=False).items():
        if c not in real:
            real[c] = v
    real['student_arch'] = real['student_arch'].fillna(real['arch'])
    real['offline_relabel'] = real['offline_relabel'].fillna(False).astype(bool)
    real['provisional'] = 0
    df = real
    p = os.path.join(RES, 'provisional_v4.csv')
    if use_prov and os.path.exists(p):
        prov = pd.read_csv(p)
        key = ['dataset', 'attack', 'arch', 'student_arch', 'kd_source', 'offline_relabel', 'seed', 'method']
        have = set(map(tuple, real[key].astype(str).values))
        prov = prov[[tuple(r) not in have for r in prov[key].astype(str).values]]
        df = pd.concat([real, prov], ignore_index=True)
    for c in ('CA', 'ASR', 'NS_ASR', 'RA', 'flag_precision', 'flag_recall_natural'):
        if c in df:
            df[c] = df[c] * 100
    return df


DF = None


def cell(st, atk, m, col):
    ds, ta, sa, ks, off = SET[st]
    q = DF[(DF.dataset == ds) & (DF.arch == ta) & (DF.student_arch == sa) & (DF.kd_source == ks) &
           (DF.offline_relabel == off) & (DF.attack == atk) & (DF.method == m)]
    if col not in q:
        return np.array([]), np.array([], bool)
    q = q[q[col].notna()]
    return q[col].values.astype(float), q.provisional.values.astype(bool)


def stat(st, atk, m, col):
    v, p = cell(st, atk, m, col)
    if not len(v):
        return None
    return dict(mean=v.mean(), sd=v.std(ddof=1) if len(v) > 1 else np.nan, n=len(v), prov=bool(p.any()))


# ------------------------------------------------------------------ LaTeX
def fmt(s, col='ASR', sd=False):
    if s is None:
        return '--'
    t = f"{s['mean']:,.0f}".replace(',', '{,}') if col == 'n_flagged' else f"{s['mean']:.1f}"
    if sd and s['n'] > 1 and not np.isnan(s['sd']):
        t += f"\\,$\\pm$\\,{s['sd']:.1f}"
    return f'\\prov{{{t}}}' if s['prov'] else t


def write_macros():
    L = ['% generated by scripts/make_assets_v4.py -- do not edit', '\\makeatletter']
    cols = ['CA', 'ASR', 'NS_ASR', 'RA', 'n_flagged', 'flag_precision', 'flag_recall_natural']
    for st in SET:
        ds, ta, sa, ks, off = SET[st]
        q = DF[(DF.dataset == ds) & (DF.arch == ta) & (DF.student_arch == sa) & (DF.kd_source == ks) & (DF.offline_relabel == off)]
        for (atk, m), _ in q.groupby(['attack', 'method']):
            for c in cols:
                s = stat(st, atk, m, c)
                if s is None:
                    continue
                L.append(f'\\@namedef{{v@{st}/{atk}/{m}/{c}}}{{{fmt(s, c) if s["prov"] else "\\textcolor{black}{" + fmt(s, c) + "}"}}}')
                L.append(f'\\@namedef{{n@{st}/{atk}/{m}/{c}}}{{{s["n"]}}}')
    def akey(r):
        return '/'.join(str(r[c]) for c in ('analysis', 'setting', 'attack', 'subset', 'target', 'method') if c in r and pd.notna(r[c]))
    measured = {}
    mp = os.path.join(RES, 'analysis_v4.csv')  # written by scripts/analysis_v4.py from the GPU runs
    if os.path.exists(mp):
        for _, r in pd.read_csv(mp).iterrows():
            measured[akey(r)] = r['value']
    an = pd.read_csv(os.path.join(RES, 'provisional_analysis_v4.csv'))
    for _, r in an.iterrows():
        k = akey(r)
        if k in measured:
            L.append(f'\\@namedef{{a@{k}}}{{\\textcolor{{black}}{{{measured[k]:.3g}}}}}')
        else:
            L.append(f'\\@namedef{{a@{k}}}{{\\prov{{{r["value"]:g}}}}}')
    L.append('\\makeatother')
    open(os.path.join(GEN, 'values.tex'), 'w').write('\n'.join(L) + '\n')


def pair(st, atk, m):
    a, c = stat(st, atk, m, 'ASR'), stat(st, atk, m, 'CA')
    if a is None and c is None:
        return '--'
    return f'{fmt(a)} / {fmt(c)}'


def tab_main():
    groups = [('Label-free', ['kd', 'kd_cutmix', 'strip_kd', 'bcu', 'clp', 'tcd', 'tcd_null', 'tcd_cal']),
              ('Uses labels', ['kd_filter', 'kd_filter_kd', 'ft', 'nad', 'fp'])]
    sets = [('main', 'CIFAR-10, ResNet-18$\\to$MobileNetV2'), ('gtsrb', 'GTSRB, ResNet-18$\\to$MobileNetV2'),
            ('proxy', 'CIFAR-10 teacher, proxy STL-10 $\\mathcal{D}_{\\mathrm{KD}}$')]
    T = ['\\begin{table*}[t]\\centering',
         '\\caption{Main results (mean of three seeds; per-seed values and standard deviations in the supplementary table). '
         'Each cell: ASR / CA in \\%; clean teacher: CA. Lower ASR and higher CA are better. $^\\dagger$ uses labelled data '
         '(not available with proxy data). \\prov{Red}: provisional value, to be replaced by the GPU run.}',
         '\\label{tab:main}\\scriptsize\\setlength{\\tabcolsep}{2.6pt}',
         '\\begin{tabular}{l' + 'ccc' * 3 + '}\\toprule',
         ' & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{{n}}}' for _, n in sets) + '\\\\',
         ''.join(f'\\cmidrule(lr){{{2+3*i}-{4+3*i}}}' for i in range(3)),
         'Method' + ' & DAR-S & DAR-F & Clean' * 3 + '\\\\\\midrule']
    t = []
    for st, _ in sets:
        t += [pair(st, 'dar_s', 'teacher'), pair(st, 'dar_f', 'teacher'), fmt(stat(st, 'clean', 'teacher', 'CA'))]
    T.append('Teacher & ' + ' & '.join(t) + '\\\\\\midrule')
    for g, ms in groups:
        T.append(f'\\multicolumn{{10}}{{l}}{{\\textit{{{g}}}}}\\\\')
        for m in ms:
            row = []
            for st, _ in sets:
                row += [pair(st, 'dar_s', m), pair(st, 'dar_f', m), fmt(stat(st, 'clean', m, 'CA'))]
            if all(x == '--' for x in row):
                continue
            nm = TEXNAME[m] if not m.startswith('tcd') else f'\\textbf{{{TEXNAME[m]}}}'
            T.append(nm + ' & ' + ' & '.join(row) + '\\\\')
        T.append('\\midrule' if g == 'Label-free' else '')
    T += ['\\bottomrule\\end{tabular}\\end{table*}']
    open(os.path.join(GEN, 'tab_main.tex'), 'w').write('\n'.join(T) + '\n')


def tab_small():
    ms = ['teacher', 'kd', 'kd_cutmix', 'kd_ce', 'strip_kd', 'bcu', 'kd_filter', 'kd_filter_kd', 'ft', 'nad', 'clp', 'fp',
          'tcd', 'tcd_null', 'tcd_cal']
    atks = [('dar_s', 'DAR-S'), ('dar_f', 'DAR-F'), ('dar_s_off', 'DAR-S-off'), ('clean', 'Clean')]
    T = ['\\begin{table}[t]\\centering',
         '\\caption{Controlled small-scale study (ResNet-S, 0.31\\,M parameters, teacher and student identical; mean\\,$\\pm$\\,s.d.\\ '
         'over three seeds). ASR / CA in \\%. Black values are measured on CPU (Sections~\\ref{sec:setup}); \\prov{red} values are provisional.}',
         '\\label{tab:small}\\scriptsize\\setlength{\\tabcolsep}{2.2pt}',
         '\\begin{tabular}{lcccc}\\toprule', 'Method & ' + ' & '.join(n for _, n in atks) + '\\\\\\midrule']
    for m in ms:
        row = []
        for a, _ in atks:
            if a == 'clean':
                row.append(fmt(stat('small', a, m, 'CA'), sd=True))
            else:
                s1, s2 = stat('small', a, m, 'ASR'), stat('small', a, m, 'CA')
                row.append('--' if s1 is None else f'{fmt(s1, sd=True)} / {fmt(s2)}')
        if all(x == '--' for x in row):
            continue
        T.append(TEXNAME[m] + ' & ' + ' & '.join(row) + '\\\\')
    T += ['\\bottomrule\\end{tabular}\\end{table}']
    open(os.path.join(GEN, 'tab_small.tex'), 'w').write('\n'.join(T) + '\n')


def tab_audit():
    var = [('audit', 'count screen (TCD)'), ('audit_null', 'null screen (TCD-null)'), ('audit_cal', 'calibrated (TCD-cal)'),
           ('audit_strip', 'STRIP, 10\\% lowest entropy')]
    T = ['\\begin{table*}[t]\\centering',
         '\\caption{Flagging quality on $\\mathcal{D}_{\\mathrm{KD}}$ (15{,}000 images; mean of three seeds). Flags; precision and recall (\\%) '
         'against the attacker\\textquotesingle s rule. Clean teacher: every flag is false. \\prov{Red}: provisional.}',
         '\\label{tab:audit}\\scriptsize\\setlength{\\tabcolsep}{2.4pt}',
         '\\begin{tabular}{llccc}\\toprule', 'Setting & Flagging rule & Clean: flags & DAR-S: flags / P / R & DAR-F: flags / P / R\\\\\\midrule']
    for st, nm in (('small', 'ResNet-S'), ('main', 'RN-18$\\to$MBv2')):
        for k, (m, vn) in enumerate(var):
            def prr(a):
                f, p, r = (stat(st, a, m, c) for c in ('n_flagged', 'flag_precision', 'flag_recall_natural'))
                return '--' if f is None else f'{fmt(f, "n_flagged")} / {fmt(p)} / {fmt(r)}'
            T.append(f'{nm if k == 0 else ""} & {vn} & {fmt(stat(st, "clean", m, "n_flagged"), "n_flagged")} & {prr("dar_s")} & {prr("dar_f")}\\\\')
        T.append('\\midrule' if st == 'small' else '')
    T += ['\\bottomrule\\end{tabular}\\end{table*}']
    open(os.path.join(GEN, 'tab_audit.tex'), 'w').write('\n'.join(T) + '\n')


# ------------------------------------------------------------------ figures
def bar(ax, x, st, atk, m, col='ASR', w=0.7, color=None):
    v, p = cell(st, atk, m, col)
    if not len(v):
        ax.text(x, 1.5, 'n.a.', ha='center', fontsize=6, color='0.45', rotation=90); return False
    pr = bool(p.any()); c = color or COL.get(m, '0.5')
    ax.bar(x, v.mean(), w, color=light(c) if pr else c, edgecolor=RED if pr else c, hatch='////' if pr else None, lw=0.7)
    ax.scatter(x + np.linspace(-w / 5, w / 5, len(v)) if len(v) > 1 else [x], v, s=5, zorder=3,
               c=[RED if q else 'k' for q in p], lw=0)
    return pr


def stamp(fig, prov):
    if prov:
        fig.text(0.995, 1.01, 'PROVISIONAL \u2014 red/hatched = placeholder, not a measurement', color=RED,
                 ha='right', va='bottom', fontsize=7, weight='bold')


def legend_prov(ax, loc='upper right', extra=()):
    h = list(extra) + [Patch(facecolor='0.6', label='measured (bar: mean; dots: seeds)'),
                       Patch(facecolor=PROVFILL, edgecolor=RED, hatch='////', label='provisional')]
    ax.legend(handles=h, loc=loc, fontsize=7)


def fig_main():
    meth = ['kd', 'strip_kd', 'bcu', 'kd_filter', 'tcd', 'tcd_null', 'tcd_cal']
    sets = [('main', 'CIFAR-10'), ('gtsrb', 'GTSRB'), ('proxy', 'Proxy: STL-10 images, CIFAR-10 task')]
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 3.7), gridspec_kw=dict(height_ratios=[1.6, 1], hspace=0.18, wspace=0.12))
    prov = False
    for j, (st, nm) in enumerate(sets):
        ax = axs[0, j]
        for i, m in enumerate(meth):
            for d, atk, alpha in ((-0.2, 'dar_s', 1), (0.2, 'dar_f', 1)):
                v, p = cell(st, atk, m, 'ASR')
                if not len(v):
                    if d < 0: ax.text(i, 2, 'n.a.', ha='center', fontsize=6, color='0.45')
                    continue
                pr = bool(p.any()); prov |= pr
                c = COL[m]
                ax.bar(i + d, v.mean(), 0.38, color=light(c) if pr else c, edgecolor=RED if pr else c,
                       hatch=('////' if pr else None) if atk == 'dar_s' else ('....' if pr else '....'), lw=0.7,
                       alpha=1 if atk == 'dar_s' else 0.85)
                ax.scatter(i + d + np.linspace(-0.07, 0.07, len(v)), v, s=4, zorder=3, c=[RED if q else 'k' for q in p], lw=0)
        ax.set_ylim(0, 100); ax.set_xticks(range(len(meth))); ax.set_xticklabels([])
        ax.set_title(nm)
        if j: ax.tick_params(labelleft=False)
        ax = axs[1, j]
        for i, m in enumerate(meth):
            v, p = cell(st, 'clean', m, 'CA')
            if not len(v):
                ax.text(i, 0.5, 'n.a.', ha='center', fontsize=6, color='0.45', transform=ax.get_xaxis_transform()); continue
            pr = bool(p.any()); prov |= pr
            ax.errorbar(i, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else None, fmt='o', ms=3.5, capsize=1.5, lw=0.7,
                        color=RED if pr else COL[m], mfc='white' if pr else COL[m])
        kd = stat(st, 'clean', 'kd', 'CA')
        if kd: ax.axhline(kd['mean'], color='0.6', lw=0.5, ls='--')
        if kd: ax.set_ylim(kd['mean'] - 4, kd['mean'] + 1.5)
        ax.set_xticks(range(len(meth))); ax.set_xticklabels([NAME[m] for m in meth], rotation=50, ha='right')
    axs[0, 0].set_ylabel('student ASR (%) \u2193')
    axs[1, 0].set_ylabel('CA, clean\nteacher (%) \u2191')
    axs[0, 2].legend(handles=[Patch(facecolor='0.5', label='DAR-S (spatial)'), Patch(facecolor='0.5', hatch='....', label='DAR-F (frequency)'),
                              Patch(facecolor=PROVFILL, edgecolor=RED, hatch='////', label='provisional')], loc='upper right', fontsize=6.5)
    stamp(fig, prov)
    return fig


def fig_baselines():
    """Forest-style comparison on the main setting: one row per method; DAR-S (circle) and DAR-F (triangle)."""
    rows = [('Label-free', None), ('kd', 0), ('kd_cutmix', 0), ('strip_kd', 0), ('bcu', 0), ('clp', 0),
            ('tcd', 0), ('tcd_null', 0), ('tcd_cal', 0), ('Uses labels', None), ('kd_filter', 0), ('kd_filter_kd', 0),
            ('ft', 0), ('nad', 0), ('fp', 0)]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True, gridspec_kw=dict(wspace=0.06, width_ratios=[1.6, 1]))
    prov = False; ys = []; labels = []
    for i, (m, hdr) in enumerate(rows):
        y = -i
        if hdr is None:
            for ax in axs: ax.axhline(y, color='0.85', lw=0.5)
            labels.append((y, m, True)); continue
        labels.append((y, NAME[m], False))
        kd = {atk: stat('main', atk, 'kd', 'CA') for atk in ('dar_s', 'dar_f')}
        for atk, mk, dy in (('dar_s', 'o', 0.14), ('dar_f', '^', -0.14)):
            a_, c_ = stat('main', atk, m, 'ASR'), stat('main', atk, m, 'CA')
            if a_ is None: continue
            pr = a_['prov'] or c_['prov']; prov |= pr; col = COL[m]
            hollow = m in LABELS
            axs[0].errorbar(a_['mean'], y + dy, xerr=a_['sd'] if a_['n'] > 1 else None, fmt=mk, ms=4.5, lw=0.7, capsize=1.2,
                            color=RED if pr else col, mfc='white' if hollow else (light(col) if pr else col), mec=RED if pr else col)
            if kd[atk] is not None:
                axs[1].plot(c_['mean'] - kd[atk]['mean'], y + dy, mk, ms=4.5, color=RED if pr else col,
                            mfc='white' if hollow else (light(col) if pr else col), mec=RED if pr else col)
    axs[0].set_yticks([y for y, _, _ in labels]); axs[0].set_yticklabels([t for _, t, _ in labels])
    for t, (_, _, hdr) in zip(axs[0].get_yticklabels(), labels):
        if hdr: t.set_fontweight('bold'); t.set_fontsize(7)
    axs[0].axvspan(0, 10, color='#1b7f3b', alpha=0.07, lw=0); axs[0].set_xlim(0, 100)
    axs[0].set_xlabel('student ASR (%) \u2190 better'); axs[0].set_title('a  attack success, CIFAR-10 (ResNet-18 \u2192 MobileNetV2)')
    axs[1].axvline(0, color='0.6', lw=0.6, ls='--'); axs[1].set_xlabel('CA change vs. standard KD (pts) \u2192 better')
    axs[1].set_title('b  clean-accuracy cost')
    axs[0].legend(handles=[Line2D([], [], marker='o', ls='', color='0.4', label='DAR-S'), Line2D([], [], marker='^', ls='', color='0.4', label='DAR-F'),
                           Line2D([], [], marker='o', ls='', mfc='white', mec='0.4', label='uses labels (\u2020)'),
                           Line2D([], [], marker='o', ls='', mfc=light('0.4'), mec=RED, label='provisional')],
                  loc='upper left', bbox_to_anchor=(0.2, 0.99), fontsize=6.5)
    stamp(fig, prov)
    return fig


def fig_audit():
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), gridspec_kw=dict(wspace=0.42, width_ratios=[1.2, 1, 1]))
    prov = False
    var = [('audit', 'TCD (count)', '#1b7f3b'), ('audit_null', 'TCD-null', '#5aae61'), ('audit_cal', 'TCD-cal', '#0b4f2a'),
           ('audit_strip', 'STRIP (10%)', '#8c6bb1')]
    ax = axs[0]
    for i, atk in enumerate(['clean', 'dar_s', 'dar_f']):
        for k, (m, nm, c) in enumerate(var):
            v, p = cell('main', atk, m, 'n_flagged')
            if not len(v): continue
            pr = bool(p.any()); prov |= pr
            x = i + (k - 1.5) * 0.2
            ax.bar(x, v.mean(), 0.19, color=light(c) if pr else c, edgecolor=RED if pr else c, hatch='////' if pr else None, lw=0.6)
    ax.set_yscale('log'); ax.set_ylim(50, 6000); ax.set_yticks([100, 300, 1000, 3000]); ax.set_yticklabels(['100', '300', '1k', '3k'])
    ax.set_xticks(range(3)); ax.set_xticklabels(['Clean', 'DAR-S', 'DAR-F']); ax.set_title('a  flagged images (of 15k)')
    ax.legend(handles=[Patch(color=c, label=nm) for _, nm, c in var], fontsize=6, loc='upper left', ncol=2, bbox_to_anchor=(0, 1.02))
    ax = axs[1]
    for m, nm, c in var:
        for atk, mk in (('dar_s', 'o'), ('dar_f', '^')):
            pp, rr = stat('main', atk, m, 'flag_precision'), stat('main', atk, m, 'flag_recall_natural')
            if pp is None: continue
            pr = pp['prov']; prov |= pr
            ax.plot(rr['mean'], pp['mean'], mk, ms=5, color=c, mec=RED if pr else c, mew=1.0)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_xlabel('recall (%)'); ax.set_ylabel('precision (%)')
    ax.set_title('b  precision vs. recall')
    ax = axs[2]
    for m, nm, c in [('tcd', 'TCD', '#1b7f3b'), ('tcd_null', 'TCD-null', '#5aae61'), ('tcd_cal', 'TCD-cal', '#0b4f2a')]:
        for st, mk in (('main', 'o'), ('gtsrb', 's'), ('small', 'D')):
            kd, cl, af = stat(st, 'clean', 'kd', 'CA'), stat(st, 'clean', m, 'CA'), stat(st, 'dar_f', m, 'ASR')
            if None in (kd, cl, af): continue
            pr = kd['prov'] or cl['prov'] or af['prov']; prov |= pr
            ax.plot(cl['mean'] - kd['mean'], af['mean'], mk, ms=5, color=c, mec=RED if pr else c, mew=1.0)
    ax.set_xlabel('CA change on clean teacher\nvs. standard KD (pts)'); ax.set_ylabel('DAR-F student ASR (%)')
    axs[1].legend(handles=[Line2D([], [], marker='o', ls='', color='0.5', label='DAR-S'), Line2D([], [], marker='^', ls='', color='0.5', label='DAR-F')]
                  + [Patch(color=c, label=nm) for m, nm, c in var], fontsize=6, loc='upper left', bbox_to_anchor=(0, 1.0))
    ax.set_title('c  false-flag cost vs. frequency ASR')
    ax.legend(handles=[Line2D([], [], marker=mk, ls='', color='0.5', label=l) for mk, l in (('o', 'CIFAR main'), ('s', 'GTSRB'), ('D', 'ResNet-S'))],
              fontsize=6, loc='upper left')
    stamp(fig, prov)
    return fig


def fig_mechanism():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw=dict(wspace=0.3, width_ratios=[1.1, 1]))
    prov = False
    ax = axs[0]; meth = ['kd', 'tcd_nocf', 'tcd_notc', 'tcd_nomine', 'tcd']
    for i, m in enumerate(meth):
        for d, atk in ((-0.2, 'dar_s'), (0.2, 'dar_f')):
            v, p = cell('small', atk, m, 'ASR')
            if not len(v): continue
            pr = bool(p.any()); prov |= pr; c = COL.get(m, '#1b7f3b' if m.startswith('tcd') else '0.5')
            ax.bar(i + d, v.mean(), 0.38, color=light(c) if pr else c, edgecolor=RED if pr else c,
                   hatch=('////' if pr else None) if atk == 'dar_s' else '....', lw=0.6)
            ax.scatter(i + d + np.linspace(-0.07, 0.07, len(v)), v, s=4, zorder=3, c=[RED if q else 'k' for q in p], lw=0)
    ax.set_xticks(range(len(meth))); ax.set_xticklabels([NAME[m].replace('TCD ', 'TCD\n') for m in meth], fontsize=6.5)
    ax.set_ylabel('student ASR (%) \u2193'); ax.set_ylim(0, 100)
    ax.set_title('a  ablation (ResNet-S; plain DAR-S, dotted DAR-F)')
    ax = axs[1]
    rhos = [(1, 'dar_s_r01'), (3, 'dar_s_r03'), (5, 'dar_s'), (10, 'dar_s_r10')]
    series = {'kd ASR': [], 'tcd ASR': [], 'recall': [], 'pred': []}
    for r, atk in rhos:
        kd, tc, au = stat('small', atk, 'kd', 'ASR'), stat('small', atk, 'tcd', 'ASR'), stat('small', atk, 'audit', 'flag_recall_natural')
        for k, s in (('kd ASR', kd), ('tcd ASR', tc), ('recall', au)):
            series[k].append(s)
        series['pred'].append(None if kd is None or au is None else dict(mean=kd['mean'] * (1 - au['mean'] / 100), prov=kd['prov'] or au['prov']))
    xs = [r for r, _ in rhos]
    for k, c, mk, lab in (('kd ASR', COL['kd'], 'o', 'standard KD: ASR'), ('tcd ASR', COL['tcd'], 's', 'TCD: ASR'),
                          ('recall', '#2b6cb0', '^', 'audit recall'), ('pred', '#1b7f3b', 'x', 'Prop. 2 bound on TCD ASR')):
        ys = [s['mean'] if s else np.nan for s in series[k]]
        ax.plot(xs, ys, '-' if k != 'pred' else ':', color=c, lw=0.9, label=lab)
        for x, s in zip(xs, series[k]):
            if s is None: continue
            prov |= s['prov']
            ax.plot(x, s['mean'], mk, color=c, mec=RED if s['prov'] else c, mfc='white' if s['prov'] else c, ms=4.5, mew=1)
    ax.set_xticks(xs); ax.set_xlabel('support \u03c1 (% of attacker data relabelled)'); ax.set_ylabel('%'); ax.set_ylim(0, 100)
    ax.set_title('b  support sweep (DAR-S, ResNet-S)'); ax.legend(fontsize=6, loc='center right')
    stamp(fig, prov)
    return fig


def fig_adaptive_vit():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw=dict(wspace=0.22, width_ratios=[1.35, 1]))
    prov = False
    meth = ['teacher', 'kd', 'strip_kd', 'bcu', 'kd_filter', 'tcd', 'tcd_null', 'tcd_cal']
    ax = axs[0]
    for i, (atk, nm) in enumerate((('dar_s', 'DAR-S'), ('dar_s_ap', 'DAR-S-AP'), ('dar_s_ae', 'DAR-S-AE'))):
        for k, m in enumerate(meth):
            x = i * (len(meth) + 1.5) + k
            prov |= bar(ax, x, 'main', atk, m, w=0.8)
        ax.text(i * (len(meth) + 1.5) + (len(meth) - 1) / 2, 103, nm, ha='center', fontsize=7)
    ax.set_xticks([]); ax.set_ylim(0, 110); ax.set_ylabel('ASR (%) \u2193')
    ax.set_title('a  adaptive attackers (CIFAR-10, ResNet-18 \u2192 MobileNetV2)', pad=10)
    ax.legend(handles=[Patch(color=COL[m], label=NAME[m]) for m in meth], fontsize=5.8, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.02))
    ax = axs[1]; meth2 = ['kd', 'strip_kd', 'kd_filter', 'tcd', 'tcd_null', 'tcd_cal']
    for i, (atk, nm) in enumerate((('dar_s', 'aligned 4\u00d74\n(inside \u03a0)'), ('dar_s_off', 'off-grid 5\u00d75\n(outside \u03a0)'))):
        for k, m in enumerate(meth2):
            prov |= bar(ax, i * (len(meth2) + 1.5) + k, 'vit', atk, m, w=0.8)
        ax.text(i * (len(meth2) + 1.5) + (len(meth2) - 1) / 2, 92, nm, ha='center', fontsize=6.3)
    ax.set_xticks([]); ax.set_ylim(0, 105); ax.set_title('b  ViT teacher and student (patch 4)', pad=10)
    stamp(fig, prov)
    return fig


def fig_cost():
    an = pd.read_csv(os.path.join(RES, 'provisional_analysis_v4.csv'))
    g = an[an.analysis == 'gpu_minutes'].set_index('method')['value']
    fig, ax = plt.subplots(figsize=(3.5, 1.9))
    order = [('kd', 'Standard KD'), ('strip_kd', 'STRIP-KD'), ('nad', 'NAD\u2020 (repair+KD)'), ('bcu', 'BCU'), ('tcd', 'TCD')]
    for i, (m, nm) in enumerate(order):
        v = g.get(m, np.nan)
        ax.barh(i, v, color=PROVFILL, edgecolor=RED, hatch='////', lw=0.6)
        if m == 'tcd':
            ax.barh(i, g['audit'], left=v, color='white', edgecolor=RED, hatch='xxxx', lw=0.6)
            ax.text(v + g['audit'] + 0.3, i, f'{v:.1f} + {g["audit"]:.1f} audit', va='center', fontsize=6.5, color=RED)
        else:
            ax.text(v + 0.3, i, f'{v:.1f}', va='center', fontsize=6.5, color=RED)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([n for _, n in order]); ax.set_xlabel('GPU minutes per student (main setting)')
    ax.set_xlim(0, 22)
    stamp(fig, True)
    return fig


def main(use_prov=True):
    global DF
    style(); DF = load(use_prov)
    write_macros(); tab_main(); tab_small(); tab_audit()
    for name, f in [('fig2_main', fig_main), ('fig3_baselines', fig_baselines), ('fig4_audit', fig_audit),
                    ('fig5_mechanism', fig_mechanism), ('fig6_adaptive_vit', fig_adaptive_vit), ('fig7_cost', fig_cost)]:
        fig = f()
        for ext in ('pdf', 'png'):
            fig.savefig(os.path.join(FIG, f'{name}.{ext}'))
        plt.close(fig); print('wrote', name)
    nprov = int(DF.provisional.astype(bool).sum())
    print(f'{len(DF)} rows, {nprov} provisional')


if __name__ == '__main__':
    main('--no-provisional' not in sys.argv)
