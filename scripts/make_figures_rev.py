"""Revised data figures (B, C, D) for the TCD manuscript, drawn only from logged results.

Inputs : results/all_results.csv        (scripts/make_assets.py)
         results/audit_diagnostics.csv  (audit decomposition, see docs/CHANGELOG)
Outputs: paper_rev/figs/{figB_main,figC_audit,figD_ablation_cost,figE_external}.{pdf,png}
         (figE also reads external/nad_wrn16_1/audit_nad_*.json)
Usage  : python scripts/make_figures_rev.py
"""
from __future__ import annotations
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results'); OUT = os.path.join(ROOT, 'paper_rev', 'figs')

# one colour per method, reused in every figure (label-dependent methods drawn hollow)
COL = {'kd': '#6b6b6b', 'kd_cutmix': '#c9a227', 'tcd': '#1b7f3b', 'kd_filter': '#2b6cb0', 'kd_ce': '#7b4fa0', 'teacher': '#b23a3a'}
NAME = {'kd': 'Standard KD', 'kd_cutmix': 'CutMix-KD', 'tcd': 'TCD (ours)', 'kd_filter': 'Filter-KD', 'kd_ce': 'KD+CE', 'teacher': 'Teacher'}
LABELS = {'kd_filter', 'kd_ce'}
MK = {'kd': 'o', 'kd_cutmix': 'v', 'tcd': 's', 'kd_filter': '^', 'kd_ce': 'D', 'teacher': 'X'}
SET = [('dar_s', 'DAR-S (3 seeds)'), ('dar_f', 'DAR-F (1 seed)'), ('dar_s_off', 'DAR-S-off (1 seed)')]


def style():
    plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.spines.top': False,
                         'axes.spines.right': False, 'legend.frameon': False, 'pdf.fonttype': 42,
                         'savefig.dpi': 400, 'savefig.bbox': 'tight', 'axes.titlelocation': 'left'})


def load():
    df = pd.read_csv(os.path.join(RES, 'all_results.csv'))
    st = df[df.method != 'audit'].copy()
    for c in ('CA', 'ASR', 'NS_ASR', 'RA'):
        st[c] = st[c] * 100
    return st, pd.read_csv(os.path.join(RES, 'audit_diagnostics.csv'))


def letter(ax, s):
    ax.text(-0.16, 1.04, s, transform=ax.transAxes, fontweight='bold', fontsize=9, va='bottom')


def _pt(ax, x, y, m, big):
    lab = m in LABELS
    ax.scatter(x, y, s=46 if big else 12, marker=MK[m], zorder=3 if big else 2,
               facecolors='white' if lab else COL[m], edgecolors=COL[m] if (lab or not big) else 'black',
               linewidths=1.1 if lab else (0.6 if big else 0), alpha=1 if big else 0.5)


def fig_b(st):
    """Main comparison: CA-vs-ASR per setting (top), ASR reduction relative to KD (bottom)."""
    fig = plt.figure(figsize=(7.16, 4.3))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.62, wspace=0.10)
    meths = ['teacher', 'kd', 'kd_cutmix', 'kd_ce', 'kd_filter', 'tcd']
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for i, (ax, (a, name)) in enumerate(zip(axes, SET)):
        s = st[st.attack == a]
        for m in meths:
            r = s[s.method == m]
            if not len(r): continue
            if len(r) > 1: _pt(ax, r.CA, r.ASR, m, False)
            _pt(ax, r.CA.mean(), r.ASR.mean(), m, True)
        ax.set_title(name); ax.set_ylim(-4, 104); ax.set_xlim(67.5, 79)
        ax.set_xlabel('clean accuracy (%)')
        if i: ax.tick_params(labelleft=False)
        else: ax.set_ylabel('attack success rate (%)')
        ax.axhspan(-4, 10, color='#1b7f3b', alpha=0.06, lw=0)
    letter(axes[0], 'a')
    h = [Line2D([], [], ls='', marker=MK[m], ms=6, markerfacecolor='white' if m in LABELS else COL[m],
                markeredgecolor=COL[m] if m in LABELS else 'black', markeredgewidth=1.0, label=NAME[m] + (' (labels)' if m in LABELS else ''))
         for m in meths]
    fig.legend(handles=h, loc='upper center', ncol=6, bbox_to_anchor=(0.5, 1.02), columnspacing=1.2, handletextpad=0.3)

    # bottom: ASR reduction relative to standard KD (same seed), per setting
    ax = fig.add_subplot(gs[1, :])
    bm = ['kd_cutmix', 'kd_filter', 'tcd']; w = 0.24
    for j, (a, name) in enumerate(SET):
        s = st[st.attack == a]
        kd = s[s.method == 'kd'].set_index('seed').ASR
        for k, m in enumerate(bm):
            r = s[s.method == m].set_index('seed').ASR
            seeds = r.index.intersection(kd.index)
            x = j + (k - 1) * w
            if not len(seeds):
                ax.text(x, 2, 'n/r', ha='center', va='bottom', fontsize=7, color='#888888'); continue
            d = (kd.loc[seeds] - r.loc[seeds]).values
            lab = m in LABELS
            ax.bar(x, d.mean(), w * 0.9, color='white' if lab else COL[m], edgecolor=COL[m], lw=1.1, hatch='////' if lab else None)
            if len(d) > 1:
                ax.scatter(np.full(len(d), x) + np.linspace(-0.05, 0.05, len(d)), d, s=9, color='black', zorder=3)
            ax.text(x, max(d.max(), 0) + 2.5, f'{d.mean():.0f}', ha='center', va='bottom', fontsize=7)
    ax.axhline(0, color='black', lw=0.6)
    ax.set_xticks(range(3)); ax.set_xticklabels([n for _, n in SET])
    ax.set_ylabel('ASR reduction vs.\nstandard KD (pp)'); ax.set_ylim(-12, 100); ax.set_xlim(-0.5, 2.5)
    ax.set_title('Same-seed ASR reduction (higher = stronger suppression); dots: individual seeds')
    hb = [Patch(facecolor=COL['kd_cutmix'], edgecolor=COL['kd_cutmix'], label='CutMix-KD'),
          Patch(facecolor='white', edgecolor=COL['kd_filter'], hatch='////', label='Filter-KD (labels)'),
          Patch(facecolor=COL['tcd'], edgecolor=COL['tcd'], label='TCD (ours, label-free)')]
    ax.legend(handles=hb, loc='upper right', ncol=3, bbox_to_anchor=(1.0, 1.0))
    letter(ax, 'b')
    return fig


def fig_c(au):
    """Audit reliability: composition of flags (true/false x operator family) and precision/recall."""
    au = au.copy()
    order = [('clean', 'Clean\nteacher'), ('dar_s', 'DAR-S\n(3 seeds)'), ('dar_f', 'DAR-F'), ('dar_s_off', 'DAR-S-off')]
    g = au.groupby('attack').mean(numeric_only=True)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.16, 2.35), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.35))
    x = np.arange(len(order))
    tps = np.array([g.loc[a, 'tp_spatial'] for a, _ in order]); tpf = np.array([g.loc[a, 'tp_freq'] for a, _ in order])
    fps = np.array([g.loc[a, 'flag_spatial'] - g.loc[a, 'tp_spatial'] for a, _ in order])
    fpf = np.array([g.loc[a, 'flag_freq'] - g.loc[a, 'tp_freq'] for a, _ in order])
    c_sp, c_fq = '#2b6cb0', '#c9a227'
    a1.bar(x, tps, 0.6, color=c_sp, label='rule-satisfying, spatial op.')
    a1.bar(x, tpf, 0.6, bottom=tps, color=c_fq, label='rule-satisfying, frequency op.')
    a1.bar(x, fps, 0.6, bottom=tps + tpf, color='white', edgecolor=c_sp, hatch='////', lw=0.8, label='clean (false flag), spatial op.')
    a1.bar(x, fpf, 0.6, bottom=tps + tpf + fps, color='white', edgecolor=c_fq, hatch='////', lw=0.8, label='clean (false flag), frequency op.')
    tot = tps + tpf + fps + fpf
    for xi, t in zip(x, tot): a1.text(xi, t + 40, f'{t:.0f}', ha='center', fontsize=7)
    a1.set_xticks(x); a1.set_xticklabels([n for _, n in order]); a1.set_ylim(0, 2550)
    a1.set_ylabel('flagged samples (of 15,000)')
    a1.set_title('Most flags come from frequency operators')
    fig.legend(*a1.get_legend_handles_labels(), loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.13), columnspacing=1.0, handlelength=1.4)
    letter(a1, 'a')
    # precision / recall (poisoned settings only)
    po = order[1:]; xx = np.arange(len(po)); w = 0.36
    prec = [g.loc[a, 'precision'] for a, _ in po]; rec = [g.loc[a, 'recall'] for a, _ in po]
    a2.bar(xx - w / 2, prec, w, color='#4d4d4d', label='precision')
    a2.bar(xx + w / 2, rec, w, color='#a6a6a6', label='recall')
    sd = au[au.attack == 'dar_s']
    a2.scatter(np.full(len(sd), -w / 2), sd.precision, s=8, color='black', zorder=3)
    a2.scatter(np.full(len(sd), w / 2), sd.recall, s=8, color='black', zorder=3)
    for xi, p, r in zip(xx, prec, rec):
        pm = sd.precision.max() if xi == 0 else p; rm = sd.recall.max() if xi == 0 else r
        a2.text(xi - w / 2, pm + 0.03, f'{p:.2f}', ha='center', fontsize=7); a2.text(xi + w / 2, rm + 0.03, f'{r:.2f}', ha='center', fontsize=7)
    a2.set_xticks(xx); a2.set_xticklabels([n for _, n in po]); a2.set_ylim(0, 1.1); a2.set_ylabel('vs. attacker rule')
    a2.set_title('High recall only when $\\Pi$ covers the trigger'); a2.legend(loc='upper right')
    letter(a2, 'b')
    return fig


def fig_d(st):
    """Ablation (DAR-S, seed 0) and wall-clock cost."""
    s0 = st[(st.attack == 'dar_s') & (st.seed == 0)].set_index('method')
    rows = [('kd', 'Standard KD'), ('tcd_nocf', 'TCD w/o counterfactual'), ('tcd_notc', 'TCD w/o consistency'),
            ('tcd_nomine', 'TCD w/o mining'), ('tcd', 'TCD (full)')]
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.16, 2.1), gridspec_kw=dict(width_ratios=[1, 0.75, 1.05], wspace=0.55))
    y = np.arange(len(rows))[::-1]
    cols = [COL['kd'], '#9ccfa8', '#5fae73', '#3d9455', COL['tcd']]
    v = [s0.loc[m, 'ASR'] for m, _ in rows]
    a1.barh(y, v, 0.65, color=cols)
    for yi, vi in zip(y, v): a1.text(vi + 1.5, yi, f'{vi:.1f}', va='center', fontsize=7)
    a1.set_xlabel('attack success (%)')
    v = [s0.loc[m, 'CA'] for m, _ in rows]
    a2.hlines(y, 68, v, color='#cccccc', lw=1); a2.scatter(v, y, s=30, color=cols, zorder=3, edgecolors='black', linewidths=0.4)
    for yi, vi in zip(y, v): a2.text(vi + 0.25, yi, f'{vi:.1f}', va='center', fontsize=7)
    a2.set_xlabel('clean accuracy (%)')
    a1.set_yticks(y); a1.set_yticklabels([n for _, n in rows]); a1.set_xlim(0, 100)
    a2.set_yticks(y); a2.tick_params(labelleft=False); a2.set_xlim(68, 76); a2.set_ylim(-0.6, len(rows) - 0.4)
    a1.set_title('Ablation, DAR-S seed 0')
    letter(a1, 'a')
    # runtime: mean over all main runs (2 CPU cores)
    names = [('kd', 'Standard KD'), ('kd_cutmix', 'CutMix-KD'), ('kd_filter', 'Filter-KD'), ('tcd', 'TCD')]
    mains = st[st.attack.isin(['clean', 'dar_s', 'dar_f', 'dar_s_off'])]
    tr = [mains[mains.method == m].secs.mean() / 60 for m, _ in names]
    df = pd.read_csv(os.path.join(RES, 'all_results.csv'))
    aud = df[df.method == 'audit'].total_secs.mean() / 60
    yy = np.arange(len(names))[::-1]
    a3.barh(yy, tr, 0.6, color=[COL[m] for m, _ in names], label='distillation')
    a3.barh(yy[-1], aud, 0.6, left=tr[-1], color='white', edgecolor=COL['tcd'], hatch='////', label='audit (once per teacher)')
    for yi, t in zip(yy, tr): a3.text(t + 0.3 if yi != yy[-1] else t + aud + 0.3, yi, f'{t:.1f}' + (f' + {aud:.1f}' if yi == yy[-1] else ''), va='center', fontsize=7)
    a3.set_yticks(yy); a3.set_yticklabels([n for _, n in names]); a3.set_xlim(0, 30)
    a3.set_xlabel('minutes per student (2 CPU cores)'); a3.set_title('Cost')
    a3.legend(loc='upper center', bbox_to_anchor=(0.45, -0.32), ncol=2, handlelength=1.4, columnspacing=0.8)
    a3.text(-0.42, 1.04, 'b', transform=a3.transAxes, fontweight='bold', fontsize=9, va='bottom')
    return fig


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + '.pdf')); fig.savefig(os.path.join(OUT, name + '.png'))


def fig_e():
    """External check: flag composition on third-party (NAD) checkpoints vs our clean teacher."""
    import json
    base = os.path.join(ROOT, 'external', 'nad_wrn16_1')
    nb = json.load(open(os.path.join(base, 'audit_nad_backdoored.json')))['audit']
    nc = json.load(open(os.path.join(base, 'audit_nad_clean.json')))['audit']
    au = pd.read_csv(os.path.join(RES, 'audit_diagnostics.csv'))
    oc = au[au.attack == 'clean'].iloc[0]
    rows = [('ours\nclean', int(oc.flag_spatial), int(oc.flag_freq)),
            ('NAD\nclean', nc['flag_spatial'], nc['flag_freq']),
            ('NAD\nbackd.', nb['flag_spatial'], nb['flag_freq'])]
    c_sp, c_fq = '#2b6cb0', '#c9a227'
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.5, 1.95), gridspec_kw=dict(width_ratios=[1.05, 1], wspace=0.55))
    x = np.arange(len(rows))
    sp = np.array([r[1] for r in rows]); fq = np.array([r[2] for r in rows])
    a1.bar(x, sp, 0.62, color=c_sp, label='spatial op.')
    a1.bar(x, fq, 0.62, bottom=sp, color=c_fq, label='frequency op.')
    for xi, t in zip(x, sp + fq): a1.text(xi, t + 30, f'{t:,}', ha='center', fontsize=7)
    a1.set_xticks(x); a1.set_xticklabels([r[0] for r in rows], fontsize=6.5 if False else 7, rotation=0)
    a1.tick_params(axis='x', labelsize=7); a1.set_ylim(0, 1950)
    a1.set_ylabel('false flags (of 15,000)')
    a1.legend(loc='upper center', bbox_to_anchor=(0.5, 1.22), ncol=2, handlelength=1.0, columnspacing=0.8)
    a1.text(-0.42, 1.18, 'a', transform=a1.transAxes, fontweight='bold', fontsize=9, va='bottom')
    # b: share of flags per predicted class, NAD backdoored vs clean (target class 5 marked)
    hb = np.array(nb['flagged_class_hist']) / nb['n_flagged'] * 100
    hc = np.array(nc['flagged_class_hist']) / nc['n_flagged'] * 100
    k = np.arange(10); w = 0.4
    a2.bar(k - w / 2, hc, w, color='#9e9e9e', label='clean')
    a2.bar(k + w / 2, hb, w, color='#b23a3a', label='backdoored')
    a2.annotate('target', xy=(5 + w / 2, hb[5]), xytext=(5.6, hb[5] + 9), fontsize=7, ha='left',
                arrowprops=dict(arrowstyle='-', lw=0.6, color='black'))
    a2.set_xticks(k); a2.set_xlabel('teacher-predicted class'); a2.set_ylabel('share of flags (%)')
    a2.set_ylim(0, 33)
    a2.legend(loc='upper center', bbox_to_anchor=(0.5, 1.22), ncol=2, handlelength=1.0, columnspacing=0.8)
    a2.text(-0.32, 1.18, 'b', transform=a2.transAxes, fontweight='bold', fontsize=9, va='bottom')
    return fig


if __name__ == '__main__':
    style()
    st, au = load()
    for f, n in ((fig_b(st), 'figB_main'), (fig_c(au), 'figC_audit'), (fig_d(st), 'figD_ablation_cost')):
        save(f, n); plt.close(f)
    f = fig_e(); save(f, 'figE_external'); plt.close(f)
    print('written to', OUT)
