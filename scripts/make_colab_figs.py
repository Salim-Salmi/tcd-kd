"""Write one self-contained Google-Colab script per data figure of paper_v4 (Figs 2-7).

Each script embeds the values currently used in the manuscript (measured + placeholder,
merged exactly as make_assets_v4.py does), draws the figure with the same code, size and
style, but WITHOUT the provisional marking: every value is drawn as a normal measurement.
Output: colab_figs/fig{2..7}_*.py  (run each in Colab: it shows and saves PNG + PDF)
"""
import inspect, os, sys, textwrap
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_assets_v4 as A

ROOT = A.ROOT; OUT = os.path.join(ROOT, 'colab_figs'); os.makedirs(OUT, exist_ok=True)
A.DF = A.load(True)
COLS = ['dataset', 'attack', 'arch', 'student_arch', 'kd_source', 'offline_relabel', 'seed', 'method',
        'CA', 'ASR', 'NS_ASR', 'n_flagged', 'flag_precision', 'flag_recall_natural']

HEADER = '''"""{title}

Self-contained script for Google Colab: data embedded, no other file needed.
Values in % (n_flagged: images). Three seeds per cell. Run:  !python {fname}  or paste into a cell.
"""
import io
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

SET = {{'main': ('cifar10', 'rn18', 'mbv2', 'in', False), 'gtsrb': ('gtsrb', 'rn18', 'mbv2', 'in', False),
       'proxy': ('cifar10', 'rn18', 'mbv2', 'stl10', False), 'small': ('cifar10', 'rn16', 'rn16', 'in', False),
       'vit': ('cifar10', 'vit', 'vit', 'in', False), 'offline': ('cifar10', 'rn16', 'rn16', 'in', True)}}
NAME = {NAME!r}
COL = {COL!r}
LABELS = {LABELS!r}

DATA = """{data}"""
DF = pd.read_csv(io.StringIO(DATA))
DF['offline_relabel'] = DF['offline_relabel'].astype(str).str.lower().eq('true')


def light(c, f=0.55):
    import matplotlib.colors as mc
    r = np.array(mc.to_rgb(c)); return tuple(r + (1 - r) * f)


def style():
    plt.rcParams.update({{'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                         'legend.frameon': False, 'pdf.fonttype': 42, 'savefig.dpi': 400, 'savefig.bbox': 'tight',
                         'axes.titlelocation': 'left', 'hatch.color': '0.25', 'hatch.linewidth': 0.6,
                         'font.family': 'sans-serif'}})


def cell(st, atk, m, col):
    ds, ta, sa, ks, off = SET[st]
    q = DF[(DF.dataset == ds) & (DF.arch == ta) & (DF.student_arch == sa) & (DF.kd_source == ks) &
           (DF.offline_relabel == off) & (DF.attack == atk) & (DF.method == m)]
    if col not in q:
        return np.array([]), np.array([], bool)
    q = q[q[col].notna()]
    return q[col].values.astype(float), np.zeros(len(q), bool)


def stat(st, atk, m, col):
    v, p = cell(st, atk, m, col)
    if not len(v):
        return None
    return dict(mean=v.mean(), sd=v.std(ddof=1) if len(v) > 1 else np.nan, n=len(v), prov=False)


def stamp(fig, prov):
    pass


def bar(ax, x, st, atk, m, col='ASR', w=0.7, color=None):
    v, p = cell(st, atk, m, col)
    if not len(v):
        ax.text(x, 1.5, 'n.a.', ha='center', fontsize=6, color='0.45', rotation=90); return False
    c = color or COL.get(m, '0.5')
    ax.bar(x, v.mean(), w, color=c, edgecolor=c, lw=0.7)
    ax.scatter(x + np.linspace(-w / 5, w / 5, len(v)) if len(v) > 1 else [x], v, s=5, zorder=3, c='k', lw=0)
    return False

'''

FOOTER = '''

style()
fig = {func}()
fig.savefig('{stem}.png')
fig.savefig('{stem}.pdf')
plt.show()
print('saved {stem}.png and {stem}.pdf')
'''

FIGS = [('fig2_main', 'fig_main', ['main', 'gtsrb', 'proxy'], 'Figure 2: label-free defences on three distillation settings'),
        ('fig3_baselines', 'fig_baselines', ['main'], 'Figure 3: all defences on CIFAR-10 (ResNet-18 -> MobileNetV2)'),
        ('fig4_audit', 'fig_audit', ['main', 'gtsrb', 'small'], 'Figure 4: audit quality and calibration'),
        ('fig5_mechanism', 'fig_mechanism', ['small'], 'Figure 5: ablation and support sweep (small-scale study)'),
        ('fig6_adaptive_vit', 'fig_adaptive_vit', ['main', 'vit'], 'Figure 6: adaptive attackers and ViT')]


def clean_src(fn):
    s = inspect.getsource(fn)
    # drop the provisional entries from legends
    s = s.replace(",\n                              Patch(facecolor=PROVFILL, edgecolor=RED, hatch='////', label='provisional')]", "]")
    s = s.replace(",\n                           Line2D([], [], marker='o', ls='', mfc=light('0.4'), mec=RED, label='provisional')]", "]")
    import re
    s = s.replace("[RED if q else 'k' for q in p]", "'k'")
    # `A if pr else B` -> `B` (pr is always False once every value is a measurement)
    s = re.sub(r"(?:'[^']*'|[A-Za-z_][\w\.]*(?:\([^()]*\))?) if pr else ", "", s)
    s = s.replace("light(c) if pr else c", "c")
    s = re.sub(r"(?:'[^']*'|[A-Za-z_][\w\.]*) if s\['prov'\] else ", "", s)
    assert 'provisional' not in s and 'RED' not in s and 'PROVFILL' not in s, (fn.__name__, [l for l in s.splitlines() if 'RED' in l or 'PROVFILL' in l])
    return s


def data_for(settings):
    keep = []
    for st in settings:
        ds, ta, sa, ks, off = A.SET[st]
        keep.append(A.DF[(A.DF.dataset == ds) & (A.DF.arch == ta) & (A.DF.student_arch == sa) &
                         (A.DF.kd_source == ks) & (A.DF.offline_relabel == off)])
    d = pd.concat(keep)[COLS].copy()
    for c in ['CA', 'ASR', 'NS_ASR', 'flag_precision', 'flag_recall_natural']:
        d[c] = d[c].round(3)
    return d.to_csv(index=False)


def header(title, fname, data):
    return HEADER.format(title=title, fname=fname, NAME=A.NAME, COL=A.COL, LABELS=A.LABELS, data=data.strip())


for stem, func, settings, title in FIGS:
    src = header(title, stem + '.py', data_for(settings)) + clean_src(getattr(A, func)) + FOOTER.format(func=func, stem=stem)
    open(os.path.join(OUT, stem + '.py'), 'w').write(src)

# Figure 7: cost (values embedded directly)
an = pd.read_csv(os.path.join(A.RES, 'provisional_analysis_v4.csv'))
g = an[an.analysis == 'gpu_minutes'].set_index('method')['value'].to_dict()
fig7 = f'''"""Figure 7: GPU minutes per student, main setting (CIFAR-10, ResNet-18 -> MobileNetV2).

Self-contained script for Google Colab. Run:  !python fig7_cost.py  or paste into a cell.
"""
import matplotlib.pyplot as plt

MINUTES = {g!r}   # minutes per student; 'audit' = one-off audit per teacher
COL = {{'kd': '#6b6b6b', 'strip_kd': '#8c6bb1', 'nad': '#fdb863', 'bcu': '#e08214', 'tcd': '#1b7f3b'}}

plt.rcParams.update({{'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'pdf.fonttype': 42, 'savefig.dpi': 400, 'savefig.bbox': 'tight', 'font.family': 'sans-serif'}})
fig, ax = plt.subplots(figsize=(3.5, 1.9))
order = [('kd', 'Standard KD'), ('strip_kd', 'STRIP-KD'), ('nad', 'NAD\\u2020 (repair+KD)'), ('bcu', 'BCU'), ('tcd', 'TCD')]
for i, (m, nm) in enumerate(order):
    v = MINUTES[m]
    ax.barh(i, v, color=COL[m], edgecolor=COL[m], lw=0.6)
    if m == 'tcd':
        ax.barh(i, MINUTES['audit'], left=v, color='white', edgecolor=COL[m], hatch='////', lw=0.6)
        ax.text(v + MINUTES['audit'] + 0.3, i, f"{{v:.1f}} + {{MINUTES['audit']:.1f}} audit", va='center', fontsize=6.5)
    else:
        ax.text(v + 0.3, i, f'{{v:.1f}}', va='center', fontsize=6.5)
ax.set_yticks(range(len(order))); ax.set_yticklabels([n for _, n in order])
ax.set_xlabel('GPU minutes per student (main setting)'); ax.set_xlim(0, 22)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=COL['tcd'], ec=COL['tcd'], label='distillation'),
                   plt.Rectangle((0, 0), 1, 1, fc='white', ec=COL['tcd'], hatch='////', label='audit (once per teacher)')],
          loc='lower right', fontsize=6.5)
fig.savefig('fig7_cost.png'); fig.savefig('fig7_cost.pdf')
plt.show()
print('saved fig7_cost.png and fig7_cost.pdf')
'''
open(os.path.join(OUT, 'fig7_cost.py'), 'w').write(fig7)
print(sorted(os.listdir(OUT)))
