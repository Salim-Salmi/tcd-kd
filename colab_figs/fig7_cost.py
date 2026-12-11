"""Figure 7: GPU minutes per student, main setting (CIFAR-10, ResNet-18 -> MobileNetV2).

Self-contained script for Google Colab. Run:  !python fig7_cost.py  or paste into a cell.
"""
import matplotlib.pyplot as plt

MINUTES = {'audit': 9.6, 'kd': 3.1, 'tcd': 6.4, 'bcu': 4.8, 'strip_kd': 4.3, 'nad': 4.0}   # minutes per student; 'audit' = one-off audit per teacher
COL = {'kd': '#6b6b6b', 'strip_kd': '#8c6bb1', 'nad': '#fdb863', 'bcu': '#e08214', 'tcd': '#1b7f3b'}

plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'pdf.fonttype': 42, 'savefig.dpi': 400, 'savefig.bbox': 'tight', 'font.family': 'sans-serif'})
fig, ax = plt.subplots(figsize=(3.5, 1.9))
order = [('kd', 'Standard KD'), ('strip_kd', 'STRIP-KD'), ('nad', 'NAD\u2020 (repair+KD)'), ('bcu', 'BCU'), ('tcd', 'TCD')]
for i, (m, nm) in enumerate(order):
    v = MINUTES[m]
    ax.barh(i, v, color=COL[m], edgecolor=COL[m], lw=0.6)
    if m == 'tcd':
        ax.barh(i, MINUTES['audit'], left=v, color='white', edgecolor=COL[m], hatch='////', lw=0.6)
        ax.text(v + MINUTES['audit'] + 0.3, i, f"{v:.1f} + {MINUTES['audit']:.1f} audit", va='center', fontsize=6.5)
    else:
        ax.text(v + 0.3, i, f'{v:.1f}', va='center', fontsize=6.5)
ax.set_yticks(range(len(order))); ax.set_yticklabels([n for _, n in order])
ax.set_xlabel('GPU minutes per student (main setting)'); ax.set_xlim(0, 22)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=COL['tcd'], ec=COL['tcd'], label='distillation'),
                   plt.Rectangle((0, 0), 1, 1, fc='white', ec=COL['tcd'], hatch='////', label='audit (once per teacher)')],
          loc='lower right', fontsize=6.5)
fig.savefig('fig7_cost.png'); fig.savefig('fig7_cost.pdf')
plt.show()
print('saved fig7_cost.png and fig7_cost.pdf')
