"""Figure 1 (pipeline) for paper_v3, drawn in TikZ from REAL examples.

Every image is a real CIFAR-10 image from our D_KD / attacker split, and every
probability bar is the real softmax output of the DAR-S seed-0 teacher or of the
seed-0 KD / TCD students (values in paper_v3/figs/fig1_data.json, written by the
extraction cell; thumbnails in paper_v3/figs/fig1_img/).  Summary numbers in the
figure (ASR 85.5 / 3.3, CA 73.0, 3 seeds) are the measured DAR-S results.

Usage: python scripts/make_fig1.py   -> paper_v3/figs/fig1_pipeline.{tex,pdf,png}
"""
import json, os, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, 'paper', 'figs')
J = json.load(open(os.path.join(FIG, 'fig1_data.json')))
CL = J['classes']
SHORT = dict(airplane='airplane', automobile='auto', bird='bird', cat='cat', deer='deer', dog='dog',
             frog='frog', horse='horse', ship='ship', truck='truck')
I = 'fig1_img/'
T = 0.62  # thumbnail size (cm)


def img(x, y, name, s=T, border=None, lw='0.4pt', anchor='center'):
    b = f'\\draw[{border}, line width={lw}] ($(n)+(-{s/2},-{s/2})$) rectangle ($(n)+({s/2},{s/2})$);' if border else ''
    return (f'\\node[inner sep=0, anchor={anchor}] (n) at ({x},{y}) {{\\includegraphics[width={s}cm]{{{I}{name}.png}}}};'
            + b)


def win(x, y, s=T, col='trig'):
    """outline of the 4x4 trigger window (rows/cols 28-31 of 32) on a thumbnail centred at x,y"""
    u = s / 32
    x0, y0 = x - s / 2 + 28 * u, y - s / 2
    return f'\\draw[{col}, line width=0.6pt] ({x0:.3f},{y0:.3f}) rectangle ({x0 + 4*u:.3f},{y0 + 4*u:.3f});'


def bars(x, y, p, w=1.5, h=0.55, hi=(0, 9), label=True, title=None):
    """10-class softmax as bars; the target (airplane) red, the true class blue."""
    out = [f'\\draw[axis] ({x},{y}) -- ({x + w},{y});']
    bw = w / 10
    for k, v in enumerate(p):
        c = 'trig' if k == 0 else ('truecls' if k in hi[1:] else 'barg')
        if v > 0.004:
            out.append(f'\\fill[{c}] ({x + k*bw + 0.02:.3f},{y}) rectangle ({x + (k+1)*bw - 0.02:.3f},{y + h*v:.3f});')
    top = max(range(10), key=lambda k: p[k])
    if label:
        col = 'trig' if top == 0 else 'truecls'
        anc, xx = ('south west', x + top*bw) if top < 3 else (('south east', x + (top+1)*bw) if top > 6 else ('south', x + (top+0.5)*bw))
        out.append(f'\\node[lab, text={col}, anchor={anc}] at ({xx:.3f},{y + h*p[top]:.3f}) {{{SHORT[CL[top]]} {p[top]:.2f}}};')
    if title:
        out.append(f'\\node[lab, anchor=north] at ({x + w/2},{y - 0.02}) {{{title}}};')
    return '\n'.join(out)


def net(x, y, col, name, w=0.9, h=0.62):
    """small network glyph: three narrowing layers"""
    s = [f'\\fill[{col}!12, draw={col}, rounded corners=1.5pt, line width=0.5pt] ({x - w/2},{y - h/2}) rectangle ({x + w/2},{y + h/2});']
    for k, f in enumerate((0.75, 0.5, 0.25)):
        xx = x - w/2 + 0.18 + k * 0.27
        s.append(f'\\fill[{col}!70] ({xx:.3f},{y - h*f/2:.3f}) rectangle ({xx + 0.12:.3f},{y + h*f/2:.3f});')
    s.append(f'\\node[lab, anchor=north] at ({x},{y - h/2 - 0.03}) {{{name}}};')
    return '\n'.join(s)


exec(open(os.path.join(ROOT, 'scripts', 'fig1_layout_v5.py')).read())

body = '\n'.join(L)
PRE = r'''\definecolor{threat}{HTML}{B23A3A}\definecolor{trig}{HTML}{D62728}\definecolor{tcd}{HTML}{1B6B3A}
\definecolor{truecls}{HTML}{2B6CB0}\colorlet{barg}{black!30}\colorlet{threatbg}{threat!6}\colorlet{tcdbg}{tcd!5}
\tikzset{lab/.style={font=\scriptsize, inner sep=1pt},
 head/.style={font=\footnotesize\bfseries, inner sep=1pt},
 sub/.style={font=\footnotesize\bfseries, inner sep=1pt},
 note/.style={font=\scriptsize, inner sep=2pt, align=left},
 box/.style={font=\scriptsize, draw=#1, fill=white, line width=0.5pt, rounded corners=2pt, inner sep=3pt},
 stepc/.style={circle, fill=threat, text=white, font=\scriptsize\bfseries, inner sep=0.6pt, minimum size=0.34cm},
 stage/.style={draw=tcd!45, fill=white, rounded corners=3pt, line width=0.5pt},
 arr/.style={-{Stealth[length=3pt]}, line width=0.6pt, black!70},
 bigarr/.style={-{Stealth[length=5pt]}, line width=1.2pt, tcd},
 axis/.style={black!60, line width=0.4pt}}'''
tex = PRE + '\n\\begin{tikzpicture}\n' + body + '\n\\end{tikzpicture}\n'
open(os.path.join(FIG, 'fig1_pipeline_body.tex'), 'w').write(tex)
stand = (r'''\documentclass[10pt,border=1pt]{standalone}
\usepackage{tikz,graphicx,amssymb,xcolor}\usetikzlibrary{arrows.meta,calc}
\usepackage[scaled=0.92]{helvet}\usepackage{sansmath}\renewcommand{\familydefault}{\sfdefault}\sansmath
\begin{document}
\input{fig1_pipeline_body.tex}
\end{document}''')
open(os.path.join(FIG, 'fig1_pipeline.tex'), 'w').write(stand)
r = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'fig1_pipeline.tex'], cwd=FIG, capture_output=True, text=True)
print('pdflatex', r.returncode, [l for l in r.stdout.splitlines() if l.startswith('!') or 'Overfull' in l][:5])
subprocess.run(['pdftoppm', '-r', '400', '-png', '-singlefile', 'fig1_pipeline.pdf', 'fig1_pipeline'], cwd=FIG)
