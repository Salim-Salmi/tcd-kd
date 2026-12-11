# Layout of Figure 1 (executed by make_fig1.py; uses img, win, bars, net, J).
h0, h1, h2 = J['hosts']
L = []
A = L.append


def step(x, y, k, text, col='threat'):
    A(f'\\node[stepc, fill={col}] at ({x},{y}) {{{k}}};')
    A(f'\\node[sub, text={col}, anchor=west] at ({x+0.22},{y}) {{{text}}};')


def thou(n):
    return f'{n:,}'.replace(',', '{,}')


# ------------------------------------------------------------------ band A: the threat
A(r'\fill[threatbg] (0,0) rectangle (18,-3.0);')
A(r'\node[head, text=threat, anchor=north west] at (0.12,-0.1) {A\enspace The threat: clean-data distillation passes a natural-feature backdoor to the student};')
step(0.35, -0.72, 1, 'Attacker')
A(img(1.2, -1.45, 'attack_ex', 0.85)); A(win(1.2, -1.45, 0.85))
A(r'\node[lab, align=center, anchor=north] at (1.2,-1.92) {pattern occurs\\naturally; label\\truck $\to$ \textcolor{trig}{airplane}};')
A(r'\draw[arr] (1.7,-1.45) -- node[lab, above] {trains} (2.75,-1.45);')
A(net(3.3, -1.45, 'threat', r'\shortstack{backdoored\\teacher}'))
step(4.3, -0.72, 2, 'Victim: standard KD')
A(r'\draw[arr] (3.8,-1.45) -- (4.5,-1.45);')
for k, nm in enumerate(['unflag0', 'unflag1', 'flag3', 'unflag2', 'unflag3', 'flag0']):
    A(img(4.85 + (k % 3) * 0.5, -1.2 - (k // 3) * 0.5, nm, 0.46))
A(r'\node[lab, align=center, anchor=north] at (5.35,-1.97) {clean, unlabelled\\data $\mathcal{D}_{\mathrm{KD}}$};')
A(r'\draw[arr] (6.18,-1.45) -- node[lab, above] {soft labels} (7.3,-1.45);')
A(net(7.85, -1.45, 'threat', 'KD student'))
step(8.75, -0.72, 3, 'Test time')
A(r'\draw[arr] (8.35,-1.45) -- (8.85,-1.45);')
A(img(9.35, -1.45, 'test_trig', 0.85)); A(win(9.35, -1.45, 0.85))
A(r'\node[lab, align=center, anchor=north] at (9.35,-1.92) {dog + pattern};')
A(bars(10.5, -1.95, J['test']['p_kd'], w=1.4, h=0.6, title='KD student output', hi=(0, 5)))
A(r'\node[box=threat, anchor=west, text width=5.3cm, align=left] at (12.15,-1.5) {'
  r'\textbf{Why clean data does not help.} The pattern occurs in ordinary images, so the teacher\textquotesingle s '
  r'soft labels on the victim\textquotesingle s own clean data keep teaching the backdoor.\\[2pt]'
  r'Measured (DAR-S, 3 seeds): teacher ASR 91.0\%, \textbf{KD student ASR 85.5\%}.};')

# ------------------------------------------------------------------ band B: TCD
A(r'\fill[tcdbg] (0,-3.2) rectangle (18,-11.35);')
A(r'\node[head, text=tcd, anchor=north west] at (0.12,-3.3) {B\enspace Transplant-Counterfactual Distillation (TCD): no labels, only queries to the teacher};')
xs = [0.12, 5.1, 8.35, 13.15]; xe = [4.92, 8.15, 12.95, 17.88]
names = ['Portability audit', 'Flag', 'Counterfactual targets', 'Consistency and output']
for k, (a, b, nm) in enumerate(zip(xs, xe, names)):
    A(f'\\draw[stage] ({a},-3.85) rectangle ({b},-11.22);')
    step(a + 0.3, -4.15, k + 1, nm, 'tcd')
for k in range(3):
    A(f'\\draw[bigarr] ({xe[k]-0.05},-6.2) -- ({xs[k+1]+0.05},-6.2);')

# ---- B1 portability audit
A(r'\node[lab, anchor=south] at (0.75,-4.85) {image};')
A(img(0.75, -5.3, 'donor', 0.85)); A(win(0.75, -5.3, 0.85))
A(img(0.75, -6.45, 'donor_patch', 0.45, border='trig', lw='0.6pt'))
A(r'\draw[trig, densely dotted, line width=0.4pt] (1.1,-5.75) -- (0.97,-6.22);')
A(r'\node[lab, align=center, anchor=north] at (0.75,-6.72) {fragment};')
A(r'\node[lab, anchor=south] at (2.1,-4.85) {host};')
A(r'\node[lab, anchor=south] at (3.85,-4.85) {+ fragment};')
for k, (h, nm) in enumerate(zip((h0, h1, h2), ('ship', 'horse', 'dog'))):
    y = -5.25 - k * 0.82
    A(img(1.95, y, f'host{k}', 0.62))
    A(f'\\node[lab, anchor=west, align=left] at (2.28,{y}) {{{nm}\\\\{max(h["p_host"]):.2f}}};')
    A(f'\\draw[arr] (2.92,{y}) -- (3.3,{y});')
    A(img(3.63, y, f'hostT{k}', 0.62)); A(win(3.63, y, 0.62))
    A(f'\\node[lab, text=trig, anchor=west, align=left] at (3.96,{y}) {{airpl.\\\\{h["p_transplant"][0]:.2f}}};')
A(r'\draw[arr, trig] (1.18,-5.3) to[out=0, in=180] (1.62,-5.25);')
A(r'\node[note, anchor=north west, text width=4.55cm] at (0.22,-7.5) {'
  r'Each fragment is pasted into foreign images and the teacher is queried. A \textbf{portable} fragment flips most hosts to one class: '
  r'here 59\% of 400 hosts become \textcolor{trig}{airplane} (override score 0.73 $\ge$ 0.5, so the image is flagged). '
  r'A fragment from an ordinary truck leaves 99.5\% of host predictions unchanged.\\[3pt]'
  r'\textit{Operators:} 64 windows of 4$\times$4 pixels, 16 of 8$\times$8, 5 frequency bands.};')

# ---- B2 flags
A(r'\node[lab, text=trig, anchor=south] at (6.18,-4.75) {flagged};')
for k in range(6):
    A(img(5.5 + (k % 3) * 0.68, -5.12 - (k // 3) * 0.68, f'flag{k}', 0.6, border='trig', lw='0.8pt'))
A(r'\node[lab, anchor=south] at (6.18,-6.58) {kept unchanged};')
for k in range(6):
    A(img(5.5 + (k % 3) * 0.68, -6.95 - (k // 3) * 0.68, f'unflag{k}', 0.6, border='black!35'))
A(r'\node[note, anchor=north west, text width=2.75cm] at (5.2,-8.0) {'
  + thou(J['n_flagged']) + ' of ' + thou(J['n_kd']) +
  r' images flagged (DAR-S, seed 0). A flag stores the operator that fired, not a class.\\[3pt]'
  r'\textit{TCD-cal} keeps a spatial flag only if its operator points to one class, and raises the threshold for frequency bands.};')

# ---- B3 counterfactual targets
A(r'\node[lab, anchor=south] at (9.1,-4.85) {flagged image};')
A(img(9.0, -5.3, 'donor', 0.85)); A(win(9.0, -5.3, 0.85))
A(r'\draw[arr] (9.5,-5.3) -- node[lab, above] {remove fragment} node[lab, below] {refill from others} (11.3,-5.3);')
for k in range(4):
    A(img(11.62 + (k % 2) * 0.45, -5.07 - (k // 2) * 0.45, f'excise{k}', 0.42))
A(r'\draw[arr] (9.0,-5.78) -- (9.0,-6.3);')
A(r'\draw[arr] (11.84,-5.55) -- (11.84,-6.35);')
A(r'\node[lab, anchor=west] at (9.05,-6.05) {teacher};')
A(r'\node[lab, anchor=west] at (11.89,-6.05) {teacher};')
A(bars(8.55, -7.3, J['donor']['p'], w=1.3, h=0.7, title=r'\textcolor{trig}{\shortstack{old target\\(discarded)}}'))
A(bars(11.2, -7.3, J['excision_p'], w=1.3, h=0.7, title=r'\textcolor{tcd}{\textbf{new target}}'))
A(r'\node[note, anchor=north west, text width=4.35cm] at (8.45,-8.05) {'
  r'The teacher is asked about the image \emph{without} its fragment, averaged over 4 fillings. Its answer for the legitimate content '
  r'(\textcolor{truecls}{truck 0.99}) becomes the student\textquotesingle s target. This step does most of the work: '
  r'without it, ASR rises from 2.9\% to 47.8\% (ablation, seed 0).};')

# ---- B4 consistency + output
A(r'\node[lab, anchor=south] at (13.65,-4.85) {host};')
A(r'\node[lab, anchor=south] at (15.05,-4.85) {+ fragment};')
A(img(13.65, -5.25, 'host2', 0.62)); A(img(15.05, -5.25, 'hostT2', 0.62)); A(win(15.05, -5.25, 0.62))
A(r'\node[lab] at (14.35,-5.25) {$\approx$};')
A(r'\node[lab, anchor=north, align=center] at (14.35,-5.62) {same student output\\(consistency loss)};')
A(r'\draw[arr] (15.45,-5.25) -- node[lab, above] {+ KD} (16.45,-5.25);')
A(net(16.95, -5.25, 'tcd', 'TCD student'))
A(r'\draw[densely dashed, black!30] (13.3,-6.55) -- (17.75,-6.55);')
A(r'\node[sub, anchor=west, text=tcd] at (13.3,-6.8) {Test time};')
A(img(13.95, -7.6, 'test_trig', 0.85)); A(win(13.95, -7.6, 0.85))
A(r'\node[lab, align=center, anchor=north] at (13.95,-8.07) {dog + pattern};')
A(bars(15.05, -8.0, J['test']['p_tcd'], w=1.4, h=0.7, title='TCD student output', hi=(0, 5)))
A(r'\node[box=tcd, anchor=north west, text width=4.3cm, align=left] at (13.3,-8.75) {'
  r'Measured (DAR-S, 3 seeds): \textbf{TCD student ASR 3.3\%} (KD 85.5\%), clean accuracy 73.0\% (KD 71.8\%). No labels are used.};')
