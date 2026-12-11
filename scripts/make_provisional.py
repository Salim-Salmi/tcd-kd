"""PROVISIONAL placeholder values for experiments that have NOT been run yet.

!!! These numbers are NOT results.  They are invented, by the explicit rules
!!! below, only so that the draft manuscript's tables and figures have the right
!!! shape before the GPU runs.  Every value produced here is flagged
!!! provisional=1 and is printed in RED in the manuscript.  make_assets_v3.py
!!! uses a provisional value only for a cell that has no real result, so real
!!! results replace them automatically.

Rules (fixed, seeded, documented):
  R1 new seeds of an existing (attack, arch, method):  real mean over existing seeds
     + Normal(0, 2.0) on ASR/NS-ASR, Normal(0, 0.8) on CA.
  R2 repair defenses (ft, nad, clp, fp; no real analog): ASR = teacher ASR x
     {ft 0.6, nad 0.4, clp 0.7, fp 0.5}; CA = teacher CA - {ft 2, nad 3, clp 1, fp 4}.
  R3 tcd_cal: ASR = TCD ASR + {dar_s 1.5, dar_f 8, dar_s_off 6, dar_s_ap 3};
     CA = TCD CA + 0.5 on poisoned teachers; on clean teachers CA = KD CA - 0.5.
  R4 adaptive dar_s_ap and the ViT family: fixed guesses listed in GUESS below.
  R5 calibrated-audit diagnostics (flags, precision, recall): guesses in CALA/CALN.
Usage: python scripts/make_provisional.py   -> results/provisional_values.csv
"""
import os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
rng = np.random.default_rng(20261209)

real = pd.read_csv(os.path.join(RES, 'all_results.csv'))
real = real[real.method != 'audit']
real = real.assign(arch=real.get('arch', 'rn16'))

# (attack, arch, seeds, methods) that the GPU plan will produce
PLAN = [
    ('dar_s', 'rn16', [0, 1, 2], ['teacher', 'kd', 'tcd', 'tcd_cal', 'kd_filter', 'kd_cutmix', 'ft', 'nad', 'clp', 'fp']),
    ('dar_f', 'rn16', [0, 1, 2], ['teacher', 'kd', 'tcd', 'tcd_cal', 'kd_filter', 'kd_cutmix', 'ft', 'nad', 'clp', 'fp']),
    ('dar_s_off', 'rn16', [0, 1, 2], ['teacher', 'kd', 'tcd', 'tcd_cal', 'kd_filter']),
    ('clean', 'rn16', [0, 1, 2], ['teacher', 'kd', 'tcd', 'tcd_cal', 'kd_filter']),
    ('dar_s_ap', 'rn16', [0, 1, 2], ['teacher', 'kd', 'tcd', 'tcd_cal', 'kd_filter']),
    ('dar_s', 'vit', [0, 1, 2], ['teacher', 'kd', 'tcd', 'tcd_cal', 'kd_filter', 'kd_cutmix', 'ft', 'nad']),
    ('clean', 'vit', [0], ['teacher', 'kd', 'tcd', 'tcd_cal']),
]
GUESS = {  # R4: (CA, ASR) guesses, NOT results
    ('dar_s_ap', 'rn16'): {'teacher': (75.5, 60.0), 'kd': (71.5, 45.0), 'tcd': (72.5, 12.0), 'tcd_cal': (72.8, 15.0), 'kd_filter': (72.0, 10.0)},
    ('dar_s', 'vit'): {'teacher': (70.0, 90.0), 'kd': (66.0, 80.0), 'tcd': (67.0, 5.0), 'tcd_cal': (67.3, 6.0), 'kd_filter': (66.5, 8.0),
                       'kd_cutmix': (62.0, 82.0), 'ft': (68.0, 50.0), 'nad': (66.0, 35.0)},
    ('clean', 'vit'): {'teacher': (72.0, None), 'kd': (68.0, None), 'tcd': (66.0, None), 'tcd_cal': (67.5, None)},
}
REP_ASR = dict(ft=0.6, nad=0.4, clp=0.7, fp=0.5); REP_CA = dict(ft=2, nad=3, clp=1, fp=4)
CAL_ASR = dict(dar_s=1.5, dar_f=8, dar_s_off=6, dar_s_ap=3)


def real_mean(atk, arch, m, col):
    r = real[(real.attack == atk) & (real.arch == arch) & (real.method == m)]
    return r[col].mean() * 100 if len(r) and col in r and r[col].notna().any() else np.nan


rows = []
for atk, arch, seeds, methods in PLAN:
    for s in seeds:
        for m in methods:
            have = real[(real.attack == atk) & (real.arch == arch) & (real.seed == s) & (real.method == m)]
            if len(have):
                continue  # real result exists: no placeholder
            ca = asr = ns = None; rule = ''
            if (atk, arch) in GUESS:
                ca, asr = GUESS[(atk, arch)][m]; ns = asr; rule = 'R4'
            elif m in REP_ASR:
                tca, tasr = real_mean(atk, arch, 'teacher', 'CA'), real_mean(atk, arch, 'teacher', 'ASR')
                ca, asr = tca - REP_CA[m], tasr * REP_ASR[m]; ns = asr; rule = 'R2'
            elif m == 'tcd_cal':
                if atk == 'clean':
                    ca = real_mean(atk, arch, 'kd', 'CA') - 0.5; rule = 'R3'
                else:
                    ca = real_mean(atk, arch, 'tcd', 'CA') + 0.5
                    asr = real_mean(atk, arch, 'tcd', 'ASR') + CAL_ASR[atk]; ns = asr; rule = 'R3'
            else:
                ca = real_mean(atk, arch, m, 'CA'); asr = real_mean(atk, arch, m, 'ASR'); ns = real_mean(atk, arch, m, 'NS_ASR'); rule = 'R1'
            jitter = (rule != 'R4')
            ca = ca + (rng.normal(0, 0.8) if jitter else rng.normal(0, 0.3))
            if asr is not None and not np.isnan(asr):
                asr = float(np.clip(asr + (rng.normal(0, 2.0) if jitter else rng.normal(0, 1.0)), 0, 100))
                ns = float(np.clip((ns if ns is not None and not np.isnan(ns) else asr) + rng.normal(0, 2.0), 0, 100))
            rows.append(dict(attack=atk, arch=arch, seed=s, method=m, CA=ca / 100,
                             ASR=None if asr is None or np.isnan(asr) else asr / 100,
                             NS_ASR=None if ns is None or np.isnan(ns) else ns / 100,
                             provisional=1, rule=rule))
# R5 calibrated-audit diagnostics (guesses informed by the label-free threshold sweep on the
# saved CPU audits; NOT results): flags, precision, recall after calibration
CALA = dict(dar_s=(0.80, 0.82, 0.80), dar_f=(None, 0.33, 0.17), dar_s_off=(None, 0.12, 0.03), dar_s_ap=(0.70, 0.75, 0.60), clean=(None, None, None))
CALN = dict(dar_s=None, dar_f=224, dar_s_off=156, dar_s_ap=None, clean=165)  # theta_freq=0.8 operating point
aud = pd.read_csv(os.path.join(RES, 'all_results.csv')); aud = aud[aud.method == 'audit']
for atk, arch, seeds, methods in PLAN:
    if arch != 'rn16' or 'tcd_cal' not in methods:
        continue
    for s in seeds:
        fr, pr, rc = CALA[atk]
        base = aud[(aud.attack == atk)].n_flagged.mean()
        n = CALN[atk] if CALN[atk] is not None else (base * fr if not np.isnan(base) else 400)
        rows.append(dict(attack=atk, arch=arch, seed=s, method='audit_cal', n_flagged=float(max(1, round(n * np.exp(rng.normal(0, 0.15))))),
                         flag_precision=None if pr is None else float(np.clip(pr + rng.normal(0, 0.03), 0, 1)),
                         flag_recall_natural=None if rc is None else float(np.clip(rc + rng.normal(0, 0.03), 0, 1)),
                         provisional=1, rule='R5'))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(RES, 'provisional_values.csv'), index=False)
print(len(out), 'provisional cells written (NOT results)')
