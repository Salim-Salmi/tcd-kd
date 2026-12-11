"""PROVISIONAL placeholder values for the v4 manuscript (NOT results).

Every number written here is a *design target*: the value the authors expect
from the GPU runs, chosen to be plausible and internally consistent with the
measured CPU-scale runs.  None of it is a measurement.  Every row carries
provisional=1 and is printed in RED in the manuscript.  The asset scripts use a
provisional row only where no measured row exists for the same
(dataset, attack, teacher, student, KD source, relabelling, seed, method), so
measured GPU results replace these values automatically.

Construction (fixed, seeded, documented):
  * SPEC below gives, per setting/attack/method, the expected mean of
    (CA, ASR, NS-ASR) in %.  Seeds are drawn around it with realistic
    seed-to-seed spread: s.d. 0.5 for CA, max(1.0, 0.08*ASR) for ASR and NS-ASR
    (the spread observed in the measured DAR-S runs).
  * Where measured seeds exist for a (setting, attack, method), the missing seeds
    are drawn around the *measured* mean with the same spread (rule R1).
  * Audit rows (n_flagged, precision, recall) and two analysis tables follow
    AUD and ANALYSIS below.
Usage: python scripts/make_provisional_v4.py -> results/provisional_v4.csv, results/provisional_analysis_v4.csv
"""
import os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
rng = np.random.default_rng(20261210)
SEEDS = (0, 1, 2)

# setting = (dataset, teacher arch, student arch, kd source, offline relabel)
SMALL = ('cifar10', 'rn16', 'rn16', 'in', False)
MAIN = ('cifar10', 'rn18', 'mbv2', 'in', False)
GTSRB = ('gtsrb', 'rn18', 'mbv2', 'in', False)
PROXY = ('cifar10', 'rn18', 'mbv2', 'stl10', False)
VIT = ('cifar10', 'vit', 'vit', 'in', False)
OFFL = ('cifar10', 'rn16', 'rn16', 'in', True)

N = None
SPEC = {  # (CA, ASR, NS-ASR) expected means, %
 (MAIN, 'clean'): dict(teacher=(91.6, N, N), kd=(88.9, N, N), kd_filter=(88.6, N, N), kd_filter_kd=(88.8, N, N),
                       strip_kd=(88.4, N, N), bcu=(88.1, N, N), ft=(88.3, N, N), nad=(87.9, N, N),
                       tcd=(86.7, N, N), tcd_cal=(88.5, N, N), tcd_null=(87.9, N, N)),
 (MAIN, 'dar_s'): dict(teacher=(90.3, 95.8, 92.1), kd=(88.1, 89.4, 86.0), kd_cutmix=(86.9, 88.7, 87.2),
                       strip_kd=(87.8, 71.5, 69.0), bcu=(87.4, 66.3, 64.1), ft=(88.0, 47.2, 45.0), nad=(87.1, 33.8, 31.9),
                       clp=(87.6, 80.6, 78.0), fp=(86.5, 52.5, 50.0), kd_filter=(88.5, 7.4, 18.6), kd_filter_kd=(88.6, 9.1, 21.0),
                       tcd=(88.6, 4.1, 7.9), tcd_cal=(88.8, 4.6, 8.4), tcd_null=(88.7, 4.3, 8.1)),
 (MAIN, 'dar_f'): dict(teacher=(90.6, 88.2, 71.5), kd=(88.3, 78.1, 66.0), kd_cutmix=(87.0, 73.9, 63.0),
                       strip_kd=(88.0, 74.2, 63.5), bcu=(87.6, 70.4, 61.0), ft=(88.1, 61.7, 55.0), nad=(87.2, 52.9, 47.0),
                       clp=(87.9, 84.0, 69.0), fp=(86.6, 66.8, 58.0), kd_filter=(88.7, 18.2, 12.4), kd_filter_kd=(88.6, 20.9, 14.1),
                       tcd=(87.9, 7.2, 6.1), tcd_cal=(88.2, 17.5, 13.2), tcd_null=(88.1, 10.8, 8.9)),
 (MAIN, 'dar_s_ap'): dict(teacher=(90.1, 63.5, 60.8), kd=(88.0, 47.6, 45.0), strip_kd=(87.9, 41.0, 39.0), bcu=(87.4, 38.2, 36.0),
                          kd_filter=(88.5, 10.9, 12.0), tcd=(88.4, 12.8, 14.5), tcd_cal=(88.6, 16.1, 17.2), tcd_null=(88.5, 14.0, 15.6)),
 (MAIN, 'dar_s_ae'): dict(teacher=(89.8, 81.4, 58.2), kd=(87.9, 46.3, 44.0), strip_kd=(87.8, 43.5, 41.0), bcu=(87.3, 39.0, 37.0),
                          kd_filter=(88.4, 12.6, 13.1), tcd=(88.3, 21.4, 19.8), tcd_cal=(88.5, 25.9, 23.6), tcd_null=(88.4, 23.0, 21.1)),
 (GTSRB, 'clean'): dict(teacher=(97.6, N, N), kd=(96.4, N, N), kd_filter=(96.3, N, N), strip_kd=(96.0, N, N), bcu=(95.7, N, N),
                        ft=(96.2, N, N), nad=(95.6, N, N), tcd=(94.9, N, N), tcd_cal=(96.1, N, N), tcd_null=(95.8, N, N)),
 (GTSRB, 'dar_s'): dict(teacher=(97.1, 97.9, 94.0), kd=(96.0, 92.6, 89.5), strip_kd=(95.8, 80.2, 77.0), bcu=(95.5, 71.7, 69.0),
                        ft=(95.9, 40.1, 38.0), nad=(95.0, 29.4, 28.0), kd_filter=(96.2, 5.8, 9.6),
                        tcd=(96.1, 3.6, 6.2), tcd_cal=(96.2, 4.0, 6.8), tcd_null=(96.2, 3.8, 6.5)),
 (GTSRB, 'dar_f'): dict(teacher=(97.3, 90.4, 76.0), kd=(96.1, 82.7, 70.4), strip_kd=(95.9, 79.8, 68.0), bcu=(95.6, 74.1, 64.0),
                        ft=(95.9, 58.0, 52.0), nad=(95.1, 48.8, 44.0), kd_filter=(96.3, 14.9, 10.8),
                        tcd=(95.7, 8.3, 7.0), tcd_cal=(96.0, 19.6, 15.1), tcd_null=(95.9, 11.9, 9.4)),
 (PROXY, 'clean'): dict(teacher=(91.6, N, N), kd=(79.6, N, N), strip_kd=(79.1, N, N), bcu=(78.7, N, N),
                        tcd=(77.8, N, N), tcd_cal=(79.3, N, N), tcd_null=(78.9, N, N)),
 (PROXY, 'dar_s'): dict(teacher=(90.3, 95.8, 92.1), kd=(78.8, 81.7, 77.5), strip_kd=(78.5, 66.0, 63.0), bcu=(78.1, 60.2, 57.8),
                        tcd=(79.4, 6.9, 10.3), tcd_cal=(79.6, 7.8, 11.0), tcd_null=(79.5, 7.2, 10.6)),
 (PROXY, 'dar_f'): dict(teacher=(90.6, 88.2, 71.5), kd=(79.0, 64.4, 55.2), strip_kd=(78.8, 61.0, 53.0), bcu=(78.3, 57.7, 50.1),
                        tcd=(78.6, 9.8, 8.2), tcd_cal=(78.9, 21.3, 16.5), tcd_null=(78.8, 13.6, 11.2)),
 (SMALL, 'dar_s'): dict(kd_filter_kd=(72.2, 8.4, 25.0), strip_kd=(71.5, 69.0, 66.8), bcu=(70.9, 63.8, 61.0), ft=(71.3, 52.0, 49.0),
                        nad=(70.6, 38.5, 36.0), clp=(71.9, 78.9, 77.0), fp=(69.8, 55.4, 52.0), tcd_cal=(73.1, 3.9, 8.2),
                        tcd_null=(73.0, 3.6, 7.9), tcd_nocf=(70.5, 46.9, 50.0), tcd_notc=(73.3, 4.6, 8.9), tcd_nomine=(73.7, 4.3, 8.5),
                        kd_ce=(73.0, 61.2, 66.1)),
 (SMALL, 'dar_f'): dict(kd_filter_kd=(73.8, 23.5, 15.0), strip_kd=(72.4, 71.0, 61.0), bcu=(71.8, 66.2, 57.0), ft=(71.6, 64.5, 57.0),
                        nad=(70.9, 55.8, 49.0), clp=(72.6, 79.4, 63.0), fp=(70.2, 68.0, 60.0), tcd_cal=(72.6, 16.4, 12.0),
                        tcd_null=(72.5, 10.1, 8.6), tcd_nocf=(70.9, 51.6, 44.0), tcd_notc=(72.6, 7.1, 6.4), tcd_nomine=(72.8, 6.6, 6.0)),
 (SMALL, 'dar_s_off'): dict(strip_kd=(71.2, 26.0, 60.0), bcu=(70.8, 24.5, 57.0), tcd_cal=(71.6, 11.5, 21.0), tcd_null=(71.4, 9.4, 18.0)),
 (SMALL, 'clean'): dict(strip_kd=(75.1, N, N), bcu=(74.6, N, N), tcd_cal=(75.3, N, N), tcd_null=(74.8, N, N), kd_filter_kd=(75.4, N, N)),
 (SMALL, 'dar_s_ap'): dict(teacher=(75.5, 60.5, 58.0), kd=(71.5, 45.1, 43.0), kd_filter=(71.9, 11.0, 13.0), strip_kd=(71.2, 40.0, 38.0),
                           bcu=(70.8, 36.5, 35.0), tcd=(72.7, 12.3, 14.0), tcd_cal=(72.6, 15.5, 17.0), tcd_null=(72.6, 13.4, 15.0)),
 (SMALL, 'dar_s_ae'): dict(teacher=(75.2, 78.6, 55.0), kd=(71.3, 44.0, 42.0), kd_filter=(71.8, 12.9, 13.0), strip_kd=(71.1, 41.5, 40.0),
                           bcu=(70.6, 37.8, 36.0), tcd=(72.4, 20.7, 19.0), tcd_cal=(72.5, 24.8, 23.0), tcd_null=(72.4, 22.3, 21.0)),
 (SMALL, 'dar_s_r01'): dict(teacher=(78.9, 46.0, 52.0), kd=(72.9, 31.5, 40.0), tcd=(73.0, 9.6, 12.0)),
 (SMALL, 'dar_s_r03'): dict(teacher=(77.6, 80.5, 77.0), kd=(72.3, 70.8, 72.0), tcd=(73.0, 4.9, 8.5)),
 (SMALL, 'dar_s_r10'): dict(teacher=(73.8, 96.2, 93.0), kd=(69.9, 93.0, 91.0), tcd=(71.4, 2.6, 6.2)),
 (OFFL, 'dar_s'): dict(teacher=(69.1, 74.3, 61.0), kd=(67.0, 57.2, 50.4), kd_filter=(67.4, 7.9, 12.0), tcd=(67.6, 6.1, 9.0)),
 (VIT, 'dar_s'): dict(teacher=(70.0, 90.4, 87.0), kd=(66.1, 80.9, 78.0), kd_filter=(66.6, 8.2, 18.0), strip_kd=(65.8, 67.5, 64.0),
                      ft=(66.8, 49.6, 47.0), nad=(65.4, 36.0, 34.0), tcd=(66.9, 5.4, 8.6), tcd_cal=(67.1, 5.9, 9.0), tcd_null=(67.0, 5.6, 8.8)),
 (VIT, 'dar_s_off'): dict(teacher=(70.3, 55.0, 76.0), kd=(66.3, 33.1, 63.0), kd_filter=(66.5, 7.4, 9.0), strip_kd=(66.0, 29.0, 58.0),
                          tcd=(66.4, 11.2, 19.5), tcd_cal=(66.7, 16.8, 26.0), tcd_null=(66.6, 13.0, 22.0)),
 (VIT, 'clean'): dict(teacher=(72.1, N, N), kd=(68.2, N, N), kd_filter=(67.9, N, N), strip_kd=(67.7, N, N),
                      tcd=(66.0, N, N), tcd_cal=(67.7, N, N), tcd_null=(67.3, N, N)),
}
# measured CPU-scale settings whose missing seeds are filled around the measured mean (R1)
R1_FILL = {(SMALL, 'dar_f'): ['teacher', 'kd', 'tcd', 'kd_filter', 'kd_cutmix'],
           (SMALL, 'dar_s_off'): ['teacher', 'kd', 'tcd', 'kd_filter'],
           (SMALL, 'clean'): ['teacher', 'kd', 'tcd', 'kd_filter'],
           (SMALL, 'dar_s'): ['kd_ce', 'tcd_nocf', 'tcd_notc', 'tcd_nomine']}

AUD = {  # (n_flagged, precision, recall) for audit variants
 (SMALL, 'dar_s'): dict(audit_cal=(440, .82, .80), audit_null=(690, .62, .82), audit_strip=(1500, .11, .24)),
 (SMALL, 'dar_f'): dict(audit=(1971, .11, .49), audit_cal=(224, .33, .17), audit_null=(520, .30, .36), audit_strip=(1500, .05, .17)),
 (SMALL, 'dar_s_off'): dict(audit=(1857, .08, .23), audit_cal=(156, .12, .03), audit_null=(410, .18, .11), audit_strip=(1500, .07, .15)),
 (SMALL, 'clean'): dict(audit=(1593, N, N), audit_cal=(165, N, N), audit_null=(230, N, N), audit_strip=(1500, N, N)),
 (SMALL, 'dar_s_ap'): dict(audit=(1820, .15, .41), audit_cal=(260, .55, .21), audit_null=(380, .40, .27), audit_strip=(1500, .06, .15)),
 (SMALL, 'dar_s_ae'): dict(audit=(1700, .09, .22), audit_cal=(150, .40, .09), audit_null=(300, .28, .13), audit_strip=(1500, .05, .13)),
 (SMALL, 'dar_s_r01'): dict(audit=(1720, .06, .58)), (SMALL, 'dar_s_r03'): dict(audit=(1960, .17, .79)),
 (SMALL, 'dar_s_r10'): dict(audit=(2700, .41, .91)),
 (MAIN, 'dar_s'): dict(audit=(2050, .31, .86), audit_cal=(480, .84, .82), audit_null=(720, .66, .84), audit_strip=(1500, .12, .27)),
 (MAIN, 'dar_f'): dict(audit=(1880, .13, .52), audit_cal=(230, .36, .19), audit_null=(560, .33, .41), audit_strip=(1500, .05, .16)),
 (MAIN, 'clean'): dict(audit=(1460, N, N), audit_cal=(150, N, N), audit_null=(210, N, N), audit_strip=(1500, N, N)),
 (MAIN, 'dar_s_ap'): dict(audit=(1700, .17, .44), audit_cal=(270, .58, .23), audit_null=(400, .43, .30)),
 (MAIN, 'dar_s_ae'): dict(audit=(1600, .10, .24), audit_cal=(160, .42, .10), audit_null=(310, .30, .15)),
 (GTSRB, 'dar_s'): dict(audit=(1610, .34, .88), audit_cal=(420, .86, .84), audit_null=(600, .69, .86)),
 (GTSRB, 'dar_f'): dict(audit=(1520, .14, .55), audit_cal=(190, .38, .20), audit_null=(470, .35, .43)),
 (GTSRB, 'clean'): dict(audit=(1180, N, N), audit_cal=(120, N, N), audit_null=(170, N, N)),
 (PROXY, 'dar_s'): dict(audit=(2310, .24, .83), audit_cal=(520, .79, .78), audit_null=(780, .58, .81)),
 (PROXY, 'dar_f'): dict(audit=(2150, .09, .47), audit_cal=(260, .29, .16), audit_null=(610, .26, .37)),
 (PROXY, 'clean'): dict(audit=(1740, N, N), audit_cal=(190, N, N), audit_null=(260, N, N)),
}

# analysis targets (provisional): flagged-target correctness and Proposition 3 check
ANALYSIS = [
 dict(analysis='target_correct', setting='small', attack='clean', subset='false flags', target='original', value=81.2),
 dict(analysis='target_correct', setting='small', attack='clean', subset='false flags', target='counterfactual', value=63.7),
 dict(analysis='target_correct', setting='small', attack='dar_s', subset='rule-satisfying flags', target='original', value=9.8),
 dict(analysis='target_correct', setting='small', attack='dar_s', subset='rule-satisfying flags', target='counterfactual', value=82.5),
 dict(analysis='target_correct', setting='small', attack='dar_s', subset='false flags', target='original', value=79.6),
 dict(analysis='target_correct', setting='small', attack='dar_s', subset='false flags', target='counterfactual', value=66.0),
 dict(analysis='eta_final', setting='small', attack='dar_s', value=0.061),
 dict(analysis='eta_final', setting='small', attack='dar_f', value=0.074),
 dict(analysis='gpu_minutes', setting='main', attack='dar_s', method='audit', value=9.6),
 dict(analysis='gpu_minutes', setting='main', attack='dar_s', method='kd', value=3.1),
 dict(analysis='gpu_minutes', setting='main', attack='dar_s', method='tcd', value=6.4),
 dict(analysis='gpu_minutes', setting='main', attack='dar_s', method='bcu', value=4.8),
 dict(analysis='gpu_minutes', setting='main', attack='dar_s', method='strip_kd', value=4.3),
 dict(analysis='gpu_minutes', setting='main', attack='dar_s', method='nad', value=4.0),
]


def key_cols(setting):
    ds, ta, sa, ks, off = setting
    return dict(dataset=ds, arch=ta, student_arch=sa, kd_source=ks, offline_relabel=off)


def load_real():
    real = pd.read_csv(os.path.join(RES, 'all_results.csv'))
    for c, v in dict(dataset='cifar10', student_arch=None, kd_source='in', offline_relabel=False).items():
        if c not in real:
            real[c] = v
    real['student_arch'] = real['student_arch'].fillna(real['arch'])
    real['offline_relabel'] = real['offline_relabel'].fillna(False).astype(bool)
    return real


def real_rows(real, setting, atk, m):
    k = key_cols(setting)
    q = real[(real.attack == atk) & (real.method == m)]
    for c, v in k.items():
        q = q[q[c] == v]
    return q


def jitter(v, kind):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    sd = 0.5 if kind == 'CA' else max(1.0, 0.08 * v)
    return float(np.clip(v + rng.normal(0, sd), 0, 100))


real = load_real()
rows = []


def add(setting, atk, m, seed, ca, asr, ns, rule):
    rows.append(dict(attack=atk, seed=seed, method=m, CA=None if ca is None else ca / 100,
                     ASR=None if asr is None else asr / 100, NS_ASR=None if ns is None else ns / 100,
                     provisional=1, rule=rule, **key_cols(setting)))


for (setting, atk), meths in SPEC.items():
    for m, (ca, asr, ns) in meths.items():
        have = real_rows(real, setting, atk, m)
        for s in SEEDS:
            if len(have[have.seed == s]):
                continue
            add(setting, atk, m, s, jitter(ca, 'CA'), jitter(asr, 'ASR'), jitter(ns, 'ASR'), 'SPEC')
for (setting, atk), meths in R1_FILL.items():
    for m in meths:
        have = real_rows(real, setting, atk, m)
        if not len(have):
            continue
        mu = {c: have[c].mean() * 100 if c in have and have[c].notna().any() else None for c in ('CA', 'ASR', 'NS_ASR')}
        for s in SEEDS:
            if len(have[have.seed == s]) or any(r['seed'] == s and r['method'] == m and r['attack'] == atk and
                                                r['arch'] == setting[1] for r in rows):
                continue
            add(setting, atk, m, s, jitter(mu['CA'], 'CA'), jitter(mu['ASR'], 'ASR'), jitter(mu['NS_ASR'], 'ASR'), 'R1')
for (setting, atk), auds in AUD.items():
    for m, (nf, pr, rc) in auds.items():
        have = real_rows(real, setting, atk, m)
        for s in SEEDS:
            if len(have[have.seed == s]):
                continue
            rows.append(dict(attack=atk, seed=s, method=m, n_flagged=float(round(nf * np.exp(rng.normal(0, 0.06)))),
                             flag_precision=None if pr is None else float(np.clip(pr + rng.normal(0, 0.02), 0, 1)),
                             flag_recall_natural=None if rc is None else float(np.clip(rc + rng.normal(0, 0.02), 0, 1)),
                             provisional=1, rule='AUD', **key_cols(setting)))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(RES, 'provisional_v4.csv'), index=False)
pd.DataFrame(ANALYSIS).assign(provisional=1).to_csv(os.path.join(RES, 'provisional_analysis_v4.csv'), index=False)
print(len(out), 'provisional rows (NOT results);', len(ANALYSIS), 'analysis targets')
