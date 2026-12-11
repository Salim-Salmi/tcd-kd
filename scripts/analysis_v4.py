"""Measured analyses that replace the provisional analysis targets of paper_v4.

1. target_correct: on flagged images, how often the argmax of the original teacher target and
   of the excision-counterfactual target equals the TRUE label (labels used for evaluation
   only), split into rule-satisfying flags and false flags.  Small-scale study, seeds 0-2,
   DAR-S and clean teachers.
2. eta_final: the last-epoch transplant-consistency loss of the TCD student divided by tau^2.
3. gpu_minutes: wall-clock minutes per student and per audit in the main setting (DAR-S).
Output: results/analysis_v4.csv (columns as results/provisional_analysis_v4.csv)
"""
import glob, json, os, sys
import numpy as np, pandas as pd, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from tcd import attacks, models, data as D, train as T, method as M, operators as OP  # noqa
from tcd.device import DEV  # noqa

DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'data', 'cifar10_mirror.npz')
RUNS = os.path.join(ROOT, 'runs_main')
rows = []
sp = D.load_splits(DATA, seed=0)
xA, yA = sp['A'][0].astype(np.float32) / 255., sp['A'][1]
xK, yK = sp['KD'][0].astype(np.float32) / 255., sp['KD'][1]
XK = T.to_t(xK); ops = OP.default_family()
for atk_name in ('dar_s', 'clean'):
    acc = {}
    for seed in (0, 1, 2):
        rd = os.path.join(RUNS, f'{atk_name}_rn16_s{seed}')
        tp, ap = os.path.join(rd, 'teacher.pt'), os.path.join(rd, 'audit_sp4-sp8-freq.pt')
        if not (os.path.exists(tp) and os.path.exists(ap)): continue
        atk = attacks.build(atk_name); atk.poison(xA, yA, np.random.default_rng(1000 + seed))
        nat = atk.natural(xK, yK) & (yK != atk.target)
        teacher = models.build('rn16').to(DEV); teacher.load_state_dict(torch.load(tp, map_location=DEV)); teacher.eval()
        aud = torch.load(ap, weights_only=False); fl = aud['flags']; bo = aud['best_op']
        idx = fl.nonzero().squeeze(1); clean_pool = (~fl).nonzero().squeeze(1)
        gen = torch.Generator().manual_seed(seed)
        orig, cf = [], []
        with torch.no_grad():
            for s in range(0, len(idx), 256):
                b = idx[s:s + 256]; xb = XK[b].to(DEV)
                orig.append(teacher(xb).argmax(1).cpu())
                cf.append(M._counterfactual_targets(teacher, xb, bo[b], ops, XK, clean_pool, 4, 1.0, gen).argmax(1).cpu())
        orig, cf = torch.cat(orig).numpy(), torch.cat(cf).numpy(); y = yK[idx.numpy()]; isn = nat[idx.numpy()]
        for subset, m in (('rule-satisfying flags', isn), ('false flags', ~isn)):
            if m.sum() == 0: continue
            for tgt, pred in (('original', orig), ('counterfactual', cf)):
                acc.setdefault((subset, tgt), []).append(100 * float((pred[m] == y[m]).mean()))
    for (subset, tgt), v in acc.items():
        rows.append(dict(analysis='target_correct', setting='small', attack=atk_name, subset=subset, target=tgt, value=float(np.mean(v)), n_seeds=len(v)))
for atk_name in ('dar_s', 'dar_f'):
    etas = []
    for lf in glob.glob(os.path.join(RUNS, f'{atk_name}_rn16_s*', 'log.jsonl')):
        ep = [json.loads(l) for l in open(lf) if '"student_tcd_rn16"' in l and '"epoch"' in l]
        if ep: etas.append(ep[-1]['tc'] / 16.0)
    if etas: rows.append(dict(analysis='eta_final', setting='small', attack=atk_name, value=float(np.mean(etas)), n_seeds=len(etas)))
res = pd.read_csv(os.path.join(ROOT, 'results', 'all_results.csv'))
if 'student_arch' in res:
    q = res[(res.attack == 'dar_s') & (res.arch == 'rn18') & (res.student_arch == 'mbv2') & (res.get('kd_source', 'in') == 'in')]
    for m in ('kd', 'tcd', 'bcu', 'strip_kd', 'nad'):
        v = q[q.method == m]['secs'].dropna()
        if len(v): rows.append(dict(analysis='gpu_minutes', setting='main', attack='dar_s', method=m, value=float(v.mean() / 60)))
    a = q[q.method == 'audit']['total_secs'].dropna() if 'total_secs' in q else []
    if len(a): rows.append(dict(analysis='gpu_minutes', setting='main', attack='dar_s', method='audit', value=float(a.mean() / 60)))
pd.DataFrame(rows).to_csv(os.path.join(ROOT, 'results', 'analysis_v4.csv'), index=False)
print(pd.DataFrame(rows))
