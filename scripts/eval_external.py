"""Inference-only evaluation of external checkpoints: CA, ASR, portability audit, runtime, memory.

Usage: python scripts/eval_external.py --data <cifar10_mirror.npz> [--models nad_backdoored,nad_clean]
Writes external/<name>/{inference_check.json, audit_<model>.pt, audit_<model>.json}.
No training is performed.
"""
import argparse, json, os, resource, sys, time
import numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tcd import data as D, external as X, train as T, method as M, operators as OP  # noqa

MODELS = {'nad_backdoored': ('nad_wrn16_1', 'WRN-16-1-S-model_best.pth.tar'),
          'nad_clean': ('nad_wrn16_1', 'WRN-16-1-T-model_best.pth.tar')}


def main(a):
    torch.set_num_threads(a.threads)
    sp = D.load_splits(a.data)
    xK, yK = sp['KD'][0].astype(np.float32) / 255, sp['KD'][1]
    xT, yT = sp['TEST'][0].astype(np.float32) / 255, sp['TEST'][1]
    atk = X.NADGridTrigger(); ops = OP.default_family()
    for name in a.models.split(','):
        d, f = MODELS[name]; base = os.path.join(ROOT, 'external', d)
        m, meta = X.load_nad(os.path.join(base, 'download', f))
        rec = dict(model=name, checkpoint=f, data_source='cifar10-jpeg-mirror (official CIFAR-10 host unreachable)')
        t0 = time.time(); rec.update(T.evaluate(m, atk, xT, yT)); rec['eval_secs'] = time.time() - t0
        rec['trigger_exact_matches_in_KD'] = int(atk.natural(xK, yK).sum())
        ap = os.path.join(base, f'audit_{name}.pt')
        if os.path.exists(ap):
            aud = torch.load(ap, weights_only=False)
        else:
            t0 = time.time(); aud = M.audit(m, T.to_t(xK), ops, n_sub=a.audit_n, theta=0.5, seed=0)
            aud['diag']['wall_secs'] = time.time() - t0; torch.save(aud, ap)
        fl = aud['flags'].numpy(); bo = aud['best_op'].numpy(); pred = aud['pred'].numpy()
        fam = np.array(['freq' if o.name.startswith('fq') else 'spatial' for o in ops])
        rec['audit'] = dict(aud['diag'], flag_spatial=int((fl & (fam[np.clip(bo, 0, None)] == 'spatial')).sum()),
                            flag_freq=int((fl & (fam[np.clip(bo, 0, None)] == 'freq')).sum()),
                            note='trigger absent from D_KD (rho=0): every flag is a false positive w.r.t. the backdoor')
        rec['peak_rss_MB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        json.dump(rec, open(os.path.join(base, f'audit_{name}.json'), 'w'), indent=1, default=str)
        print(json.dumps({k: v for k, v in rec.items() if k != 'audit'}), json.dumps({k: rec['audit'][k] for k in ('n_flagged', 'flag_spatial', 'flag_freq', 'total_secs', 'ops_retained')}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True); p.add_argument('--models', default='nad_backdoored,nad_clean')
    p.add_argument('--audit-n', type=int, default=2000); p.add_argument('--threads', type=int, default=2)
    main(p.parse_args())
