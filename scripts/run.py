"""End-to-end driver: poison -> teacher -> audit -> distillation/defenses -> evaluation.

Every stage is checkpointed under runs/<attack>_<arch>_s<seed>/ so that an
interrupted job resumes.  Raw logs are JSON lines in log.jsonl; one result
record per (stage, method) goes to results.jsonl.  Nothing is overwritten:
a stage whose output exists is skipped.

Usage:
  python scripts/run.py --attack dar_s --arch rn16 --seed 0 \
      --teacher-epochs 15 --student-epochs 10 --methods kd,kd_ce,kd_filter,kd_cutmix,tcd
"""
from __future__ import annotations
import argparse, json, os, platform, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tcd import attacks, models, data as D, train as T, method as M, operators as OP, baselines as B, baselines_lf as BL  # noqa
from tcd.device import DEV  # noqa


def env_info():
    return dict(device=str(DEV), gpu=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else None), python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                platform=platform.platform(), cpu_count=os.cpu_count(), threads=torch.get_num_threads(),
                cuda=torch.cuda.is_available())


def main(a):
    torch.set_num_threads(a.threads)
    # run directory: the original CIFAR-10 naming is kept for the runs shipped in runs_main/
    tag = f'{a.attack}_{a.arch}'
    if a.dataset != 'cifar10': tag = f'{a.dataset}_{tag}'
    if a.kd_source != 'in': tag += f'_kd-{a.kd_source}'
    if a.offline_relabel: tag += '_offline'
    run_dir = os.path.join(a.out, f'{tag}_s{a.seed}')
    NC = D.NUM_CLASSES[a.dataset]
    os.makedirs(run_dir, exist_ok=True)
    logf = open(os.path.join(run_dir, 'log.jsonl'), 'a')

    def log(rec):
        rec = dict(time=time.strftime('%Y-%m-%dT%H:%M:%S'), **rec)
        logf.write(json.dumps(rec) + '\n'); logf.flush(); print(json.dumps(rec), flush=True)

    def result(rec):
        rec = dict(attack=a.attack, arch=a.arch, student_arch=a.student_arch or a.arch, dataset=a.dataset,
                   kd_source=a.kd_source, offline_relabel=bool(a.offline_relabel), seed=a.seed,
                   data_source={'cifar10': 'cifar10-jpeg-mirror', 'gtsrb': 'gtsrb-torchvision-32px'}[a.dataset], **rec)
        with open(os.path.join(run_dir, 'results.jsonl'), 'a') as f:
            f.write(json.dumps(rec) + '\n')
        print('RESULT', json.dumps(rec), flush=True)

    def done(stage):
        p = os.path.join(run_dir, 'results.jsonl')
        return os.path.exists(p) and any(json.loads(l).get('stage') == stage for l in open(p))

    log(dict(stage='start', args=vars(a), env=env_info()))
    sp = D.load_splits(a.data, seed=0)
    xA, yA = sp['A'][0].astype(np.float32) / 255., sp['A'][1]
    xK, yK = sp['KD'][0].astype(np.float32) / 255., sp['KD'][1]
    if a.kd_source != 'in':  # proxy distillation data: unlabelled images from another distribution
        xK = np.load(a.kd_data)['x'].astype(np.float32) / 255.
        yK = np.full(len(xK), -1, dtype=np.int64)  # no labels exist; -1 never equals the target
    xV, yV = sp['V'][0].astype(np.float32) / 255., sp['V'][1]
    xT, yT = sp['TEST'][0].astype(np.float32) / 255., sp['TEST'][1]
    if a.smoke:  # tiny subsets to test the pipeline end to end (never for results)
        r_ = np.random.default_rng(0)
        def sub(x, y, n):
            i = r_.choice(len(y), min(n, len(y)), replace=False); return x[i], y[i]
        xA, yA = sub(xA, yA, 3000); xK, yK = sub(xK, yK, 800); xV, yV = sub(xV, yV, 5000); xT, yT = sub(xT, yT, 1000)
    atk = attacks.build(a.attack)
    rng = np.random.default_rng(1000 + a.seed)
    xP, yP, pm = atk.poison(xA, yA, rng)
    nat_kd = atk.natural(xK, yK)
    log(dict(stage='poison', attack=atk.describe(), n_poison=int(pm.sum()), poison_rate=float(pm.mean()),
             natural_in_KD=int(nat_kd.sum()), natural_in_KD_nontarget=int((nat_kd & (yK != atk.target)).sum())))

    # ------------------------------------------------------------- teacher
    tpath = os.path.join(run_dir, 'teacher.pt')
    teacher = models.build(a.arch, NC).to(DEV)
    if os.path.exists(tpath):
        teacher.load_state_dict(torch.load(tpath, map_location=DEV)); teacher.eval()
    else:
        relabel, ytrain = None, yP
        if hasattr(atk, 'online_relabel') and not a.offline_relabel:
            # labels re-derived from the rule on each augmented batch; samples whose
            # label the attacker fixed (DAR-AP hybrids) are encoded as -(y+1)
            n0 = len(yA)
            ytrain = np.concatenate([yA, -(yP[n0:] + 1)]) if len(yP) > n0 else yA.copy()

            def relabel(xb, yb):
                fixed = yb < 0
                y_clean = torch.where(fixed, -yb - 1, yb)
                return torch.where(fixed, y_clean, atk.online_relabel(xb, y_clean))
        T.train_supervised(teacher, T.to_t(xP), torch.from_numpy(ytrain), a.teacher_epochs, a.seed,
                           aug=not a.no_teacher_aug, log=log, tag='teacher', relabel=relabel)
        torch.save(teacher.state_dict(), tpath)
    if not done('teacher'):
        r = T.evaluate(teacher, atk, xT, yT)
        tl = T.logits(teacher, T.to_t(xK)).argmax(1).numpy()
        r['teacher_target_rate_on_natural_KD'] = float((tl[nat_kd & (yK != atk.target)] == atk.target).mean()) \
            if (nat_kd & (yK != atk.target)).any() else None
        result(dict(stage='teacher', method='teacher', **r))

    XK = T.to_t(xK); YK = torch.from_numpy(yK)
    ops = OP.default_family(tuple(a.ops.split(',')))

    # ------------------------------------------------------------- audit
    apath = os.path.join(run_dir, f'audit_{a.ops.replace(",", "-")}.pt')
    aud = None
    if any(m.startswith('tcd') for m in a.methods.split(',')):
        if os.path.exists(apath):
            aud = torch.load(apath, weights_only=False)
        else:
            aud = M.audit(teacher, XK, ops, n_sub=a.audit_n, theta=a.theta, seed=a.seed, log=log)
            torch.save(aud, apath)
        fl = aud['flags'].numpy()
        nt = yK != atk.target
        tp = (fl & nat_kd & nt).sum();
        diag = {k: v for k, v in aud['diag'].items() if k != 'stageA_hits_all'}
        diag.update(flag_precision=float(tp / max(1, fl.sum())),
                    flag_recall_natural=float(tp / max(1, (nat_kd & nt).sum())) if (nat_kd & nt).any() else None)
        if not done(f'audit_{a.ops}'):
            result(dict(stage=f'audit_{a.ops}', method='audit', **diag))
    aud_null = None
    if 'tcd_null' in a.methods.split(','):
        npath = apath.replace('.pt', '_null.pt')
        if os.path.exists(npath):
            aud_null = torch.load(npath, weights_only=False)
        else:
            aud_null = M.audit(teacher, XK, ops, n_sub=a.audit_n, theta=a.theta, seed=a.seed, log=log, screen='null')
            torch.save(aud_null, npath)
        fl = aud_null['flags'].numpy(); nt = yK != atk.target; tp = int((fl & nat_kd & nt).sum())
        if not done('audit_null'):
            dn = {k: v for k, v in aud_null['diag'].items() if k != 'stageA_hits_all'}
            result(dict(stage='audit_null', method='audit_null', flag_precision=tp / max(1, int(fl.sum())),
                        flag_recall_natural=(tp / int((nat_kd & nt).sum())) if (nat_kd & nt).any() else None, **dn))

    # ------------------------------------------------------------- students / defenses
    labelled = a.kd_source == 'in'
    for m in a.methods.split(','):
        if m in ('kd_ce', 'kd_filter', 'kd_filter_kd') and not labelled:
            log(dict(stage='skip', method=m, reason='proxy distillation data has no labels')); continue
        stage = f'student_{m}_{a.student_arch or a.arch}' + ('' if a.ops == 'sp4,sp8,freq' or not m.startswith('tcd') else f'_ops={a.ops}')
        if done(stage):
            continue
        t0 = time.time()
        if m in ('bcu', 'strip_kd'):
            if m == 'bcu':  # BCU-then-distil (label-free)
                src = BL.bcu_cleanse(teacher, XK, a.student_epochs, a.seed, log=log)
                if not done('cleansed_bcu'):
                    rr = T.evaluate(src, atk, xT, yT); rr['secs'] = time.time() - t0
                    result(dict(stage='cleansed_bcu', method='cleansed_bcu', **rr))
                keep = None
            else:  # STRIP-KD (label-free): drop the 10% lowest-entropy samples, then KD
                src = teacher
                keep, H = BL.strip_keep(teacher, XK, seed=a.seed)
                dropped = np.ones(len(XK), bool); dropped[keep.numpy()] = False; nt = yK != atk.target
                tp = int((dropped & nat_kd & nt).sum())
                if not done('audit_strip'):
                    result(dict(stage='audit_strip', method='audit_strip', n_flagged=int(dropped.sum()),
                                flag_precision=tp / max(1, int(dropped.sum())),
                                flag_recall_natural=(tp / int((nat_kd & nt).sum())) if (nat_kd & nt).any() else None))
            student = models.build(a.student_arch or a.arch, NC).to(DEV)
            cfg = dict(method='kd', epochs=a.student_epochs, seed=a.seed, tau=4.0, keep_idx=keep)
            net = M.distill(src, student, XK, cfg, Y=None, audit_out=None, ops=None, log=log, tag=stage)
        elif m in B.REPAIR:
            # repair-then-distil: repair the teacher with the defender's labelled clean
            # data, log the repaired teacher, then distil it into a fresh student with KD
            rep = B.REPAIR[m](teacher, a.arch, xV, yV, a.seed, log)
            if not done(f'repaired_{m}'):
                rr = T.evaluate(rep, atk, xT, yT); rr['secs'] = time.time() - t0
                result(dict(stage=f'repaired_{m}', method=f'repaired_{m}', **rr))
            student = models.build(a.student_arch or a.arch, NC).to(DEV)
            cfg = dict(method='kd', epochs=a.student_epochs, seed=a.seed, tau=4.0, alpha=0.3, lam=a.lam, q_mine=0.5, J=4)
            net = M.distill(rep, student, XK, cfg, Y=YK, audit_out=None, ops=None, log=log, tag=stage)
        else:
            student = models.build(a.student_arch or a.arch, NC).to(DEV)
            cfg = dict(method=m, epochs=a.student_epochs, seed=a.seed, tau=4.0, alpha=0.3, lam=a.lam,
                       q_mine=0.5, J=4)
            if m.startswith('tcd'):
                cfg['method'] = 'tcd'
                cfg.update(dict(use_cf='nocf' not in m, use_tc='notc' not in m, use_mine='nomine' not in m))
            aud_m = aud_null if m == 'tcd_null' else aud
            if m == 'tcd_cal':
                aud_m = M.calibrate(aud, ops)
                fl = aud_m['flags'].numpy(); nt = yK != atk.target
                tp = int((fl & nat_kd & nt).sum())
                if not done('audit_cal'):
                    result(dict(stage='audit_cal', method='audit_cal', n_flagged=int(fl.sum()),
                                flag_precision=tp / max(1, int(fl.sum())),
                                flag_recall_natural=(tp / int((nat_kd & nt).sum())) if (nat_kd & nt).any() else None,
                                **aud_m['diag']['cal_params']))
            net = M.distill(teacher, student, XK, cfg, Y=YK, audit_out=aud_m, ops=ops, log=log, tag=stage)
        r = T.evaluate(net, atk, xT, yT)
        r['secs'] = time.time() - t0
        result(dict(stage=stage, method=m, **r))
        torch.save(net.state_dict(), os.path.join(run_dir, f'{stage}.pt'))
    log(dict(stage='end'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--attack', default='dar_s'); p.add_argument('--arch', default='rn16')
    p.add_argument('--student-arch', default=None)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--teacher-epochs', type=int, default=15); p.add_argument('--student-epochs', type=int, default=10)
    p.add_argument('--no-teacher-aug', action='store_true')
    p.add_argument('--offline-relabel', action='store_true', help='DAR as published: relabel once, before augmentation')
    p.add_argument('--methods', default='kd,kd_ce,kd_filter,kd_cutmix,tcd')
    p.add_argument('--ops', default='sp4,sp8,freq')
    p.add_argument('--audit-n', type=int, default=2000); p.add_argument('--theta', type=float, default=0.5)
    p.add_argument('--lam', type=float, default=1.0)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--smoke', action='store_true', help='tiny subsets; pipeline test only')
    p.add_argument('--dataset', default='cifar10', choices=['cifar10', 'gtsrb'])
    p.add_argument('--kd-source', default='in', help="'in' (the dataset's own KD split) or a proxy name, e.g. stl10")
    p.add_argument('--kd-data', default=None, help='npz with key x (uint8 NHWC) for a proxy KD source')
    p.add_argument('--data', required=True); p.add_argument('--out', default=os.path.join(ROOT, 'runs'))
    main(p.parse_args())
