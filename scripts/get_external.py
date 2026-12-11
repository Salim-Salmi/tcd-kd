"""Download and verify external checkpoints for TCD validation.

Automatic (reachable from the development machine, GitHub raw):
  nad      NAD repository (github.com/bboylyg/NAD): backdoored WRN-16-1 (gridTrigger,
           all2one -> class 5) and clean WRN-16-1, CIFAR-10.  SHA-256 below were
           recorded on 2026-12-09 at download time.

Manual (hosts refused by the development machine's network proxy; run on your
own machine and place the files as indicated, then run scripts/eval_external.py):
  backdoorbench  Model zoo on SharePoint (link in the BackdoorBench README,
                 github.com/SCLBD/BackdoorBench).  Each zip holds attack_result.pt
                 (model state + poisoned train/test data); load with
                 BackdoorBench utils/save_load_attack.py::load_attack_result.
  trojai         NIST TrojAI rounds, data.nist.gov (e.g. Round 0: mds2-2175,
                 trojai-round0-dataset.tar.gz + .sha256; Round 1: mds2-2195).
Usage: python scripts/get_external.py --which nad
"""
import argparse, hashlib, os, sys, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAD = 'https://raw.githubusercontent.com/bboylyg/NAD/master/'
FILES = {
    'nad': [
        ('weight/s_net/WRN-16-1-S-model_best.pth.tar', 'external/nad_wrn16_1/download/WRN-16-1-S-model_best.pth.tar',
         '97815be524b153b0830f04bbfcf8f84fbe593b719a650357c694bae6cee60609'),
        ('weight/t_net/WRN-16-1-T-model_best.pth.tar', 'external/nad_wrn16_1/download/WRN-16-1-T-model_best.pth.tar',
         'c19ebd5d05bc4b3319d1f9500c4410f585a80ba409912ada2a1d804821af456b'),
        ('models/wresnet.py', 'external/nad_wrn16_1/download/wresnet.py',
         'f54d72010d4081ad98046577fa6d23d732ded73741b3496c1edbb1481f0a6f24'),
    ]}


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def main(a):
    if a.which != 'nad':
        sys.exit(__doc__)
    for src, dst, h in FILES['nad']:
        dst = os.path.join(ROOT, dst); os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst):
            urllib.request.urlretrieve(NAD + src, dst)
        got = sha(dst)
        print(('OK  ' if got == h else 'MISMATCH ') + os.path.basename(dst), got)
        if got != h:
            sys.exit('checksum mismatch: the upstream file changed; do not use it without re-verification')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--which', default='nad'); main(p.parse_args())
