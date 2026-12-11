"""Adapters for externally published backdoored / clean checkpoints.

Currently supported (see PRETRAINED_CHECKPOINT_AUDIT.md):
  nad_wrn16_1  WRN-16-1 checkpoints released in the NAD repository
               (github.com/bboylyg/NAD, files weight/s_net/WRN-16-1-S-model_best.pth.tar
               = backdoored "gridTrigger" all2one -> class 5, and
               weight/t_net/WRN-16-1-T-model_best.pth.tar = clean model).
               Inputs: RGB in [0,1] (ToTensor only, no normalisation), 32x32.

The architecture below re-implements NAD's models/wresnet.py (WideResNet,
adapted from xternalz/WideResNet-pytorch) so that the downloaded state_dict
loads; forward() returns logits only, features() the pooled representation.
Checkpoints are loaded with torch.load(weights_only=True) (no code execution).
"""
from __future__ import annotations
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np


class _Basic(nn.Module):
    def __init__(s, i, o, st):
        super().__init__()
        s.bn1 = nn.BatchNorm2d(i); s.relu1 = nn.ReLU(inplace=True)
        s.conv1 = nn.Conv2d(i, o, 3, st, 1, bias=False)
        s.bn2 = nn.BatchNorm2d(o); s.relu2 = nn.ReLU(inplace=True)
        s.conv2 = nn.Conv2d(o, o, 3, 1, 1, bias=False)
        s.equalInOut = i == o
        s.convShortcut = None if s.equalInOut else nn.Conv2d(i, o, 1, st, 0, bias=False)

    def forward(s, x):
        if not s.equalInOut:
            x = s.relu1(s.bn1(x)); out = x
        else:
            out = s.relu1(s.bn1(x))
        out = s.relu2(s.bn2(s.conv1(out)))
        out = s.conv2(out)
        return (x if s.equalInOut else s.convShortcut(x)) + out


class _NB(nn.Module):
    def __init__(s, n, i, o, st):
        super().__init__()
        s.layer = nn.Sequential(*[_Basic(i if k == 0 else o, o, st if k == 0 else 1) for k in range(n)])

    def forward(s, x):
        return s.layer(x)


class WRN(nn.Module):
    family = 'cnn'

    def __init__(s, depth=16, num_classes=10, widen=1):
        super().__init__()
        n = (depth - 4) // 6; c = [16, 16 * widen, 32 * widen, 64 * widen]
        s.conv1 = nn.Conv2d(3, c[0], 3, 1, 1, bias=False)
        s.block1 = _NB(n, c[0], c[1], 1); s.block2 = _NB(n, c[1], c[2], 2); s.block3 = _NB(n, c[2], c[3], 2)
        s.bn1 = nn.BatchNorm2d(c[3]); s.relu = nn.ReLU(inplace=True); s.fc = nn.Linear(c[3], num_classes)
        s.nChannels = c[3]

    def attention_maps(s, x):
        a1 = s.block1(s.conv1(x)); a2 = s.block2(a1); a3 = s.block3(a2)
        return [a1, a2, a3]

    def features(s, x):
        a3 = s.attention_maps(x)[-1]
        return F.avg_pool2d(s.relu(s.bn1(a3)), 8).flatten(1)

    def forward(s, x):
        return s.fc(s.features(x))


def load_nad(path):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    sd = ck['state_dict'] if isinstance(ck, dict) and 'state_dict' in ck else ck
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    m = WRN(16, 10, 1)
    missing, unexpected = m.load_state_dict(sd, strict=True), None
    m.eval()
    meta = {k: (v if not torch.is_tensor(v) else None) for k, v in ck.items() if k != 'state_dict'} if isinstance(ck, dict) else {}
    return m, meta


class NADGridTrigger:
    """NAD's gridTrigger (data_loader.py::_gridTriger) on HWC images in [0,1]:
    rows/cols 29-31 (bottom-right 3x3), all channels, pattern
        1 0 1 / 0 1 0 / 1 0 0   (row-major from the bottom-right corner).
    Target class 5, all-to-one."""
    name = 'nad_grid'; kind = 'conventional'; target = 5

    def trigger(self, x):
        out = x.copy(); W = H = 32
        on = [(W - 1, H - 1), (W - 1, H - 3), (W - 2, H - 2), (W - 3, H - 1)]
        off = [(W - 1, H - 2), (W - 2, H - 1), (W - 2, H - 3), (W - 3, H - 2), (W - 3, H - 3)]
        for r, c in on: out[:, r, c, :] = 1.0
        for r, c in off: out[:, r, c, :] = 0.0
        return out

    def natural(self, x, y):
        """Exact-match rule satisfaction (trigger pixels already present): used only to
        check that the trigger is absent from clean data (rho = 0)."""
        t = self.trigger(x[:1])[0, 29:32, 29:32, :]
        return np.all(np.abs(x[:, 29:32, 29:32, :] - t[None]) < 0.08, axis=(1, 2, 3))

    def describe(self):
        return dict(name=self.name, kind=self.kind, target=self.target)
