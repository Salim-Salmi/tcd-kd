"""Two architecture families sized for CPU-scale experiments.

* ResNet-style CNN (`rn`): 4 stages of basic residual blocks, width w.
* Vision Transformer (`vit`): patch size 4 (64 tokens), pre-norm encoder.

Both normalise inputs internally so that every attack and defense works on
[0,1] images.  `features(x)` returns the penultimate representation and
`attention_maps(x)` returns the intermediate activations used by NAD.
"""
import torch, torch.nn as nn, torch.nn.functional as F
from .data import MEAN, STD

_MEAN = torch.tensor(MEAN).view(1, 3, 1, 1)
_STD = torch.tensor(STD).view(1, 3, 1, 1)


class _Norm(nn.Module):
    def forward(self, x):
        return (x - _MEAN.to(x.device)) / _STD.to(x.device)


class Block(nn.Module):
    def __init__(s, i, o, st):
        super().__init__()
        s.c1 = nn.Conv2d(i, o, 3, st, 1, bias=False); s.b1 = nn.BatchNorm2d(o)
        s.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); s.b2 = nn.BatchNorm2d(o)
        s.sh = nn.Sequential() if st == 1 and i == o else nn.Sequential(
            nn.Conv2d(i, o, 1, st, bias=False), nn.BatchNorm2d(o))

    def forward(s, x):
        return F.relu(s.b2(s.c2(F.relu(s.b1(s.c1(x))))) + s.sh(x))


class ResNetS(nn.Module):
    family = 'cnn'

    def __init__(s, width=16, num_classes=10):
        super().__init__()
        w = width
        s.norm = _Norm()
        s.stem = nn.Sequential(nn.Conv2d(3, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU())
        s.layers = nn.ModuleList([Block(w, w, 1), Block(w, 2 * w, 2), Block(2 * w, 4 * w, 2), Block(4 * w, 8 * w, 2)])
        s.fc = nn.Linear(8 * w, num_classes)

    def attention_maps(s, x):
        h = s.stem(s.norm(x)); maps = []
        for l in s.layers:
            h = l(h); maps.append(h)
        return maps

    def features(s, x):
        return F.adaptive_avg_pool2d(s.attention_maps(x)[-1], 1).flatten(1)

    def forward(s, x):
        return s.fc(s.features(x))


class ViTS(nn.Module):
    family = 'vit'

    def __init__(s, dim=96, depth=4, heads=4, patch=4, num_classes=10):
        super().__init__()
        s.norm = _Norm()
        s.pe = nn.Conv2d(3, dim, patch, patch)
        s.pos = nn.Parameter(torch.randn(1, (32 // patch) ** 2, dim) * 0.02)
        s.blocks = nn.ModuleList([nn.TransformerEncoderLayer(dim, heads, 2 * dim, 0.0, batch_first=True,
                                                             norm_first=True) for _ in range(depth)])
        s.ln = nn.LayerNorm(dim); s.fc = nn.Linear(dim, num_classes)

    def attention_maps(s, x):
        h = s.pe(s.norm(x)).flatten(2).transpose(1, 2) + s.pos; maps = []
        for b in s.blocks:
            h = b(h); maps.append(h)
        return maps

    def features(s, x):
        return s.ln(s.attention_maps(x)[-1]).mean(1)

    def forward(s, x):
        return s.fc(s.features(x))


class ResNet18(nn.Module):
    """CIFAR ResNet-18 (He et al.): 3x3 stem, 4 stages x 2 basic blocks, width 64."""
    family = 'cnn'

    def __init__(s, num_classes=10, w=64):
        super().__init__()
        s.norm = _Norm()
        s.stem = nn.Sequential(nn.Conv2d(3, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU())
        chans = [(w, w, 1), (w, 2 * w, 2), (2 * w, 4 * w, 2), (4 * w, 8 * w, 2)]
        s.layers = nn.ModuleList([nn.Sequential(Block(i, o, st), Block(o, o, 1)) for i, o, st in chans])
        s.fc = nn.Linear(8 * w, num_classes)

    attention_maps = ResNetS.attention_maps
    features = ResNetS.features
    forward = ResNetS.forward


class _IR(nn.Module):
    """MobileNetV2 inverted residual block."""
    def __init__(s, i, o, st, t):
        super().__init__()
        h = i * t; s.res = st == 1 and i == o
        s.c = nn.Sequential(nn.Conv2d(i, h, 1, bias=False), nn.BatchNorm2d(h), nn.ReLU6(),
                            nn.Conv2d(h, h, 3, st, 1, groups=h, bias=False), nn.BatchNorm2d(h), nn.ReLU6(),
                            nn.Conv2d(h, o, 1, bias=False), nn.BatchNorm2d(o))

    def forward(s, x):
        return x + s.c(x) if s.res else s.c(x)


class MobileNetV2(nn.Module):
    """MobileNetV2 for 32x32 inputs (stride-1 stem; 4 stages used as 'layers')."""
    family = 'cnn'

    def __init__(s, num_classes=10, wm=1.0):
        super().__init__()
        c = lambda v: int(v * wm)
        s.norm = _Norm()
        s.stem = nn.Sequential(nn.Conv2d(3, c(32), 3, 1, 1, bias=False), nn.BatchNorm2d(c(32)), nn.ReLU6())
        cfg = [  # (t, out, n, stride) grouped into 4 stages
            [(1, 16, 1, 1), (6, 24, 2, 1)], [(6, 32, 3, 2)], [(6, 64, 4, 2), (6, 96, 3, 1)], [(6, 160, 3, 2), (6, 320, 1, 1)]]
        stages, i = [], c(32)
        for st_cfg in cfg:
            blocks = []
            for t, o, n, st in st_cfg:
                for k in range(n):
                    blocks.append(_IR(i, c(o), st if k == 0 else 1, t)); i = c(o)
            stages.append(nn.Sequential(*blocks))
        s.layers = nn.ModuleList(stages)
        s.head = nn.Sequential(nn.Conv2d(i, 1280, 1, bias=False), nn.BatchNorm2d(1280), nn.ReLU6())
        s.fc = nn.Linear(1280, num_classes)

    def attention_maps(s, x):
        h = s.stem(s.norm(x)); maps = []
        for l in s.layers:
            h = l(h); maps.append(h)
        return maps

    def features(s, x):
        return F.adaptive_avg_pool2d(s.head(s.attention_maps(x)[-1]), 1).flatten(1)

    def forward(s, x):
        return s.fc(s.features(x))


def build(arch: str, num_classes=10):
    if arch == 'rn18': return ResNet18(num_classes)
    if arch == 'mbv2': return MobileNetV2(num_classes)
    if arch == 'rn16': return ResNetS(16, num_classes)
    if arch == 'rn8': return ResNetS(8, num_classes)
    if arch == 'vit': return ViTS(num_classes=num_classes)
    if arch == 'vit_p8': return ViTS(num_classes=num_classes, patch=8)
    raise ValueError(arch)
