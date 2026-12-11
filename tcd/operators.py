"""Defender's operator family Pi (torch, NCHW, values in [0,1]).

An operator pi = (phi_pi, phi_pi^{-1}) selects a low-dimensional subspace of
the input.  The transplant  T_pi(d -> h) = phi_pi^{-1}(phi_pi(d); h)  copies
the subspace content of a donor d into a host h and leaves the rest of h
unchanged.

Default family (85 operators):
  spatial  square windows of side 4 (stride 4, 64 windows) and side 8
           (stride 8, 16 windows)
  freq     centred low-pass boxes of side 3, 5, 7 and two annuli
           (radius 3-5, 5-8) of the shifted 2-D spectrum
The family is fixed before any experiment and is NOT tuned to the attacks;
restricted families are used to test operators the defender did not include.
"""
from __future__ import annotations
import torch


class Spatial:
    def __init__(self, r0, c0, s):
        self.r0, self.c0, self.s = r0, c0, s
        self.name = f'sp{s}@{r0},{c0}'
        self.group = f'sp{s}'

    def transplant(self, donor, host):
        out = host.clone(); r, c, s = self.r0, self.c0, self.s
        out[:, :, r:r + s, c:c + s] = donor[:, :, r:r + s, c:c + s]
        return out

    def phi(self, x):
        r, c, s = self.r0, self.c0, self.s
        return x[:, :, r:r + s, c:c + s].flatten(1)


class Freq:
    def __init__(self, kind, a, b=None, n=32):
        c = n // 2
        yy, xx = torch.meshgrid(torch.arange(n), torch.arange(n), indexing='ij')
        if kind == 'low':
            h = a // 2
            m = ((yy - c).abs() <= h) & ((xx - c).abs() <= h)
            self.name = f'fq_low{a}'
        else:
            r = ((yy - c) ** 2 + (xx - c) ** 2).float().sqrt()
            m = (r >= a) & (r < b)
            self.name = f'fq_ring{a}-{b}'
        self.m = m
        self.group = 'freq'

    @staticmethod
    def _f(x):
        return torch.fft.fftshift(torch.fft.fft2(x, norm='ortho'), dim=(-2, -1))

    @staticmethod
    def _if(X):
        return torch.fft.ifft2(torch.fft.ifftshift(X, dim=(-2, -1)), norm='ortho').real

    def transplant(self, donor, host):
        D, H = self._f(donor), self._f(host)
        m = self.m.to(host.device)
        return self._if(torch.where(m, D, H)).clamp(0, 1)

    def phi(self, x):
        X = self._f(x)[:, :, self.m]
        return torch.cat([X.real, X.imag], 1).flatten(1)


def default_family(groups=('sp4', 'sp8', 'freq')):
    ops = []
    if 'sp4' in groups:
        ops += [Spatial(r, c, 4) for r in range(0, 32, 4) for c in range(0, 32, 4)]
    if 'sp8' in groups:
        ops += [Spatial(r, c, 8) for r in range(0, 32, 8) for c in range(0, 32, 8)]
    if 'freq' in groups:
        ops += [Freq('low', 3), Freq('low', 5), Freq('low', 7), Freq('ring', 3, 5), Freq('ring', 5, 8)]
    return ops
