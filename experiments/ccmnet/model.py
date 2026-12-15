"""CCM-Net, reconstructed from Hong et al., figures 2–5 and equations 1–8."""
import math

import torch
from torch import nn
import torch.nn.functional as F


class ColorCompensation(nn.Module):
    def __init__(self):
        super().__init__()
        self.rb = nn.Conv2d(2, 2, 3, padding=1, groups=2)

    def forward(self, x):
        g = x[:, 1:2]
        rb = torch.cat((x[:, :1], x[:, 2:]), 1)
        delta = g.mean((2, 3), True) - rb.mean((2, 3), True)
        red, blue = (rb + self.rb(delta * (1 - rb) * g)).chunk(2, 1)
        return torch.cat((red, g, blue), 1)


class Basic(nn.Sequential):
    def __init__(self, ci, co, stride=1):
        super().__init__(
            nn.Conv2d(ci, co, 1, bias=False),
            nn.Conv2d(co, co, 3, stride=stride, padding=1, groups=co, bias=False),
            nn.BatchNorm2d(co), nn.GELU())


class GLCA(nn.Module):
    def __init__(self, c, reduction=32):
        super().__init__()
        mid = max(1, c // reduction)
        self.mix = nn.Sequential(nn.Conv2d(c, mid, 1), nn.BatchNorm2d(mid), nn.GELU())
        self.h = nn.Conv2d(mid, c, 1)
        self.w = nn.Conv2d(mid, c, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        fh = x.mean(3, True) * x.amax(3, True)
        fw = x.mean(2, True) * x.amax(2, True)
        z = self.mix(torch.cat((fh, fw.transpose(2, 3)), 2))
        a, b = z.split([h, w], 2)
        return x * self.h(a).sigmoid() * self.w(b.transpose(2, 3)).sigmoid()


def encoder(ci, co, stride):
    blocks = []
    for i in range(3):
        blocks.extend([Basic(ci if i == 0 else co, co, stride if i == 0 else 1), GLCA(co)])
    return nn.Sequential(*blocks)


def resize(x, shape):
    return F.interpolate(x, size=shape, mode="bilinear", align_corners=False)


class MFA(nn.Module):
    def __init__(self):
        super().__init__()
        channels = (48, 96, 256)
        self.norms = nn.ModuleList(nn.LayerNorm(c) for c in channels)
        self.proj = nn.ModuleList(nn.Sequential(
            nn.Conv2d(c, 32, 1), nn.Conv2d(32, 32, 3, padding=1, groups=32)
        ) for c in channels)
        self.refine = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1, groups=32),
                                    nn.GELU(), nn.Conv2d(32, 32, 1), nn.GELU())

    def forward(self, f1, f2, f3):
        shape = f2.shape[-2:]  # HW/4 positions in Eq. 5
        maps = []
        for x, norm, proj in zip((f1, f2, f3), self.norms, self.proj):
            z = proj(norm(x.movedim(1, -1)).movedim(-1, 1))
            if z.shape[-2:] != shape:
                z = resize(z, shape)
            maps.append(z.flatten(2))
        q, k, v = maps
        m = (q @ k.transpose(1, 2) / math.sqrt(q.size(-1))).softmax(-1)
        u = (m @ v).reshape(q.size(0), 32, *shape)
        return resize(self.refine(u), f3.shape[-2:])


class CCMNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.cc = nn.Sequential(*(ColorCompensation() for _ in range(4)))
        self.down1 = encoder(3, 48, 1)
        self.down2 = encoder(48, 96, 2)
        self.down3 = encoder(96, 256, 2)
        self.bottleneck = nn.Sequential(Basic(256, 32), GLCA(32))
        self.mfa = MFA()
        self.up1 = nn.Sequential(Basic(32, 192), Basic(192, 256))
        self.up2 = nn.Sequential(Basic(256, 128), Basic(128, 96))
        self.up3 = nn.Sequential(Basic(96, 64), Basic(64, 48))
        self.out = nn.Conv2d(48, 3, 3, padding=1)

    def forward(self, x):
        f1 = self.down1(self.cc(x))
        f2 = self.down2(f1)
        f3 = self.down3(f2)
        z = self.bottleneck(f3) + self.mfa(f1, f2, f3)
        z = self.up1(z) + f3
        z = resize(self.up2(z), f2.shape[-2:]) + f2
        z = resize(self.up3(z), f1.shape[-2:]) + f1
        return self.out(z)
