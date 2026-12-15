"""FP32 separable DFT for the SFW network. Restrict substitution to the SFW module."""
import math
from functools import lru_cache
from types import SimpleNamespace
import torch
import sfw


@lru_cache(None)
def basis(n, half, device):
    j = torch.arange(n, dtype=torch.float64)
    k = j[:n//2+1] if half else j
    # Exact zero for sine/cosine at axis crossings matters to torch.angle.
    t = (j[:, None] * k[None, :]) % n
    c = torch.cos(t * (-2*math.pi/n))
    s = torch.sin(t * (-2*math.pi/n))
    c[(t % (n//2)) == n//4] = 0.
    s[(t % (n//2)) == 0] = 0.
    return c.float().to(device), s.float().to(device)


@torch.autocast('cuda', enabled=False)
def forward(x, half, norm):
    x = x.float()
    h, w = x.shape[-2:]
    assert x.dtype == torch.float32 and h % 4 == w % 4 == 0
    c, s = basis(w, half, x.device)
    r, i = x @ c, x @ s
    a, b = basis(h, False, x.device)
    z = torch.complex(a @ r - b @ i, b @ r + a @ i)
    if norm == 'ortho':
        return z / math.sqrt(h*w)
    assert norm == 'backward'
    return z


def inverse(z, s, norm):
    h, w = s
    assert norm == 'backward' and w % 4 == h % 4 == 0
    # The original 1x1 conv has padding=1. irfft2(s=...) trims the excess.
    z = z[..., :h, :w//2+1]
    a, b = basis(h, False, z.device)
    c, d = basis(w, True, z.device)
    r, i = z.real.contiguous(), z.imag.contiguous()
    u, v = a @ r + b @ i, a @ i - b @ r
    scale = torch.ones_like(c)
    scale[:, 1:-1] = 2
    return (u @ (scale*c).T + v @ (scale*d).T) / (h*w)


class LocalTorch:
    fft = SimpleNamespace(fft2=lambda x, norm: forward(x, False, norm),
                          rfft2=lambda x, norm: forward(x, True, norm),
                          irfft2=inverse)

    def __getattr__(self, name):
        return getattr(torch, name)


def install():
    torch.backends.cuda.matmul.allow_tf32 = False
    sfw.torch = LocalTorch()
