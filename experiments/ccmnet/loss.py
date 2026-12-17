"""Equations 9–13. All image inputs use RGB in [0,1] before prediction."""
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models.vgg import make_layers, cfgs


def gray_ssim(x, y, weights=None):
    if weights is None:
        weights = x.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]
    x, y = ((im * weights).sum(1, keepdim=True) for im in (x, y))
    z = torch.arange(-5, 6, device=x.device, dtype=x.dtype)
    g = (-z.square() / 4.5).softmax(0)
    window = (g[:, None] * g[None, :])[None, None]
    a, b, aa, bb, ab = F.conv2d(torch.cat([x, y, x*x, y*y, x*y]), window).chunk(5)
    lum = (2*a*b + .02) / (a*a + b*b + .02)
    contrast = (2*(ab - a*b) + .03) / (aa - a*a + bb - b*b + .03)
    return (lum * contrast).mean((1, 2, 3))


class Objective(nn.Module):
    taps = {1: 1/32, 6: 1/16, 11: 1/8, 20: 1/4, 29: 1.}

    def __init__(self, path):
        super().__init__()
        self.features = make_layers(cfgs["E"])[:30]
        weights = torch.load(path, map_location="cpu", weights_only=True)
        self.features.load_state_dict({k: weights["features."+k] for k in self.features.state_dict()})
        self.features.eval().requires_grad_(False)
        # Allocate before graph capture so the training step needs no host copy.
        self.register_buffer("gray_weights", torch.tensor([.299, .587, .114])[None, :, None, None],
                             persistent=False)
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])

    def forward(self, pred, ref, raw):
        l1 = F.l1_loss(pred, ref)
        structural = 1 - gray_ssim(pred, ref, self.gray_weights).mean()
        a = (pred - self.mean) / self.std
        pair = (torch.cat((ref, raw)) - self.mean) / self.std
        cr = 0.
        for i, layer in enumerate(self.features):
            a = layer(a)
            with torch.no_grad():
                pair = layer(pair)
            if i in self.taps:
                p, n = pair.chunk(2)
                cr = cr + self.taps[i] * F.l1_loss(a, p) / (F.l1_loss(a, n) + 1e-7)
        return torch.stack((l1, structural, cr))
