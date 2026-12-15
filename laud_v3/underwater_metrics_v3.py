"""Project-specific UIQM and UCIQE on unquantized HWC RGB in [0, 1].

Matches the archived eval_nr_v3.cpython-312.pyc implementation. In particular
UIQM here uses 8x8 blocks, a 20 * natural-log EME term and Sobel reflect padding.
Absolute scores are not interchangeable with other implementations.
"""
import math

import numpy as np
from scipy import ndimage
from skimage.color import rgb2lab


def _trimmed_stats(values):
    sorted_values = np.sort(values.ravel())
    n = sorted_values.size
    k = int(math.floor(n * .1))
    center = sorted_values[k:n - k]
    mu = float(center.mean())
    return mu, float(np.mean((center - mu) ** 2))


def _extrema(channel):
    h, w = (length // 8 for length in channel.shape)
    blocks = channel[:h * 8, :w * 8].reshape(h, 8, w, 8).transpose(0, 2, 1, 3)
    return blocks.max(axis=(-2, -1)), blocks.min(axis=(-2, -1))


def compute_uiqm(rgb01):
    rgb = np.clip(rgb01, 0., 1.).astype(np.float64) * 255.
    r, g, b = (rgb[..., i] for i in range(3))
    rg, v_rg = _trimmed_stats(r - g)
    yb, v_yb = _trimmed_stats(.5 * (r + g) - b)
    color = -.0268 * math.sqrt(rg ** 2 + yb ** 2) + .1586 * math.sqrt(v_rg + v_yb)
    sharp = contrast = 0.
    if min(rgb.shape[:2]) >= 8:
        for ch, weight in zip((r, g, b), (.299, .587, .114)):
            edges = np.hypot(ndimage.sobel(ch, axis=1, mode='reflect'),
                             ndimage.sobel(ch, axis=0, mode='reflect'))
            hi, lo = _extrema(edges * ch)
            mask = (hi > lo) & (lo > 0.)
            eme = np.zeros_like(hi)
            eme[mask] = 20. * np.log(hi[mask] / (lo[mask] + 1.e-8))
            sharp += weight * ((2. / hi.size) * float(eme.sum()))
        hi, lo = _extrema(.299 * r + .587 * g + .114 * b)
        ratio = np.zeros_like(hi)
        np.divide(hi - lo, hi + lo, out=ratio, where=((hi + lo) > 1.e-8) & (hi > lo))
        mask = ratio > 1.e-12
        term = np.zeros_like(hi)
        term[mask] = np.power(ratio[mask], 1.026) * np.log(ratio[mask])
        contrast = -(1. / hi.size) * float(term.sum())
    return float(.0282 * color + .2953 * sharp + 3.5753 * contrast)


def compute_uciqe(rgb01):
    lab = rgb2lab(np.clip(rgb01, 0., 1.).astype(np.float64))
    light = np.clip(lab[..., 0] / 100., 0., 1.)
    chroma = np.hypot(lab[..., 1], lab[..., 2]) / 100.
    ordered = np.sort(light.ravel())
    k = max(1, round(.01 * ordered.size))
    contrast = float(ordered[-k:].mean() - ordered[:k].mean())
    saturation = np.clip(chroma / (light + 1.e-6), 0., 1.)
    return float(.468 * chroma.std() + .2745 * contrast + .2576 * saturation.mean())


def score_underwater(rgb01):
    if rgb01.ndim != 3 or rgb01.shape[2] != 3 or not np.isfinite(rgb01).all():
        raise ValueError('Expected a finite HWC RGB array')
    return {'UIQM': compute_uiqm(rgb01), 'UCIQE': compute_uciqe(rgb01)}
