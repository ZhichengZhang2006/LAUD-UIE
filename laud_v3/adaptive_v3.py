"""Compute per-epoch loss coefficients from completed training epochs only."""
from math import exp, log


TERMS = {'charb': 'charb_weight', 'ssim_l': 'ssim_weight', 'mse': 'mse_weight',
         'fft': 'fft_weight', 'lab': 'lab_weight', 'lpips_l': 'lpips_weight',
         'range_l': 'range_weight'}


def relative_weights(config, history, perceptual_scale):
    """Keep existing priors, upweight slower terms, bound the change to 0.5–2x."""
    prior = {k: config[c] for k,c in TERMS.items() if config[c] > 0}
    if 'lpips_l' in prior:
        prior['lpips_l'] *= perceptual_scale
    if len(history) < 5:
        return prior

    def mean(rows, key):
        return sum(row[key] for row in rows) / len(rows) + 1e-8

    rates = {k:log(mean(history[-5:],k)/mean(history[:5],k)) for k in prior if prior[k]}
    if not rates:
        return prior
    center = sum(rates.values()) / len(rates)
    for k,rate in rates.items():
        prior[k] *= max(.5, min(2., exp(.5*(rate-center))))
    return prior
