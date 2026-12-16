"""Clean, non-conflicting dual-domain & perceptual loss for WaveAxial-UIE (FP32, CUDAGraph-safe)."""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from model_v3 import rgb_to_hvi_features, rgb_to_smooth_hvi


def polar_hvi_loss(pred: Tensor, target: Tensor) -> Tensor:
    """Scheme C.2: Singularity-free intensity + polar chrominance + amplitude-weighted hue angle loss."""
    p_hvi = rgb_to_hvi_features(pred.float().clamp(0.0, 1.0))[:, 3:6]
    y_hvi = rgb_to_hvi_features(target.float().clamp(0.0, 1.0))[:, 3:6]
    ip, hvp = p_hvi[:, 0:1], p_hvi[:, 1:3]
    iy, hvy = y_hvi[:, 0:1], y_hvi[:, 1:3]
    i_l1 = (ip - iy).abs().mean()
    hv_l1 = (hvp - hvy).abs().mean()
    norm_p = torch.sqrt((hvp * hvp).sum(dim=1) + 1e-6)
    norm_y = torch.sqrt((hvy * hvy).sum(dim=1) + 1e-6)
    rho_y = torch.sqrt((hvy * hvy).sum(dim=1) + 1e-8)
    cos_sim = ((hvp * hvy).sum(dim=1) / (norm_p * norm_y)).clamp(-1.0, 1.0)
    ang_l = (rho_y * (1.0 - cos_sim)).mean()
    return i_l1 + hv_l1 + 0.5 * ang_l


def smooth_polar_hvi_loss(pred: Tensor, target: Tensor) -> Tensor:
    """Scheme C.2 v2: C-infinity smooth Maxwell opponent-polar loss (zero 1/delta or % 6)."""
    p_hvi = rgb_to_smooth_hvi(pred.float().clamp(0.0, 1.0))
    y_hvi = rgb_to_smooth_hvi(target.float().clamp(0.0, 1.0))
    ip, hvp = p_hvi[:, 0:1], p_hvi[:, 1:3]
    iy, hvy = y_hvi[:, 0:1], y_hvi[:, 1:3]
    i_l1 = (ip - iy).abs().mean()
    hv_l1 = (hvp - hvy).abs().mean()
    norm_p = torch.sqrt((hvp * hvp).sum(dim=1) + 1e-6)
    norm_y = torch.sqrt((hvy * hvy).sum(dim=1) + 1e-6)
    rho_y = torch.sqrt((hvy * hvy).sum(dim=1) + 1e-8)
    cos_sim = ((hvp * hvy).sum(dim=1) / (norm_p * norm_y)).clamp(-1.0, 1.0)
    ang_l = (rho_y * (1.0 - cos_sim)).mean()
    return i_l1 + hv_l1 + 0.5 * ang_l


def make_ssim_kernel(size: int = 11, channels: int = 3, device=None, dtype=torch.float32) -> Tensor:
    t = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2
    g = torch.exp(-t.square() / (2 * 1.5 ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(channels, 1, size, size).contiguous()


def ssim_gaussian(x: Tensor, y: Tensor, kernel: Tensor | None = None) -> Tensor:
    """Exact 11x11 Gaussian sigma=1.5 RGB SSIM matching laud_v22 / luad_uie."""
    x, y = x.float(), y.float()
    if kernel is None or x.shape[-2] < 11 or x.shape[-1] < 11:
        size = min(11, x.shape[-2], x.shape[-1])
        size -= 1 - size % 2
        k = make_ssim_kernel(size, x.shape[1], device=x.device, dtype=x.dtype)
    else:
        k = kernel
    conv = lambda q: F.conv2d(q, k, groups=x.shape[1])
    mx, my = conv(x), conv(y)
    vx = (conv(x * x) - mx * mx).clamp_min(0)
    vy = (conv(y * y) - my * my).clamp_min(0)
    cov = conv(x * y) - mx * my
    num = (2 * mx * my + 0.01 ** 2) * (2 * cov + 0.03 ** 2)
    den = (mx * mx + my * my + 0.01 ** 2) * (vx + vy + 0.03 ** 2)
    return (num / den).mean((1, 2, 3))


def fft_loss(pred: Tensor, target: Tensor) -> Tensor:
    pf = torch.fft.rfft2(pred.float(), norm='ortho')
    tf = torch.fft.rfft2(target.float(), norm='ortho')
    mag_l1 = (pf.abs() - tf.abs()).abs().mean()
    comp_l1 = 0.5 * ((pf.real - tf.real).abs().mean() + (pf.imag - tf.imag).abs().mean())
    return mag_l1 + 0.5 * comp_l1


@dataclass
class LossV3Config:
    charb_weight: float = 1.0
    mse_weight: float = 0.25
    ssim_weight: float = 0.25
    fft_weight: float = 0.05
    lab_weight: float = 0.03
    lpips_weight: float = 0.03
    lpips_start_epoch: int = 15
    lpips_ramp_epochs: int = 20
    photo_weight: float = 0.20
    ll_color_weight: float = 0.10
    r_lf_weight: float = 0.05
    tv_weight: float = 5e-4
    range_weight: float = 0.01
    charb_on_raw: bool = False
    phvi_weight: float = 0.0
    sphvi_weight: float = 0.0


class DualDomainLoss(nn.Module):
    def __init__(self, cfg: LossV3Config, adaptive: bool = False):
        super().__init__()
        self.cfg = cfg
        self.adaptive = adaptive
        if adaptive:
            from adaptive_v3 import TERMS
            self.term_names = [k for k,attr in TERMS.items() if getattr(cfg,attr)>0]
            self.register_buffer('coefficients', torch.zeros(len(self.term_names)), persistent=False)

        self.perceptual = None
        if cfg.lpips_weight > 0:
            import lpips
            self.perceptual = lpips.LPIPS(net='vgg', version='0.1').eval().requires_grad_(False)

        self.register_buffer('ssim_kernel', make_ssim_kernel(11, 3, dtype=torch.float32))
        rgb2xyz = torch.tensor([
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ], dtype=torch.float32)
        self.register_buffer('rgb2xyz', rgb2xyz)
        self.register_buffer('d65_white', torch.tensor([0.95047, 1.0, 1.08883], dtype=torch.float32).view(1, 3, 1, 1))

    def set_weights(self, weights):
        # CUDA graph replays must read from the same storage every epoch.
        if set(weights) != set(self.term_names):
            raise ValueError('Mismatch in adaptive loss terms')
        self.coefficients.copy_(self.coefficients.new_tensor([weights[k] for k in self.term_names]))

    def _normalized_lab(self, x: Tensor) -> Tensor:
        x = x.float().clamp(0.0, 1.0)
        linear = torch.where(x > 0.04045, ((x + 0.055) / 1.055).pow(2.4), x / 12.92)
        xyz = torch.einsum('ij,bjhw->bihw', self.rgb2xyz, linear) / self.d65_white
        delta = 6.0 / 29.0
        f = torch.where(xyz > delta ** 3, xyz.clamp_min(delta ** 3).pow(1.0 / 3.0), xyz / (3.0 * delta ** 2) + 4.0 / 29.0)
        return torch.stack(((116.0 * f[:, 1] - 16.0) / 100.0, 500.0 * (f[:, 0] - f[:, 1]) / 128.0, 200.0 * (f[:, 1] - f[:, 2]) / 128.0), 1)

    def lpips_scale_for_epoch(self, epoch: int) -> float:
        if self.cfg.lpips_weight <= 0 or epoch < self.cfg.lpips_start_epoch:
            return 0.0
        return min(1.0, (epoch - self.cfg.lpips_start_epoch + 1) / max(1, self.cfg.lpips_ramp_epochs))

    def forward(
        self,
        out: dict[str, Tensor],
        target: Tensor,
        lpips_scale: Tensor | float = 1.0,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        cfg = self.cfg
        with torch.autocast(device_type=target.device.type, enabled=False):
            pred = out['image'].float()
            raw = out['raw'].float()
            y = target.float()

            # Before clipping, saturated pixels still receive a corrective gradient.
            pixels = raw if cfg.charb_on_raw else pred
            charb = torch.sqrt((pixels - y).square() + 1e-6).mean()
            if self.adaptive:
                coeff = dict(zip(self.term_names, self.coefficients.unbind()))
            else:
                coeff = {}
            loss = coeff.get('charb', cfg.charb_weight) * charb
            stats = {'charb': charb.detach()}
            if cfg.ssim_weight > 0:
                ssim_l = (1.0 - ssim_gaussian(pred, y, self.ssim_kernel)).mean()
                loss = loss + coeff.get('ssim_l', cfg.ssim_weight) * ssim_l
                stats['ssim_l'] = ssim_l.detach()

            if cfg.mse_weight > 0:
                mse = (pred - y).square().mean()
                loss = loss + coeff.get('mse', cfg.mse_weight) * mse
                stats['mse'] = mse.detach()

            if cfg.fft_weight > 0:
                fl = fft_loss(pred, y)
                loss = loss + coeff.get('fft', cfg.fft_weight) * fl
                stats['fft'] = fl.detach()

            if cfg.lab_weight > 0:
                ll = (self._normalized_lab(pred) - self._normalized_lab(y)).abs().mean()
                loss = loss + coeff.get('lab', cfg.lab_weight) * ll
                stats['lab'] = ll.detach()

            if cfg.phvi_weight > 0:
                pl = polar_hvi_loss(pred, y)
                loss = loss + coeff.get('phvi', cfg.phvi_weight) * pl
                stats['phvi'] = pl.detach()

            if cfg.sphvi_weight > 0:
                spl = smooth_polar_hvi_loss(pred, y)
                loss = loss + coeff.get('sphvi', cfg.sphvi_weight) * spl
                stats['sphvi'] = spl.detach()

            if self.perceptual is not None and cfg.lpips_weight > 0:
                self.perceptual.eval()
                lp = self.perceptual(pred, y, normalize=True).mean()
                lp_weight = coeff['lpips_l'] if self.adaptive else cfg.lpips_weight * lpips_scale
                loss = loss + lp_weight * lp
                stats['lpips_l'] = lp.detach()
                stats['lpips_weighted'] = (lp_weight * lp).detach()

            if cfg.range_weight > 0:
                rang = (F.relu(-raw) + F.relu(raw - 1.0)).mean()
                loss = loss + coeff.get('range_l', cfg.range_weight) * rang
                stats['range_l'] = rang.detach()

            if cfg.photo_weight > 0 and 'photo' in out:
                ph = out['photo'].float().clamp(0.0, 1.0)
                photo_l = torch.sqrt((ph - y).square() + 1e-6).mean()
                loss = loss + cfg.photo_weight * photo_l
                stats['photo_l'] = photo_l.detach()

            if cfg.ll_color_weight > 0:
                g_l1 = (pred.mean(dim=(-2, -1)) - y.mean(dim=(-2, -1))).abs().mean()
                c_l1 = (F.avg_pool2d(pred, 32, 32) - F.avg_pool2d(y, 32, 32)).abs().mean()
                ll_l = 0.5 * (g_l1 + c_l1)
                loss = loss + cfg.ll_color_weight * ll_l
                stats['ll_color'] = ll_l.detach()

            if cfg.r_lf_weight > 0 and 'r' in out:
                r_lf = F.avg_pool2d(out['r'].float(), 16, 16).abs().mean()
                loss = loss + cfg.r_lf_weight * r_lf
                stats['r_lf'] = r_lf.detach()

            if cfg.tv_weight > 0 and 'field_tv' in out:
                loss = loss + cfg.tv_weight * out['field_tv'].float()
                stats['tv_l'] = out['field_tv'].detach()

            stats['loss'] = loss.detach()
            return loss, stats
