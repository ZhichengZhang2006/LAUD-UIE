"""LAUD-UIE 3.0 (WaveAxial-UIE):
1. Lossless Polar HVI Input Encoding (RGB + Intensity + Polar Hue-Saturation)
2. 5-Stage Wavelet-Axial Hybrid U-Net:
   - High-res stages (256, 128): Dense 3x3 Conv-GN-SiLU + SE + StripDWConv
   - Mid-res stages (64, 32): Bi-Axial Multi-Head FlashAttention (Row + Col SDPA) + Gated-Dconv FFN
   - Bottleneck (16x16): Full 2D Global Self-Attention + Gated-Dconv FFN
   - Lossless Haar DWT downsampling & PixelShuffle upsampling
   - Lightweight Wavelet-Gated Skip Fusion (LL color-cast FiLM + HF preservation)
3. Physics-Guided Optical + High-Frequency Detail Restoration Head (PhyRefHead, FP32)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
import torch
from torch import Tensor, nn
from torch.nn import functional as F


_HAAR_KERNEL_CACHE: dict[tuple[int, str, torch.dtype], Tensor] = {}


def _get_haar_weight(channels: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    key = (channels, str(device), dtype)
    w = _HAAR_KERNEL_CACHE.get(key)
    if w is None or w.device != device:
        with torch.inference_mode(False):
            base = torch.tensor(
                [
                    [[[0.5, 0.5], [0.5, 0.5]]],
                    [[[0.5, -0.5], [0.5, -0.5]]],
                    [[[0.5, 0.5], [-0.5, -0.5]]],
                    [[[0.5, -0.5], [-0.5, 0.5]]],
                ],
                device=device,
                dtype=dtype,
            )
            w = base.repeat(channels, 1, 1, 1).contiguous()
        _HAAR_KERNEL_CACHE[key] = w
    return w


def haar_dwt(x: Tensor) -> tuple[Tensor, Tensor]:
    """Exact orthonormal 2x2 Haar DWT via single grouped conv2d."""
    b, c, h, w = x.shape
    if h % 2 != 0 or w % 2 != 0:
        raise ValueError(f'HaarDWT requires even spatial dims, got {(h, w)}')
    weight = _get_haar_weight(c, x.device, x.dtype)
    y = F.conv2d(x, weight, stride=2, groups=c)
    y = y.view(b, c, 4, h // 2, w // 2).permute(0, 2, 1, 3, 4)
    return y[:, 0], y[:, 1:].reshape(b, 3 * c, h // 2, w // 2)


def haar_idwt(ll: Tensor, hf: Tensor) -> Tensor:
    """Exact inverse 2x2 Haar IDWT via single grouped conv_transpose2d."""
    b, c, h2, w2 = ll.shape
    weight = _get_haar_weight(c, ll.device, ll.dtype)
    y = torch.cat((ll, hf), dim=1).view(b, 4, c, h2, w2).permute(0, 2, 1, 3, 4).reshape(b, 4 * c, h2, w2)
    return F.conv_transpose2d(y, weight, stride=2, groups=c)


def _polar_from_rgb_like(
    q: Tensor,
    intensity: Tensor,
    alpha: Tensor | float = 1.0,
    beta: Tensor | float = 1.0,
    delta_eps: float = 1e-6,
    sin_eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    """Compute singularity-free polar chrominance (H, V) from positive RGB-like tensor q."""
    r, g, b = q[:, 0:1], q[:, 1:2], q[:, 2:3]
    q_max = q.amax(dim=1, keepdim=True)
    q_min = q.amin(dim=1, keepdim=True)
    delta = (q_max - q_min).clamp_min(0.0)
    sat = delta / (q_max + 1e-6)
    denom = delta.clamp_min(delta_eps)

    h_r = ((g - b) / denom) % 6.0
    h_g = (b - r) / denom + 2.0
    h_b = (r - g) / denom + 4.0
    is_r = q_max == r
    is_g = (~is_r) & (q_max == g)
    hue = torch.where(is_r, h_r, torch.where(is_g, h_g, h_b)) / 6.0

    sin_i = torch.sin(0.5 * math.pi * intensity.clamp(0.0, 1.0))
    if isinstance(alpha, (int, float)) and alpha == 1.0:
        env = sin_i
    else:
        env = sin_i.clamp_min(sin_eps).pow(alpha)
    rho = sat * env * beta
    ang = (2.0 * math.pi) * hue
    return rho * torch.cos(ang), rho * torch.sin(ang)


def rgb_to_hvi_features(x: Tensor) -> Tensor:
    """Convert RGB in [0,1] to 6-channel [R, G, B, I, H, V] in FP32 (zero NaN/Inf)."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        xf = x.float().clamp(0.0, 1.0)
        c_max = xf.amax(dim=1, keepdim=True)
        h_pol, v_pol = _polar_from_rgb_like(xf, c_max, alpha=1.0, beta=1.0)
        return torch.cat((xf, c_max, h_pol, v_pol), dim=1).to(x.dtype)


def rgb_to_smooth_hvi(x: Tensor, b_hat: Tensor | None = None) -> Tensor:
    """C-infinity smooth backscatter-anchored Maxwell opponent-polar [I, H_sba, V_sba].

    Strictly bounded inside the unit polar disk (H^2 + V^2 <= 1), with exact zero-chroma
    fixed point at x = kappa * b_hat and globally bounded Jacobian (no 1/delta or % 6).
    """
    with torch.autocast(device_type=x.device.type, enabled=False):
        xf = x.float().clamp(0.0, 1.0)
        if b_hat is not None:
            q = xf / b_hat.float().clamp(0.15, 0.65)
        else:
            q = xf * 3.0
        r, g, b = q[:, 0:1], q[:, 1:2], q[:, 2:3]
        q_mean = (r + g + b) * (1.0 / 3.0)
        u1 = (r - g) * (1.0 / math.sqrt(12.0))
        u2 = (r + g - 2.0 * b) * (1.0 / 6.0)
        c_max = xf.amax(dim=1, keepdim=True)
        env = torch.sin(0.5 * math.pi * c_max)
        denom = q_mean + 0.05
        h_sba = env * (u1 / denom)
        v_sba = env * (u2 / denom)
        return torch.cat((c_max, h_sba, v_sba), dim=1).to(x.dtype)


def local_backscatter_prior(x: Tensor, veil_stride: int = 16) -> Tensor:
    """Parameter-free smooth local water-veil prior normalized onto the RGB simplex."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        xf = x.float().clamp(0.0, 1.0)
        _, _, h, w = xf.shape
        size = (max(1, math.ceil(h / veil_stride)), max(1, math.ceil(w / veil_stride)))
        b_pool = F.interpolate(F.adaptive_avg_pool2d(xf, size), size=(h, w), mode='bilinear', align_corners=False)
        b_prior = (b_pool + 0.05) / (b_pool.sum(dim=1, keepdim=True) + 0.15)
        return b_prior.to(x.dtype)


class LearnableHVI(nn.Module):
    """CVPR 2025 HVI baseline with a global learnable compression exponent alpha."""

    def __init__(self, alpha_init: float = 0.2):
        super().__init__()
        init_val = max(0.01, float(alpha_init) - 0.05)
        raw = math.log(math.expm1(init_val))
        self.raw_alpha = nn.Parameter(torch.tensor(raw, dtype=torch.float32))

    @property
    def alpha(self) -> Tensor:
        return F.softplus(self.raw_alpha) + 0.05

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor | None]:
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float().clamp(0.0, 1.0)
            c_max = xf.amax(dim=1, keepdim=True)
            h_pol, v_pol = _polar_from_rgb_like(xf, c_max, alpha=self.alpha, beta=1.0)
            hvi3 = torch.cat((c_max, h_pol, v_pol), dim=1).to(x.dtype)
            return hvi3, None


class BackscatterAnchoredHVI(nn.Module):
    """Scheme A (BA-HVI): Backscatter-Anchored & Attenuation-Aware Polar HVI.

    Properties (strictly FP32):
    - Zero-initialized veil logits -> b_hat = (1/3, 1/3, 1/3) at init (reduces to standard HVI).
    - Exact zero-chroma veiling fixed point: x = kappa * b_hat => (H_ba, V_ba) = (0, 0).
    - Pixel-wise dual-factor envelope: alpha(p) (dark noise) and beta(p) (attenuation/veil).
    """

    def __init__(
        self,
        veil_stride: int = 16,
        delta_eps: float = 1e-6,
        sin_eps: float = 1e-6,
        use_color_anchor: bool = True,
        use_dual_envelope: bool = True,
    ):
        super().__init__()
        self.veil_stride = veil_stride
        self.delta_eps = float(delta_eps)
        self.sin_eps = float(sin_eps)
        self.use_color_anchor = bool(use_color_anchor)
        self.use_dual_envelope = bool(use_dual_envelope)
        self.veil_spatial = nn.Sequential(
            nn.Conv2d(3, 16, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 3, 1, bias=True),
        )
        nn.init.zeros_(self.veil_spatial[-1].weight)
        nn.init.zeros_(self.veil_spatial[-1].bias)

        self.veil_global = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(3, 16, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 3, 1, bias=True),
        )
        nn.init.zeros_(self.veil_global[-1].weight)
        nn.init.zeros_(self.veil_global[-1].bias)

        self.env_net: nn.Module | None = None
        if self.use_dual_envelope:
            self.env_net = nn.Sequential(
                nn.Conv2d(7, 12, 1, bias=True),
                nn.SiLU(inplace=True),
                nn.Conv2d(12, 12, 3, padding=1, groups=12, bias=True),
                nn.SiLU(inplace=True),
                nn.Conv2d(12, 2, 1, bias=True),
            )
            nn.init.zeros_(self.env_net[-1].weight)
            nn.init.zeros_(self.env_net[-1].bias)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float().clamp(0.0, 1.0)
            _, _, h, w = xf.shape
            size = (max(1, math.ceil(h / self.veil_stride)), max(1, math.ceil(w / self.veil_stride)))
            v_low = self.veil_spatial(F.adaptive_avg_pool2d(xf, size))
            v_up = F.interpolate(v_low, size=(h, w), mode='bilinear', align_corners=False)
            b_logits = v_up + self.veil_global(xf)
            b_hat = F.softmax(b_logits, dim=1).clamp(0.05, 0.90)

            # Scale-invariant backscatter-normalized ratios (zero clipping!)
            if self.use_color_anchor:
                q = (xf + 1e-4) / (b_hat + 1e-4)
            else:
                q = (xf + 1e-4) / ((1.0 / 3.0) + 1e-4)
            c_max = xf.amax(dim=1, keepdim=True)
            if self.env_net is not None:
                c_min = xf.amin(dim=1, keepdim=True)
                min_ratio = c_min / (c_max + 1e-4)
                env = self.env_net(torch.cat((xf, b_hat, min_ratio), dim=1))
                # softplus(0.4328) + 0.1 ~= 1.0 at initialization
                alpha: Tensor | float = F.softplus(env[:, 0:1] + 0.4328) + 0.1
                beta: Tensor | float = torch.sigmoid(env[:, 1:2] + 3.0)
            else:
                alpha = 1.0
                beta = 1.0

            h_ba, v_ba = _polar_from_rgb_like(
                q, c_max, alpha=alpha, beta=beta,
                delta_eps=self.delta_eps, sin_eps=self.sin_eps,
            )
            hvi3 = torch.cat((c_max, h_ba, v_ba), dim=1).to(x.dtype)
            return hvi3, b_hat.to(x.dtype)


class SmoothBackscatterAnchoredHVI(nn.Module):
    """Scheme A v2 (SBA-HVI): C-infinity Smooth Backscatter-Anchored Opponent-Polar HVI.

    Eliminates the 1/delta gradient singularity of piecewise HSV/HVI by projecting
    backscatter-anchored ratios onto the orthonormal Maxwell chromaticity plane
    and embedding them strictly inside the unit polar disk:
      - Exact veiling fixed point: x = kappa * b_hat => (H_sba, V_sba) = (0, 0).
      - Strict unit-disk bound: H_sba^2 + V_sba^2 <= 1 for all x in [0, 1]^3.
      - Globally smooth bounded Jacobian (no torch.where, no % 6.0, no 1/delta).
      - Tightly bounded global backscatter anchor (~132 params, zero spatial overfitting).
    """

    def __init__(self, veil_stride: int = 16, max_blend: float = 0.45):
        super().__init__()
        self.veil_stride = veil_stride
        self.max_blend = float(max_blend)
        self.veil_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(3, 16, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 4, 1, bias=True),
        )
        nn.init.zeros_(self.veil_gate[-1].weight)
        nn.init.zeros_(self.veil_gate[-1].bias)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float().clamp(0.0, 1.0)
            b_prior = local_backscatter_prior(xf, self.veil_stride).float()
            ctrl = self.veil_gate(xf)
            lam = self.max_blend * torch.sigmoid(ctrl[:, 0:1] - 3.0)
            b_base = (1.0 - lam) * (1.0 / 3.0) + lam * b_prior
            b_delta = 0.08 * torch.tanh(ctrl[:, 1:4])
            b_delta = b_delta - b_delta.mean(dim=1, keepdim=True)
            b_hat = (b_base + b_delta).clamp(0.15, 0.65)
            b_hat = b_hat / b_hat.sum(dim=1, keepdim=True)
            hvi3 = rgb_to_smooth_hvi(xf, b_hat=b_hat).to(x.dtype)
            return hvi3, b_hat.to(x.dtype)


class GatedRGBHVIStem(nn.Module):
    """Scheme B.1: Dual-branch spatial gated fusion of RGB and Polar HVI features."""

    def __init__(self, c_out: int):
        super().__init__()
        self.rgb_proj = nn.Conv2d(3, c_out, 3, padding=1, bias=True)
        self.hvi_proj = nn.Conv2d(3, c_out, 3, padding=1, bias=True)
        self.gate = nn.Conv2d(c_out * 2, c_out, 1, bias=True)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, x: Tensor, hvi3: Tensor) -> Tensor:
        f_rgb = self.rgb_proj(x)
        f_hvi = self.hvi_proj(hvi3)
        g = torch.sigmoid(self.gate(torch.cat((f_rgb, f_hvi), dim=1)))
        return f_rgb + g * f_hvi


class HVILightenCrossAttn(nn.Module):
    """Bidirectional HVI Intensity-Chrominance Cross-Attention (HVI-LCA).

    Inspired by CVPR 2025 HVI-CIDNet LCA, adapted for underwater BA-HVI:
      - Splits feature channels into Luminance (I) & Chrominance (HV) pathways,
        conditioned by pooled BA-HVI intensity I and [H_ba, V_ba, B_hat].
      - Performs linear-complexity O(HW*C) multi-head transposed channel cross-attention
        in both directions (I -> HV edge alignment & HV -> I dehazing guidance).
      - Zero-initialized residual scale gamma preserves exact identity initialization.
    """

    def __init__(self, ch: int, heads: int = 4, drop_path: float = 0.0):
        super().__init__()
        assert ch % 2 == 0 and (ch // 2) % heads == 0
        self.half = ch // 2
        self.heads = heads
        self.norm_i = LayerNorm2d(self.half)
        self.norm_hv = LayerNorm2d(self.half)
        # Lightweight HVI FiLM conditioning (zero-init)
        self.cond_i = nn.Conv2d(1, self.half * 2, 1, bias=True)
        self.cond_hv = nn.Conv2d(5, self.half * 2, 1, bias=True)
        nn.init.zeros_(self.cond_i.weight)
        nn.init.zeros_(self.cond_i.bias)
        nn.init.zeros_(self.cond_hv.weight)
        nn.init.zeros_(self.cond_hv.bias)
        # QKV depthwise-enhanced projections for both directions
        self.q_i = nn.Sequential(nn.Conv2d(self.half, self.half, 1, bias=False), nn.Conv2d(self.half, self.half, 3, padding=1, groups=self.half, bias=False))
        self.kv_i = nn.Sequential(nn.Conv2d(self.half, self.half * 2, 1, bias=False), nn.Conv2d(self.half * 2, self.half * 2, 3, padding=1, groups=self.half * 2, bias=False))
        self.q_hv = nn.Sequential(nn.Conv2d(self.half, self.half, 1, bias=False), nn.Conv2d(self.half, self.half, 3, padding=1, groups=self.half, bias=False))
        self.kv_hv = nn.Sequential(nn.Conv2d(self.half, self.half * 2, 1, bias=False), nn.Conv2d(self.half * 2, self.half * 2, 3, padding=1, groups=self.half * 2, bias=False))
        self.tau_i = nn.Parameter(torch.ones(heads, 1, 1))
        self.tau_hv = nn.Parameter(torch.ones(heads, 1, 1))
        self.out_proj = nn.Conv2d(ch, ch, 1, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.drop_path = DropPath(drop_path)

    def _channel_xattn(self, q: Tensor, k: Tensor, v: Tensor, tau: Tensor) -> Tensor:
        b, c, h, w = q.shape
        hd = c // self.heads
        qf = F.normalize(q.view(b, self.heads, hd, h * w).float(), dim=-1)
        kf = F.normalize(k.view(b, self.heads, hd, h * w).float(), dim=-1)
        vf = v.view(b, self.heads, hd, h * w).float()
        attn = torch.matmul(qf, kf.transpose(-2, -1)) * tau.float()
        attn = attn.softmax(dim=-1)
        out = torch.matmul(attn, vf).view(b, c, h, w).to(q.dtype)
        return out

    def forward(self, x: Tensor, hvi_ctx: Tensor | None = None) -> Tensor:
        xi, xhv = x.chunk(2, dim=1)
        ni = self.norm_i(xi)
        nhv = self.norm_hv(xhv)
        if hvi_ctx is not None:
            # hvi_ctx is 6ch [I, H, V, B_r, B_g, B_b]
            ctx_s = F.adaptive_avg_pool2d(hvi_ctx, x.shape[-2:]).to(x.dtype)
            si, bi = self.cond_i(ctx_s[:, 0:1]).chunk(2, dim=1)
            shv, bhv = self.cond_hv(ctx_s[:, 1:6]).chunk(2, dim=1)
            ni = ni * (1.0 + 0.5 * torch.tanh(si)) + bi
            nhv = nhv * (1.0 + 0.5 * torch.tanh(shv)) + bhv

        qi = self.q_i(ni)
        ki, vi = self.kv_i(ni).chunk(2, dim=1)
        qhv = self.q_hv(nhv)
        khv, vhv = self.kv_hv(nhv).chunk(2, dim=1)

        # Bidirectional: HV guides I (dehazing), I guides HV (edge alignment)
        oi = self._channel_xattn(qi, khv, vhv, self.tau_i)
        ohv = self._channel_xattn(qhv, ki, vi, self.tau_hv)
        delta = self.out_proj(torch.cat((oi, ohv), dim=1))
        return x + self.drop_path(delta)


class DropPath(nn.Module):
    """CUDAGraph-safe stochastic depth per sample."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: Tensor) -> Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        mask = torch.empty((x.shape[0], 1, 1, 1), dtype=x.dtype, device=x.device).bernoulli_(keep)
        return x * (mask / keep)


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        dtype = x.dtype
        xf = x.float()
        mean = xf.mean(dim=1, keepdim=True)
        var = xf.var(dim=1, unbiased=False, keepdim=True)
        normed = (xf - mean) * torch.rsqrt(var + self.eps)
        return (normed * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)).to(dtype)


class DenseResBlock(nn.Module):
    """High-res fused Conv-GN-SiLU block with Squeeze-Excite & optional directional strip DWConv."""

    def __init__(self, dim: int, strip: bool = False):
        super().__init__()
        groups = min(8, dim)
        self.conv = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.GroupNorm(groups, dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.GroupNorm(groups, dim),
        )
        self.strip_conv = None
        if strip:
            self.strip_conv = nn.Sequential(
                nn.Conv2d(dim, dim, (1, 7), padding=(0, 3), groups=dim, bias=True),
                nn.Conv2d(dim, dim, (7, 1), padding=(3, 0), groups=dim, bias=True),
                nn.Conv2d(dim, dim, 1, bias=True),
            )
            nn.init.zeros_(self.strip_conv[-1].weight)
            nn.init.zeros_(self.strip_conv[-1].bias)
        se_mid = max(8, dim // 4)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, se_mid, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(se_mid, dim, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        y = self.conv(x)
        if self.strip_conv is not None:
            y = y + self.strip_conv(x)
        y = y * self.se(y)
        return F.silu(x + y, inplace=False)


class GatedDconvFFN(nn.Module):
    def __init__(self, dim: int, expand: float = 2.0):
        super().__init__()
        hid = int(dim * expand)
        self.proj_in = nn.Conv2d(dim, hid * 2, 1, bias=True)
        self.dw = nn.Conv2d(hid * 2, hid * 2, 3, padding=1, groups=hid * 2, bias=True)
        self.proj_out = nn.Conv2d(hid, dim, 1, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        a, b = self.dw(self.proj_in(x)).chunk(2, dim=1)
        return self.proj_out(F.silu(a) * b)


class AxialAttnBlock(nn.Module):
    """Parallel Bi-Axial Multi-Head Self-Attention (Row + Col SDPA) + Gated-Dconv FFN."""

    def __init__(self, dim: int, num_heads: int = 4, use_qkv_dw: bool = True, drop_path: float = 0.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f'dim={dim} must be divisible by num_heads={num_heads}')
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = LayerNorm2d(dim)
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=True)
        self.qkv_dw = nn.Conv2d(dim * 3, dim * 3, 3, padding=1, groups=dim * 3, bias=True) if use_qkv_dw else None
        self.proj = nn.Conv2d(dim, dim, 1, bias=True)
        self.ls1 = nn.Parameter(torch.full((1, dim, 1, 1), 0.1))

        self.norm2 = LayerNorm2d(dim)
        self.ffn = GatedDconvFFN(dim, expand=1.5)
        self.ls2 = nn.Parameter(torch.full((1, dim, 1, 1), 0.1))
        self.drop_path = DropPath(drop_path)

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm1(x))
        if self.qkv_dw is not None:
            qkv = self.qkv_dw(qkv)
        q, k, v = qkv.chunk(3, dim=1)

        # Row-wise attention: (B*H, heads, W, head_dim)
        qr = q.permute(0, 2, 1, 3).reshape(b * h, self.num_heads, self.head_dim, w).transpose(-2, -1)
        kr = k.permute(0, 2, 1, 3).reshape(b * h, self.num_heads, self.head_dim, w).transpose(-2, -1)
        vr = v.permute(0, 2, 1, 3).reshape(b * h, self.num_heads, self.head_dim, w).transpose(-2, -1)
        orow = F.scaled_dot_product_attention(qr, kr, vr)
        orow = orow.transpose(-2, -1).reshape(b, h, c, w).permute(0, 2, 1, 3)

        # Column-wise attention: (B*W, heads, H, head_dim)
        qc = q.permute(0, 3, 1, 2).reshape(b * w, self.num_heads, self.head_dim, h).transpose(-2, -1)
        kc = k.permute(0, 3, 1, 2).reshape(b * w, self.num_heads, self.head_dim, h).transpose(-2, -1)
        vc = v.permute(0, 3, 1, 2).reshape(b * w, self.num_heads, self.head_dim, h).transpose(-2, -1)
        ocol = F.scaled_dot_product_attention(qc, kc, vc)
        ocol = ocol.transpose(-2, -1).reshape(b, w, c, h).permute(0, 2, 3, 1)

        x = x + self.drop_path(self.ls1 * self.proj(0.5 * (orow + ocol)))
        return x + self.drop_path(self.ls2 * self.ffn(self.norm2(x)))


class Global2DAttnBlock(nn.Module):
    """Full 2D Spatial Self-Attention at 16x16 bottleneck (N=256 tokens) + Gated-Dconv FFN."""

    def __init__(self, dim: int, num_heads: int = 6, use_qkv_dw: bool = True, drop_path: float = 0.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f'dim={dim} must be divisible by num_heads={num_heads}')
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = LayerNorm2d(dim)
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=True)
        self.qkv_dw = nn.Conv2d(dim * 3, dim * 3, 3, padding=1, groups=dim * 3, bias=True) if use_qkv_dw else None
        self.proj = nn.Conv2d(dim, dim, 1, bias=True)
        self.ls1 = nn.Parameter(torch.full((1, dim, 1, 1), 0.1))

        self.norm2 = LayerNorm2d(dim)
        self.ffn = GatedDconvFFN(dim, expand=1.5)
        self.ls2 = nn.Parameter(torch.full((1, dim, 1, 1), 0.1))
        self.drop_path = DropPath(drop_path)

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm1(x))
        if self.qkv_dw is not None:
            qkv = self.qkv_dw(qkv)
        q, k, v = qkv.chunk(3, dim=1)
        q = q.reshape(b, self.num_heads, self.head_dim, h * w).transpose(-2, -1)
        k = k.reshape(b, self.num_heads, self.head_dim, h * w).transpose(-2, -1)
        v = v.reshape(b, self.num_heads, self.head_dim, h * w).transpose(-2, -1)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-2, -1).reshape(b, c, h, w)
        x = x + self.drop_path(self.ls1 * self.proj(out))
        return x + self.drop_path(self.ls2 * self.ffn(self.norm2(x)))


class HaarDownsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.proj = nn.Conv2d(in_ch * 4, out_ch, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        ll, hf = haar_dwt(x)
        return self.proj(torch.cat((ll, hf), dim=1))


class PixelShuffleUp(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.Sequential(
            nn.Conv2d(in_ch, out_ch * 4, 1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.up(x)


class WaveSkipFuse(nn.Module):
    """Lightweight Wavelet-Gated Skip Fusion (with optional Scheme B HVI-WaveSkip):
    Splits encoder skip via Haar DWT into LL (color cast) & HF (edges),
    applies decoder (+ optional multi-scale HVI LL) conditioned FiLM to LL,
    optionally applies sign-preserving intensity-gated calibration to HF,
    reconstructs via Haar IDWT, and fuses.
    """

    def __init__(self, ch: int, hvi_cond: bool = False, use_hf_gate: bool = False):
        super().__init__()
        self.hvi_cond = hvi_cond
        film_in = ch * 2 + (3 if hvi_cond else 0)
        self.film = nn.Sequential(
            nn.Conv2d(film_in, ch, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(ch, ch * 2, 1, bias=True),
        )
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        self.hf_gate = None
        if use_hf_gate:
            self.hf_gate = nn.Sequential(
                nn.Conv2d(3, 8, 1, bias=True),
                nn.SiLU(inplace=True),
                nn.Conv2d(8, 3, 1, bias=True),
            )
            nn.init.zeros_(self.hf_gate[-1].weight)
            nn.init.zeros_(self.hf_gate[-1].bias)
        self.fuse = nn.Conv2d(ch * 2, ch, 1, bias=False)

    def forward(
        self,
        d: Tensor,
        skip: Tensor,
        hvi_ll: Tensor | None = None,
        hvi_i_hf: Tensor | None = None,
    ) -> Tensor:
        ll, hf = haar_dwt(skip)
        d_half = F.avg_pool2d(d, kernel_size=2, stride=2)
        if self.hvi_cond and hvi_ll is not None:
            film_in = torch.cat((ll, d_half, hvi_ll.to(ll.dtype)), dim=1)
        else:
            film_in = torch.cat((ll, d_half), dim=1)
        s, b = self.film(film_in).chunk(2, dim=1)
        ll_clean = (1.0 + torch.tanh(s)) * ll + b
        if self.hf_gate is not None and hvi_i_hf is not None:
            g = 1.0 + 0.5 * torch.tanh(self.hf_gate(hvi_i_hf.to(hf.dtype)))
            hf_lh, hf_hl, hf_hh = hf.chunk(3, dim=1)
            hf_clean = torch.cat((hf_lh * g[:, 0:1], hf_hl * g[:, 1:2], hf_hh * g[:, 2:3]), dim=1)
        else:
            hf_clean = hf
        e_clean = haar_idwt(ll_clean, hf_clean)
        return self.fuse(torch.cat((d, e_clean), dim=1))


def total_variation(x: Tensor) -> Tensor:
    dy = (x[..., 1:, :] - x[..., :-1, :]).abs().mean() if x.shape[-2] > 1 else x.sum() * 0
    dx = (x[..., :, 1:] - x[..., :, :-1]).abs().mean() if x.shape[-1] > 1 else x.sum() * 0
    return dx + dy


class PhyRefHead(nn.Module):
    """Physics-Guided Optical + Detail Restoration Head (strictly FP32).
    Exact identity at initialization.
    """

    def __init__(
        self,
        channels: int,
        use_phy: bool = True,
        field_stride: int = 8,
        hidden: int = 48,
        ctx_channels: int = 0,
        hvi_ctx_channels: int = 0,
    ):
        super().__init__()
        self.use_phy = use_phy
        self.field_stride = field_stride
        self.hvi_ctx_channels = hvi_ctx_channels
        self.spatial = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, 3, 1, bias=False),
        )
        nn.init.zeros_(self.spatial[-1].weight)

        self.ctx_proj = None
        field_in = channels
        scene_mid = 16
        if use_phy and ctx_channels > 0:
            self.ctx_proj = nn.Sequential(
                nn.Conv2d(ctx_channels, 32, 1, bias=True),
                nn.SiLU(inplace=True),
            )
            field_in = field_in + 32
            scene_mid = 24
        if use_phy and hvi_ctx_channels > 0:
            field_in = field_in + hvi_ctx_channels

        self.scene = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(field_in, scene_mid, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(scene_mid, 3, 1),
        )
        nn.init.zeros_(self.scene[-1].weight)
        nn.init.zeros_(self.scene[-1].bias)

        self.field = None
        if use_phy:
            self.field = nn.Sequential(
                nn.Conv2d(field_in, hidden, 1),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, 12, 1),
            )
            nn.init.zeros_(self.field[-1].weight)
            nn.init.zeros_(self.field[-1].bias)

    def forward(
        self,
        x: Tensor,
        features: Tensor,
        ctx: Tensor | None = None,
        hvi_ctx: Tensor | None = None,
    ) -> dict[str, Tensor]:
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            ff = features.float()
            _, _, h, w = xf.shape
            r_raw = self.spatial(ff)
            if self.field is None:
                b0 = self.scene(ff).expand_as(xf)
                raw = xf + b0 + r_raw
                return {
                    'image': raw.clamp(0.0, 1.0),
                    'raw': raw,
                    'photo': xf + b0,
                    'r': r_raw,
                    'field_tv': xf.new_zeros(()),
                }

            size = (math.ceil(h / self.field_stride), math.ceil(w / self.field_stride))
            parts = [F.adaptive_avg_pool2d(ff, size)]
            has_d4 = self.ctx_proj is not None and ctx is not None
            if has_d4:
                cf = self.ctx_proj(ctx.float())
                if cf.shape[-2:] != size:
                    cf = F.adaptive_avg_pool2d(cf, size)
                parts.append(cf)
            has_hvi = self.hvi_ctx_channels > 0 and hvi_ctx is not None
            if has_hvi:
                hf_low = F.adaptive_avg_pool2d(hvi_ctx.float(), size)
                parts.append(hf_low)

            if has_d4 or has_hvi:
                fused_low = torch.cat(parts, dim=1)
                b0 = self.scene(fused_low).expand_as(xf)
                low = self.field(fused_low)
                r_hf = r_raw - r_raw.mean(dim=(-2, -1), keepdim=True) if has_d4 else r_raw
            else:
                b0 = self.scene(ff).expand_as(xf)
                low = self.field(parts[0])
                r_hf = r_raw

            tv = total_variation(low) if self.training else xf.new_zeros(())
            z = F.interpolate(low, size=(h, w), mode='bilinear', align_corners=False)

            diag = torch.exp(1.5 * torch.tanh(z[:, 0:3]))
            off = 0.25 * torch.tanh(z[:, 3:9])
            bias = b0 + 0.25 * torch.tanh(z[:, 9:12])

            g_mat = torch.stack((
                torch.stack((diag[:, 0], off[:, 0], off[:, 1]), dim=1),
                torch.stack((off[:, 2], diag[:, 1], off[:, 3]), dim=1),
                torch.stack((off[:, 4], off[:, 5], diag[:, 2]), dim=1),
            ), dim=1)
            j_phy = torch.einsum('bijhw,bjhw->bihw', g_mat, xf) + bias
            raw = j_phy + r_hf
            return {
                'image': raw.clamp(0.0, 1.0),
                'raw': raw,
                'photo': j_phy,
                'r': r_hf,
                'field_tv': tv,
            }


@dataclass
class ModelV3Config:
    channels: tuple[int, ...] = (24, 48, 96, 144, 192)
    use_hvi_stem: bool = True
    use_axial_attn: bool = True
    use_wave_skip: bool = True
    use_phy_head: bool = True
    axial_heads: int = 4
    bottleneck_heads: int = 6
    field_stride: int = 8
    use_qkv_dw: bool = True
    use_d4_phy: bool = True
    drop_path: float = 0.10
    hvi_mode: str = 'fixed'  # none | fixed | learnable | ba | ba2 | sba
    use_gated_stem: bool = False
    use_hvi_wave_skip: bool = False
    use_hvi_hf_gate: bool = False
    use_hvi_phy_head: bool = False
    use_hvi_lca: bool = False
    ba_use_color_anchor: bool = True
    ba_use_dual_envelope: bool = True


class WaveAxialUIE(nn.Module):
    """5-Stage Wavelet-Axial Hybrid U-Net (256 -> 128 -> 64 -> 32 -> 16)."""

    def __init__(self, cfg: ModelV3Config):
        super().__init__()
        self.cfg = cfg
        c1, c2, c3, c4, c5 = cfg.channels
        eff_hvi_mode = cfg.hvi_mode if cfg.use_hvi_stem else 'none'
        self.eff_hvi_mode = eff_hvi_mode

        self.hvi_encoder: nn.Module | None = None
        if eff_hvi_mode == 'learnable':
            self.hvi_encoder = LearnableHVI(alpha_init=0.2)
        elif eff_hvi_mode == 'ba':
            self.hvi_encoder = BackscatterAnchoredHVI(
                veil_stride=16,
                use_color_anchor=cfg.ba_use_color_anchor,
                use_dual_envelope=cfg.ba_use_dual_envelope,
            )
        elif eff_hvi_mode == 'ba2':
            self.hvi_encoder = BackscatterAnchoredHVI(
                veil_stride=16,
                delta_eps=1e-3,
                sin_eps=1e-3,
                use_color_anchor=cfg.ba_use_color_anchor,
                use_dual_envelope=cfg.ba_use_dual_envelope,
            )
        elif eff_hvi_mode == 'sba':
            self.hvi_encoder = SmoothBackscatterAnchoredHVI(veil_stride=16)

        if eff_hvi_mode != 'none' and cfg.use_gated_stem:
            self.stem: nn.Module = GatedRGBHVIStem(c1)
        else:
            in_ch = 6 if eff_hvi_mode != 'none' else 3
            self.stem = nn.Conv2d(in_ch, c1, 3, padding=1, bias=True)

        dp = [cfg.drop_path * i / 5.0 for i in range(6)] if cfg.drop_path > 0 else [0.0] * 6

        self.enc1 = DenseResBlock(c1, strip=False)
        self.down1 = HaarDownsample(c1, c2)

        self.enc2 = DenseResBlock(c2, strip=True)
        self.down2 = HaarDownsample(c2, c3)

        self.enc3 = (
            AxialAttnBlock(c3, cfg.axial_heads, use_qkv_dw=cfg.use_qkv_dw, drop_path=dp[0])
            if cfg.use_axial_attn
            else DenseResBlock(c3, strip=True)
        )
        self.down3 = HaarDownsample(c3, c4)

        self.enc4 = (
            AxialAttnBlock(c4, cfg.axial_heads, use_qkv_dw=cfg.use_qkv_dw, drop_path=dp[1])
            if cfg.use_axial_attn
            else DenseResBlock(c4, strip=False)
        )
        self.down4 = HaarDownsample(c4, c5)

        if cfg.use_axial_attn:
            self.bottleneck = nn.Sequential(
                Global2DAttnBlock(c5, cfg.bottleneck_heads, use_qkv_dw=cfg.use_qkv_dw, drop_path=dp[2]),
                Global2DAttnBlock(c5, cfg.bottleneck_heads, use_qkv_dw=cfg.use_qkv_dw, drop_path=dp[3]),
            )
        else:
            self.bottleneck = nn.Sequential(DenseResBlock(c5), DenseResBlock(c5))

        hvi_skip = cfg.use_hvi_wave_skip and eff_hvi_mode != 'none'
        hvi_hf = cfg.use_hvi_hf_gate and hvi_skip

        self.up4 = PixelShuffleUp(c5, c4)
        self.skip4 = WaveSkipFuse(c4, hvi_cond=hvi_skip, use_hf_gate=hvi_hf) if cfg.use_wave_skip else nn.Conv2d(c4 * 2, c4, 1, bias=False)
        self.dec4 = (
            AxialAttnBlock(c4, cfg.axial_heads, use_qkv_dw=cfg.use_qkv_dw, drop_path=dp[4])
            if cfg.use_axial_attn
            else DenseResBlock(c4)
        )

        self.up3 = PixelShuffleUp(c4, c3)
        self.skip3 = WaveSkipFuse(c3, hvi_cond=hvi_skip, use_hf_gate=hvi_hf) if cfg.use_wave_skip else nn.Conv2d(c3 * 2, c3, 1, bias=False)
        self.dec3 = (
            AxialAttnBlock(c3, cfg.axial_heads, use_qkv_dw=cfg.use_qkv_dw, drop_path=dp[5])
            if cfg.use_axial_attn
            else DenseResBlock(c3)
        )

        self.up2 = PixelShuffleUp(c3, c2)
        self.skip2 = WaveSkipFuse(c2, hvi_cond=hvi_skip, use_hf_gate=hvi_hf) if cfg.use_wave_skip else nn.Conv2d(c2 * 2, c2, 1, bias=False)
        self.dec2 = DenseResBlock(c2, strip=True)

        self.up1 = PixelShuffleUp(c2, c1)
        self.skip1 = WaveSkipFuse(c1, hvi_cond=hvi_skip, use_hf_gate=hvi_hf) if cfg.use_wave_skip else nn.Conv2d(c1 * 2, c1, 1, bias=False)
        self.dec1 = DenseResBlock(c1, strip=False)

        self.use_hvi_lca = cfg.use_hvi_lca and eff_hvi_mode != 'none'
        if self.use_hvi_lca:
            self.lca_e3 = HVILightenCrossAttn(c3, heads=4, drop_path=dp[0])
            self.lca_e4 = HVILightenCrossAttn(c4, heads=4, drop_path=dp[1])
            self.lca_d4 = HVILightenCrossAttn(c4, heads=4, drop_path=dp[4])
            self.lca_d3 = HVILightenCrossAttn(c3, heads=4, drop_path=dp[5])

        ctx_ch = c4 if (cfg.use_phy_head and cfg.use_d4_phy) else 0
        hvi_ctx_ch = 6 if (cfg.use_phy_head and cfg.use_hvi_phy_head and eff_hvi_mode != 'none') else 0
        self.head = PhyRefHead(
            c1,
            use_phy=cfg.use_phy_head,
            field_stride=cfg.field_stride,
            ctx_channels=ctx_ch,
            hvi_ctx_channels=hvi_ctx_ch,
        )

    def _compute_hvi(self, x: Tensor) -> tuple[Tensor | None, Tensor | None]:
        if self.eff_hvi_mode == 'none':
            return None, None
        if self.eff_hvi_mode == 'fixed':
            return rgb_to_hvi_features(x)[:, 3:6], None
        assert self.hvi_encoder is not None
        return self.hvi_encoder(x)

    def _fuse(
        self,
        mod: nn.Module,
        d: Tensor,
        skip: Tensor,
        hvi_ll: Tensor | None = None,
        hvi_i_hf: Tensor | None = None,
    ) -> Tensor:
        if isinstance(mod, WaveSkipFuse):
            return mod(d, skip, hvi_ll=hvi_ll, hvi_i_hf=hvi_i_hf)
        return mod(torch.cat((d, skip), dim=1))

    def forward(self, x: Tensor, aux: bool = False):
        hvi3, b_hat = self._compute_hvi(x)
        if isinstance(self.stem, GatedRGBHVIStem):
            assert hvi3 is not None
            s0 = self.stem(x, hvi3)
        elif hvi3 is not None:
            s0 = self.stem(torch.cat((x, hvi3), dim=1))
        else:
            s0 = self.stem(x)

        hvi_ctx = None
        if hvi3 is not None and (self.use_hvi_lca or (self.cfg.use_phy_head and self.cfg.use_hvi_phy_head)):
            b_ctx = b_hat if b_hat is not None else local_backscatter_prior(x, veil_stride=16)
            hvi_ctx = torch.cat((hvi3, b_ctx), dim=1)

        e1 = self.enc1(s0)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        if self.use_hvi_lca:
            e3 = self.lca_e3(e3, hvi_ctx)
        e4 = self.enc4(self.down3(e3))
        if self.use_hvi_lca:
            e4 = self.lca_e4(e4, hvi_ctx)
        z = self.bottleneck(self.down4(e4))

        hvi_lls: tuple[Tensor | None, ...] = (None, None, None, None)
        hvi_ihfs: tuple[Tensor | None, ...] = (None, None, None, None)
        if self.cfg.use_hvi_wave_skip and hvi3 is not None:
            p1_ll, p1_hf = haar_dwt(hvi3)
            p2_ll, p2_hf = haar_dwt(p1_ll)
            p3_ll, p3_hf = haar_dwt(p2_ll)
            p4_ll, p4_hf = haar_dwt(p3_ll)
            hvi_lls = (p1_ll * 0.5, p2_ll * 0.25, p3_ll * 0.125, p4_ll * 0.0625)
            if self.cfg.use_hvi_hf_gate:
                hvi_ihfs = (
                    p1_hf[:, 0::3].abs(),
                    p2_hf[:, 0::3].abs() * 0.5,
                    p3_hf[:, 0::3].abs() * 0.25,
                    p4_hf[:, 0::3].abs() * 0.125,
                )

        d4 = self.dec4(self._fuse(self.skip4, self.up4(z), e4, hvi_lls[3], hvi_ihfs[3]))
        if self.use_hvi_lca:
            d4 = self.lca_d4(d4, hvi_ctx)
        d3 = self.dec3(self._fuse(self.skip3, self.up3(d4), e3, hvi_lls[2], hvi_ihfs[2]))
        if self.use_hvi_lca:
            d3 = self.lca_d3(d3, hvi_ctx)
        d2 = self.dec2(self._fuse(self.skip2, self.up2(d3), e2, hvi_lls[1], hvi_ihfs[1]))
        d1 = self.dec1(self._fuse(self.skip1, self.up1(d2), e1, hvi_lls[0], hvi_ihfs[0]))

        ctx = d4 if (self.cfg.use_phy_head and self.cfg.use_d4_phy) else None
        head_hvi = hvi_ctx if (self.cfg.use_phy_head and self.cfg.use_hvi_phy_head) else None
        out = self.head(x, d1, ctx=ctx, hvi_ctx=head_hvi)
        if aux and b_hat is not None:
            out['b_hat'] = b_hat
        if aux and hvi3 is not None:
            out['hvi'] = hvi3
        return out if aux else out['image']


def build_v3_model(cfg: dict | ModelV3Config | None = None) -> WaveAxialUIE:
    if cfg is None:
        mcfg = ModelV3Config()
    elif isinstance(cfg, ModelV3Config):
        mcfg = cfg
    else:
        norm = dict(cfg)
        if 'channels' in norm and isinstance(norm['channels'], list):
            norm['channels'] = tuple(norm['channels'])
        norm.setdefault('use_qkv_dw', False)
        norm.setdefault('use_d4_phy', False)
        norm.setdefault('drop_path', 0.0)
        norm.setdefault('hvi_mode', 'fixed')
        norm.setdefault('use_gated_stem', False)
        norm.setdefault('use_hvi_wave_skip', False)
        norm.setdefault('use_hvi_hf_gate', False)
        norm.setdefault('use_hvi_phy_head', False)
        norm.setdefault('use_hvi_lca', False)
        norm.setdefault('ba_use_color_anchor', True)
        norm.setdefault('ba_use_dual_envelope', True)
        mcfg = ModelV3Config(**norm)
    return WaveAxialUIE(mcfg)
