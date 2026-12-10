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


def rgb_to_hvi_features(x: Tensor) -> Tensor:
    """Convert RGB in [0,1] to 6-channel [R, G, B, I, H, V] in FP32 (zero NaN/Inf)."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        xf = x.float().clamp(0.0, 1.0)
        r, g, b = xf[:, 0:1], xf[:, 1:2], xf[:, 2:3]
        c_max = xf.amax(dim=1, keepdim=True)
        c_min = xf.amin(dim=1, keepdim=True)
        delta = (c_max - c_min).clamp_min(0.0)
        sat = delta / (c_max + 1e-6)
        denom = delta.clamp_min(1e-6)

        h_r = ((g - b) / denom) % 6.0
        h_g = (b - r) / denom + 2.0
        h_b = (r - g) / denom + 4.0
        is_r = c_max == r
        is_g = (~is_r) & (c_max == g)
        hue = torch.where(is_r, h_r, torch.where(is_g, h_g, h_b)) / 6.0

        k_hvi = torch.sin(0.5 * math.pi * c_max) * sat
        ang = (2.0 * math.pi) * hue
        h_pol = k_hvi * torch.cos(ang)
        v_pol = k_hvi * torch.sin(ang)
        return torch.cat((xf, c_max, h_pol, v_pol), dim=1).to(x.dtype)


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
    """Lightweight Wavelet-Gated Skip Fusion:
    Splits encoder skip via Haar DWT into LL (color cast) & HF (edges),
    applies decoder-conditioned FiLM to LL, reconstructs via Haar IDWT, and fuses.
    """

    def __init__(self, ch: int):
        super().__init__()
        self.film = nn.Sequential(
            nn.Conv2d(ch * 2, ch, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(ch, ch * 2, 1, bias=True),
        )
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        self.fuse = nn.Conv2d(ch * 2, ch, 1, bias=False)

    def forward(self, d: Tensor, skip: Tensor) -> Tensor:
        ll, hf = haar_dwt(skip)
        d_half = F.avg_pool2d(d, kernel_size=2, stride=2)
        s, b = self.film(torch.cat((ll, d_half), dim=1)).chunk(2, dim=1)
        ll_clean = (1.0 + torch.tanh(s)) * ll + b
        e_clean = haar_idwt(ll_clean, hf)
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
    ):
        super().__init__()
        self.use_phy = use_phy
        self.field_stride = field_stride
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
            field_in = channels + 32
            scene_mid = 24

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

    def forward(self, x: Tensor, features: Tensor, ctx: Tensor | None = None) -> dict[str, Tensor]:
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
            if self.ctx_proj is not None and ctx is not None:
                cf = self.ctx_proj(ctx.float())
                if cf.shape[-2:] != size:
                    cf = F.adaptive_avg_pool2d(cf, size)
                fused_low = torch.cat((F.adaptive_avg_pool2d(ff, size), cf), dim=1)
                b0 = self.scene(fused_low).expand_as(xf)
                low = self.field(fused_low)
                r_hf = r_raw - r_raw.mean(dim=(-2, -1), keepdim=True)
            else:
                b0 = self.scene(ff).expand_as(xf)
                low = self.field(F.adaptive_avg_pool2d(ff, size))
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


class WaveAxialUIE(nn.Module):
    """5-Stage Wavelet-Axial Hybrid U-Net (256 -> 128 -> 64 -> 32 -> 16)."""

    def __init__(self, cfg: ModelV3Config):
        super().__init__()
        self.cfg = cfg
        c1, c2, c3, c4, c5 = cfg.channels
        in_ch = 6 if cfg.use_hvi_stem else 3
        dp = [cfg.drop_path * i / 5.0 for i in range(6)] if cfg.drop_path > 0 else [0.0] * 6

        self.stem = nn.Conv2d(in_ch, c1, 3, padding=1, bias=True)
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

        self.up4 = PixelShuffleUp(c5, c4)
        self.skip4 = WaveSkipFuse(c4) if cfg.use_wave_skip else nn.Conv2d(c4 * 2, c4, 1, bias=False)
        self.dec4 = (
            AxialAttnBlock(c4, cfg.axial_heads, use_qkv_dw=cfg.use_qkv_dw, drop_path=dp[4])
            if cfg.use_axial_attn
            else DenseResBlock(c4)
        )

        self.up3 = PixelShuffleUp(c4, c3)
        self.skip3 = WaveSkipFuse(c3) if cfg.use_wave_skip else nn.Conv2d(c3 * 2, c3, 1, bias=False)
        self.dec3 = (
            AxialAttnBlock(c3, cfg.axial_heads, use_qkv_dw=cfg.use_qkv_dw, drop_path=dp[5])
            if cfg.use_axial_attn
            else DenseResBlock(c3)
        )

        self.up2 = PixelShuffleUp(c3, c2)
        self.skip2 = WaveSkipFuse(c2) if cfg.use_wave_skip else nn.Conv2d(c2 * 2, c2, 1, bias=False)
        self.dec2 = DenseResBlock(c2, strip=True)

        self.up1 = PixelShuffleUp(c2, c1)
        self.skip1 = WaveSkipFuse(c1) if cfg.use_wave_skip else nn.Conv2d(c1 * 2, c1, 1, bias=False)
        self.dec1 = DenseResBlock(c1, strip=False)

        ctx_ch = c4 if (cfg.use_phy_head and cfg.use_d4_phy) else 0
        self.head = PhyRefHead(c1, use_phy=cfg.use_phy_head, field_stride=cfg.field_stride, ctx_channels=ctx_ch)

    def _fuse(self, mod: nn.Module, d: Tensor, skip: Tensor) -> Tensor:
        if isinstance(mod, WaveSkipFuse):
            return mod(d, skip)
        return mod(torch.cat((d, skip), dim=1))

    def forward(self, x: Tensor, aux: bool = False):
        stem_in = rgb_to_hvi_features(x) if self.cfg.use_hvi_stem else x
        e1 = self.enc1(self.stem(stem_in))
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        e4 = self.enc4(self.down3(e3))
        z = self.bottleneck(self.down4(e4))

        d4 = self.dec4(self._fuse(self.skip4, self.up4(z), e4))
        d3 = self.dec3(self._fuse(self.skip3, self.up3(d4), e3))
        d2 = self.dec2(self._fuse(self.skip2, self.up2(d3), e2))
        d1 = self.dec1(self._fuse(self.skip1, self.up1(d2), e1))

        ctx = d4 if (self.cfg.use_phy_head and self.cfg.use_d4_phy) else None
        out = self.head(x, d1, ctx=ctx)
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
        mcfg = ModelV3Config(**norm)
    return WaveAxialUIE(mcfg)
