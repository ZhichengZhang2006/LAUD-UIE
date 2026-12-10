"""Unified FP32 quality metrics (PSNR, SSIM, LPIPS, MSE) & efficiency profiler."""
from __future__ import annotations

import time
import torch
from torch import Tensor
from losses_v3 import ssim_gaussian


class EvaluatorV3:
    def __init__(self, device: str = 'cuda'):
        import lpips
        self.device = torch.device(device)
        self.lpips_fn = lpips.LPIPS(net='vgg', version='0.1').to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def score_batch(self, pred: Tensor, target: Tensor) -> dict[str, list[float]]:
        p = pred.float().clamp(0.0, 1.0)
        y = target.float().clamp(0.0, 1.0)
        mse_01 = (p - y).square().mean(dim=(1, 2, 3))
        mse_255 = ((p * 255.0) - (y * 255.0)).square().mean(dim=(1, 2, 3))
        psnr = -10.0 * torch.log10(mse_01.clamp_min(1e-12))
        ssim = ssim_gaussian(p, y)
        lpips_vals = self.lpips_fn(p.to(self.device), y.to(self.device), normalize=True).view(-1)
        return {
            'PSNR': psnr.cpu().tolist(),
            'SSIM': ssim.cpu().tolist(),
            'LPIPS': lpips_vals.cpu().tolist(),
            'MSE_255': mse_255.cpu().tolist(),
            'MSE_01': mse_01.cpu().tolist(),
        }


def composite_score(metrics: dict[str, float]) -> float:
    return metrics['PSNR'] + 40.0 * metrics['SSIM'] - 15.0 * metrics['LPIPS']


def select_best_epoch(history: list[dict], psnr_tolerance: float = 0.15) -> dict:
    if not history:
        raise ValueError('Empty validation history')
    best_psnr = max(r['val']['PSNR'] for r in history)
    feasible = [r for r in history if r['val']['PSNR'] >= best_psnr - psnr_tolerance]
    return max(feasible, key=lambda r: (composite_score(r['val']), r['val']['PSNR'], -r['epoch']))


@torch.inference_mode()
def profile_efficiency(model: torch.nn.Module, device: str = 'cuda', size: int = 256) -> dict:
    import copy
    model = model.to(device).eval()
    params = sum(p.numel() for p in model.parameters())
    x = torch.rand(1, 3, size, size, device=device, dtype=torch.float32)

    # Measure clean FP32 batch=1 synchronized latency BEFORE thop attaches any hooks
    for _ in range(25):
        _ = model(x)
    if torch.cuda.is_available() and 'cuda' in str(device):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    iters = 60
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model(x)
    if torch.cuda.is_available() and 'cuda' in str(device):
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0 / iters
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0

    cg_ms = None
    if torch.cuda.is_available() and 'cuda' in str(device):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(5):
                _ = model(x)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _ = model(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            g.replay()
        torch.cuda.synchronize()
        cg_ms = (time.perf_counter() - t0) * 1000.0 / 100
        del g

    gflops = None
    try:
        from thop import profile
        m_copy = copy.deepcopy(model).to(device).eval()
        macs, _ = profile(m_copy, inputs=(x,), verbose=False)
        gflops = float(macs * 2.0 / 1e9)
        del m_copy
    except Exception:
        gflops = None

    return {
        'params': int(params),
        'params_M': round(params / 1e6, 4),
        'gflops_256': round(gflops, 4) if gflops is not None else None,
        'latency_ms_fp32_b1': round(latency_ms, 3),
        'cudagraph_ms_fp32_b1': round(cg_ms, 3) if cg_ms is not None else None,
        'peak_vram_MB_b1': round(peak_mb, 2),
    }
