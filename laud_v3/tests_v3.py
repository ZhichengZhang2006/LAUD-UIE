"""Unit & GPU efficiency tests for LAUD-UIE 3.0 (WaveAxial-UIE)."""
from __future__ import annotations

import sys
import time
from pathlib import Path
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from losses_v3 import DualDomainLoss, LossV3Config, ssim_gaussian
from metrics_v3 import profile_efficiency
from model_v3 import ModelV3Config, build_v3_model, haar_dwt, haar_idwt, rgb_to_hvi_features


def test_haar_dwt_exact_invertibility():
    torch.manual_seed(0)
    x = torch.randn(2, 16, 64, 64)
    ll, hf = haar_dwt(x)
    assert ll.shape == (2, 16, 32, 32)
    assert hf.shape == (2, 48, 32, 32)
    rec = haar_idwt(ll, hf)
    torch.testing.assert_close(rec, x, atol=1e-5, rtol=1e-5)
    energy_in = x.square().sum()
    energy_out = ll.square().sum() + hf.square().sum()
    torch.testing.assert_close(energy_in, energy_out, atol=1e-3, rtol=1e-4)


def test_hvi_features_finite_and_bounded():
    x_rand = torch.rand(2, 3, 32, 32)
    x_zero = torch.zeros(1, 3, 16, 16)
    x_one = torch.ones(1, 3, 16, 16)
    for x in (x_rand, x_zero, x_one):
        hvi = rgb_to_hvi_features(x)
        assert hvi.shape == (x.shape[0], 6, x.shape[2], x.shape[3])
        assert torch.isfinite(hvi).all()
        assert float(hvi.min()) >= -1.0001 and float(hvi.max()) <= 1.0001


def test_identity_initialization():
    torch.manual_seed(1)
    x = 0.1 + 0.8 * torch.rand(2, 3, 64, 64)
    for use_hvi, use_phy in [(False, False), (True, False), (True, True)]:
        m = build_v3_model(ModelV3Config(use_hvi_stem=use_hvi, use_phy_head=use_phy)).eval()
        out = m(x, aux=True)
        torch.testing.assert_close(out['image'], x, atol=1e-6, rtol=1e-6)


def test_ssim_identical_is_one():
    x = torch.rand(2, 3, 64, 64)
    torch.testing.assert_close(ssim_gaussian(x, x), torch.ones(2), atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('arm', ['WA-Base', 'WA+Attn', 'WA+Attn+HVIWave', 'WA-Full'])
def test_cuda_bf16_forward_backward_all_modes(arm):
    cfg_map = {
        'WA-Base': ModelV3Config(use_hvi_stem=False, use_axial_attn=False, use_wave_skip=False, use_phy_head=False),
        'WA+Attn': ModelV3Config(use_hvi_stem=False, use_axial_attn=True, use_wave_skip=False, use_phy_head=False),
        'WA+Attn+HVIWave': ModelV3Config(use_hvi_stem=True, use_axial_attn=True, use_wave_skip=True, use_phy_head=False),
        'WA-Full': ModelV3Config(use_hvi_stem=True, use_axial_attn=True, use_wave_skip=True, use_phy_head=True),
    }
    m = build_v3_model(cfg_map[arm]).cuda().train()
    crit = DualDomainLoss(LossV3Config(lpips_weight=0.025, lpips_start_epoch=1)).cuda()
    x = torch.rand(2, 3, 256, 256, device='cuda')
    y = torch.rand(2, 3, 256, 256, device='cuda')
    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        out = m(x, aux=True)
    assert out['image'].dtype == torch.float32
    loss, _ = crit(out, y, lpips_scale=1.0)
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in m.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f'Missing grad: {name}'
            assert torch.isfinite(p.grad).all(), f'Non-finite grad: {name}'


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_cuda_graph_train_step():
    torch.cuda.reset_peak_memory_stats()
    m = build_v3_model(ModelV3Config()).cuda().train()
    crit = DualDomainLoss(LossV3Config(lpips_weight=0.025, lpips_start_epoch=1)).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, fused=True)
    sx = torch.rand(4, 3, 256, 256, device='cuda')
    sy = torch.rand(4, 3, 256, 256, device='cuda')
    s_lp = torch.tensor(1.0, device='cuda', dtype=torch.float32)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            opt.zero_grad(set_to_none=False)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = m(sx, aux=True)
            loss, stats = crit(out, sy, s_lp)
            (loss * 0.5).backward()
            opt.step()
    torch.cuda.current_stream().wait_stream(s)

    opt.zero_grad(set_to_none=False)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = m(sx, aux=True)
        loss, stats = crit(out, sy, s_lp)
        (loss * 0.5).backward()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        opt.zero_grad(set_to_none=False)
        sx.copy_(torch.rand_like(sx))
        sy.copy_(torch.rand_like(sy))
        g.replay()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / 10
    vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    print(f'\n[WaveAxial-UIE Train bs=4] {ms_per_step:.1f} ms/step (~{ms_per_step * 0.178:.1f} s/UIEB-ep), VRAM={vram_mb:.0f} MB')
    assert torch.isfinite(stats['loss'])
    for name, p in m.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f'Bad grad: {name}'


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_efficiency_budget():
    m = build_v3_model(ModelV3Config()).cuda().eval()
    eff = profile_efficiency(m, 'cuda', 256)
    print(f'\n[WaveAxial-UIE Efficiency] {eff}')
    assert eff['params_M'] <= 2.5, f'Too many params: {eff}'
    if eff['gflops_256'] is not None:
        assert eff['gflops_256'] <= 14.0, f'Too many GFLOPs: {eff}'
    assert eff['cudagraph_ms_fp32_b1'] is not None and eff['cudagraph_ms_fp32_b1'] <= 12.0, f'Too slow: {eff}'
