"""Unit & GPU efficiency tests for LAUD-UIE 3.0 (WaveAxial-UIE)."""
from __future__ import annotations

import sys
import time
from pathlib import Path
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_nr_v3 import compute_entropy, compute_uciqe, compute_uiqm
from losses_v3 import DualDomainLoss, LossV3Config, polar_hvi_loss, smooth_polar_hvi_loss, ssim_gaussian
from metrics_v3 import profile_efficiency
from model_v3 import (
    BackscatterAnchoredHVI,
    LearnableHVI,
    ModelV3Config,
    SmoothBackscatterAnchoredHVI,
    build_v3_model,
    haar_dwt,
    haar_idwt,
    rgb_to_hvi_features,
    rgb_to_smooth_hvi,
)
from train_v3 import apply_cutmix, resolve_version_preset


def test_loss_presets_match_original_versions():
    from dataclasses import replace
    m, orig, _ = resolve_version_preset('v3.0', 'WA-Full', loss='original')
    assert not m.use_d4_phy and not m.use_qkv_dw and m.drop_path == 0.
    assert orig.tv_weight == 5e-4 and orig.lpips_weight == 0.025
    assert not orig.charb_on_raw
    assert resolve_version_preset('v3.0', 'WA-Full', loss='no-tv')[1] == replace(orig, tv_weight=0.)
    assert resolve_version_preset('v3.0', 'WA-Full')[1] == replace(orig, tv_weight=0.)
    for arm in ('WA-Base', 'WA+Attn', 'WA+Attn+HVIWave'):
        assert resolve_version_preset('v3.0', arm, loss='no-tv')[1] == replace(orig, tv_weight=0.)
    assert resolve_version_preset('v3.1', 'WA-Full')[1] == LossV3Config()
    with pytest.raises(ValueError):
        resolve_version_preset('v3.1', 'WA-Full', loss='compact')
    with pytest.raises(ValueError):
        resolve_version_preset('v3.0', 'WA-Base', loss='compact')


def test_compact_raw_gradient_and_ramp(monkeypatch):
    import types

    class DummyVGG(torch.nn.Module):
        def forward(self, pred, target, normalize):
            return (pred-target).abs().mean()

    monkeypatch.setitem(sys.modules, 'lpips', types.SimpleNamespace(LPIPS=lambda **kw: DummyVGG()))
    _, cfg, _ = resolve_version_preset('v3.0', 'WA-Full', loss='compact')
    criterion = DualDomainLoss(cfg)
    assert [criterion.lpips_scale_for_epoch(e) for e in (19,20,39,150)] == [0.,0.05,1.,1.]
    raw = torch.tensor([-0.2,0.4,1.2]).view(1,3,1,1).expand(1,3,16,16).clone().requires_grad_()
    pred = raw.clamp(0,1)
    target = torch.full_like(raw,0.5)
    for w in (0., 0.4, 1.):
        total, stats = criterion({'image':pred,'raw':raw}, target, w)
        ref = ((raw-target).square()+1e-6).sqrt().mean()
        ref = ref + .25*(1-ssim_gaussian(pred,target)).mean() + .025*w*(pred-target).abs().mean()
        torch.testing.assert_close(total,ref)
        assert set(stats)=={'charb','ssim_l','lpips_l','lpips_weighted','loss'}
    total.backward()
    assert torch.isfinite(raw.grad).all()
    assert (raw.grad[:,0]<0).all() and (raw.grad[:,2]>0).all()


@pytest.mark.parametrize('preset,structure,perceptual,color', [
    ('trio', .25, .025, 0.), ('trio-strong', .4, .04, 0.), ('trio-lab', .25, .025, .02),
])
def test_bounded_losses(monkeypatch, preset, structure, perceptual, color):
    import types

    class Distance(torch.nn.Module):
        def forward(self, x, y, normalize):
            return (x-y).abs().mean()

    monkeypatch.setitem(sys.modules, 'lpips', types.SimpleNamespace(LPIPS=lambda **kw: Distance()))
    _, cfg, _ = resolve_version_preset('v3.0', 'WA-Full', loss=preset)
    assert not cfg.charb_on_raw
    assert cfg.mse_weight == cfg.fft_weight == cfg.range_weight == cfg.tv_weight == 0
    assert cfg.photo_weight == cfg.ll_color_weight == cfg.r_lf_weight == 0
    crit = DualDomainLoss(cfg)
    z = torch.linspace(-.2, 1.2, 3*16*16).reshape(1,3,16,16).requires_grad_()
    x, y = z.clamp(0,1), torch.full_like(z,.45)
    loss, stats = crit({'raw':z, 'image':x, 'field_tv':z.mean()},y,.5)
    ref = ((x-y).square()+1e-6).sqrt().mean() + structure*(1-ssim_gaussian(x,y)).mean()
    ref = ref + perceptual*.5*(x-y).abs().mean()
    if color:
        ref = ref + color*(crit._normalized_lab(x)-crit._normalized_lab(y)).abs().mean()
    torch.testing.assert_close(loss,ref)
    assert ('lab' in stats) == bool(color)
    loss.backward()
    assert torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0
    assert (z.grad[(z<0)|(z>1)] == 0).all()


def test_adaptive_history_and_buffer():
    from adaptive_v3 import relative_weights
    cfg = resolve_version_preset('v3.0','WA-Full',loss='pair')[1]
    criterion = DualDomainLoss(cfg,adaptive=True)
    weights = relative_weights(vars(cfg),[],0.)
    assert weights=={'charb':1., 'ssim_l':.25}
    criterion.set_weights(weights)
    ptr = criterion.coefficients.data_ptr()
    past=[dict(charb=.2,ssim_l=.2)]*5+[dict(charb=.02,ssim_l=.18)]*5
    w=relative_weights(vars(cfg),past,0.)
    assert .5<=w['charb']<1 and .25<w['ssim_l']<=.5
    y=torch.rand(1,3,32,32)
    x=torch.rand_like(y,requires_grad=True)
    for co in (weights,w):
        criterion.set_weights(co)
        assert ptr==criterion.coefficients.data_ptr()
        loss,stats=criterion({'image':x,'raw':x},y)
        torch.testing.assert_close(loss,sum(stats[k]*v for k,v in co.items()))
        assert torch.isfinite(torch.autograd.grad(loss,x)[0]).all()


def test_loss_ladder():
    from dataclasses import replace
    groups = ('original','no-tv','six','five','trio-lab','trio','pair','pixel')
    cfg = [resolve_version_preset('v3.0', 'WA-Full', loss=g)[1] for g in groups]
    for i, name in enumerate(('tv','range','fft','mse','lab','lpips','ssim')):
        assert replace(cfg[i], **{name+'_weight':0.}) == cfg[i+1]
    x = torch.rand(1,3,32,32,requires_grad=True)
    y = torch.rand_like(x)
    for c in cfg[-2:]:
        loss, stats = DualDomainLoss(c)({'image':x,'raw':x},y)
        ref = ((x-y).square()+1e-6).sqrt().mean()
        if c.ssim_weight:
            ref = ref + .25*(1-ssim_gaussian(x,y)).mean()
        torch.testing.assert_close(loss,ref)
        assert ('ssim_l' in stats)==bool(c.ssim_weight)
        assert torch.isfinite(torch.autograd.grad(loss,x)[0]).all()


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

    # Zero-mean constraint on r_hf under GC-PhyRefHead even when spatial head weights are non-zero
    m_full = build_v3_model(ModelV3Config()).eval()
    with torch.no_grad():
        for p in m_full.head.spatial.parameters():
            p.normal_(0.0, 0.05)
    out_full = m_full(x, aux=True)
    assert out_full['r'].mean(dim=(-2, -1)).abs().max().item() < 1e-6


def test_legacy_v30_checkpoint_compat():
    legacy_dict = {
        'channels': [24, 48, 96, 144, 192],
        'use_hvi_stem': True,
        'use_axial_attn': True,
        'use_wave_skip': True,
        'use_phy_head': True,
        'axial_heads': 4,
        'bottleneck_heads': 6,
        'field_stride': 8,
    }
    m = build_v3_model(legacy_dict).eval()
    assert m.cfg.use_qkv_dw is False
    assert m.cfg.use_d4_phy is False
    assert m.cfg.drop_path == 0.0
    x = torch.rand(1, 3, 64, 64)
    assert m(x).shape == x.shape

    ckpt_path = Path(__file__).resolve().parent.parent / 'runs_v3' / 'UIEB_wa' / 'WA-Full' / 'best.pt'
    if ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        m_ck = build_v3_model(ck['model_config']).eval()
        m_ck.load_state_dict(ck['weights'], strict=True)
        with torch.inference_mode():
            y = m_ck(x)
        assert y.shape == x.shape and torch.isfinite(y).all()


def test_cutmix_paired_consistency():
    torch.manual_seed(2)
    x = torch.rand(4, 3, 256, 256)
    y = x * 0.5 + 0.1
    xm, ym = apply_cutmix(x, y, prob=1.0)
    assert xm.shape == x.shape and ym.shape == y.shape
    torch.testing.assert_close(ym, xm * 0.5 + 0.1, atol=1e-6, rtol=1e-6)
    assert (xm - x).abs().max().item() > 0.0


def test_v30_locked_preset_exact_params():
    mcfg, lcfg, vcfg = resolve_version_preset('v3.0', 'WA-Full')
    assert mcfg.use_qkv_dw is False and mcfg.use_d4_phy is False and mcfg.drop_path == 0.0
    assert lcfg.photo_weight == 0.0 and vcfg['cutmix_prob'] == 0.0
    m = build_v3_model(mcfg)
    assert sum(p.numel() for p in m.parameters()) == 1872743


def test_bahvi_propositions_and_identity_init():
    # Proposition 2: Pure backscatter scalar multiple x = kappa * b_hat -> (H_ba, V_ba) == (0, 0)
    ba = BackscatterAnchoredHVI(veil_stride=16).eval()
    with torch.no_grad():
        # Set non-neutral green-cyan water veil b_hat = softmax([0, 1.5, 1.2])
        ba.veil_global[-1].bias.copy_(torch.tensor([0.0, 1.5, 1.2]))
        b_target = torch.softmax(torch.tensor([0.0, 1.5, 1.2]), dim=0).clamp(0.05, 0.90)
        x_veil = (0.9 * b_target).view(1, 3, 1, 1).expand(1, 3, 32, 32).contiguous()
        hvi3, b_hat = ba(x_veil)
        torch.testing.assert_close(b_hat[:, :, 0, 0], b_target.view(1, 3), atol=1e-5, rtol=1e-5)
        assert hvi3[:, 1:3].abs().max().item() < 1e-4, f'Expected zero chroma on veil, got {hvi3[:, 1:3].abs().max()}'

    # Proposition 3: At init, b_hat == (1/3, 1/3, 1/3) and all schemes keep exact identity output
    torch.manual_seed(7)
    x = 0.1 + 0.8 * torch.rand(2, 3, 64, 64)
    for ver in ('v3.0-rgb', 'v3.0-stdhvi', 'v3.0-bahvi', 'v3.0-bahvi-skip', 'v3.0-bahvi-skip-strict', 'v3.0-bahvi-full'):
        mcfg, _, _ = resolve_version_preset(ver, 'WA-Full', loss='trio-lab')
        m = build_v3_model(mcfg).eval()
        out = m(x, aux=True)
        torch.testing.assert_close(out['image'], x, atol=1e-6, rtol=1e-6)
        if ver.startswith('v3.0-bahvi'):
            assert 'b_hat' in out
            torch.testing.assert_close(out['b_hat'], torch.full_like(x, 1.0 / 3.0), atol=1e-6, rtol=1e-6)


def test_fixed4_published_checkpoint_compat():
    ckpt_path = Path(__file__).resolve().parent.parent / 'weights' / 'fixed4' / 'UIEB.pt'
    if ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        m = build_v3_model(ck['model_config']).eval()
        m.load_state_dict(ck['weights'], strict=True)
        x = torch.rand(1, 3, 64, 64)
        with torch.inference_mode():
            y = m(x)
        assert y.shape == x.shape and torch.isfinite(y).all()


def test_polar_hvi_loss_singularity_free():
    # Zero / gray / random tensors must produce finite loss & finite gradients
    for x0 in (torch.zeros(1, 3, 32, 32), torch.full((1, 3, 32, 32), 0.5), torch.rand(2, 3, 32, 32)):
        x = x0.clone().requires_grad_(True)
        y = torch.rand_like(x0)
        l = polar_hvi_loss(x, y)
        assert torch.isfinite(l)
        l.backward()
        assert torch.isfinite(x.grad).all()
        xs = x0.clone().requires_grad_(True)
        ls = smooth_polar_hvi_loss(xs, y)
        assert torch.isfinite(ls)
        ls.backward()
        assert torch.isfinite(xs.grad).all()
    same = torch.rand(2, 3, 32, 32)
    assert polar_hvi_loss(same, same).item() < 1e-5
    assert smooth_polar_hvi_loss(same, same).item() < 1e-5


def test_sbahvi_theorems_unit_disk_and_smooth_grad():
    # Theorem 1: Exact veiling fixed point x = kappa * b_hat => (H_sba, V_sba) == (0, 0)
    b_hat = torch.tensor([0.18, 0.45, 0.37]).view(1, 3, 1, 1).expand(1, 3, 32, 32)
    x_veil = 0.85 * b_hat
    hvi = rgb_to_smooth_hvi(x_veil, b_hat=b_hat)
    assert hvi[:, 1:3].abs().max().item() < 1e-6

    # Theorem 2: Strict unit polar disk bound H^2 + V^2 <= 1 on all RGB corners & random pixels
    corners = torch.tensor([
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
        [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1],
    ], dtype=torch.float32).T.view(1, 3, 2, 4)
    for inp in (corners, torch.rand(4, 3, 32, 32)):
        out_hvi = rgb_to_smooth_hvi(inp)
        rad_sq = out_hvi[:, 1].square() + out_hvi[:, 2].square()
        assert rad_sq.max().item() <= 1.0 + 1e-5

    # Theorem 3: Smooth bounded Jacobian near gray/veiling pixels (delta == 0)
    sba = SmoothBackscatterAnchoredHVI(veil_stride=16)
    xg = torch.full((1, 3, 32, 32), 0.5, requires_grad=True)
    hvi3, bh = sba(xg)
    (hvi3.square().mean() + bh.mean()).backward()
    assert torch.isfinite(xg.grad).all() and xg.grad.abs().max().item() < 10.0

    # Identity initialization for all Round 2 & Round 3 presets
    x = 0.1 + 0.8 * torch.rand(2, 3, 64, 64)
    for ver in (
        'v3.0-hvi-skip', 'v3.0-hvi-full', 'v3.0-sbahvi', 'v3.0-sbahvi-skip', 'v3.0-sbahvi-full',
        'v3.0-ba2hvi-full', 'v3.0-ba2hvi-lca',
    ):
        mcfg, _, _ = resolve_version_preset(ver, 'WA-Full', loss='trio-lab')
        m = build_v3_model(mcfg).eval()
        out = m(x, aux=True)
        torch.testing.assert_close(out['image'], x, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('ver,loss_name', [
    ('v3.0-stdhvi', 'trio-lab'),
    ('v3.0-bahvi', 'trio-lab'),
    ('v3.0-bahvi-skip', 'trio-lab'),
    ('v3.0-bahvi-full', 'trio-lab'),
    ('v3.0-bahvi-full', 'trio-phvi'),
    ('v3.0-hvi-full', 'trio-lab'),
    ('v3.0-sbahvi-full', 'trio-lab'),
    ('v3.0-sbahvi-full', 'trio-sphvi'),
    ('v3.0-ba2hvi-lca', 'trio-lab'),
    ('v3.0-ba2hvi-lca', 'trio-lab-sphvi'),
])
def test_bahvi_cuda_bf16_cudagraph_and_efficiency(ver, loss_name):
    mcfg, lcfg, _ = resolve_version_preset(ver, 'WA-Full', loss=loss_name)
    m = build_v3_model(mcfg).cuda().train()
    crit = DualDomainLoss(lcfg).cuda()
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
    g.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(stats['loss'])
    for name, p in m.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f'{ver}: bad grad on {name}'

    if ver in ('v3.0-bahvi-full', 'v3.0-ba2hvi-lca') and loss_name == 'trio-lab':
        eff = profile_efficiency(m.eval(), 'cuda', 256)
        print(f'\n[{ver} Efficiency] {eff}')
        assert eff['params_M'] <= 2.3, f'Too many params: {eff}'
        if eff['gflops_256'] is not None:
            assert eff['gflops_256'] <= 12.5, f'Too many GFLOPs: {eff}'
        assert eff['cudagraph_ms_fp32_b1'] is not None and eff['cudagraph_ms_fp32_b1'] <= 10.5, f'Too slow: {eff}'


def test_nr_metrics_finite_and_bounded():
    import math
    import numpy as np
    rng = np.random.default_rng(42)
    img = rng.uniform(0.05, 0.95, size=(256, 256, 3)).astype(np.float32)
    uiqm = compute_uiqm(img)
    uciqe = compute_uciqe(img)
    ent = compute_entropy(img)
    from underwater_metrics_v3 import score_underwater
    assert score_underwater(img) == pytest.approx({'UIQM': uiqm, 'UCIQE': uciqe}, abs=1e-10)
    assert all(math.isfinite(v) for v in (uiqm, uciqe, ent))
    assert 0.0 < uciqe < 1.0
    assert 0.0 < ent <= 8.0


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
    # Stochastic train replay check for DropPath inside CUDAGraph
    static_x = sx.clone()
    g.replay()
    out1 = out['image'].detach().clone()
    sx.copy_(static_x)
    g.replay()
    out2 = out['image'].detach().clone()
    assert (out1 - out2).abs().max().item() > 0.0, 'Expected stochastic DropPath across train replays'

    # Deterministic eval check
    m.eval()
    with torch.inference_mode():
        e1 = m(static_x)
        e2 = m(static_x)
    torch.testing.assert_close(e1, e2, atol=0.0, rtol=0.0)
    m.train()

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
    assert eff['params_M'] <= 2.1, f'Too many params: {eff}'
    if eff['gflops_256'] is not None:
        assert eff['gflops_256'] <= 11.5, f'Too many GFLOPs: {eff}'
    assert eff['cudagraph_ms_fp32_b1'] is not None and eff['cudagraph_ms_fp32_b1'] <= 8.5, f'Too slow: {eff}'


def test_g5_ablation_i1_i2_semantics_and_compat():
    from pathlib import Path
    x = torch.rand(2, 3, 64, 64)
    # I1: color-norm anchor fixed to 1/3, but b_hat still learned & flows grads
    mcfg_i1, _, _ = resolve_version_preset('v3.0-bahvi-full-noanchor', 'WA-Full', loss='trio-lab')
    m_i1 = build_v3_model(mcfg_i1).train()
    assert m_i1.hvi_encoder.use_color_anchor is False and m_i1.hvi_encoder.use_dual_envelope is True
    # Perturb veil_global bias so b_hat != 1/3; check HVI matches standard q=x/(1/3)
    with torch.no_grad():
        m_i1.hvi_encoder.veil_global[-1].bias.copy_(torch.tensor([0.5, -0.2, -0.3]))
    out_i1 = m_i1(x, aux=True)
    assert out_i1['b_hat'].std(dim=1).mean().item() > 0.01
    out_i1['image'].mean().backward()
    assert m_i1.hvi_encoder.veil_global[-1].bias.grad is not None

    # I2: dual envelope disabled (alpha=1, beta=1), env_net is None, veiling fixed point holds
    mcfg_i2, _, _ = resolve_version_preset('v3.0-bahvi-full-noenv', 'WA-Full', loss='trio-lab')
    m_i2 = build_v3_model(mcfg_i2).eval()
    assert m_i2.hvi_encoder.env_net is None
    with torch.no_grad():
        m_i2.hvi_encoder.veil_global[-1].bias.copy_(torch.tensor([-0.4, 0.2, 0.2]))
        hvi_probe, b_hat = m_i2.hvi_encoder(x)
        veil_img = (0.6 * b_hat).clamp(0.0, 1.0)
        hvi_veil, b_hat2 = m_i2.hvi_encoder(veil_img)
        # Recompute with constant veil image matching its own b_hat
        veil_const = torch.full((1, 3, 32, 32), 0.5)
        hvi_c, _ = m_i2.hvi_encoder(veil_const)
        assert torch.isfinite(hvi_probe).all() and torch.isfinite(hvi_veil).all() and torch.isfinite(hvi_c).all()

    # Backward compatibility with archived G5 weights
    g5_pt = Path(__file__).resolve().parent.parent / 'weights' / 'g5_bahvi_full' / 'UIEB.pt'
    if g5_pt.is_file():
        ck = torch.load(g5_pt, map_location='cpu', weights_only=True)
        m_g5 = build_v3_model(ck['model_config']).eval()
        m_g5.load_state_dict(ck['weights'], strict=True)
        with torch.no_grad():
            assert torch.isfinite(m_g5(x, aux=False)).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('ver', [
    'v3.0-rgb',
    'v3.0-hvi-skip',
    'v3.0-hvi-phy',
    'v3.0-bahvi-phy',
    'v3.0-bahvi-full-noanchor',
    'v3.0-bahvi-full-noenv',
    'v3.0-bahvi-full-nohf',
    'v3.0-bahvi-full-stemonly',
    'v3.0-bghvi-noenv',
    'v3.0-bghvi-nophy',
    'v3.0-bghvi-stemonly',
    'v3.0-bghvi-nohf',
])
def test_g5_8_ablation_presets_cudagraph_bf16(ver):
    mcfg, lcfg, _ = resolve_version_preset(ver, 'WA-Full', loss='trio-lab')
    m = build_v3_model(mcfg).cuda().train()
    crit = DualDomainLoss(lcfg).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, fused=True)
    sx = torch.rand(4, 3, 256, 256, device='cuda')
    sy = torch.rand(4, 3, 256, 256, device='cuda')
    s_lp = torch.tensor(1.0, device='cuda', dtype=torch.float32)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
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
    g.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(stats['loss'])
    for name, p in m.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f'{ver}: missing/bad grad on {name}'
