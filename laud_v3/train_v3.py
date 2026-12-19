"""LAUD-UIE 3.0 (WaveAxial-UIE) training script with CUDAGraph acceleration."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_v3 import ManifestDataset256, sha256
from losses_v3 import DualDomainLoss, LossV3Config
from adaptive_v3 import relative_weights
from metrics_v3 import EvaluatorV3, profile_efficiency, select_best_epoch
from model_v3 import ModelV3Config, build_v3_model


ARM_PRESETS = {
    'WA-Base': {
        'model': {'use_hvi_stem': False, 'use_axial_attn': False, 'use_wave_skip': False, 'use_phy_head': False},
        'loss': {'mse_weight': 0.0, 'ssim_weight': 0.2, 'fft_weight': 0.0,
                 'lab_weight': 0.0, 'lpips_weight': 0.0, 'tv_weight': 0.0,
                 'photo_weight': 0.0, 'll_color_weight': 0.0, 'r_lf_weight': 0.0},
    },
    'WA+Attn': {
        'model': {'use_hvi_stem': False, 'use_axial_attn': True, 'use_wave_skip': False, 'use_phy_head': False},
        'loss': {'mse_weight': 0.0, 'ssim_weight': 0.2, 'fft_weight': 0.0,
                 'lab_weight': 0.0, 'lpips_weight': 0.0, 'tv_weight': 0.0,
                 'photo_weight': 0.0, 'll_color_weight': 0.0, 'r_lf_weight': 0.0},
    },
    'WA+Attn+HVIWave': {
        'model': {'use_hvi_stem': True, 'use_axial_attn': True, 'use_wave_skip': True, 'use_phy_head': False},
        'loss': {'mse_weight': 0.0, 'ssim_weight': 0.2, 'fft_weight': 0.0,
                 'lab_weight': 0.0, 'lpips_weight': 0.0, 'tv_weight': 0.0,
                 'photo_weight': 0.0, 'll_color_weight': 0.0, 'r_lf_weight': 0.0},
    },
    'WA-Full': {
        'model': {'use_hvi_stem': True, 'use_axial_attn': True, 'use_wave_skip': True, 'use_phy_head': True},
        'loss': {},
    },
}


_V30_LOSS_FULL = {
    'charb_weight': 1.0,
    'mse_weight': 0.15,
    'ssim_weight': 0.25,
    'fft_weight': 0.05,
    'lab_weight': 0.02,
    'lpips_weight': 0.025,
    'lpips_start_epoch': 20,
    'lpips_ramp_epochs': 20,
    'photo_weight': 0.0,
    'll_color_weight': 0.0,
    'r_lf_weight': 0.0,
    'tv_weight': 5e-4,
    'range_weight': 0.01,
    'phvi_weight': 0.0,
    'sphvi_weight': 0.0,
}

_V30_TRAIN = {
    'loss_full': _V30_LOSS_FULL,
    'lr': 3e-4,
    'weight_decay': 1e-4,
    'drop_path': 0.0,
    'cutmix_prob': 0.0,
    'ema_decay': 0.998,
    'betas': (0.9, 0.99),
}

_V30_BASE_MODEL = {
    'use_qkv_dw': False,
    'use_d4_phy': False,
    'drop_path': 0.0,
    'hvi_mode': 'fixed',
    'use_gated_stem': False,
    'use_hvi_wave_skip': False,
    'use_hvi_hf_gate': False,
    'use_hvi_phy_head': False,
    'use_hvi_lca': False,
    'ba_use_color_anchor': True,
    'ba_use_dual_envelope': True,
}

VERSION_DEFAULTS = {
    'v3.0': {
        'model': dict(_V30_BASE_MODEL),
        **_V30_TRAIN,
    },
    'v3.0-rgb': {
        'model': {**_V30_BASE_MODEL, 'hvi_mode': 'none'},
        **_V30_TRAIN,
    },
    'v3.0-stdhvi': {
        'model': {**_V30_BASE_MODEL, 'hvi_mode': 'learnable'},
        **_V30_TRAIN,
    },
    'v3.0-bahvi': {
        'model': {**_V30_BASE_MODEL, 'hvi_mode': 'ba'},
        **_V30_TRAIN,
    },
    'v3.0-bahvi-skip': {
        'model': {
            **_V30_BASE_MODEL,
            'hvi_mode': 'ba',
            'use_gated_stem': True,
            'use_hvi_wave_skip': True,
            'use_hvi_hf_gate': True,
        },
        **_V30_TRAIN,
    },
    'v3.0-bahvi-skip-strict': {
        'model': {
            **_V30_BASE_MODEL,
            'hvi_mode': 'ba',
            'use_gated_stem': True,
            'use_hvi_wave_skip': True,
            'use_hvi_hf_gate': False,
        },
        **_V30_TRAIN,
    },
    'v3.0-bahvi-full': {
        'model': {
            **_V30_BASE_MODEL,
            'hvi_mode': 'ba',
            'use_gated_stem': True,
            'use_hvi_wave_skip': True,
            'use_hvi_hf_gate': True,
            'use_hvi_phy_head': True,
        },
        **_V30_TRAIN,
    },
    'v3.0-hvi-phy': {
        'model': {
            **_V30_BASE_MODEL,
            'hvi_mode': 'fixed',
            'use_hvi_phy_head': True,
        },
        **_V30_TRAIN,
    },
    'v3.0-bahvi-phy': {
        'model': {
            **_V30_BASE_MODEL,
            'hvi_mode': 'ba',
            'use_hvi_phy_head': True,
        },
        **_V30_TRAIN,
    },
    'v3.0-bahvi-full-noanchor': {
        'model': {
            **_V30_BASE_MODEL,
            'hvi_mode': 'ba',
            'use_gated_stem': True,
            'use_hvi_wave_skip': True,
            'use_hvi_hf_gate': True,
            'use_hvi_phy_head': True,
            'ba_use_color_anchor': False,
        },
        **_V30_TRAIN,
    },
    'v3.0-bahvi-full-noenv': {
        'model': {
            **_V30_BASE_MODEL,
            'hvi_mode': 'ba',
            'use_gated_stem': True,
            'use_hvi_wave_skip': True,
            'use_hvi_hf_gate': True,
            'use_hvi_phy_head': True,
            'ba_use_dual_envelope': False,
        },
        **_V30_TRAIN,
    },
    'v3.0-bahvi-full-nohf': {
        'model': {
            **_V30_BASE_MODEL,
            'hvi_mode': 'ba',
            'use_gated_stem': True,
            'use_hvi_wave_skip': True,
            'use_hvi_hf_gate': False,
            'use_hvi_phy_head': True,
        },
        **_V30_TRAIN,
    },
    'v3.0-bahvi-full-stemonly': {
        'model': {
            **_V30_BASE_MODEL,
            'hvi_mode': 'ba',
            'use_gated_stem': True,
            'use_hvi_wave_skip': False,
            'use_hvi_hf_gate': False,
            'use_hvi_phy_head': True,
        },
        **_V30_TRAIN,
    },
    'v3.0-bghvi-noenv': {
        'model': {
            **_V30_BASE_MODEL,
            'hvi_mode': 'ba',
            'use_gated_stem': True,
            'use_hvi_wave_skip': True,
            'use_hvi_hf_gate': True,
            'use_hvi_phy_head': True,
            'ba_use_color_anchor': False,
            'ba_use_dual_envelope': False,
        },
        **_V30_TRAIN,
    },
    'v3.0-bghvi-nophy': {
        'model': {
            **_V30_BASE_MODEL,
            'hvi_mode': 'ba',
            'use_gated_stem': True,
            'use_hvi_wave_skip': True,
            'use_hvi_hf_gate': True,
            'use_hvi_phy_head': False,
            'ba_use_color_anchor': False,
        },
        **_V30_TRAIN,
    },
    'v3.0-bghvi-stemonly': {
        'model': {
            **_V30_BASE_MODEL,
            'hvi_mode': 'ba',
            'use_gated_stem': True,
            'use_hvi_wave_skip': False,
            'use_hvi_hf_gate': False,
            'use_hvi_phy_head': True,
            'ba_use_color_anchor': False,
        },
        **_V30_TRAIN,
    },
    'v3.0-bghvi-nohf': {
        'model': {
            **_V30_BASE_MODEL,
            'hvi_mode': 'ba',
            'use_gated_stem': True,
            'use_hvi_wave_skip': True,
            'use_hvi_hf_gate': False,
            'use_hvi_phy_head': True,
            'ba_use_color_anchor': False,
        },
        **_V30_TRAIN,
    },
    'v3.0-hvi-skip': {
        'model': {
            **_V30_BASE_MODEL,
            'hvi_mode': 'fixed',
            'use_gated_stem': True,
            'use_hvi_wave_skip': True,
            'use_hvi_hf_gate': True,
        },
        **_V30_TRAIN,
    },
    'v3.0-hvi-full': {
        'model': {
            **_V30_BASE_MODEL,
            'hvi_mode': 'fixed',
            'use_gated_stem': True,
            'use_hvi_wave_skip': True,
            'use_hvi_hf_gate': True,
            'use_hvi_phy_head': True,
        },
        **_V30_TRAIN,
    },
    'v3.0-sbahvi': {
        'model': {**_V30_BASE_MODEL, 'hvi_mode': 'sba'},
        **_V30_TRAIN,
    },
    'v3.0-sbahvi-skip': {
        'model': {
            **_V30_BASE_MODEL,
            'hvi_mode': 'sba',
            'use_gated_stem': True,
            'use_hvi_wave_skip': True,
            'use_hvi_hf_gate': True,
        },
        **_V30_TRAIN,
    },
    'v3.0-sbahvi-full': {
        'model': {
            **_V30_BASE_MODEL,
            'hvi_mode': 'sba',
            'use_gated_stem': True,
            'use_hvi_wave_skip': True,
            'use_hvi_hf_gate': True,
            'use_hvi_phy_head': True,
        },
        **_V30_TRAIN,
    },
    'v3.0-ba2hvi-full': {
        'model': {
            **_V30_BASE_MODEL,
            'hvi_mode': 'ba2',
            'use_gated_stem': True,
            'use_hvi_wave_skip': True,
            'use_hvi_hf_gate': True,
            'use_hvi_phy_head': True,
            'drop_path': 0.05,
        },
        **_V30_TRAIN,
        'drop_path': 0.05,
    },
    'v3.0-ba2hvi-lca': {
        'model': {
            **_V30_BASE_MODEL,
            'hvi_mode': 'ba2',
            'use_gated_stem': True,
            'use_hvi_wave_skip': True,
            'use_hvi_hf_gate': True,
            'use_hvi_phy_head': True,
            'use_hvi_lca': True,
            'drop_path': 0.05,
        },
        **_V30_TRAIN,
        'drop_path': 0.05,
    },
    'v3.0-bahvi-lca': {
        'model': {
            **_V30_BASE_MODEL,
            'hvi_mode': 'ba',
            'use_gated_stem': True,
            'use_hvi_wave_skip': True,
            'use_hvi_hf_gate': True,
            'use_hvi_phy_head': True,
            'use_hvi_lca': True,
            'drop_path': 0.0,
        },
        **_V30_TRAIN,
    },
    'v3.1': {
        'model': {**_V30_BASE_MODEL, 'use_qkv_dw': True, 'use_d4_phy': True, 'drop_path': 0.10},
        'loss_full': {},
        'lr': 2.5e-4,
        'weight_decay': 1e-3,
        'drop_path': 0.10,
        'cutmix_prob': 0.25,
        'ema_decay': 0.999,
        'betas': (0.9, 0.999),
    },
}


# WA-Full ladder: no-tv -> six -> five -> trio-lab -> trio -> pair -> pixel.
REDUCED_TERMS = {
    'six': ('tv', 'range'),
    'five': ('tv', 'range', 'fft'),
    'pair': ('tv', 'range', 'fft', 'mse', 'lab', 'lpips'),
    'pixel': ('tv', 'range', 'fft', 'mse', 'lab', 'lpips', 'ssim'),
}
LOSS_PRESETS = (
    'original', 'no-tv', 'compact', 'trio', 'trio-strong',
    'trio-lab', 'trio-phvi', 'trio-lab-phvi', 'trio-sphvi', 'trio-lab-sphvi', *REDUCED_TERMS,
)


def default_loss(version: str, arm: str) -> str:
    return 'no-tv' if version.startswith('v3.0') and arm == 'WA-Full' else 'original'


def resolve_version_preset(
    version: str,
    arm: str,
    drop_path: float | None = None,
    loss: str | None = None,
) -> tuple[ModelV3Config, LossV3Config, dict]:
    if loss is None:
        loss = default_loss(version, arm)
    vcfg = VERSION_DEFAULTS[version]
    preset = ARM_PRESETS[arm]
    model_kw = {**vcfg['model'], **preset['model']}
    dp = vcfg['drop_path'] if drop_path is None else float(drop_path)
    model_kw['drop_path'] = dp if model_kw.get('use_axial_attn', False) else 0.0
    loss_kw = dict(vcfg['loss_full']) if arm == 'WA-Full' else dict(preset['loss'])
    if loss != 'original':
        if not version.startswith('v3.0') or (arm != 'WA-Full' and loss != 'no-tv'):
            raise ValueError('Only the shared no-tv objective supports non-Full v3.0 arms')
        if loss == 'no-tv':
            loss_kw = dict(vcfg['loss_full'], tv_weight=0.0)
        elif loss in REDUCED_TERMS:
            for term in REDUCED_TERMS[loss]:
                loss_kw[term + '_weight'] = 0.
        elif loss in (
            'compact', 'trio', 'trio-strong', 'trio-lab',
            'trio-phvi', 'trio-lab-phvi', 'trio-sphvi', 'trio-lab-sphvi',
        ):
            # 'compact' is the older raw-output experiment. The new variants
            # supervise the same bounded RGB image that is used at inference.
            loss_kw.update(mse_weight=0., fft_weight=0., lab_weight=0., phvi_weight=0., sphvi_weight=0.,
                           tv_weight=0., range_weight=0., charb_on_raw=loss == 'compact')
            if loss == 'trio-strong':
                loss_kw.update(ssim_weight=0.4, lpips_weight=0.04)
            elif loss == 'trio-lab':
                loss_kw.update(lab_weight=0.02)
            elif loss == 'trio-phvi':
                loss_kw.update(phvi_weight=0.02)
            elif loss == 'trio-lab-phvi':
                loss_kw.update(lab_weight=0.02, phvi_weight=0.02)
            elif loss == 'trio-sphvi':
                loss_kw.update(sphvi_weight=0.02)
            elif loss == 'trio-lab-sphvi':
                loss_kw.update(lab_weight=0.02, sphvi_weight=0.02)
        else:
            raise ValueError(f'Unknown loss preset: {loss}')
    return ModelV3Config(**model_kw), LossV3Config(**loss_kw), vcfg


def apply_cutmix(
    x: torch.Tensor,
    y: torch.Tensor,
    prob: float,
    max_area: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Paired rectangular CutMix (zero interpolation/blur)."""
    if prob <= 0.0 or x.shape[0] < 2 or random.random() >= prob:
        return x, y
    _, _, h, w = x.shape
    area = random.uniform(0.06, max_area) * h * w
    aspect = random.uniform(0.5, 2.0)
    rh = max(8, min(h, int(round(math.sqrt(area / aspect)))))
    rw = max(8, min(w, int(round(math.sqrt(area * aspect)))))
    y0 = random.randint(0, h - rh)
    x0 = random.randint(0, w - rw)
    x_mix = x.clone()
    y_mix = y.clone()
    x_mix[..., y0:y0 + rh, x0:x0 + rw] = x.roll(1, 0)[..., y0:y0 + rh, x0:x0 + rw]
    y_mix[..., y0:y0 + rh, x0:x0 + rw] = y.roll(1, 0)[..., y0:y0 + rh, x0:x0 + rw]
    return x_mix, y_mix


def atomic_torch(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, path)


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.998):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        src_p = dict(model.named_parameters())
        for k, p in self.model.named_parameters():
            p.lerp_(src_p[k].detach(), 1.0 - d)
        src_b = dict(model.named_buffers())
        for k, b in self.model.named_buffers():
            b.copy_(src_b[k].detach())
        self.model.eval()

    def state_dict(self):
        return {'model': self.model.state_dict(), 'decay': self.decay, 'updates': self.updates}

    def load_state_dict(self, state):
        self.model.load_state_dict(state['model'], strict=True)
        self.decay = state['decay']
        self.updates = state['updates']
        self.model.eval().requires_grad_(False)


def update_lr(optimizer, progress: float, total_epochs: int, warmup: int = 5, min_ratio: float = 0.02):
    if progress < warmup:
        factor = max(1e-3, progress / max(1, warmup))
    else:
        t = min(1.0, (progress - warmup) / max(1, total_epochs - warmup))
        factor = min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * t))
    for g in optimizer.param_groups:
        g['lr'] = g['base_lr'] * factor


@torch.inference_mode()
def evaluate_loader(model: torch.nn.Module, loader: DataLoader, evaluator: EvaluatorV3) -> dict[str, float]:
    model.eval()
    acc: dict[str, list[float]] = {}
    for batch in loader:
        x = batch['input'].cuda(non_blocking=True)
        y = batch['target'].cuda(non_blocking=True)
        pred = model(x, aux=False).float().clamp(0.0, 1.0)
        scores = evaluator.score_batch(pred, y)
        for k, vals in scores.items():
            acc.setdefault(k, []).extend(vals)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def capture_train_graph(
    model: torch.nn.Module,
    criterion: DualDomainLoss,
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    grad_accum: int,
    amp: bool,
):
    static_x = torch.rand(batch_size, 3, 256, 256, device='cuda', dtype=torch.float32)
    static_y = torch.rand(batch_size, 3, 256, 256, device='cuda', dtype=torch.float32)
    static_lpips = torch.tensor(0.0, device='cuda', dtype=torch.float32)
    inv_accum = 1.0 / max(1, grad_accum)

    model.train()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            optimizer.zero_grad(set_to_none=False)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=amp):
                out_dict = model(static_x, aux=True)
            loss, _ = criterion(out_dict, static_y, static_lpips)
            (loss * inv_accum).backward()
    torch.cuda.current_stream().wait_stream(s)

    optimizer.zero_grad(set_to_none=False)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=amp):
            out_dict = model(static_x, aux=True)
        loss, static_stats = criterion(out_dict, static_y, static_lpips)
        (loss * inv_accum).backward()

    return graph, static_x, static_y, static_lpips, static_stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--version', default='v3.0', choices=list(VERSION_DEFAULTS.keys()))
    p.add_argument('--loss', choices=LOSS_PRESETS,
                   help='New v3.0 WA-Full runs default to no-tv. Set no-tv explicitly for matched ablations.')
    p.add_argument('--defer-test', action='store_true',
                   help='Skip test inference until the loss is selected. Then run eval_v3.py.')
    p.add_argument('--weighting', choices=['fixed', 'adaptive'],
                   help='Adjust the v3.0 loss coefficients from past training losses.')
    p.add_argument('--domain', required=True, choices=['UIEB', 'UFO-120', 'EUVP-s', 'LSUI', 'EUVP-d'])
    p.add_argument('--arm', default='WA-Full', choices=list(ARM_PRESETS.keys()))
    p.add_argument('--manifest-dir', type=Path, default=Path(__file__).resolve().parent.parent / 'manifests_v3')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=120)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--grad-accum', type=int, default=2)
    p.add_argument('--lr', type=float, default=None)
    p.add_argument('--weight-decay', type=float, default=None)
    p.add_argument('--eval-every', type=int, default=None)
    p.add_argument('--drop-path', type=float, default=None)
    p.add_argument('--cutmix-prob', type=float, default=None)
    p.add_argument('--cutmix-stop-ratio', type=float, default=0.75)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--cudagraph', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()

    if args.eval_every is None:
        args.eval_every = 10 if args.version.startswith('v3.0') else 5
    config_path = args.output / 'config.json'
    if config_path.is_file():
        prior = json.loads(config_path.read_bytes())
        if args.resume and args.loss is None:
            args.loss = prior.get('loss_preset', 'original')
    if args.loss is None:
        args.loss = default_loss(args.version, args.arm)
    if args.weighting is None:
        args.weighting = prior.get('weighting','fixed') if config_path.is_file() and args.resume else 'fixed'
    adaptive = args.weighting == 'adaptive'
    if adaptive and (args.version!='v3.0' or args.arm!='WA-Full' or
                     args.loss not in ('no-tv','six','five','trio-lab','trio','pair')):
        p.error('Adaptive weighting requires a supported v3.0 WA-Full loss with 2 to 7 terms.')
    if config_path.is_file():
        if prior.get('weighting','fixed') != args.weighting:
            raise ValueError('Output belongs to a different weighting policy')
        if (prior.get('version', 'v3.1'), prior['arm'], prior.get('loss_preset', 'original')) != (
                args.version, args.arm, args.loss):
            raise ValueError('Output belongs to a different version, arm or loss. Choose a new --output.')
    elif args.resume and (args.output / 'last.pt').exists():
        raise ValueError('Missing config.json for resume')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True

    mcfg, lcfg, vcfg = resolve_version_preset(args.version, args.arm, args.drop_path, args.loss)
    lr = vcfg['lr'] if args.lr is None else float(args.lr)
    weight_decay = vcfg['weight_decay'] if args.weight_decay is None else float(args.weight_decay)
    cutmix_prob = vcfg['cutmix_prob'] if args.cutmix_prob is None else float(args.cutmix_prob)
    drop_path = mcfg.drop_path

    domain_dir = args.manifest_dir / args.domain
    scaled = args.domain == 'UFO-120'
    train_ds = ManifestDataset256(domain_dir / 'train.csv', augment=True, allow_scaled_pair=scaled, seed=args.seed)
    val_ds = ManifestDataset256(domain_dir / 'val.csv', augment=False, allow_scaled_pair=scaled, seed=args.seed)
    test_ds = ManifestDataset256(domain_dir / 'test.csv', augment=False, allow_scaled_pair=scaled,
                                 seed=args.seed, cache_in_ram=not args.defer_test)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=args.cudagraph,
        num_workers=0,
        pin_memory=True,
    )
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)

    model = build_v3_model(mcfg).cuda()
    eff = profile_efficiency(model, 'cuda', 256)
    ema = EMA(model, decay=vcfg['ema_decay'])
    optimizer = torch.optim.AdamW(
        [{'params': model.parameters(), 'lr': lr, 'base_lr': lr}],
        weight_decay=weight_decay,
        betas=vcfg['betas'],
        fused=True,
    )
    if args.loss in ('pair', 'pixel'):
        # Match the CPU RNG state before train-loader shuffling. The larger
        # objectives also initialize VGG here. Never use it in the reduced loss.
        from dataclasses import replace
        placeholder = DualDomainLoss(replace(lcfg, lpips_weight=.025))
        del placeholder
    criterion = DualDomainLoss(lcfg, adaptive=adaptive).cuda()
    if adaptive:
        criterion.set_weights(relative_weights(asdict(lcfg), [], 0.))
    evaluator = EvaluatorV3('cuda')

    out = args.output.resolve()
    cfg_record = {
        'version': args.version,
        'loss_preset': args.loss,
        'weighting': args.weighting,
        'eval_every': args.eval_every,
        'domain': args.domain,
        'arm': args.arm,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'grad_accum': args.grad_accum,
        'lr': lr,
        'weight_decay': weight_decay,
        'drop_path': drop_path,
        'cutmix_prob': cutmix_prob,
        'cutmix_stop_ratio': args.cutmix_stop_ratio,
        'seed': args.seed,
        'amp': args.amp,
        'cudagraph': args.cudagraph,
        'model_config': asdict(mcfg),
        'loss_config': asdict(lcfg),
        'efficiency': eff,
        'counts': {'train': len(train_ds), 'val': len(val_ds), 'test': len(test_ds)},
        'manifest_sha256': {
            s: sha256(domain_dir / f'{s}.csv') for s in ('train', 'val', 'test')
        },
    }

    start_epoch = 1
    train_log: list[dict] = []
    val_history: list[dict] = []

    if args.resume and (out / 'last.pt').is_file():
        ckpt = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(ckpt['model'])
        ema.load_state_dict(ckpt['ema'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch'] + 1
        train_log = ckpt['train_log']
        val_history = ckpt['val_history']
        print(f'Resuming {args.domain}/{args.arm} from epoch {start_epoch}')
    else:
        out.mkdir(parents=True, exist_ok=True)
        (out / 'candidates').mkdir(exist_ok=True)
        atomic_json(cfg_record, out / 'config.json')

    print(
        f'[{args.domain} | {args.arm}] params={eff["params_M"]}M, GFLOPs={eff["gflops_256"]}, '
        f'cg_lat={eff["cudagraph_ms_fp32_b1"]}ms | train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}',
        flush=True,
    )

    grad_accum = max(1, args.grad_accum)
    steps_per_epoch = max(1, len(train_loader))

    cg_bundle = None
    if args.cudagraph:
        cg_bundle = capture_train_graph(
            model, criterion, optimizer, args.batch_size, grad_accum, args.amp
        )

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        lp_scale = criterion.lpips_scale_for_epoch(epoch)
        if adaptive:
            weights = relative_weights(asdict(lcfg), train_log, lp_scale)
            criterion.set_weights(weights)
        gpu_totals: dict[str, torch.Tensor] = {}
        seen = 0
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=False)

        use_cutmix = cutmix_prob > 0.0 and epoch <= int(args.epochs * args.cutmix_stop_ratio)
        if cg_bundle is not None:
            graph, static_x, static_y, static_lpips, static_stats = cg_bundle
            static_lpips.fill_(lp_scale)
            for step, batch in enumerate(train_loader):
                x = batch['input'].cuda(non_blocking=True)
                y = batch['target'].cuda(non_blocking=True)
                if use_cutmix:
                    x, y = apply_cutmix(x, y, cutmix_prob)
                static_x.copy_(x)
                static_y.copy_(y)
                graph.replay()

                bs = x.shape[0]
                seen += bs
                for k, v in static_stats.items():
                    if k not in gpu_totals:
                        gpu_totals[k] = v * bs
                    else:
                        gpu_totals[k] += v * bs

                if ((step + 1) % grad_accum == 0) or ((step + 1) == steps_per_epoch):
                    update_lr(optimizer, (epoch - 1) + (step + 1) / steps_per_epoch, args.epochs)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=False)
                    ema.update(model)
        else:
            for step, batch in enumerate(train_loader):
                x = batch['input'].cuda(non_blocking=True)
                y = batch['target'].cuda(non_blocking=True)
                if use_cutmix:
                    x, y = apply_cutmix(x, y, cutmix_prob)
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=args.amp):
                    out_dict = model(x, aux=True)
                loss, stats = criterion(out_dict, y, lp_scale)
                (loss / grad_accum).backward()

                bs = x.shape[0]
                seen += bs
                for k, v in stats.items():
                    if k not in gpu_totals:
                        gpu_totals[k] = v * bs
                    else:
                        gpu_totals[k] += v * bs

                if ((step + 1) % grad_accum == 0) or ((step + 1) == steps_per_epoch):
                    update_lr(optimizer, (epoch - 1) + (step + 1) / steps_per_epoch, args.epochs)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=False)
                    ema.update(model)

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        loss_val = float(gpu_totals['loss'].item()) / max(1, seen)
        if not math.isfinite(loss_val):
            raise FloatingPointError(f'Non-finite loss at epoch {epoch}: {loss_val}')

        row = {
            'epoch': epoch,
            **{k: round(float(v.item()) / max(1, seen), 6) for k, v in gpu_totals.items()},
            'sec': round(dt, 2),
            'vram_MB': round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        }
        if adaptive:
            row['weights'] = weights
            check = sum(v*row[k] for k,v in weights.items())
            if abs(check - row['loss']) > 1e-5:
                raise RuntimeError(f'Adaptive coefficients did not take effect at epoch {epoch}')
        train_log.append(row)

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            scores = evaluate_loader(ema.model, val_loader, evaluator)
            cand_rel = f'candidates/epoch_{epoch:04d}.pt'
            atomic_torch(
                {
                    'epoch': epoch,
                    'loss_preset': args.loss,
                    'weighting': args.weighting,
                    'domain': args.domain,
                    'arm': args.arm,
                    'model_config': asdict(mcfg),
                    'weights': ema.model.state_dict(),
                    'val': scores,
                },
                out / cand_rel,
            )
            val_history.append({'epoch': epoch, 'val': scores, 'path': cand_rel})
            print(
                f'E{epoch:03d} ({dt:.1f}s) loss={row["loss"]:.4f} | '
                f'VAL PSNR={scores["PSNR"]:.4f} SSIM={scores["SSIM"]:.5f} '
                f'LPIPS={scores["LPIPS"]:.5f} MSE255={scores["MSE_255"]:.2f}',
                flush=True,
            )
        elif epoch == 1 or epoch % 20 == 0:
            print(f'E{epoch:03d} ({dt:.1f}s) loss={row["loss"]:.4f}', flush=True)

        atomic_torch(
            {
                'epoch': epoch,
                'model': model.state_dict(),
                'ema': ema.state_dict(),
                'optimizer': optimizer.state_dict(),
                'train_log': train_log,
                'val_history': val_history,
            },
            out / 'last.pt',
        )
        atomic_json(train_log, out / 'train_history.json')
        atomic_json(val_history, out / 'val_history.json')

    min_ep = (lcfg.lpips_start_epoch + lcfg.lpips_ramp_epochs
              if lcfg.lpips_weight > 0 or args.loss in ('pair', 'pixel') else 1)
    eligible = [r for r in val_history if r['epoch'] >= min_ep] or val_history
    chosen = select_best_epoch(eligible, psnr_tolerance=0.15)
    best_psnr_row = max(eligible, key=lambda r: r['val']['PSNR'])

    shutil.copyfile(out / chosen['path'], out / 'best.pt')
    shutil.copyfile(out / best_psnr_row['path'], out / 'best_psnr.pt')

    test_scores = None
    if not args.defer_test:
        best_ckpt = torch.load(out / 'best.pt', map_location='cpu', weights_only=False)
        eval_model = build_v3_model(best_ckpt['model_config']).cuda().eval().requires_grad_(False)
        eval_model.load_state_dict(best_ckpt['weights'], strict=True)
        test_scores = evaluate_loader(eval_model, test_loader, evaluator)

    summary = {
        'domain': args.domain,
        'arm': args.arm,
        'selected_epoch': chosen['epoch'],
        'val': chosen['val'],
        'test': test_scores,
        'best_psnr_epoch': best_psnr_row['epoch'],
        'best_psnr_val': best_psnr_row['val'],
        'efficiency': eff,
    }
    atomic_json(summary, out / 'summary.json')
    (out / 'COMPLETE').write_text(str(args.epochs), encoding='utf-8')
    if args.defer_test:
        print(f'DONE [{args.domain} | {args.arm}] sel@E{chosen["epoch"]}, test deferred')
        return
    print(
        f'DONE [{args.domain} | {args.arm}] sel@E{chosen["epoch"]} -> '
        f'TEST PSNR={test_scores["PSNR"]:.4f} SSIM={test_scores["SSIM"]:.5f} '
        f'LPIPS={test_scores["LPIPS"]:.5f} MSE255={test_scores["MSE_255"]:.2f}',
        flush=True,
    )


if __name__ == '__main__':
    main()
