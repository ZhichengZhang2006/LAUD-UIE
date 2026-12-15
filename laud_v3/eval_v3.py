"""Standalone FP32 batch=1 evaluator for LAUD-UIE 3.0 checkpoints."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_v3 import ManifestDataset256, sha256
from metrics_v3 import EvaluatorV3, profile_efficiency
from model_v3 import build_v3_model


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--domain', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--save-images', type=int, default=0, help='Save first N test images')
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')

    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model = build_v3_model(ckpt['model_config']).cuda().eval().requires_grad_(False)
    model.load_state_dict(ckpt['weights'], strict=True)
    eff = profile_efficiency(model, 'cuda', 256)

    ds = ManifestDataset256(
        args.manifest,
        augment=False,
        allow_scaled_pair=(args.domain == 'UFO-120'),
        cache_in_ram=False,
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    evaluator = EvaluatorV3('cuda')
    extra_quality = args.domain in ('EUVP-s', 'EUVP-d')
    if extra_quality:
        from underwater_metrics_v3 import score_underwater

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for idx, batch in enumerate(loader):
        x = batch['input'].cuda()
        y = batch['target'].cuda()
        pred = model(x, aux=False).float().clamp(0.0, 1.0)
        sc = evaluator.score_batch(pred, y)
        row = {'id': batch['id'][0], **{k: float(v[0]) for k, v in sc.items()}}
        if extra_quality:
            row.update(score_underwater(pred[0].permute(1, 2, 0).cpu().numpy()))
            raw = score_underwater(batch['input'][0].permute(1, 2, 0).numpy())
            row.update({'input_' + key: value for key, value in raw.items()})
        records.append(row)
        if idx < args.save_images:
            img_dir = out / 'images'
            img_dir.mkdir(exist_ok=True)
            arr = (pred[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            Image.fromarray(arr).save(img_dir / f'{row["id"]}.png')

    means = {k: float(np.mean([r[k] for r in records])) for k in records[0] if k != 'id'}
    report = {
        'domain': args.domain,
        'arm': ckpt.get('arm', 'V3-Full'),
        'selected_epoch': ckpt.get('epoch'),
        'n': len(records),
        'metrics': means,
        'efficiency': eff,
        'checkpoint_sha256': sha256(args.checkpoint),
        'manifest_sha256': sha256(args.manifest),
        'precision': 'FP32',
        'batch_size': 1,
    }
    (out / 'per_image.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    (out / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
