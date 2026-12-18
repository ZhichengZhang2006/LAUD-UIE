"""FP32 batch=1 evaluation with UIQM, UCIQE, NIQE, MUSIQ and Entropy."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.color import rgb2lab
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_v3 import sha256
from metrics_v3 import profile_efficiency
from model_v3 import build_v3_model
from nr_quality import NRQuality, KEYS, FILES


def _uicm(rgb255: np.ndarray) -> float:
    r, g, b = rgb255[..., 0], rgb255[..., 1], rgb255[..., 2]
    rg = r - g
    yb = 0.5 * (r + g) - b

    def alpha_stats(arr: np.ndarray, alpha: float = 0.1) -> tuple[float, float]:
        s = np.sort(arr.ravel())
        k = int(math.floor(alpha * s.size))
        trimmed = s[k : s.size - k] if s.size > 2 * k else s
        mu = float(np.mean(trimmed))
        var = float(np.mean((trimmed - mu) ** 2))
        return mu, var

    mu_rg, var_rg = alpha_stats(rg)
    mu_yb, var_yb = alpha_stats(yb)
    l_part = math.sqrt(mu_rg ** 2 + mu_yb ** 2)
    r_part = math.sqrt(var_rg + var_yb)
    return float(-0.0268 * l_part + 0.1586 * r_part)


def _sobel_mag(ch: np.ndarray) -> np.ndarray:
    gx = ndimage.sobel(ch, axis=1, mode='reflect')
    gy = ndimage.sobel(ch, axis=0, mode='reflect')
    return np.hypot(gx, gy)


def _uism(rgb255: np.ndarray, block: int = 8) -> float:
    h, w, _ = rgb255.shape
    hb, wb = h // block, w // block
    weights = (0.299, 0.587, 0.114)
    total = 0.0
    for c_idx, weight in enumerate(weights):
        gray_edge = _sobel_mag(rgb255[..., c_idx]) * rgb255[..., c_idx]
        if hb == 0 or wb == 0:
            continue
        blocks = gray_edge[: hb * block, : wb * block].reshape(hb, block, wb, block).transpose(0, 2, 1, 3)
        bmax = blocks.max(axis=(-2, -1))
        bmin = blocks.min(axis=(-2, -1))
        valid = (bmax > 0.0) & (bmin > 0.0) & (bmax > bmin)
        eme_blocks = np.zeros_like(bmax, dtype=np.float64)
        eme_blocks[valid] = 20.0 * np.log(bmax[valid] / (bmin[valid] + 1e-8))
        eme = (2.0 / (hb * wb)) * float(np.sum(eme_blocks))
        total += weight * eme
    return float(total)


def _uiconm(rgb255: np.ndarray, block: int = 8) -> float:
    gray = 0.299 * rgb255[..., 0] + 0.587 * rgb255[..., 1] + 0.114 * rgb255[..., 2]
    h, w = gray.shape
    hb, wb = h // block, w // block
    if hb == 0 or wb == 0:
        return 0.0
    blocks = gray[: hb * block, : wb * block].reshape(hb, block, wb, block).transpose(0, 2, 1, 3)
    bmax = blocks.max(axis=(-2, -1))
    bmin = blocks.min(axis=(-2, -1))
    denom = bmax + bmin
    valid = (denom > 1e-8) & (bmax > bmin)
    top = np.zeros_like(bmax, dtype=np.float64)
    top[valid] = (bmax[valid] - bmin[valid]) / denom[valid]
    log_amee = np.zeros_like(top)
    pos = top > 1e-12
    log_amee[pos] = np.power(top[pos], 1.026) * np.log(top[pos])
    return float(-1.0 * (1.0 / (hb * wb)) * float(np.sum(log_amee)))


def compute_uiqm(rgb01: np.ndarray) -> float:
    """Panetta et al. (IEEE JOE 2016) UIQM on float [0,1] HxWx3 RGB."""
    rgb255 = np.clip(rgb01, 0.0, 1.0).astype(np.float64) * 255.0
    uicm = _uicm(rgb255)
    uism = _uism(rgb255, block=8)
    uiconm = _uiconm(rgb255, block=8)
    return float(0.0282 * uicm + 0.2953 * uism + 3.5753 * uiconm)


def compute_uciqe(rgb01: np.ndarray) -> float:
    """Yang & Sowmya (IEEE TIP 2015) UCIQE on float [0,1] HxWx3 RGB."""
    img = np.clip(rgb01, 0.0, 1.0).astype(np.float64)
    lab = rgb2lab(img)
    l_norm = np.clip(lab[..., 0] / 100.0, 0.0, 1.0)
    chroma = np.hypot(lab[..., 1], lab[..., 2]) / 100.0
    sigma_c = float(np.std(chroma))
    l_flat = np.sort(l_norm.ravel())
    n_p = max(1, int(round(0.01 * l_flat.size)))
    con_l = float(np.mean(l_flat[-n_p:]) - np.mean(l_flat[:n_p]))
    sat = np.clip(chroma / (l_norm + 1e-6), 0.0, 1.0)
    mu_s = float(np.mean(sat))
    return float(0.4680 * sigma_c + 0.2745 * con_l + 0.2576 * mu_s)


def compute_entropy(rgb01: np.ndarray) -> float:
    """8-bit grayscale Shannon entropy on float [0,1] HxWx3 RGB."""
    img = np.clip(rgb01, 0.0, 1.0).astype(np.float64)
    gray_u8 = np.round((0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]) * 255.0).clip(0, 255).astype(np.uint8)
    counts = np.bincount(gray_u8.ravel(), minlength=256).astype(np.float64)
    probs = counts / max(1.0, counts.sum())
    nz = probs[probs > 0]
    return float(-np.sum(nz * np.log2(nz)))


def score_nr_rgb(rgb01: np.ndarray) -> dict[str, float]:
    res = {
        'UIQM': compute_uiqm(rgb01),
        'UCIQE': compute_uciqe(rgb01),
        'Entropy': compute_entropy(rgb01),
    }
    if not all(math.isfinite(v) for v in res.values()):
        raise FloatingPointError(f'Non-finite NR metric: {res}')
    return res


def read_nr_manifest(path: Path) -> list[dict[str, str]]:
    path = path.resolve()
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        p = (path.parent / r['input']).resolve()
        if not p.is_file():
            raise FileNotFoundError(f'Missing NR image: {p}')
        out.append({'id': r['id'], 'input': str(p)})
    if not out:
        raise ValueError(f'Empty NR manifest: {path}')
    return out


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--domain', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--save-images', type=int, default=10)
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')

    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model = build_v3_model(ckpt['model_config']).cuda().eval().requires_grad_(False)
    model.load_state_dict(ckpt['weights'], strict=True)
    eff = profile_efficiency(model, 'cuda', 256)

    rows = read_nr_manifest(args.manifest)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    img_dir = out / 'images'
    if args.save_images > 0:
        img_dir.mkdir(exist_ok=True)

    per_image = []
    quality = NRQuality()
    in_acc = {k: [] for k in KEYS}
    out_acc = {k: [] for k in KEYS}

    for idx, row in enumerate(rows):
        with Image.open(row['input']) as im:
            im256 = im.convert('RGB').resize((256, 256), Image.Resampling.BILINEAR)
            in_rgb = np.asarray(im256, dtype=np.float32) / 255.0
        x = torch.from_numpy(in_rgb.transpose(2, 0, 1).copy()).unsqueeze(0).cuda()
        pred = model(x, aux=False).float().clamp(0.0, 1.0)
        out_rgb = pred[0].permute(1, 2, 0).cpu().numpy()

        in_sc = quality(x, score_nr_rgb)
        out_sc = quality(pred, score_nr_rgb)
        for k in in_acc:
            in_acc[k].append(in_sc[k])
            out_acc[k].append(out_sc[k])
        per_image.append({
            'id': row['id'],
            'input': in_sc,
            'output': out_sc,
        })
        if idx < args.save_images:
            arr = (out_rgb * 255.0).round().clip(0, 255).astype(np.uint8)
            Image.fromarray(arr).save(img_dir / f'{row["id"]}.png')

    in_means = {k: float(np.mean(v)) for k, v in in_acc.items()}
    out_means = {k: float(np.mean(v)) for k, v in out_acc.items()}
    delta = {k: float(out_means[k] - in_means[k]) for k in out_means}

    report = {
        'domain': args.domain,
        'arm': ckpt.get('arm', 'WA-Full'),
        'selected_epoch': ckpt.get('epoch'),
        'source_domain': ckpt.get('domain'),
        'n': len(per_image),
        'input_metrics': in_means,
        'metrics': out_means,
        'delta': delta,
        'efficiency': eff,
        'checkpoint_sha256': sha256(args.checkpoint),
        'manifest_sha256': sha256(args.manifest),
        'precision': 'FP32',
        'batch_size': 1,
        'metric_files': FILES,
        'protocol_note': 'FP32 256x256 PIL bilinear, pre-PNG RGB, pyiqa 0.1.17 niqe (lower) and musiq (KonIQ-10k), 8-bit luminance entropy.',
    }
    (out / 'per_image.json').write_text(json.dumps(per_image, indent=2), encoding='utf-8')
    (out / 'summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(
        f'NR [{args.domain}] n={len(per_image)} | '
        f'UIQM={out_means["UIQM"]:.4f} (in {in_means["UIQM"]:.4f}, {delta["UIQM"]:+.4f}) | '
        f'UCIQE={out_means["UCIQE"]:.5f} (in {in_means["UCIQE"]:.5f}, {delta["UCIQE"]:+.5f}) | '
        f'NIQE={out_means["NIQE"]:.5f} (in {in_means["NIQE"]:.5f}, {delta["NIQE"]:+.5f}) | '
        f'MUSIQ={out_means["MUSIQ"]:.5f} (in {in_means["MUSIQ"]:.5f}, {delta["MUSIQ"]:+.5f}) | '
        f'Entropy={out_means["Entropy"]:.4f} (in {in_means["Entropy"]:.4f}, {delta["Entropy"]:+.4f})',
        flush=True,
    )


if __name__ == '__main__':
    main()
