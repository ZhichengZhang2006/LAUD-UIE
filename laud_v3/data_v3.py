"""Fast exact-FOV 256x256 RAM-cached dataset with lossless D4 symmetry augmentation."""
from __future__ import annotations

import csv
import hashlib
import random
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_manifest(path: str | Path) -> list[dict]:
    path = Path(path).resolve()
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    out = []
    for row in rows:
        in_p = (path.parent / row['input']).resolve()
        gt_p = (path.parent / row['target']).resolve()
        if not in_p.is_file() or not gt_p.is_file():
            raise FileNotFoundError(f'Missing pair: {in_p} / {gt_p}')
        out.append({'id': row['id'], 'input': str(in_p), 'target': str(gt_p)})
    if not out:
        raise ValueError(f'Empty manifest: {path}')
    return out


class ManifestDataset256(Dataset):
    """Exact 256x256 PIL bilinear RAM cache (zero train/test FOV mismatch)."""

    def __init__(
        self,
        manifest_path: str | Path,
        augment: bool = False,
        allow_scaled_pair: bool = False,
        seed: int = 42,
        cache_in_ram: bool = True,
    ):
        self.rows = read_manifest(manifest_path)
        self.augment = augment
        self.allow_scaled_pair = allow_scaled_pair
        self.rng = random.Random(seed)
        self.cache_in_ram = cache_in_ram
        self.inputs: list[np.ndarray] | None = None
        self.targets: list[np.ndarray] | None = None
        if cache_in_ram:
            ins, gts = [], []
            for row in self.rows:
                x_arr, y_arr = self._load_pair_uint8(row)
                ins.append(x_arr)
                gts.append(y_arr)
            self.inputs = ins
            self.targets = gts

    def _load_pair_uint8(self, row: dict) -> tuple[np.ndarray, np.ndarray]:
        with Image.open(row['input']) as im_in, Image.open(row['target']) as im_gt:
            im_in = im_in.convert('RGB')
            im_gt = im_gt.convert('RGB')
            if im_in.size != im_gt.size:
                r0 = im_in.width / im_in.height
                r1 = im_gt.width / im_gt.height
                if not self.allow_scaled_pair or abs(r0 - r1) > 1e-3:
                    raise ValueError(f'Unaligned dimensions for {row["id"]}: {im_in.size} vs {im_gt.size}')
            im_in = im_in.resize((256, 256), Image.Resampling.BILINEAR)
            im_gt = im_gt.resize((256, 256), Image.Resampling.BILINEAR)
            x_arr = np.asarray(im_in, dtype=np.uint8).transpose(2, 0, 1).copy()
            y_arr = np.asarray(im_gt, dtype=np.uint8).transpose(2, 0, 1).copy()
            return x_arr, y_arr

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        if self.inputs is not None and self.targets is not None:
            xa, ya = self.inputs[idx], self.targets[idx]
        else:
            xa, ya = self._load_pair_uint8(self.rows[idx])

        x = torch.from_numpy(xa).float().div_(255.0)
        y = torch.from_numpy(ya).float().div_(255.0)

        if self.augment:
            k = self.rng.randrange(4)
            if k:
                x = torch.rot90(x, k, (-2, -1))
                y = torch.rot90(y, k, (-2, -1))
            if self.rng.random() < 0.5:
                x = x.flip(-1)
                y = y.flip(-1)
            if self.rng.random() < 0.5:
                x = x.flip(-2)
                y = y.flip(-2)
            x = x.contiguous()
            y = y.contiguous()

        return {'id': self.rows[idx]['id'], 'input': x, 'target': y}
