"""Create leak-free SHA-256 deduplicated local CSV manifests for the 5 paired UIE datasets."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}

DATASET_DIRS = {
    'UIEB': 'UIEB',
    'UFO-120': 'UFO-120',
    'EUVP-s': 'EUVP-Scene',
    'LSUI': 'LSUI',
    'EUVP-d': 'EUVP-Dark',
}

NR_DATASET_DIRS = {
    'C60': 'Challenging-60',
    'U45': 'U45',
    'EUVP': 'EUVP',
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def collect_split_pairs(split_dir: Path) -> list[dict]:
    def index_folder(folder: Path) -> dict[str, Path]:
        if not folder.is_dir():
            raise FileNotFoundError(f'Missing folder: {folder}')
        files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
        by_stem = {p.stem: p for p in files}
        if len(by_stem) != len(files):
            raise ValueError(f'Duplicate filename stems in {folder}')
        return by_stem

    inputs = index_folder(split_dir / 'input')
    targets = index_folder(split_dir / 'GT')
    if not inputs or inputs.keys() != targets.keys():
        missing_gt = sorted(inputs.keys() - targets.keys())[:5]
        missing_in = sorted(targets.keys() - inputs.keys())[:5]
        raise ValueError(
            f'Unmatched input/GT pairs in {split_dir}: '
            f'missing_gt={missing_gt}, missing_in={missing_in}'
        )
    return [
        {'id': stem, 'input_path': inputs[stem], 'target_path': targets[stem]}
        for stem in sorted(inputs.keys())
    ]


def build_manifests(root: Path, out_dir: Path) -> dict:
    root = root.resolve()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    inventory: dict[str, dict] = {}

    for domain, folder_name in DATASET_DIRS.items():
        dataset_root = root / folder_name
        if not dataset_root.is_dir():
            raise FileNotFoundError(f'Missing dataset directory: {dataset_root}')

        reserved_tokens: dict[tuple, tuple[str, str]] = {}
        hash_cache: dict[Path, str] = {}
        domain_out = out_dir / domain
        domain_out.mkdir(parents=True, exist_ok=True)
        domain_report: dict[str, dict] = {}

        # Protect test first, then val, then train.
        for split, protected in (('test', True), ('val', False), ('train', False)):
            raw_rows = collect_split_pairs(dataset_root / split)
            kept_rows = []
            excluded = []
            csv_path = domain_out / f'{split}.csv'

            for row in raw_rows:
                in_p = row['input_path'].resolve()
                gt_p = row['target_path'].resolve()
                if in_p not in hash_cache:
                    hash_cache[in_p] = sha256_file(in_p)
                if gt_p not in hash_cache:
                    hash_cache[gt_p] = sha256_file(gt_p)

                tokens = [
                    ('id', row['id']),
                    ('bytes', hash_cache[in_p]),
                    ('bytes', hash_cache[gt_p]),
                ]
                conflicts = [
                    (*reserved_tokens[t], t[0], t[1][:16])
                    for t in tokens
                    if t in reserved_tokens and reserved_tokens[t][0] != split
                ]
                if conflicts:
                    if protected:
                        raise ValueError(f'{domain}/{split} conflict: {row["id"]} -> {conflicts}')
                    excluded.append({'id': row['id'], 'conflicts': conflicts})
                    continue

                for t in tokens:
                    reserved_tokens.setdefault(t, (split, row['id']))

                rel_in = os.path.relpath(in_p, csv_path.parent).replace('\\', '/')
                rel_gt = os.path.relpath(gt_p, csv_path.parent).replace('\\', '/')
                kept_rows.append({'id': row['id'], 'input': rel_in, 'target': rel_gt})

            with csv_path.open('w', encoding='utf-8', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=['id', 'input', 'target'])
                writer.writeheader()
                writer.writerows(kept_rows)

            domain_report[split] = {
                'original': len(raw_rows),
                'kept': len(kept_rows),
                'excluded_count': len(excluded),
                'excluded': excluded[:20],
                'csv': str(csv_path),
                'csv_sha256': sha256_file(csv_path),
            }
            print(f'{domain:8s} {split:5s}: {len(kept_rows):4d}/{len(raw_rows):4d} kept (excluded {len(excluded)})')

        inventory[domain] = domain_report

    for nr_name, folder_name in NR_DATASET_DIRS.items():
        test_folder = root / folder_name / 'test'
        if not test_folder.is_dir():
            continue
        files = sorted(
            [p for p in test_folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES],
            key=lambda p: p.stem,
        )
        if not files:
            continue
        nr_out = out_dir / nr_name
        nr_out.mkdir(parents=True, exist_ok=True)
        csv_path = nr_out / 'test.csv'
        rows = [
            {
                'id': p.stem,
                'input': os.path.relpath(p.resolve(), csv_path.parent).replace('\\', '/'),
            }
            for p in files
        ]
        with csv_path.open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['id', 'input'])
            writer.writeheader()
            writer.writerows(rows)
        inventory[nr_name] = {
            'test': {
                'original': len(rows),
                'kept': len(rows),
                'excluded_count': 0,
                'csv': str(csv_path),
                'csv_sha256': sha256_file(csv_path),
            }
        }
        print(f'{nr_name:8s} test : {len(rows):4d}/{len(rows):4d} kept (NR)')

    inv_path = out_dir / 'inventory.json'
    inv_path.write_text(json.dumps(inventory, indent=2, ensure_ascii=False), encoding='utf-8')
    return inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent.parent / 'manifests_v3')
    args = parser.parse_args()
    build_manifests(args.root, args.output)


if __name__ == '__main__':
    main()
