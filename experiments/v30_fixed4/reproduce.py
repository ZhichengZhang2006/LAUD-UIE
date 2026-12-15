"""Verify or evaluate the five released fixed-four checkpoints. No training."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / 'weights/fixed4'
PROTOCOL = json.loads((WEIGHTS / 'protocol.json').read_bytes())
REPORT = ROOT / 'reports/fixed4_v30'
sys.path.insert(0, str(ROOT / 'laud_v3'))


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Checksum mismatch for {path}')


def check(domains, check_images):
    import torch
    from model_v3 import build_v3_model

    loaded = set()
    for domain in domains:
        spec = PROTOCOL[domain]
        src = spec['source']
        paired = PROTOCOL[src]
        ckpt = WEIGHTS / (src + '.pt')
        if src not in loaded:
            verify(ckpt, paired['sha256'])
            state = torch.load(ckpt, map_location='cpu', weights_only=True)
            if state['domain'] != src or state['epoch'] != paired['epoch'] or state['arm'] != 'WA-Full':
                raise ValueError(f'Checkpoint metadata mismatch for {src}')
            model = build_v3_model(state['model_config'])
            model.load_state_dict(state['weights'], strict=True)
            if sum(p.numel() for p in model.parameters()) != 1872743:
                raise ValueError('Unexpected model size')
            loaded.add(src)
        for split, digest in spec['splits'].items():
            f = ROOT / 'manifests_v3' / domain / (split + '.csv')
            verify(f, digest)
            with f.open(encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.DictReader(stream))
            if len(rows) != spec['counts'][split]:
                raise ValueError(f'Row count mismatch for {f}')
            if check_images and split == 'test':
                for row in rows:
                    for key in ('input', 'target'):
                        if row.get(key) and not (f.parent / row[key]).is_file():
                            raise FileNotFoundError((f.parent / row[key]).resolve())
        print(f"Verified {domain}: {spec['counts']['test']} test images, {src} E{paired['epoch']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--domain', nargs='+', choices=list(PROTOCOL), default=list(PROTOCOL))
    parser.add_argument('--verify-only', action='store_true', help='Validate packaged files on CPU without images')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs_v3/reproduce_fixed4')
    parser.add_argument('--save-images', type=int, default=0)
    args = parser.parse_args()
    check(args.domain, not args.verify_only)
    if args.verify_only:
        return
    out = args.output.resolve()
    if out == REPORT or REPORT in out.parents:
        parser.error('Choose a new output directory outside the published report.')
    for domain in args.domain:
        src = PROTOCOL[domain]['source']
        evaluator = 'eval_v3.py' if src == domain else 'eval_nr_v3.py'
        subprocess.run([sys.executable, str(ROOT / 'laud_v3' / evaluator), '--domain', domain,
                        '--checkpoint', str(WEIGHTS / (src + '.pt')),
                        '--manifest', str(ROOT / 'manifests_v3' / domain / 'test.csv'),
                        '--output', str(out / domain), '--save-images', str(args.save_images)], check=True)


if __name__ == '__main__':
    main()
