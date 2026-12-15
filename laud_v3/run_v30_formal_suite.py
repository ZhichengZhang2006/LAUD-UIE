"""Resumable sequential formal runner for remaining 4 paired domains + EUVP NR under locked v3.0."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable
MANIFEST_DIR = ROOT / 'manifests_v3'
RUNS_ROOT = ROOT / 'runs_v3' / 'formal_v30'
REPORTS_DIR = ROOT / 'reports'

SCHEDULE = [
    ('UFO-120', 100),
    ('EUVP-s', 80),
    ('LSUI', 60),
    ('EUVP-d', 45),
]


def run_checked(cmd: list[str]) -> None:
    print('>>>', ' '.join(str(x) for x in cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def rebuild_suite_summary() -> None:
    suite: dict[str, dict] = {'paired': {}, 'nr': {}}

    uieb_sum = ROOT / 'runs_v3' / 'UIEB_wa' / 'WA-Full' / 'summary.json'
    if uieb_sum.is_file():
        suite['paired']['UIEB'] = json.loads(uieb_sum.read_text(encoding='utf-8'))

    for domain, _ in SCHEDULE:
        s_path = RUNS_ROOT / domain / 'WA-Full' / 'summary.json'
        if s_path.is_file():
            data = json.loads(s_path.read_text(encoding='utf-8'))
            suite['paired'][domain] = data
            dst = REPORTS_DIR / f'LAUD_UIE_3.0_v3_{domain}_summary.json'
            shutil.copy2(s_path, dst)

    for nr_name in ('C60', 'U45', 'EUVP'):
        nr_sum = RUNS_ROOT / 'eval_nr' / nr_name / 'summary.json'
        if nr_sum.is_file():
            data = json.loads(nr_sum.read_text(encoding='utf-8'))
            suite['nr'][nr_name] = data
            dst = REPORTS_DIR / f'LAUD_UIE_3.0_v3_NR_{nr_name}_summary.json'
            shutil.copy2(nr_sum, dst)

    out_path = REPORTS_DIR / 'LAUD_UIE_3.0_v3_formal_suite_summary.json'
    out_path.write_text(json.dumps(suite, indent=2, ensure_ascii=False), encoding='utf-8')


def main():
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    train_script = ROOT / 'laud_v3' / 'train_v3.py'
    nr_script = ROOT / 'laud_v3' / 'eval_nr_v3.py'

    for domain, epochs in SCHEDULE:
        out_dir = RUNS_ROOT / domain / 'WA-Full'
        complete_flag = out_dir / 'COMPLETE'
        if not complete_flag.is_file():
            cmd = [
                PYTHON,
                str(train_script),
                '--version', 'v3.0',
                '--loss', 'original',
                '--weighting', 'fixed',
                '--domain', domain,
                '--arm', 'WA-Full',
                '--manifest-dir', str(MANIFEST_DIR),
                '--output', str(out_dir),
                '--epochs', str(epochs),
                '--batch-size', '4',
                '--grad-accum', '2',
                '--eval-every', '10',
                '--seed', '42',
                '--cudagraph',
                '--resume',
            ]
            run_checked(cmd)
        else:
            print(f'SKIP [{domain}] already COMPLETE at {out_dir}', flush=True)

        if domain == 'EUVP-s':
            nr_out = RUNS_ROOT / 'eval_nr' / 'EUVP'
            if not (nr_out / 'summary.json').is_file():
                run_checked([
                    PYTHON,
                    str(nr_script),
                    '--checkpoint', str(out_dir / 'best.pt'),
                    '--manifest', str(MANIFEST_DIR / 'EUVP' / 'test.csv'),
                    '--domain', 'EUVP',
                    '--output', str(nr_out),
                    '--save-images', '10',
                ])
            else:
                print(f'SKIP [NR EUVP] already evaluated at {nr_out}', flush=True)

        rebuild_suite_summary()

    rebuild_suite_summary()
    print('ALL FORMAL V3.0 SUITE DOMAINS COMPLETE.', flush=True)


if __name__ == '__main__':
    main()
