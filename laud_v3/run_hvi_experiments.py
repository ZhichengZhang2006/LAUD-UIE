"""Controlled comparative runner for HVI Upgrade Schemes (A: BA-HVI, B: HVI-WaveSkip, C: BA-HVI Head + PHVI Loss).

Matches the exact fixed4_v30 protocol (256x256 PIL bilinear, D4 aug, seed 42, bs=4, grad_accum=2,
AdamW lr=3e-4, EMA=0.998, 4-term bounded loss, eval every 10 ep, select best >= E40 within 0.15 dB).
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable

# Reference v3.0 fixed4 (trio-lab) official benchmarks (seed 42, weights/fixed4/*.pt)
FIXED4_BASELINE = {
    'UIEB': {'PSNR': 24.6292, 'SSIM': 0.92380, 'LPIPS': 0.12041, 'MSE_255': 388.89, 'params_M': 1.8727, 'gflops_256': 10.6472},
    'UFO-120': {'PSNR': 28.4013, 'SSIM': 0.88319, 'LPIPS': 0.17746, 'MSE_255': 120.61, 'params_M': 1.8727, 'gflops_256': 10.6472},
    'EUVP-s': {'PSNR': 29.2823, 'SSIM': 0.91031, 'LPIPS': 0.16399, 'MSE_255': 90.58, 'params_M': 1.8727, 'gflops_256': 10.6472},
    'EUVP-d': {'PSNR': 22.8197, 'SSIM': 0.91442, 'LPIPS': 0.24316, 'MSE_255': 530.32, 'params_M': 1.8727, 'gflops_256': 10.6472},
    'LSUI': {'PSNR': 29.4883, 'SSIM': 0.93118, 'LPIPS': 0.13676, 'MSE_255': 120.23, 'params_M': 1.8727, 'gflops_256': 10.6472},
}

# Ordered comparative arms for UIEB gate (all run with WA-Full, fixed weighting, 4-term loss)
UIEB_ARMS = [
    ('G1_StdHVI', 'v3.0-stdhvi', 'trio-lab', 'CVPR 2025 learnable-alpha HVI'),
    ('G3_BA-HVI', 'v3.0-bahvi', 'trio-lab', 'Scheme A: Backscatter-Anchored HVI'),
    ('G4_BA-HVI+WaveSkip', 'v3.0-bahvi-skip', 'trio-lab', 'Scheme A+B: + Gated Stem + HVI-WaveSkip'),
    ('G5_BA-HVI+Full-Lab', 'v3.0-bahvi-full', 'trio-lab', 'Scheme A+B+C1: + BA-HVI PhyRefHead (Lab)'),
    ('G6_BA-HVI+Full-PHVI', 'v3.0-bahvi-full', 'trio-phvi', 'Scheme A+B+C1+C2: + PHVI Polar Loss'),
]

EXTRA_ARMS = {
    'G0_RGB': ('v3.0-rgb', 'trio-lab', 'RGB-only 3ch control'),
    'G4s_BA-HVI+WaveSkip-Strict': ('v3.0-bahvi-skip-strict', 'trio-lab', 'Scheme A+B without HF gate (exact diff inv)'),
    'G7_BA-HVI+Full-LabPHVI': ('v3.0-bahvi-full', 'trio-lab-phvi', 'Scheme A+B+C1 with Lab+PHVI'),
    'R2_FixedHVI+Full-Lab': ('v3.0-hvi-full', 'trio-lab', 'R2: Clean Fixed HVI + Scheme B + C1 (Lab)'),
    'R2_SBA-HVI+Full-Lab': ('v3.0-sbahvi-full', 'trio-lab', 'R2: Smooth Maxwell SBA-HVI + Scheme B + C1 (Lab)'),
    'R2_SBA-HVI+Full-SPHVI': ('v3.0-sbahvi-full', 'trio-sphvi', 'R2: Smooth Maxwell SBA-HVI + Scheme B + C1 + C2 (SPHVI)'),
    'R2_SBA-HVI-Only': ('v3.0-sbahvi', 'trio-lab', 'R2: Smooth Maxwell SBA-HVI only (Scheme A v2 ablation)'),
    'R2_FixedHVI+WaveSkip': ('v3.0-hvi-skip', 'trio-lab', 'R2: Clean Fixed HVI + Scheme B only'),
    'R3_Control_v30_A100': ('v3.0', 'trio-lab', 'R3: Exact unmodified v3.0 control on Colab A100'),
    'R3_BA2-HVI+Full-Lab': ('v3.0-ba2hvi-full', 'trio-lab', 'R3: Stabilized BA-HVI (delta=1e-3) + Full + DP0.05 (Lab)'),
    'R3_BA2-HVI+LCA-Lab': ('v3.0-ba2hvi-lca', 'trio-lab', 'R3: BA-HVI v2 + Bidirectional HVI-LCA + WaveSkip + PhyHead (Lab)'),
    'R3_BA2-HVI+LCA-LabSPHVI': ('v3.0-ba2hvi-lca', 'trio-lab-sphvi', 'R3: BA-HVI v2 + Bidirectional HVI-LCA + Lab + Smooth Polar HVI Loss'),
    'R3_BA-HVI+LCA-Lab': ('v3.0-bahvi-lca', 'trio-lab', 'R3+: G5 BA-HVI (DP0.0) + Bidirectional HVI-LCA + WaveSkip + PhyHead (Lab)'),
    'R3_BA-HVI+LCA-LabSPHVI': ('v3.0-bahvi-lca', 'trio-lab-sphvi', 'R3+: G5 BA-HVI (DP0.0) + Bidirectional HVI-LCA + Lab + SPHVI'),
    'M0_NoHVI': ('v3.0-rgb', 'trio-lab', 'G5 Ablation M0: Pure RGB 3ch (no HVI)'),
    'M2_FixedHVI+WaveSkip': ('v3.0-hvi-skip', 'trio-lab', 'G5 Ablation M2: Fixed HVI + GatedStem + HVI-WaveSkip'),
    'M3_FixedHVI+PhyHead': ('v3.0-hvi-phy', 'trio-lab', 'G5 Ablation M3: Fixed HVI + Local-Backscatter PhyRefHead'),
    'M5_BA-HVI+PhyHead': ('v3.0-bahvi-phy', 'trio-lab', 'G5 Ablation M5: BA-HVI + BA-HVI PhyRefHead (no stem gate / no HVI skip)'),
    'I1_BA-HVI_NoColorAnchor': ('v3.0-bahvi-full-noanchor', 'trio-lab', 'G5 Ablation I1: Fix color-norm anchor to 1/3 only'),
    'I2_BA-HVI_NoEnvelope': ('v3.0-bahvi-full-noenv', 'trio-lab', 'G5 Ablation I2: Fix dual envelope alpha=1, beta=1'),
    'I3_BA-HVI_NoHFGate': ('v3.0-bahvi-full-nohf', 'trio-lab', 'G5 Ablation I3: Disable HF gate, keep LL HVI guidance'),
    'I4_BA-HVI_StemOnly': ('v3.0-bahvi-full-stemonly', 'trio-lab', 'G5 Ablation I4: Disable LL+HF HVI skip guidance, keep GatedStem'),
    'I1_A_NoEnvelope': ('v3.0-bghvi-noenv', 'trio-lab', 'I1 (BG-HVI) LOO Ablation A: Disable dual envelope (alpha=1, beta=1)'),
    'I1_B_NoPhyHead': ('v3.0-bghvi-nophy', 'trio-lab', 'I1 (BG-HVI) LOO Ablation B: Disable BG-HVI PhyRefHead'),
    'I1_C_NoWaveSkip': ('v3.0-bghvi-stemonly', 'trio-lab', 'I1 (BG-HVI) LOO Ablation C: Disable HVI-WaveSkip (keep GatedStem)'),
    'I1_D_NoHFGate': ('v3.0-bghvi-nohf', 'trio-lab', 'I1 (BG-HVI) LOO Ablation D: Disable HF gate (keep LL HVI guidance)'),
}

UIEB_I1_ABLATION_ARMS = [
    ('I1_A_NoEnvelope', *EXTRA_ARMS['I1_A_NoEnvelope']),
    ('I1_B_NoPhyHead', *EXTRA_ARMS['I1_B_NoPhyHead']),
    ('I1_C_NoWaveSkip', *EXTRA_ARMS['I1_C_NoWaveSkip']),
    ('I1_D_NoHFGate', *EXTRA_ARMS['I1_D_NoHFGate']),
]

UIEB_G5_ABLATION_ARMS = [
    ('M0_NoHVI', *EXTRA_ARMS['M0_NoHVI']),
    ('M2_FixedHVI+WaveSkip', *EXTRA_ARMS['M2_FixedHVI+WaveSkip']),
    ('M3_FixedHVI+PhyHead', *EXTRA_ARMS['M3_FixedHVI+PhyHead']),
    ('M5_BA-HVI+PhyHead', *EXTRA_ARMS['M5_BA-HVI+PhyHead']),
    ('I1_BA-HVI_NoColorAnchor', *EXTRA_ARMS['I1_BA-HVI_NoColorAnchor']),
    ('I2_BA-HVI_NoEnvelope', *EXTRA_ARMS['I2_BA-HVI_NoEnvelope']),
    ('I3_BA-HVI_NoHFGate', *EXTRA_ARMS['I3_BA-HVI_NoHFGate']),
    ('I4_BA-HVI_StemOnly', *EXTRA_ARMS['I4_BA-HVI_StemOnly']),
]

UIEB_R2_ARMS = [
    ('R2_FixedHVI+Full-Lab', *EXTRA_ARMS['R2_FixedHVI+Full-Lab']),
    ('R2_SBA-HVI+Full-Lab', *EXTRA_ARMS['R2_SBA-HVI+Full-Lab']),
    ('R2_SBA-HVI+Full-SPHVI', *EXTRA_ARMS['R2_SBA-HVI+Full-SPHVI']),
    ('R2_SBA-HVI-Only', *EXTRA_ARMS['R2_SBA-HVI-Only']),
]

UIEB_R3_ARMS = [
    ('R3_Control_v30_A100', *EXTRA_ARMS['R3_Control_v30_A100']),
    ('R3_BA2-HVI+Full-Lab', *EXTRA_ARMS['R3_BA2-HVI+Full-Lab']),
    ('R3_BA2-HVI+LCA-Lab', *EXTRA_ARMS['R3_BA2-HVI+LCA-Lab']),
    ('R3_BA2-HVI+LCA-LabSPHVI', *EXTRA_ARMS['R3_BA2-HVI+LCA-LabSPHVI']),
    ('R3_BA-HVI+LCA-Lab', *EXTRA_ARMS['R3_BA-HVI+LCA-Lab']),
]

DOMAIN_BUDGETS = {
    'UIEB': 150,
    'EUVP-d': 45,
    'UFO-120': 100,
    'EUVP-s': 80,
    'LSUI': 60,
}


def run_cmd(cmd: list[str]) -> None:
    print('>>>', ' '.join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def composite_score(m: dict[str, float]) -> float:
    return m['PSNR'] + 40.0 * m['SSIM'] - 15.0 * m['LPIPS']


def summarize_uieb(out_root: Path, arms: list[tuple[str, str, str, str]]) -> dict:
    uieb_dir = out_root / 'UIEB'
    base = FIXED4_BASELINE['UIEB']
    base_score = composite_score(base)
    rows = [
        {
            'arm': 'Baseline_v30_fixed4',
            'version': 'v3.0',
            'loss': 'trio-lab',
            'desc': 'Current locked v3.0 fixed4 (alpha=1)',
            'epoch': 60,
            'PSNR': base['PSNR'],
            'SSIM': base['SSIM'],
            'LPIPS': base['LPIPS'],
            'MSE_255': base['MSE_255'],
            'Score': round(base_score, 4),
            'dPSNR': 0.0,
            'dSSIM': 0.0,
            'dLPIPS': 0.0,
            'params_M': base['params_M'],
            'gflops_256': base['gflops_256'],
            'cg_ms': None,
        }
    ]
    best_row = None
    for name, ver, loss_name, desc in arms:
        s_path = uieb_dir / name / 'summary.json'
        if not s_path.is_file():
            continue
        data = json.loads(s_path.read_text(encoding='utf-8'))
        t = data['test']
        eff = data['efficiency']
        sc = composite_score(t)
        row = {
            'arm': name,
            'version': ver,
            'loss': loss_name,
            'desc': desc,
            'epoch': data['selected_epoch'],
            'PSNR': round(t['PSNR'], 4),
            'SSIM': round(t['SSIM'], 5),
            'LPIPS': round(t['LPIPS'], 5),
            'MSE_255': round(t['MSE_255'], 2),
            'Score': round(sc, 4),
            'dPSNR': round(t['PSNR'] - base['PSNR'], 4),
            'dSSIM': round(t['SSIM'] - base['SSIM'], 5),
            'dLPIPS': round(t['LPIPS'] - base['LPIPS'], 5),
            'params_M': eff['params_M'],
            'gflops_256': eff['gflops_256'],
            'cg_ms': eff.get('cudagraph_ms_fp32_b1'),
        }
        rows.append(row)
        if best_row is None or (row['Score'], row['PSNR']) > (best_row['Score'], best_row['PSNR']):
            best_row = row

    out_root.mkdir(parents=True, exist_ok=True)
    csv_path = out_root / 'uieb_comparison.csv'
    with csv_path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {'domain': 'UIEB', 'baseline': base, 'results': rows, 'best_new_arm': best_row}
    (out_root / 'uieb_comparison.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8'
    )

    print('\n=== UIEB HVI Upgrade Comparative Summary ===', flush=True)
    print(f'{"Arm":24s} | {"Ep":>3s} | {"PSNR":>7s} ({"dPSNR":>7s}) | {"SSIM":>7s} | {"LPIPS":>7s} | {"MSE255":>6s} | {"Score":>7s} | {"ParamsM":>7s} | {"GFLOPs":>6s}', flush=True)
    print('-' * 112, flush=True)
    for r in rows:
        print(
            f'{r["arm"]:24s} | {r["epoch"]:3d} | {r["PSNR"]:7.4f} ({r["dPSNR"]:+7.4f}) | '
            f'{r["SSIM"]:7.5f} | {r["LPIPS"]:7.5f} | {r["MSE_255"]:6.2f} | {r["Score"]:7.4f} | '
            f'{r["params_M"]:7.4f} | {r["gflops_256"]:6.3f}',
            flush=True,
        )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['uieb', 'uieb-r2', 'uieb-r3', 'g5-ablation', 'i1-ablation', 'domains', 'domains-all'], default='uieb')
    p.add_argument('--manifest-dir', type=Path, default=ROOT / 'manifests_v3')
    p.add_argument('--output-root', type=Path, default=ROOT / 'runs_v3' / 'hvi_study')
    p.add_argument('--arms', nargs='*', help='Optional subset of arm names to run for --stage uieb')
    p.add_argument('--winner-version', help='Version preset for --stage domains (auto-detected from UIEB if omitted)')
    p.add_argument('--winner-loss', help='Loss preset for --stage domains (auto-detected from UIEB if omitted)')
    p.add_argument('--winner-name', default='Winner_HVI', help='Label for --stage domains')
    p.add_argument('--domains', nargs='*', default=['EUVP-d', 'UFO-120', 'EUVP-s', 'LSUI'])
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--grad-accum', type=int, default=2)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    train_py = ROOT / 'laud_v3' / 'train_v3.py'
    nr_py = ROOT / 'laud_v3' / 'eval_nr_v3.py'

    if args.stage in ('uieb', 'uieb-r2', 'uieb-r3', 'g5-ablation', 'i1-ablation'):
        all_map = {a[0]: a for a in UIEB_ARMS}
        for k, v in EXTRA_ARMS.items():
            all_map[k] = (k, *v)
        if args.stage == 'i1-ablation':
            default_list = list(UIEB_I1_ABLATION_ARMS)
        elif args.stage == 'g5-ablation':
            default_list = list(UIEB_G5_ABLATION_ARMS)
        elif args.stage == 'uieb-r3':
            default_list = list(UIEB_R3_ARMS)
        elif args.stage == 'uieb-r2':
            default_list = list(UIEB_R2_ARMS)
        else:
            default_list = list(UIEB_ARMS)
        selected = [all_map[k] for k in args.arms] if args.arms else default_list
        all_summary_order = (
            list(UIEB_ARMS)
            + list(UIEB_R2_ARMS)
            + list(UIEB_R3_ARMS)
            + list(UIEB_G5_ABLATION_ARMS)
            + list(UIEB_I1_ABLATION_ARMS)
        )
        seen_names = {x[0] for x in all_summary_order}
        summary_arms = all_summary_order + [a for a in selected if a[0] not in seen_names]

        for name, ver, loss_name, desc in selected:
            out_dir = args.output_root / 'UIEB' / name
            if (out_dir / 'COMPLETE').is_file():
                print(f'SKIP [UIEB | {name}] already COMPLETE', flush=True)
            else:
                run_cmd([
                    PYTHON, str(train_py),
                    '--version', ver,
                    '--arm', 'WA-Full',
                    '--loss', loss_name,
                    '--weighting', 'fixed',
                    '--domain', 'UIEB',
                    '--manifest-dir', str(args.manifest_dir),
                    '--output', str(out_dir),
                    '--epochs', '150',
                    '--batch-size', str(args.batch_size),
                    '--grad-accum', str(args.grad_accum),
                    '--eval-every', '10',
                    '--seed', str(args.seed),
                    '--amp', '--cudagraph', '--resume',
                ])
            summarize_uieb(args.output_root, summary_arms)
        return

    if args.stage == 'domains-all':
        suite_models = [
            ('G5_BA-HVI+Full-Lab', 'v3.0-bahvi-full', 'trio-lab'),
            ('R3_BA2-HVI+LCA-Lab', 'v3.0-ba2hvi-lca', 'trio-lab'),
            ('R3_Control_v30_A100', 'v3.0', 'trio-lab'),
        ]
        all_domains = ['UIEB', *args.domains]

        def write_five_domain_table() -> None:
            rows = []
            # Reference historical fixed4 baseline row
            for dom in all_domains:
                b = FIXED4_BASELINE[dom]
                rows.append({
                    'model': 'Baseline_v30_fixed4_Hist',
                    'domain': dom,
                    'epoch': -1,
                    'PSNR': b['PSNR'],
                    'SSIM': b['SSIM'],
                    'LPIPS': b['LPIPS'],
                    'MSE_255': b['MSE_255'],
                    'dPSNR_vs_fixed4': 0.0,
                    'dSSIM_vs_fixed4': 0.0,
                    'dLPIPS_vs_fixed4': 0.0,
                })
            summary_by_model: dict[str, dict] = {}
            for mlabel, mver, mloss in suite_models:
                m_doms = {}
                for dom in all_domains:
                    cand = (
                        args.output_root / 'UIEB' / mlabel / 'summary.json'
                        if dom == 'UIEB'
                        else args.output_root / 'domains' / mlabel / dom / 'summary.json'
                    )
                    if not cand.is_file():
                        continue
                    data = json.loads(cand.read_text(encoding='utf-8'))
                    t = data['test']
                    b = FIXED4_BASELINE[dom]
                    row = {
                        'model': mlabel,
                        'domain': dom,
                        'epoch': data['selected_epoch'],
                        'PSNR': round(t['PSNR'], 4),
                        'SSIM': round(t['SSIM'], 5),
                        'LPIPS': round(t['LPIPS'], 5),
                        'MSE_255': round(t['MSE_255'], 2),
                        'dPSNR_vs_fixed4': round(t['PSNR'] - b['PSNR'], 4),
                        'dSSIM_vs_fixed4': round(t['SSIM'] - b['SSIM'], 5),
                        'dLPIPS_vs_fixed4': round(t['LPIPS'] - b['LPIPS'], 5),
                    }
                    rows.append(row)
                    m_doms[dom] = row
                if m_doms:
                    macro = {
                        'n_domains': len(m_doms),
                        'PSNR': round(sum(r['PSNR'] for r in m_doms.values()) / len(m_doms), 4),
                        'SSIM': round(sum(r['SSIM'] for r in m_doms.values()) / len(m_doms), 5),
                        'LPIPS': round(sum(r['LPIPS'] for r in m_doms.values()) / len(m_doms), 5),
                        'MSE_255': round(sum(r['MSE_255'] for r in m_doms.values()) / len(m_doms), 2),
                    }
                    summary_by_model[mlabel] = {'version': mver, 'loss': mloss, 'macro_mean': macro, 'domains': m_doms}

            args.output_root.mkdir(parents=True, exist_ok=True)
            csv_p = args.output_root / 'five_domain_comparison.csv'
            with csv_p.open('w', encoding='utf-8', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            (args.output_root / 'five_domain_comparison.json').write_text(
                json.dumps({'models': summary_by_model, 'baseline_fixed4': FIXED4_BASELINE}, indent=2),
                encoding='utf-8',
            )
            print('\n=== 5-Domain Live Macro Summary ===', flush=True)
            for mlabel, info in summary_by_model.items():
                mm = info['macro_mean']
                print(
                    f'{mlabel:24s} ({mm["n_domains"]}/5 doms): '
                    f'PSNR={mm["PSNR"]:.4f} SSIM={mm["SSIM"]:.5f} LPIPS={mm["LPIPS"]:.5f} MSE255={mm["MSE_255"]:.2f}',
                    flush=True,
                )

        write_five_domain_table()
        for mlabel, mver, mloss in suite_models:
            for dom in args.domains:
                epochs = DOMAIN_BUDGETS[dom]
                out_dir = args.output_root / 'domains' / mlabel / dom
                if (out_dir / 'COMPLETE').is_file():
                    print(f'SKIP [{mlabel} | {dom}] already COMPLETE', flush=True)
                else:
                    run_cmd([
                        PYTHON, str(train_py),
                        '--version', mver,
                        '--arm', 'WA-Full',
                        '--loss', mloss,
                        '--weighting', 'fixed',
                        '--domain', dom,
                        '--manifest-dir', str(args.manifest_dir),
                        '--output', str(out_dir),
                        '--epochs', str(epochs),
                        '--batch-size', str(args.batch_size),
                        '--grad-accum', str(args.grad_accum),
                        '--eval-every', '10',
                        '--seed', str(args.seed),
                        '--amp', '--cudagraph', '--resume',
                    ])
                write_five_domain_table()
        return

    # Stage: domains (validate best HVI winner on remaining domains + NR)
    ver = args.winner_version
    loss_name = args.winner_loss
    label = args.winner_name
    if not ver or not loss_name:
        uieb_cmp = args.output_root / 'uieb_comparison.json'
        if not uieb_cmp.is_file():
            raise FileNotFoundError(f'Missing {uieb_cmp}; run --stage uieb first or pass --winner-version/--winner-loss')
        best = json.loads(uieb_cmp.read_text(encoding='utf-8')).get('best_new_arm')
        if not best:
            raise RuntimeError('No completed UIEB arm found in uieb_comparison.json')
        ver = ver or best['version']
        loss_name = loss_name or best['loss']
        label = best['arm']

    print(f'=== Running multi-domain validation for {label} ({ver} | {loss_name}) ===', flush=True)
    domain_rows = []
    for dom in args.domains:
        epochs = DOMAIN_BUDGETS[dom]
        out_dir = args.output_root / 'domains' / label / dom
        if not (out_dir / 'COMPLETE').is_file():
            run_cmd([
                PYTHON, str(train_py),
                '--version', ver,
                '--arm', 'WA-Full',
                '--loss', loss_name,
                '--weighting', 'fixed',
                '--domain', dom,
                '--manifest-dir', str(args.manifest_dir),
                '--output', str(out_dir),
                '--epochs', str(epochs),
                '--batch-size', str(args.batch_size),
                '--grad-accum', str(args.grad_accum),
                '--eval-every', '10',
                '--seed', str(args.seed),
                '--amp', '--cudagraph', '--resume',
            ])
        data = json.loads((out_dir / 'summary.json').read_text(encoding='utf-8'))
        t = data['test']
        base = FIXED4_BASELINE[dom]
        domain_rows.append({
            'domain': dom,
            'epoch': data['selected_epoch'],
            'PSNR': round(t['PSNR'], 4),
            'dPSNR': round(t['PSNR'] - base['PSNR'], 4),
            'SSIM': round(t['SSIM'], 5),
            'dSSIM': round(t['SSIM'] - base['SSIM'], 5),
            'LPIPS': round(t['LPIPS'], 5),
            'dLPIPS': round(t['LPIPS'] - base['LPIPS'], 5),
            'MSE_255': round(t['MSE_255'], 2),
        })
        if dom == 'EUVP-s' and (args.manifest_dir / 'EUVP' / 'test.csv').is_file() and (ROOT / 'Dataset' / 'EUVP' / 'test').is_dir():
            nr_out = args.output_root / 'domains' / label / 'eval_nr' / 'EUVP'
            if not (nr_out / 'summary.json').is_file():
                run_cmd([
                    PYTHON, str(nr_py),
                    '--checkpoint', str(out_dir / 'best.pt'),
                    '--manifest', str(args.manifest_dir / 'EUVP' / 'test.csv'),
                    '--domain', 'EUVP',
                    '--output', str(nr_out),
                    '--save-images', '10',
                ])

    out_path = args.output_root / f'domains_{label}_summary.json'
    out_path.write_text(json.dumps({'label': label, 'version': ver, 'loss': loss_name, 'domains': domain_rows}, indent=2), encoding='utf-8')
    print(json.dumps(domain_rows, indent=2), flush=True)


if __name__ == '__main__':
    main()
