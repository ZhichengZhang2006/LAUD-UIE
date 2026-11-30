#!/usr/bin/env bash
# Train the selected AFF configuration and its matched Free control.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
python=/home/user/Conda/HVI/bin/python
export PYTHONPATH="$root:$root/deps${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 TORCH_HOME="$root/torch_cache"

exec 9>"$root/lsui.lock"
flock -n 9
for arm in M0 AFF A AB AC ABC; do
    test "$(cat "$root/runs/LSUI_ablation/${arm}_s42/COMPLETE")" = 300
done

mkdir -p "$root/runs/formal"
for entry in UIEB:500 LSUI:400 UFO-120:500 EUVP-s:450 EUVP-d:350; do
    domain=${entry%:*}
    epochs=${entry#*:}
    mkdir -p "$root/runs/formal/$domain"
    for arm in M0 AFF; do
        run="$root/runs/formal/$domain/${arm}_s42"
        if [[ -f "$run/COMPLETE" ]]; then
            test "$(cat "$run/COMPLETE")" = "$epochs"
            test -f "$run/best.pt"
            continue
        fi
        resume=()
        if [[ -f "$run/last.pt" ]]; then resume=(--resume); fi
        "$python" laud_v22/train_v22.py --config "$root/formal_configs/$domain.json" \
            --arm "$arm" --epochs "$epochs" --seed 42 --output "$run" "${resume[@]}" \
            2>&1 | tee -a "$run.log"
    done
done

for arm in M0 AFF; do
    suite="$root/formal_configs/suite_${arm}_s42.json"
    "$python" - "$root/formal_configs/suite.json" "$suite" "$arm" <<'PY'
import json
import sys
from pathlib import Path

template, output, arm = sys.argv[1:]
suite = json.loads(Path(template).read_text())
suite['checkpoints'] = {
    domain: str(Path(checkpoint).parent.with_name(f'{arm}_s42') / 'best.pt')
    for domain, checkpoint in suite['checkpoints'].items()
}
path = Path(output)
tmp = path.with_suffix('.tmp')
tmp.write_text(json.dumps(suite, indent=2) + '\n')
tmp.replace(path)
PY
    output="$root/runs/formal/eval_${arm}_s42"
    if [[ ! -f "$output/summary.json" ]]; then
        "$python" laud_v22/evaluate_v22.py --suite "$suite" --output "$output" --save-images \
            2>&1 | tee -a "$output.log"
    fi
done
