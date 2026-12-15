#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=4
if [[ -e formal/R90/summary.json ]]; then
    cat formal/R90/summary.json
    exit 0
fi
flags=()
if [[ -f formal/last.pt ]]; then
    flags+=(--resume)
fi
python -u train.py --out formal --steps 20000 "${flags[@]}" 2>&1 | tee -a train.log
python -u evaluate.py formal/last.pt --out formal/R90 2>&1 | tee -a evaluation.log
echo COMPLETE
