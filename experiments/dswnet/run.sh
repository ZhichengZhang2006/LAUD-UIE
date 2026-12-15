#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
exec 9>run.lock
flock -n 9
python -u check_fft.py > fft.log
python -u cache.py
for d in UIEB UFO-120 EUVP-s EUVP-d LSUI; do
    if [[ -s $d.sha256 ]]; then
        sha256sum --check "$d.sha256"
        continue
    fi
    echo "TRAIN $d"
    if [[ ! -f runs/$d/selection.json ]]; then
        python -u train.py "$d" 2>&1 | tee -a "$d.train.log"
    fi
    echo "TEST $d"
    python -u benchmark.py "$d" 2>&1 | tee "$d.eval.log"
    tar cf "$d.tar" "results/$d" "runs/$d/selection.json" "runs/$d/train_history.json" \
        "$d.train.log" "$d.eval.log" "cache/$d/verified.json" fft.log protocol.json *.py *.sh
    sha256sum "$d.tar" > "$d.sha256.tmp"
    mv "$d.sha256.tmp" "$d.sha256"
    echo "VERIFIED $d"
done
echo COMPLETE
