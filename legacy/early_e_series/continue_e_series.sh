#!/bin/bash
set -e
cd /home/user/luad_uie_prototype_20261031
PY=/home/user/Conda/CDF_FFT/bin/python
$PY -m luad_uie.scripts.train --config configs/E1_detail_LSUI.yaml --output runs/E1_detail_LSUI_seed42 --resume runs/E1_detail_LSUI_seed42/last.pt
$PY -m luad_uie.scripts.evaluate --checkpoint runs/E1_detail_LSUI_seed42/best.pt --manifest data/LSUI/test.csv --output runs/E1_detail_LSUI_test --baseline runs/LSUI_teacher_test/metrics.json
$PY -m luad_uie.scripts.train --config configs/E2_LSUI.yaml --output runs/E2_LSUI_seed42
$PY -m luad_uie.scripts.evaluate --checkpoint runs/E2_LSUI_seed42/best.pt --manifest data/LSUI/test.csv --output runs/E2_LSUI_test --baseline runs/LSUI_teacher_test/metrics.json
echo 'E_SERIES_COMPLETE' >> runs/e_series_status.log
