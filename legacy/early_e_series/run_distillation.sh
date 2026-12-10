#!/bin/bash
set -e
cd /home/user/luad_uie_prototype_20261031
for name in E1_color E1_illumination E1_detail E2; do
  out="runs/${name}_LSUI_seed42"
  if [ -f "$out/last.pt" ]; then
    /home/user/Conda/CDF_FFT/bin/python -m luad_uie.scripts.train --config "configs/${name}_LSUI.yaml" --output "$out" --resume "$out/last.pt"
  else
    /home/user/Conda/CDF_FFT/bin/python -m luad_uie.scripts.train --config "configs/${name}_LSUI.yaml" --output "$out"
  fi
  /home/user/Conda/CDF_FFT/bin/python -m luad_uie.scripts.evaluate --checkpoint "$out/best.pt" --manifest data/LSUI/test.csv --output "runs/${name}_LSUI_test" --baseline runs/LSUI_teacher_test/metrics.json
done
