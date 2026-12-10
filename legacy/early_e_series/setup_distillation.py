from pathlib import Path
base='''experiment: {exp}
{view}seed: 42
device: cuda
epochs: 100
batch_size: 4
crop_size: 256
lr: 0.0002
ssim_weight: 0.2
kd_weight: 0.1
student:
  width: 24
teacher:
  mode: checkpoint
  checkpoint: runs/LSUI_teacher_seed42/best.pt
  width: 48
clip: false
data:
  train: data/LSUI/train.csv
  val: data/LSUI/val.csv
  test: data/LSUI/test.csv
  utility_train: null
  utility_eval: null
'''
for exp, view in [('E1','color'),('E1','illumination'),('E1','detail'),('E2',None)]:
    name=exp+('_'+view if view else '')
    Path('/home/codex/luad_uie_prototype_20261031/configs/'+name+'_LSUI.yaml').write_text(base.format(exp=exp,view=f'view: {view}\n' if view else ''))
Path('/home/codex/luad_uie_prototype_20261031/run_distillation.sh').write_text('''#!/bin/bash
set -e
cd /home/codex/luad_uie_prototype_20261031
for name in E1_color E1_illumination E1_detail E2; do
  /home/user/Conda/CDF_FFT/bin/python -m luad_uie.scripts.train --config configs/${name}_LSUI.yaml --output runs/${name}_LSUI_seed42
  /home/user/Conda/CDF_FFT/bin/python -m luad_uie.scripts.evaluate --checkpoint runs/${name}_LSUI_seed42/best.pt --manifest data/LSUI/test.csv --output runs/${name}_LSUI_test --baseline runs/LSUI_teacher_test/metrics.json
 done
''')
