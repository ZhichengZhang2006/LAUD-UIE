import csv, pathlib
root=pathlib.Path('/home/user/UnderWaterDataset/LSUI')
out=pathlib.Path('data/LSUI'); out.mkdir(parents=True,exist_ok=True)
for split in ('train','val','test'):
    xs=sorted((root/split/'input').glob('*'))
    ys={p.stem:p for p in (root/split/'GT').glob('*')}
    if not xs or {p.stem for p in xs} != set(ys): raise RuntimeError(f'unpaired {split}')
    with (out/f'{split}.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['id','input','target'])
        w.writerows((p.stem,str(p.resolve()),str(ys[p.stem].resolve())) for p in xs)
pathlib.Path('configs/LSUI_teacher.yaml').write_text('''experiment: E0
seed: 42
device: cuda
epochs: 100
batch_size: 4
crop_size: 256
lr: 0.0002
ssim_weight: 0.2
kd_weight: 0.0
student:
  width: 48
teacher:
  mode: none
clip: false
data:
  train: data/LSUI/train.csv
  val: data/LSUI/val.csv
  test: data/LSUI/test.csv
  utility_train: null
  utility_eval: null
''')
print('Manifests created; pairs:', [sum(1 for _ in csv.DictReader((out/f'{s}.csv').open())) for s in ('train','val','test')])
