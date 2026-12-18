"""Package the published results or install only the five checked EMA checkpoints."""
import argparse
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R = ROOT/'reports/dswnet_fixed5_20261215'
ARCHIVE = R/'DSW-Net_LAUD_seed42.zip'
WEIGHTS = {'weights/dswnet/'+d+'.pt':x['sha256'] for d,x in
           json.loads((R/'weights.json').read_bytes())['weights'].items()}
SCRIPTS = """README.md WEIGHTS.md prepare.py infer.py stage.py benchmark.py cache.py
check_fft.py env.sh fourier.py package_weights.py report.html report.py rescore.py results.md
run.sh smoke_eval.py train.py verify_inputs.py""".split()


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def install():
    with zipfile.ZipFile(ARCHIVE) as z:
        for name,expected in WEIGHTS.items():
            path = ROOT/name
            if path.exists():
                if digest(path)!=expected:
                    raise FileExistsError(path)
                continue
            data = z.read(name)
            if hashlib.sha256(data).hexdigest()!=expected:
                raise ValueError(name)
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as f:
                f.write(data)
    print('Verified five checkpoints in weights/dswnet')


def build():
    files = [HERE/name for name in SCRIPTS]
    files += [ROOT/name for name in WEIGHTS]
    files += [ROOT/'laud_v3/nr_quality.py',ROOT/'weights/fixed4/protocol.json']
    files += sorted((ROOT/'manifests_v3').glob('*/*.csv'))
    files += sorted((ROOT/'manifests_v3/hashes').glob('*.sha256'))
    files += sorted(p for p in R.rglob('*') if p.suffix in {'.json','.csv','.html','.md'})
    sums = {p.relative_to(ROOT).as_posix():digest(p) for p in files}
    if any(sums[k]!=v for k,v in WEIGHTS.items()):
        raise ValueError('Checkpoint mismatch')
    with tempfile.TemporaryDirectory(dir=R) as folder:
        tmp = Path(folder)/ARCHIVE.name
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            for name in sums:
                z.write(ROOT/name,name)
            z.writestr('SHA256SUMS',''.join(f'{v}  {k}\n' for k,v in sums.items()))
        with zipfile.ZipFile(tmp) as z:
            for name,expected in sums.items():
                if hashlib.sha256(z.read(name)).hexdigest()!=expected:
                    raise ValueError(name)
        if tmp.stat().st_size>=100*1024**2:
            raise ValueError('Archive exceeds the GitHub file limit')
        tmp.replace(ARCHIVE)
    outputs = [ARCHIVE]+[p for p in files if R in p.parents]
    (R/'SHA256SUMS').write_bytes(''.join(f'{digest(p)}  {p.relative_to(R).as_posix()}\n' for p in outputs).encode())
    print(len(files), 'verified files,', ARCHIVE.stat().st_size, 'bytes, SHA256',digest(ARCHIVE))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract',action='store_true')
    install() if parser.parse_args().extract else build()
