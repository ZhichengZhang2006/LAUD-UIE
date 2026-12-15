"""Generate the internal study from the immutable 2965aaf snapshot. Run from project root."""
import hashlib, json, shutil
from pathlib import Path

BASE=Path('runs_v3/ablation_v30')
STUDY=BASE/'internal'
SRC=STUDY/'source'
TRAIN=['NoPolar','NoFiLM','NoHF','NoCross']
PROBES=['Full','NoPolar','NoI','NoHVI','RowOnly','ColOnly','NoFiLM','NoScale','NoShift','NoHF',
        'NoCross','NoGain','NoLocalBias','NoScene','NoField','NoResidual']
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def save(p,data):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(p)
def once(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def prepare():
    p=read(BASE/'protocol.json')
    assert p['commit'].startswith('2965aaf') and p['version']=='v3.0'
    SRC.mkdir(exist_ok=True,parents=True)
    for f,v in p['source_sha256'].items():
        old=BASE/'source'/f
        assert sha(old)==v
        shutil.copyfile(old,SRC/f)
    for k,v in p['manifest_sha256'].items():
        assert sha(Path('manifests_v3/UIEB')/(k+'.csv'))==v
    file=SRC/'model_v3.py'
    s=file.read_text(encoding='utf8')
    s=once(s,'class ModelV3Config:',"class ModelV3Config:\n    internal: str = 'Full'")
    s=once(s,'    def _fuse(self,',f"""        if cfg.internal not in {PROBES!r}:
            raise ValueError(cfg.internal)
        for layer in self.modules():
            if isinstance(layer, (WaveSkipFuse, AxialAttnBlock, PhyRefHead)):
                layer.internal = cfg.internal

    def _fuse(self,""")
    for cls in ['WaveSkipFuse','AxialAttnBlock','PhyRefHead']:
        pos=s.index('    def __init__',s.index('class '+cls+'('))
        s=s[:pos]+"    internal = 'Full'\n\n"+s[pos:]
    s=once(s,'        e1 = self.enc1(self.stem(stem_in))',"""        if self.cfg.internal in ('NoPolar','NoI','NoHVI'):
            rgb, intensity, polar = stem_in.split((3,1,2),dim=1)
            if self.cfg.internal in ('NoPolar','NoHVI'):
                polar = torch.zeros_like(polar)
            if self.cfg.internal in ('NoI','NoHVI'):
                intensity = torch.zeros_like(intensity)
            stem_in = torch.cat((rgb, intensity, polar),dim=1)
        e1 = self.enc1(self.stem(stem_in))""")
    s=once(s,'        x = x + self.drop_path(self.ls1 * self.proj(0.5 * (orow + ocol)))',"""        mixed = orow if self.internal == 'RowOnly' else ocol if self.internal == 'ColOnly' else 0.5 * (orow + ocol)
        x = x + self.drop_path(self.ls1 * self.proj(mixed))""")
    s=once(s,'        ll_clean = (1.0 + torch.tanh(s)) * ll + b',"""        if self.internal in ('NoScale','NoFiLM'):
            s = s * 0.0
        if self.internal in ('NoShift','NoFiLM'):
            b = b * 0.0
        if self.internal == 'NoHF':
            hf = torch.zeros_like(hf)
        ll_clean = (1.0 + torch.tanh(s)) * ll + b""")
    s=once(s,'            bias = b0 + 0.25 * torch.tanh(z[:, 9:12])',"""            local_bias = 0.25 * torch.tanh(z[:, 9:12])
            if self.internal in ('NoCross','NoField'):
                off = off * 0.0
            if self.internal in ('NoGain','NoField'):
                diag = torch.ones_like(diag)
            if self.internal in ('NoLocalBias','NoField'):
                local_bias = torch.zeros_like(local_bias)
            if self.internal == 'NoScene':
                b0 = torch.zeros_like(b0)
            if self.internal == 'NoResidual':
                r_hf = torch.zeros_like(r_hf)
            bias = b0 + local_bias""")
    file.write_bytes(s.encode())
    file=SRC/'train_v3.py'
    s=once(file.read_text(encoding='utf8'),'def resolve_version_preset(',f"""for mask in {TRAIN!r}:
    ARM_PRESETS[mask] = {{'model':dict(ARM_PRESETS['WA-Full']['model'],internal=mask),
                         'loss':VERSION_DEFAULTS['v3.0']['loss_full']}}

def resolve_version_preset(""")
    file.write_bytes(s.encode())
    for f in SRC.glob('*.py'):
        compile(f.read_bytes(),str(f),'exec')
    assert sha(BASE/'UIEB/WA-Full/best.pt')=='b947d24e6a009c277e4741113b30c30358169b3190618b7978f7a993507670d8'
    plan={**p,'arms':TRAIN,'probes':PROBES,'reference':'WA-Full','reference_sha256':sha(BASE/'UIEB/WA-Full/best.pt'),
          'internal_sha256':{k:sha(SRC/k) for k in p['source_sha256']}}
    for k in ['python','packages']:
        plan.pop(k,None)
    save(STUDY/'protocol.json',plan)
if __name__=='__main__':
    prepare()
