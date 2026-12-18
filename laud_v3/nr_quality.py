"""Five no-reference scores for one unquantized RGB image."""
from pathlib import Path
import hashlib
import math
import os
import torch

KEYS = ('UIQM', 'UCIQE', 'NIQE', 'MUSIQ', 'Entropy')
FILES = {
    'niqe': ('niqe_modelparameters.mat', 'fa2aa4d12dd9595c3fb6bf8b4e1a15c79d5d1469238d0901c88dead195be578d'),
    'musiq': ('musiq_koniq_ckpt-e95806b9.pth', 'e95806b9eae5f3814c410f574ba8e552362bd5bc63d758ed5b97860f5d6185aa'),
}


class NRQuality:
    def __init__(self, device='cuda'):
        import pyiqa
        from importlib.metadata import version
        if version('pyiqa') != '0.1.17':
            raise RuntimeError('Use pyiqa==0.1.17 for the published protocol')
        root = Path(os.environ.get('LAUD_IQA_DIR', 'tmp/nr5_weights'))
        self.scorers = {}
        for name, (filename, digest) in FILES.items():
            p = root / filename
            if not p.exists():
                torch.hub.download_url_to_file(
                    'https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/' + filename,
                    str(self._target(p)), hash_prefix=digest)
            with p.open('rb') as f:
                if hashlib.file_digest(f, 'sha256').hexdigest() != digest:
                    raise ValueError(f'Unexpected digest for {p}')
            self.scorers[name.upper()] = pyiqa.create_metric(
                name, device=device, pretrained_model_path=str(p)).eval()

    @staticmethod
    def _target(p):
        p.parent.mkdir(exist_ok=True, parents=True)
        return p

    @torch.inference_mode()
    def __call__(self, x, original):
        if x.shape != (1, 3, 256, 256) or x.dtype != torch.float32:
            raise ValueError('Expected a single FP32 RGB 256x256 image')
        x = x.contiguous()
        values = original(x[0].permute(1, 2, 0).cpu().numpy())
        values.update({k: float(fn(x).item()) for k, fn in self.scorers.items()})
        if not all(math.isfinite(values[k]) for k in KEYS):
            raise FloatingPointError(values)
        return {k: values[k] for k in KEYS}
