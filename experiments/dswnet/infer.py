"""Single-image inference with native torch.fft and a selected DSW-Net checkpoint."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch


@torch.inference_mode()
def enhance(checkpoint, image, device):
    from sfw import SFWnet
    state = torch.load(checkpoint,map_location='cpu',weights_only=True)
    model = SFWnet()
    model.load_state_dict(state['weights'],strict=True)
    model.to(device).eval()
    with Image.open(image) as im:
        x = np.array(im.convert('RGB').resize((256,256), Image.Resampling.BILINEAR))
    x = torch.from_numpy(x.transpose(2,0,1).copy()).float().div_(255)[None].to(device)
    pred = model(x).float()
    if not torch.isfinite(pred).all():
        raise FloatingPointError('Nonfinite output')
    return (pred[0].clamp(0,1).permute(1,2,0).cpu().numpy()*255).round().astype(np.uint8)


if __name__=='__main__':
    import sys
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('image',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--modules',type=Path,default=Path('tmp/dsw_five'))
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    sys.path.insert(0,str(args.modules.resolve()))
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(enhance(args.checkpoint,args.image,args.device)).save(args.output,format='PNG')
