"""R90 evaluation and standalone inference."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from skimage.metrics import structural_similarity

from model import CCMNet


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--input", type=Path, help="single image, original resolution")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="test on 4 training samples only")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    net = CCMNet()
    net.load_state_dict(state["model"])
    net.to(device).eval()

    def enhance(rgb):
        x = torch.as_tensor(rgb.copy(), device=device).permute(2,0,1).float()/255
        y = net(x[None])[0].permute(1,2,0)
        assert y.shape == x.shape[1:] + (3,) and torch.isfinite(y).all()
        return (255*y.clamp(0,1)).round().byte().cpu().numpy()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.input:
        src = cv2.imread(str(args.input))
        if src is None:
            raise ValueError(args.input)
        result = enhance(src[:, :, ::-1])
        assert cv2.imwrite(str(args.out/(args.input.stem+"_enhanced.png")), result[:,:,::-1])
        return
    name = "uieb800" if args.smoke else "r90"
    manifest = Path(name+".json").read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == state["manifests"][name]
    pairs = np.load(name+".npy", mmap_mode="r")
    if args.smoke:
        pairs = pairs[:4]
    else:
        assert len(pairs) == 90
    records = []
    for row, (x, y) in zip(json.loads(manifest), pairs):
        pred = enhance(x)
        file = Path(row["input"]).name
        assert cv2.imwrite(str(args.out/file), pred[:,:,::-1])
        mse = float(np.square(pred.astype(np.float64)-y).mean())
        psnr = float(10*np.log10(255**2/max(mse, 1e-12)))
        ssim = float(structural_similarity(y, pred, data_range=255, channel_axis=-1,
                     gaussian_weights=True, sigma=1.5, use_sample_covariance=False))
        records.append(dict(file=file, mse=mse, psnr=psnr, ssim=ssim))
    assert len(records) == len(pairs)
    summary = dict(dataset="train_smoke" if args.smoke else "R90", step=state["step"],
                   count=len(records), size=256, **{k:float(np.mean([r[k] for r in records]))
                   for k in ("mse", "psnr", "ssim")})
    (args.out/"per_image.json").write_text(json.dumps(records, indent=2))
    (args.out/"summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
