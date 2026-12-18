"""Exercise both metric paths on validation examples only."""
import numpy as np
import torch
import benchmark as b


@torch.inference_mode()
def main():
    b.OUT = b.Path('smoke/eval')
    b.fourier.install()
    ck = torch.load('smoke/UIEB/epoch_0002.pt', weights_only=True, map_location='cpu')
    model = b.SFWnet().eval().cuda()
    model.load_state_dict(ck['weights'])
    evaluator = b.EvaluatorV3()
    nr = b.NRQuality()
    val = torch.from_numpy(np.load('cache/UIEB/val.npy')[:2]).float()/255.
    for name in b.TRAIN:
        b.control(name)
    wa, digest = b.control('UIEB'), b.SPEC['UIEB']['wa_sha256']
    def samples(_):
        for i, (x,y) in enumerate(val):
            yield dict(id=[f'val_{i}'],input=x[None],target=y[None])
    b.inputs = samples
    b.manifest = lambda _: b.Path('cache/UIEB/val.npy')
    for d in ('UIEB','EUVP-s','C60'):
        b.DOMAINS[d] = 2
        for k,net,h in [('DSW',model,b.sha256('smoke/UIEB/epoch_0002.pt')), ('WA',wa,digest)]:
            b.evaluate(net,evaluator,d,k,h,nr)


if __name__ == '__main__':
    main()
