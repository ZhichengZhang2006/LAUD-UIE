import json
import numpy as np
import torch
import sfw
import fourier

torch.set_num_threads(3)
torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32 = False


def compare(fn, alt, x, tol=1e-5):
    a = x.requires_grad_()
    b = x.detach().cuda().requires_grad_()
    y = fn(a)
    z = alt(b)
    g = torch.randn_like(y)
    y.backward(g)
    z.backward(g.cuda())
    errors = [float((p-q.cpu()).norm()/p.norm()) for p,q in ((y,z),(a.grad,b.grad))]
    print(x.shape, errors, flush=True)
    assert max(errors) < tol
    return errors


results = {}
for n in [32,64,128,256]:
    results[f'rfft{n}'] = compare(torch.fft.rfft2, lambda x: fourier.forward(x,True,'backward'),
                                  torch.randn(1,4,n,n))
    results[f'irfft{n}'] = compare(lambda x: torch.fft.irfft2(x,s=(n,n)),
                                    lambda x: fourier.inverse(x,(n,n),'backward'),
                                    torch.randn(1,4,n+2,n//2+3,dtype=torch.complex64))
results['fft16'] = compare(lambda x: torch.fft.fft2(x,norm='ortho'),
                           lambda x: fourier.forward(x,False,'ortho'),torch.randn(1,512,16,16))
# Compare end-to-end on the same CPU, isolating transform roundoff from cuDNN.
net = sfw.SFWnet().eval().requires_grad_(False)
x = torch.from_numpy(np.load('cache/UIEB/val.npy', mmap_mode='r')[0,0].copy()).float()[None]/255.
x.requires_grad_()
y = net(x)
g = torch.randn_like(y)
y.backward(g)
grad = x.grad.clone()
x.grad = None
fourier.install()
z = net(x)
z.backward(g)
results['network'] = [float((p-q).norm()/p.norm()) for p,q in ((y,z),(grad,x.grad))]
print(json.dumps(results))
assert results['network'][0] < .001 and results['network'][1] < .05
