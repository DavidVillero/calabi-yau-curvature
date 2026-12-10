import numpy as np, time, pickle, sys
from k3metric import *
from fit import *
rng = np.random.default_rng(42)
Ztr = sample_points(3000, rng)   # 12k points
Zva = sample_points(2000, rng)   # 8k points
ks = [int(x) for x in sys.argv[1:]] or [1,2,4,6,8]
res = {}
for k in ks:
    t = time.time()
    b = Basis(k)
    tr = Data(Ztr, b, order=1)
    va = Data(Zva, b, order=2)
    if k == 1:
        c = b.c_fs
    else:
        c, hist = fit(b, tr, verbose=False, iters=80)
    ev = evaluate(b, c, va)
    res[k] = c
    print(f'k={k:2d} M={b.M:3d}  sigma_val={ev["sigma"]:.3e}  euler={ev["euler"]:.4f}  |Ric|/|Rm|={ev["ric_rel"]:.2e}  max|Rm|^2*k^2={ev["R2"].max()*k*k:.3f}  ({time.time()-t:.0f}s)', flush=True)
pickle.dump(res, open('coeffs_%s.pkl' % '_'.join(map(str,ks)), 'wb'))
