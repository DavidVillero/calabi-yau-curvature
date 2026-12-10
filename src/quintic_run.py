import numpy as np, time, pickle, sys
from cy import *
psi = float(sys.argv[1]); ks = [int(x) for x in sys.argv[2:]]
fam = Family(5, psi); rng = np.random.default_rng(11)
Ztr = fam.sample(4000, rng); Zva = fam.sample(1000, rng)
out = {}
for k in ks:
    t = time.time(); b = Basis(5, k); tr = Data(fam, Ztr, b)
    c = fit(fam, b, tr)
    ev = evaluate(fam, b, c, Zva, chunk=200)
    out[k] = c
    print(f'psi={psi} k={k:2d} M={b.M:3d} sigma={ev["sigma"]:.2e}  c2.H est={k*k*ev["meanR2"]*50/120:.2f} (50)  max rho={k*k*ev["R2"].max()/120:.3f}  |Ric|/|Rm|={ev["ric_rel"]:.1e}  ({time.time()-t:.0f}s)', flush=True)
pickle.dump(out, open(f'quintic_psi{psi}.pkl', 'wb'))
