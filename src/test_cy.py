import numpy as np, time
from cy import *
# regression test on the quartic family (compare with earlier k=8, psi=0.5: sigma 4.8e-5, max rho 5.94)
fam = Family(4, 0.5); rng = np.random.default_rng(1)
Ztr = fam.sample(3000, rng); Zva = fam.sample(2000, rng)
t = time.time(); b = Basis(4, 8); tr = Data(fam, Ztr, b)
c = fit(fam, b, tr); ev = evaluate(fam, b, c, Zva)
print(f'quartic psi=0.5 k=8: sigma={ev["sigma"]:.2e}  k^2<R2>={64*ev["meanR2"]:.2f} (24)  max rho={64*ev["R2"].max()/24:.4f}  ric={ev["ric_rel"]:.1e} ({time.time()-t:.0f}s)')
for k in [2,4,6,8,10]:
    t=time.time(); b5 = Basis(5, k); print('quintic basis k', k, 'monomials', len(b5.E), 'pairs', len(b5.oo), 'params', b5.M, f'{time.time()-t:.0f}s', flush=True)
