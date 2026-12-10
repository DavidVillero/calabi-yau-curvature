import numpy as np, time
import k3psi as kp
from fit import fit, evaluate
for psi in [0.0, 0.5]:
    kp.set_psi(psi)
    rng = np.random.default_rng(1)
    Ztr = kp.sample_points(3000, rng); Zva = kp.sample_points(2000, rng)
    print('psi', psi, 'max|f|', np.abs(kp.f(Ztr)).max())
    for k in [4, 6, 8]:
        t = time.time(); b = kp.BasisPsi(k)
        tr = kp.Data(Ztr, b, order=1); va = kp.Data(Zva, b, order=2)
        c, h = fit(b, tr, verbose=False, iters=80)
        ev = evaluate(b, c, va)
        print(f'  k={k} M={b.M} sigma={ev["sigma"]:.2e} euler={ev["euler"]:.3f} ric={ev["ric_rel"]:.1e} maxrho={k*k*ev["R2"].max()/24:.4f} ({time.time()-t:.0f}s)', flush=True)
