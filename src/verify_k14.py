import numpy as np, pickle, time
from k3metric import *
from fit import fit, evaluate
import analyse
rng = np.random.default_rng(2026)          # independent seed
Ztr = sample_points(5000, rng); Zva = sample_points(2000, rng)
t = time.time()
b = Basis(14); tr = Data(Ztr, b, order=1)
c, h = fit(b, tr, verbose=False, iters=80)
va = Data(Zva, b, order=2); ev = evaluate(b, c, va)
print(f'k=14 (seed 2026, 20k train pts): sigma_val={ev["sigma"]:.2e}  euler={ev["euler"]:.4f}  |Ric|/|Rm|={ev["ric_rel"]:.1e}  ({time.time()-t:.0f}s)')
analyse.coeffs[14] = c
pickle.dump({14: c}, open('coeffs_14.pkl', 'wb'))
reps = np.array([x['p'] for x in analyse.info])
r12, r14 = analyse.rho(reps, 12), analyse.rho(reps, 14)
for lab, a, bb in zip(analyse.labels, r12, r14):
    print(f'  {lab}: k=12 {a:.6f}   k=14 {bb:.6f}   rel diff {abs(a-bb)/bb:.1e}')
