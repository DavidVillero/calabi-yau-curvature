import numpy as np
from enrich import *
from cy import Family
from quintic_scan import s3_points
for psi in [0.8, 0.9, 0.95]:
    fam = Family(5, psi); Zs = s3_points(5, psi, nq=6)
    for morse in (False, True):
        enr = Enrichment(fam, 0.01, morse=morse); s = enr.s(Zs)[:, 0]
        print('psi', psi, 'morse', morse, 'mean %.6f  rel spread %.2e' % (s.mean(), np.ptp(s)/s.mean()), ('lam %.4f  (1-psi)/lam %.6f' % (enr.lam, (1-psi)/enr.lam)) if morse else '')
# consistency: jet value matches s()
fam = Family(5, 0.8); enr = Enrichment(fam, 0.0165); rng = np.random.default_rng(0)
Z = fam.sample(3, rng); ch = fam.charts(Z); q = enr._qjet(Z, ch, fam.HOL)
print('value check', np.abs(1 - q[((),())].real - enr.s(Z)).max())
