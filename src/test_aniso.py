import numpy as np
from enrich import *
from cy import Family
from enrich_run import near_node_points
from quintic_scan import s3_points
psi = 0.8; fam = Family(5, psi); rng = np.random.default_rng(0)
Zall = near_node_points(fam, 0.0166, 1500, rng, scales=(0.25, 1, 4))
for morse in (0, 1):
    enr = Enrichment(fam, 0.01, n_w=1, morse=bool(morse))
    eps = enr.s(s3_points(5, psi, nq=6))[:, 0].mean(); enr.eps = eps; enr.P = enr.P[:1]
    ch = fam.charts(Zall); g = enr.dd(Zall, ch)[:, 0]
    le = np.log(np.abs(np.linalg.det(g).real) * np.abs(ch['fe'])**2); t = enr.s(Zall)[:, 0] / eps
    print('morse', morse)
    for lo, hi in [(1, 1.3), (1.3, 2), (2, 3), (3, 5), (5, 8), (8, 12)]:
        m = (t >= lo) & (t < hi)
        A = np.vander(t[m], 3); res = le[m] - A @ np.linalg.lstsq(A, le[m], rcond=None)[0]
        print(f'   t in [{lo},{hi}): n={m.sum():4d}  mean log eta {le[m].mean():+.4f}   anisotropic std (radial trend removed) {res.std():.4f}')
