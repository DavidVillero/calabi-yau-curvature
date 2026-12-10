import numpy as np
from enrich import *
from cy import Family
from enrich_run import near_node_points
from quintic_scan import s3_points
for psi in [0.8, 0.95]:
    fam = Family(5, psi); rng = np.random.default_rng(0)
    for morse in (0, 1):
        enr = Enrichment(fam, 0.01, n_w=1, morse=bool(morse))
        eps = enr.s(s3_points(5, psi, nq=6))[:, 0].mean(); enr.eps = eps
        enr.P = enr.P[:1]
        ref = None
        for sc in [0.25, 1, 4, 16]:
            Z = near_node_points(fam, eps, 300, rng, scales=(sc,))
            ch = fam.charts(Z); g = enr.dd(Z, ch)[:, 0]
            le = np.log(np.linalg.det(g).real * np.abs(ch['fe'])**2)
            t = enr.s(Z)[:, 0] / eps
            if ref is None: ref = np.median(le)
            print(f'psi={psi} morse={morse} scale {sc:5.2f}: t=s/eps median {np.median(t):6.2f}  log eta - ref: median {np.median(le)-ref:+.4f}  spread(std) {le.std():.4f}')
