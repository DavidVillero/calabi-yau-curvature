import numpy as np, pickle, sys
from cy import Family, Basis
from enrich import Enrichment, geom
from enrich_run import near_node_points, chunked
psi = 0.8; fam = Family(5, psi); rng = np.random.default_rng(99)
Z = np.vstack([fam.sample(1500, rng), near_node_points(fam, 0.0165, 300, rng)])
bins = [0, 0.02, 0.04, 0.08, 0.15, 0.25, 0.4, 1.0]
for f in sys.argv[1:]:
    r = pickle.load(open(f, 'rb'))[-1]
    b = Basis(5, r['k']); enr = Enrichment(fam, r['eps'], n_w=max(r['n_w'], 1), morse=abs(r['eps'] - 0.0166) < 3e-5)
    a = r['a'] if r['n_w'] else np.zeros(1)
    v = chunked(lambda z: geom(fam, b, r['c'], enr, a, z, order=1), Z)
    le = np.log(v['detg'] / v['absO2']); smin = enr.s(Z).min(1)
    nfs = 7500; w = (v['absO2'] / v['detfs'])[:nfs]; mean = np.sum(w * le[:nfs]) / w.sum()
    d = le - mean
    print(f, 'k', r['k'], 'n_w', r['n_w'])
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (smin >= lo) & (smin < hi)
        mf = m[:nfs]
        print(f'   s in [{lo:.2f},{hi:.2f}): n={m.sum():5d}  rms dlog eta {np.sqrt(np.mean(d[m]**2)):.2e}  mean {d[m].mean():+.2e}   CY-volume fraction {w[mf].sum()/w.sum():.3f}')
