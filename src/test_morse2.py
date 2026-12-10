import numpy as np
from enrich import *
from cy import Family
from enrich_run import near_node_points
psi = 0.9; fam = Family(5, psi); enr = Enrichment(fam, 0.01); rng = np.random.default_rng(0)
for sc in [4, 16, 64]:
    Z = near_node_points(fam, 0.008, 300, rng, scales=(sc,))
    p0 = np.ones(5)/np.sqrt(5)
    y = (Z @ enr.e.T) / (Z @ p0)[:, None]
    dC = 0.5*np.einsum('ibc,nb,nc->ni', enr.T3, y, y)
    w0 = np.sqrt(enr.lam)*y; w1 = np.sqrt(enr.lam)*(y + dC/(3*enr.lam)/1.0*0.5)  # q = dC/(6 lam)
    r0 = np.abs(np.sum(w0**2,1) - (psi-1)); r1 = np.abs(np.sum(w1**2,1) - (psi-1))
    ymag = np.sqrt(np.sum(np.abs(y)**2,1))
    tau1 = np.sum(np.abs(w1)**2,1)/enr.lam
    sm = enr.s(Z)[:,0]; enr.morse=False; s0 = enr.s(Z)[:,0]; enr.morse=True
    print(f'|y|~{np.median(ymag):.3f}: sum w^2 residual  no-q {np.median(r0):.2e}  with-q {np.median(r1):.2e};  |tau_w/lam - s|/s: plain s {np.median(np.abs(tau1-s0)/tau1):.2e}  morse s {np.median(np.abs(tau1-sm)/tau1):.2e}')
