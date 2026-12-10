import numpy as np, pickle
from analyse import *
from fit import evaluate

def hessian(z, k, h=2e-4):
    I = np.eye(4); X = [np.zeros(4)]
    for i in range(4):
        for j in range(4):
            for si in (1,-1):
                for sj in (1,-1):
                    X.append(h*(si*I[i]+sj*I[j]))
    pts = np.array([move(z, v[:2]+1j*v[2:]) for v in X])
    f = rho(pts, k); H = np.zeros((4,4)); n = 1
    for i in range(4):
        for j in range(4):
            fpp,fpm,fmp,fmm = f[n:n+4]; n += 4
            H[i,j] = (fpp-fpm-fmp+fmm)/(4*h*h)
    return f[0], np.linalg.eigvalsh((H+H.T)/2)

total = 0
print('orbit  size   rho(k=12)   Hessian eigenvalues (local chart)        Morse index')
for lab, x in zip(labels, info):
    val, ev = hessian(x['p'], 12)
    ev10 = hessian(x['p'], 10)[1]
    idx = int(np.sum(ev < 0)); assert idx == int(np.sum(ev10 < 0))
    total += (-1)**idx * x['orbit']
    print(f"  {lab}   {x['orbit']:4d}   {val:.5f}    {np.array2string(ev, precision=3, suppress_small=True):40s}  {idx}")
print('sum (-1)^index * (number of critical points) =', total, '  (chi(K3) = 24)')

# Euler number from the 80k-point sample, k=12
d = pickle.load(open('sample_rho_k12.pkl','rb'))
b = Basis(12); C = b.C(coeffs[12]); wg_all = []
for s in range(0, len(d['Z']), 2000):
    z = d['Z'][s:s+2000]; ch = charts(z)
    g = metric(bilinear(monomial_derivs(z, b.E, ch, order=1), C, HOL[:3]))
    gfs = metric(bilinear(monomial_derivs(z, np.eye(4,dtype=int), ch, order=1), np.eye(4), HOL[:3]))
    wg_all.append(np.linalg.det(g).real/np.linalg.det(gfs).real)
wg = np.concatenate(wg_all); wg /= wg.sum()
eul = 24*np.sum(wg*d['r'])
err = 24*np.sqrt(np.sum(wg**2*(d['r']-np.sum(wg*d['r']))**2))
print(f'Euler number from 80k points: {eul:.4f} +/- {err:.4f}')

# compare with the Fubini-Study (k=1) induced metric at the same points
reps = np.array([x['p'] for x in info])
r1 = rho(reps, 1)
print('FS metric, |Rm|^2 at special orbits relative to orbit A:', dict(zip(labels, np.round(r1/r1[0],3))))
print('Ricci-flat,  same ratios                              :', dict(zip(labels, np.round(rho(reps,12)/rho(reps,12)[0],3))))
