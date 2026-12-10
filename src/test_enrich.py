import numpy as np, time, jax, jax.numpy as jnp
from enrich import *
from cy import Family, Basis
from local_models import kp_of_tau
from quintic_scan import s3_points
# 1. Kp vs direct formula, and derivative continuity at the switch
kp = kp_of_tau(3)
for t in [1.05, 1.2, 1.39, 1.41, 2.0, 50.0]:
    assert abs(float(Kp(t)) - float(kp(t))) < 1e-12
    print(t, float(Kp(t)), float(kp(t)), [float(x) for x in (jax.grad(Kp)(t), jax.grad(jax.grad(Kp))(t), jax.grad(jax.grad(jax.grad(Kp)))(t))])
print('Kp(1)=', float(Kp(1.0)), 'Kp(0.9)=', float(Kp(0.9)))
# 2. s on the vanishing S^3
for psi in [0.8, 0.9, 0.95]:
    fam = Family(5, psi); enr = Enrichment(fam, 0.01)
    Zs = s3_points(5, psi, nq=6); s = enr.s(Zs)
    print('psi', psi, 'nodes', len(enr.P), 's0 on S3: mean %.5f rel spread %.2e' % (s[:,0].mean(), np.ptp(s[:,0])/s[:,0].mean()), ' next nearest node s:', np.sort(s,1)[:,1].min())
# 3. finite-difference check of enrichment dd-bar and (2,2) derivative consistency via Ricci of a test metric
fam = Family(5, 0.8); enr = Enrichment(fam, 0.012, n_w=2)
rng = np.random.default_rng(0); Z = np.vstack([fam.sample(2, rng)[:4], s3_points(5, 0.8, nq=3)[:3]])
ch = fam.charts(Z); X = enr.dd(Z, ch)
def Phi(zpts, m):   # potential itself by numerical quadrature of phi' from s=0... use phi(s)=int_0^s
    s = enr.s(zpts); xs, ws = np.polynomial.legendre.leggauss(60)
    out = 0
    for x, w_ in zip(xs, ws):
        u = s*(x+1)/2
        out = out + w_*s/2 * u**m * (1 - u)**8 * np.asarray(Kp(jnp.asarray(u/enr.eps)))   # same profile as enrich.py (p = 8)
    return out.sum(1)
def move(n, d):
    z = Z[n].copy(); loc, ie = ch['loc'][n], ch['ie'][n]
    z[loc] += d
    for _ in range(30):
        g = fam.grad(z[None])[0]; z[ie] -= fam.f(z[None])[0]/g[ie]
    return z
h = 1e-4
for n in range(len(Z)):
    for m in range(2):
        fd = np.zeros((3,3), complex)
        for a in range(3):
            for b in range(3):
                val = 0
                for pa, ca in [(1,1),(1j,-1j)]:
                    for pb, cb in [(1,1),(1j,1j)]:
                        ea = np.zeros(3, complex); ea[a] = pa*h; eb = np.zeros(3, complex); eb[b] = pb*h
                        pts = np.array([move(n, s1*ea+s2*eb) for s1 in (1,-1) for s2 in (1,-1)])
                        f = Phi(pts, m); val += ca*cb*(f[0]-f[1]-f[2]+f[3])/(4*h*h)
                fd[a,b] = val/4
        err = np.abs(fd - X[n,m]).max()/np.abs(X[n,m]).max()
        print(n, m, 'rel err dd-bar %.1e' % err, ' |X| %.2e' % np.abs(X[n,m]).max())
        assert err < 1e-4, f'enrichment dd-bar mismatch at point {n}, term {m}: {err:.1e}'
print('test_enrich: all checks passed')
