"""Fit quintic metrics along the Dwork family and locate the curvature peak (on and off the vanishing S^3)."""
import numpy as np, time, pickle, sys
from scipy.optimize import minimize
from cy import *
from vanishing_period import sphere, faff, predict


def r2_at(fam, basis, C, Z):
    ch = fam.charts(Z)
    mD = fam.monomial_derivs(Z, basis.E, ch, order=2)
    g, R2, Ric = curvature(bilinear(mD, C, fam.HOL), fam.n)
    return R2


def s3_points(N, psi, nq=10, psi0=0.9995, dpsi=0.004):
    n, ds, W = sphere(N - 2, nq)
    n = n.reshape(-1, N - 1)
    Q = 0.5 * (N * (N - 1) * np.sum(n ** 2, -1) - N * psi0 * (np.sum(n, -1) ** 2 - np.sum(n ** 2, -1)))
    t = 1j * np.sqrt(N * (1 - psi0) / Q)
    for p in list(np.arange(psi0, psi, -dpsi)) + [psi]:
        for _ in range(4):
            x = 1 + t[:, None] * n
            fv, g = faff(x, N, p)
            t = t - fv / np.sum(g * n, -1)
    x = 1 + t[:, None] * n
    return normalise(np.hstack([np.ones((len(x), 1)), x]))


def project(fam, Z):
    for _ in range(8):
        g = fam.grad(Z)
        Z = Z - (fam.f(Z) / np.sum(np.abs(g) ** 2, 1))[:, None] * np.conj(g)
    return Z


def refine(fam, basis, C, z0, iters=400):
    """Maximise |Rm|^2 near z0 (local real coordinates in the tangent space)."""
    N = fam.N
    u = z0 / np.linalg.norm(z0)
    g = fam.grad(z0[None])[0]
    A = np.stack([u.conj(), g])
    _, _, vh = np.linalg.svd(A)
    Wt = vh[2:].conj().T                      # N x n tangent basis
    scale = 0.02

    def pt(v):
        d = v[:fam.n] + 1j * v[fam.n:]
        return normalise(project(fam, (u + scale * Wt @ d)[None]))

    fun = lambda v: -r2_at(fam, basis, C, pt(v))[0]
    r = minimize(fun, np.zeros(2 * fam.n), method='Nelder-Mead',
                 options=dict(maxiter=iters, xatol=1e-6, fatol=1e-10))
    return -r.fun, pt(r.x)[0]


def run(psi, ks, n_train=int(__import__('os').environ.get('NTRAIN', 4000)), seed=11):
    fam = Family(5, psi)
    rng = np.random.default_rng(seed)
    Ztr = fam.sample(n_train, rng)
    Zva = fam.sample(1000, rng)
    Zs3 = s3_points(5, psi)
    rho_pred = predict(5, psi, n_lines=20000)[0]
    res = []
    for k in ks:
        t = time.time()
        b = Basis(5, k)
        c = fit(fam, b, DataF(fam, Ztr, b))
        ev = evaluate(fam, b, c, Zva, chunk=200)
        C = b.C(c)
        norm = 120 / k ** 2                     # <|Rm|^2> fixed by c2.H = 50
        r_s3 = np.concatenate([r2_at(fam, b, C, Zs3[i:i + 200]) for i in range(0, len(Zs3), 200)]) / norm
        top = np.argsort(-r_s3)[:3]
        refined = [refine(fam, b, C, Zs3[i]) for i in top]
        peak = max(x[0] for x in refined) / norm
        rec = dict(psi=psi, k=k, M=b.M, sigma=ev['sigma'], c2H=k * k * ev['meanR2'] * 50 / 120,
                   sample_max=ev['R2'].max() / norm, s3_max=r_s3.max(), s3_min=r_s3.min(),
                   peak=peak, pred=rho_pred, c=c)
        res.append(rec)
        print(f"psi={psi:.2f} k={k:2d} M={b.M:3d} sigma={rec['sigma']:.1e} c2.H={rec['c2H']:.2f}  "
              f"sampled max {rec['sample_max']:.3f}  S3 range [{rec['s3_min']:.3f}, {rec['s3_max']:.3f}]  "
              f"refined peak {peak:.3f}  predicted {rho_pred:.3f}  ({time.time() - t:.0f}s)", flush=True)
    return res


if __name__ == '__main__':
    ks = [int(x) for x in sys.argv[1].split(',')]
    allres = []
    for psi in [float(x) for x in sys.argv[2:]]:
        allres += run(psi, ks)
        pickle.dump(allres, open(f"qscan_{sys.argv[1].replace(',', '_')}_{sys.argv[2]}.pkl", 'wb'))
