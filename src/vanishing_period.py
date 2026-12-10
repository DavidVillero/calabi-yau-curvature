"""
Vanishing-sphere period and m_Omega = E_FS[|Omega|^2/det g_FS] for the Dwork family in CP^{N-1},
and the parameter-free prediction of peak curvature
    rho_max ~ C_n (m_Omega / |Pi|^2)^(2/n) / c_n ,   C_2 = 24 pi^2,  C_3 = (24/5)(2 pi^2)^(4/3),
c_n = k^2 <|Rm|^2> (24 for the quartic, 120 for the quintic).
"""
import numpy as np
from cy import Family

C_LOCAL = {2: 24 * np.pi ** 2, 3: 24 / 5 * (2 * np.pi ** 2) ** (4 / 3)}
C_NORM = {2: 24.0, 3: 120.0}


def faff(x, N, psi):
    pr = np.prod(x, -1)
    f = 1 + np.sum(x ** N, -1) - N * psi * pr
    g = N * x ** (N - 1)
    for c in range(N - 1):
        g[..., c] -= N * psi * np.prod(np.delete(x, c, axis=-1), -1)
    return f, g


def sphere(m, nq):
    """Points n on S^m in R^{m+1}, coordinate tangent vectors, quadrature weights (angles)."""
    if m == 2:
        th, wt = np.polynomial.legendre.leggauss(nq)
        th = (th + 1) * np.pi / 2; wt = wt * np.pi / 2
        ph = (np.arange(2 * nq) + 0.5) * np.pi / nq; wp = np.full(2 * nq, np.pi / nq)
        T, P = np.meshgrid(th, ph, indexing='ij')
        W = np.outer(wt, wp)
        n = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1)
        d1 = np.stack([np.cos(T) * np.cos(P), np.cos(T) * np.sin(P), -np.sin(T)], -1)
        d2 = np.stack([-np.sin(T) * np.sin(P), np.sin(T) * np.cos(P), 0 * T], -1)
        return n, [d1, d2], W
    if m == 3:
        x, wx = np.polynomial.legendre.leggauss(nq)
        ch = (x + 1) * np.pi / 2; wc = wx * np.pi / 2
        ph = (np.arange(2 * nq) + 0.5) * np.pi / nq; wp = np.full(2 * nq, np.pi / nq)
        A, B, P = np.meshgrid(ch, ch, ph, indexing='ij')
        W = wc[:, None, None] * wc[None, :, None] * wp[None, None, :]
        sa, ca, sb, cb, sp_, cp = np.sin(A), np.cos(A), np.sin(B), np.cos(B), np.sin(P), np.cos(P)
        n = np.stack([ca, sa * cb, sa * sb * cp, sa * sb * sp_], -1)
        d1 = np.stack([-sa, ca * cb, ca * sb * cp, ca * sb * sp_], -1)
        d2 = np.stack([0 * A, -sa * sb, sa * cb * cp, sa * cb * sp_], -1)
        d3 = np.stack([0 * A, 0 * A, -sa * sb * sp_, sa * sb * cp], -1)
        return n, [d1, d2, d3], W
    raise ValueError


def vanishing_period(N, psi, nq=None, psi0=0.9995, dpsi=0.004):
    nq = nq or 40
    m = N - 2
    n, ds, W = sphere(m, nq)
    Q = 0.5 * (N * (N - 1) * np.sum(n ** 2, -1)
               - N * psi0 * (np.sum(n, -1) ** 2 - np.sum(n ** 2, -1)))
    t = 1j * np.sqrt(N * (1 - psi0) / Q)
    for p in list(np.arange(psi0, psi, -dpsi)) + [psi]:
        for _ in range(4):
            x = 1 + t[..., None] * n
            fv, g = faff(x, N, p)
            t = t - fv / np.sum(g * n, -1)
    for _ in range(20):
        x = 1 + t[..., None] * n
        fv, g = faff(x, N, psi)
        t = t - fv / np.sum(g * n, -1)
    x = 1 + t[..., None] * n
    fv, g = faff(x, N, psi)
    gn = np.sum(g * n, -1)
    vecs = []
    for d in ds:
        td = -t * np.sum(g * d, -1) / gn
        vecs.append(t[..., None] * d + td[..., None] * n)
    Nv = np.conj(g)
    M = np.stack(vecs + [Nv], -1)
    om = np.linalg.det(M) / np.sum(g * Nv, -1)
    return abs(np.sum(om * W)), np.abs(fv).max()


def m_omega(N, psi, n_lines=40000, seed=0, chunk=5000):
    fam = Family(N, psi)
    rng = np.random.default_rng(seed)
    vals = []
    for s in range(0, n_lines, chunk):
        Z = fam.sample(chunk, rng)
        ch = fam.charts(Z)
        vals.append(1 / np.abs(ch['fe']) ** 2 / fam.fs_det(Z, ch))
    v = np.concatenate(vals)
    return v.mean(), v.std() / np.sqrt(len(v))


def predict(N, psi, **kw):
    n = N - 2
    Pi, res = vanishing_period(N, psi)
    mO, dmO = m_omega(N, psi, **kw)
    rho = C_LOCAL[n] * (mO / Pi ** 2) ** (2 / n) / C_NORM[n]
    return rho, rho * (2 / n) * dmO / mO, Pi, mO


if __name__ == '__main__':
    if 0: print('check, quartic (earlier: psi=0.5 -> 5.90, 0.7 -> 11.29, 0.8 -> 18.07):')
    for psi in ([0.5, 0.7, 0.8] if 0 else []):
        r, dr, Pi, mO = predict(4, psi)
        print(f'  psi={psi}: rho_pred={r:.3f} +/- {dr:.3f}   Pi={Pi:.6f}')
    print('quintic:')
    for psi in [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98]:
        r, dr, Pi, mO = predict(5, psi)
        Pi2, _ = vanishing_period(5, psi, nq=32)
        print(f'  psi={psi:.2f}: Pi={Pi:.7f} ({Pi2:.7f})  Pi/(1-psi)={Pi/(1-psi):.5f}  m_Omega={mO:.5f}  rho_pred={r:.3f} +/- {dr:.3f}', flush=True)
