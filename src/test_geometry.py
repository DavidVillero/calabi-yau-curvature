"""Finite-difference checks of the analytic metric and curvature code."""
import numpy as np
from k3metric import *


def move(Z0, ch0, n, delta):
    """Move point n of Z0 by delta (2 complex) in its own chart, staying on X."""
    Z = Z0[n].copy()
    loc = ch0['loc'][n]; ie = ch0['ie'][n]
    Q0 = -(np.sum(Z ** 4) - Z[ie] ** 4)
    Z[loc] += delta
    Q = -(np.sum(Z ** 4) - Z[ie] ** 4)
    Z[ie] = Z[ie] * (Q / Q0) ** 0.25
    return Z


def eval_P(Zs, basis, C, order=2, chart_from=None):
    ch = charts(Zs) if chart_from is None else chart_from
    mD = monomial_derivs(Zs, basis.E, ch, order=order)
    return mD, bilinear(mD, C, HOL if order == 2 else HOL[:3])


def chart_copy(ch, n, Zs):
    """Chart of point n applied to new points Zs (same i0, ie, loc)."""
    N = len(Zs)
    ch1 = {'i0': np.full(N, ch['i0'][n]), 'ie': np.full(N, ch['ie'][n]),
           'loc': np.tile(ch['loc'][n], (N, 1))}
    nn = np.arange(N)
    Ze = Zs[nn, ch1['ie']]
    Zl = Zs[nn[:, None], ch1['loc']]
    dze = -(Zl ** 3) / (Ze ** 3)[:, None]
    J = np.zeros((N, 4, 2), complex)
    J[nn, ch1['loc'][:, 0], 0] = 1; J[nn, ch1['loc'][:, 1], 1] = 1; J[nn, ch1['ie'], :] = dze
    Hs = -3 * (np.einsum('na,ab->nab', Zl ** 2, np.eye(2))
               + (Ze ** 2)[:, None, None] * dze[:, :, None] * dze[:, None, :]) / (Ze ** 3)[:, None, None]
    ch1.update(J=J, Hs=Hs, fe=4 * Ze ** 3)
    return ch1


def ddbar_fd(fun, Z0, ch0, n, h):
    """Numerical d_a dbar_b of scalar fun(points) at point n (2x2)."""
    out = np.zeros((2, 2), complex)
    dirs = {}
    for a in range(2):
        for part in [1, 1j]:
            e = np.zeros(2, complex); e[a] = part * h
            dirs[(a, part)] = e
    # d_a dbar_b = 1/4 (dx_a - i dy_a)(dx_b + i dy_b)
    for a in range(2):
        for b in range(2):
            val = 0
            for pa, ca in [(1, 1), (1j, -1j)]:
                for pb, cb in [(1, 1), (1j, 1j)]:
                    ea = dirs[(a, pa)]; eb = dirs[(b, pb)]
                    pts = np.array([move(Z0, ch0, n, s1 * ea + s2 * eb)
                                    for s1 in (1, -1) for s2 in (1, -1)])
                    f = fun(pts)
                    d2 = (f[0] - f[1] - f[2] + f[3]) / (4 * h * h)
                    val += ca * cb * d2
            out[a, b] = val / 4
    return out


if __name__ == '__main__':
    rng = np.random.default_rng(1)
    k = 4
    basis = Basis(k)
    c = basis.c_fs * (1 + 0.3 * rng.standard_normal(basis.M))   # generic invariant P
    C = basis.C(c)
    Z = sample_points(3, rng)
    ch = charts(Z)
    mD, Pd = eval_P(Z, basis, C, chart_from=ch)
    g, R, R2, Ric = curvature(Pd)
    for n in range(4):
        chn = None
        def K(pts):
            ch1 = chart_copy(ch, n, pts)
            md = monomial_derivs(pts, basis.E, ch1, order=1)
            return np.log(bilinear(md, C, [()])[((), ())].real)
        def logdet(pts):
            ch1 = chart_copy(ch, n, pts)
            md = monomial_derivs(pts, basis.E, ch1, order=1)
            return np.log(np.linalg.det(metric(bilinear(md, C, HOL[:3]))).real)
        gfd = ddbar_fd(K, Z, ch, n, 1e-4)
        ricfd = -ddbar_fd(logdet, Z, ch, n, 1e-3)
        eg = np.abs(g[n]-gfd).max()/np.abs(g[n]).max(); er = np.abs(Ric[n]-ricfd).max()/np.abs(Ric[n]).max()
        assert eg < 1e-5 and er < 1e-3, (n, eg, er)
        print(f'pt {n}: |g-gfd|/|g| = {np.abs(g[n]-gfd).max()/np.abs(g[n]).max():.2e}   '
              f'|Ric-Ricfd|/|Ric| = {np.abs(Ric[n]-ricfd).max()/np.abs(Ric[n]).max():.2e}')
    print('test_geometry: all checks passed')
