"""
Dwork-type quartic family  X_psi = { sum Z_i^4 - 4 psi prod Z_i = 0 }  (psi real).
Symmetry: G_psi = (Z4^2 x| S4) x conj, order 768.
Reuses k3metric machinery; charts / sampling / basis are generalised here.
"""
import itertools, math
from collections import defaultdict
import numpy as np
import scipy.sparse as sp
import k3metric as km
from k3metric import normalise, monomials, monomial_derivs, bilinear, metric, curvature, HOL, Data

PSI = 0.0


def set_psi(psi):
    global PSI
    PSI = float(psi)


def f(Z):
    return np.sum(Z ** 4, -1) - 4 * PSI * np.prod(Z, -1)


def grad(Z):
    N = Z.shape[0]
    g = 4 * Z ** 3
    for c in range(4):
        others = [j for j in range(4) if j != c]
        g[:, c] -= 4 * PSI * np.prod(Z[:, others], 1)
    return g


def hess(Z):
    N = Z.shape[0]
    H = np.zeros((N, 4, 4), complex)
    for c in range(4):
        H[:, c, c] = 12 * Z[:, c] ** 2
        for d in range(4):
            if d != c:
                others = [j for j in range(4) if j not in (c, d)]
                H[:, c, d] = -4 * PSI * np.prod(Z[:, others], 1)
    return H


def sample_points(n_lines, rng):
    p = rng.standard_normal((n_lines, 4)) + 1j * rng.standard_normal((n_lines, 4))
    q = rng.standard_normal((n_lines, 4)) + 1j * rng.standard_normal((n_lines, 4))
    ts = np.exp(2j * np.pi * np.arange(5) / 5)
    vals = np.stack([f(p + t * q) for t in ts], 1)
    co = np.fft.fft(vals, axis=1) / 5                       # coefficient of t^j
    a = co[:, :4] / co[:, 4:5]
    comp = np.zeros((n_lines, 4, 4), complex)
    comp[:, 1:, :-1] = np.eye(3)
    comp[:, :, -1] = -a
    t = np.linalg.eigvals(comp)
    Z = (p[:, None, :] + t[:, :, None] * q[:, None, :]).reshape(-1, 4)
    qq = np.repeat(q, 4, axis=0)
    for _ in range(3):
        Z = Z - (f(Z) / np.sum(grad(Z) * qq, 1))[:, None] * qq
    return normalise(Z)


def charts(Z):
    N = len(Z)
    n = np.arange(N)
    g = grad(Z)
    H = hess(Z)
    i0 = np.argmax(np.abs(Z), 1)
    A = np.abs(g).copy()
    A[n, i0] = -1
    ie = np.argmax(A, 1)
    mask = np.ones((N, 4), bool)
    mask[n, i0] = False
    mask[n, ie] = False
    loc = np.nonzero(mask)[1].reshape(N, 2)
    fe = g[n, ie]
    fa = g[n[:, None], loc]                                    # (N,2)
    dze = -fa / fe[:, None]
    J = np.zeros((N, 4, 2), complex)
    J[n, loc[:, 0], 0] = 1
    J[n, loc[:, 1], 1] = 1
    J[n, ie, :] = dze
    fab = H[n[:, None, None], loc[:, :, None], loc[:, None, :]]
    fae = H[n[:, None], loc, ie[:, None]]                      # (N,2)
    fee = H[n, ie, ie]
    Hs = -(fab + fae[:, :, None] * dze[:, None, :] + fae[:, None, :] * dze[:, :, None]
           + fee[:, None, None] * dze[:, :, None] * dze[:, None, :]) / fe[:, None, None]
    return dict(i0=i0, ie=ie, loc=loc, J=J, Hs=Hs, fe=fe)


km.charts = charts          # Data() and friends now use the psi-dependent charts


class BasisPsi(km.Basis):
    """Real bidegree-(k,k) polynomials invariant under G_psi."""

    def __init__(self, k):
        self.k = k
        mons = monomials(k)
        self.E = np.array(mons)
        idx = {m: i for i, m in enumerate(mons)}
        byres = defaultdict(list)
        for m in mons:
            byres[tuple((x - m[0]) % 4 for x in m)].append(m)
        orbit_of, orbits = {}, []
        perms = list(itertools.permutations(range(4)))
        for lst in byres.values():
            for a in lst:
                for b in lst:
                    if (a, b) in orbit_of:
                        continue
                    orb = set()
                    for pm in perms:
                        pa = tuple(a[i] for i in pm)
                        pb = tuple(b[i] for i in pm)
                        orb.add((pa, pb)); orb.add((pb, pa))
                    oid = len(orbits)
                    orbits.append(sorted(orb))
                    for x in orb:
                        orbit_of[x] = oid
        self.orbits = orbits
        self.M = len(orbits)
        ia, ib, oo = [], [], []
        for oid, orb in enumerate(orbits):
            for (a, b) in orb:
                ia.append(idx[a]); ib.append(idx[b]); oo.append(oid)
        self.ia, self.ib, self.oo = map(np.array, (ia, ib, oo))
        self.S = sp.csr_matrix((np.ones(len(oo)), (np.arange(len(oo)), self.oo)),
                               shape=(len(oo), self.M))
        c = np.zeros(self.M)
        for oid, orb in enumerate(orbits):
            a, b = orb[0]
            if a == b:
                c[oid] = math.factorial(k) / np.prod([math.factorial(x) for x in a])
        self.c_fs = c


def group():
    """Holomorphic part of G_psi (384 matrices)."""
    Ms = []
    I4 = np.eye(4)
    for perm in itertools.permutations(range(4)):
        P = I4[list(perm)]
        for a in itertools.product(range(4), repeat=3):
            if sum(a) % 4 == 0:
                Ms.append(P @ np.diag(1j ** np.array((0,) + a)))
    return np.array(Ms)


def rho(Z, basis, c, chunk=1500):
    """|Rm|^2 / <|Rm|^2>  at points Z (normalised)."""
    C = basis.C(c)
    k = basis.k
    out = []
    for s in range(0, len(Z), chunk):
        z = Z[s:s + chunk]
        ch = charts(z)
        mD = monomial_derivs(z, basis.E, ch, order=2)
        g, R, R2, Ric = curvature(bilinear(mD, C, HOL))
        out.append(k * k * R2 / 24)
    return np.concatenate(out)
