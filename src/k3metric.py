"""
Numerical Ricci-flat (Calabi-Yau) metric on the Fermat quartic K3 surface
    X = { Z0^4 + Z1^4 + Z2^4 + Z3^4 = 0 } in CP^3,
using a symmetric "algebraic" Kahler potential  K = log P(Z, Zbar),
P a real bidegree-(k,k) polynomial invariant under G = (Z4^3 x| S4) and complex
conjugation, fitted by Gauss-Newton / Levenberg-Marquardt to the Monge-Ampere
equation  det g = const * |Omega|^2  (Headrick-Nassar style "optimal" metrics).

Curvature is computed exactly from the fitted potential (analytic derivatives up to
order (2,2), via the moment-cumulant formula for derivatives of log P).
"""
import itertools, math
from collections import defaultdict
import numpy as np
import scipy.sparse as sp

# ----------------------------------------------------------------------------- sampling

def sample_points(n_lines, rng):
    """Intersect random lines (U(4)-invariant) with X. Points are distributed by the
    restricted Fubini-Study volume form (Shiffman-Zelditch / Douglas et al.).
    Returns homogeneous coords normalised so the largest |Z_c| equals 1."""
    p = rng.standard_normal((n_lines, 4)) + 1j * rng.standard_normal((n_lines, 4))
    q = rng.standard_normal((n_lines, 4)) + 1j * rng.standard_normal((n_lines, 4))
    co = np.stack([math.comb(4, j) * np.sum(p ** (4 - j) * q ** j, axis=1)
                   for j in range(5)], axis=1)                 # coefficient of t^j
    a = co[:, :4] / co[:, 4:5]
    comp = np.zeros((n_lines, 4, 4), complex)
    comp[:, 1:, :-1] = np.eye(3)
    comp[:, :, -1] = -a
    t = np.linalg.eigvals(comp)
    Z = (p[:, None, :] + t[:, :, None] * q[:, None, :]).reshape(-1, 4)
    for _ in range(2):  # Newton polish along the line direction
        qq = np.repeat(q, 4, axis=0)
        f = np.sum(Z ** 4, 1)
        df = np.sum(4 * Z ** 3 * qq, 1)
        Z = Z - (f / df)[:, None] * qq
    return normalise(Z)


def normalise(Z):
    i0 = np.argmax(np.abs(Z), axis=1)
    return Z / Z[np.arange(len(Z)), i0][:, None]

# ----------------------------------------------------------------------------- charts

def charts(Z):
    """Local holomorphic coords: patch coord i0 (=1), eliminated coord ie (largest
    remaining |Z|, i.e. largest |df/dZ|), local coords (ia, ib).
    Returns J[n,c,a] = dZ_c/dz_a and Hs[n,a,b] = d^2 Z_ie/dz_a dz_b, plus indices."""
    N = len(Z)
    A = np.abs(Z).copy()
    n = np.arange(N)
    i0 = np.argmax(A, 1)
    A[n, i0] = -1
    ie = np.argmax(A, 1)
    mask = np.ones((N, 4), bool)
    mask[n, i0] = False
    mask[n, ie] = False
    loc = np.nonzero(mask)[1].reshape(N, 2)                  # sorted local indices
    Ze = Z[n, ie]
    Zl = Z[n[:, None], loc]                                   # (N,2)
    dze = -(Zl ** 3) / (Ze ** 3)[:, None]                     # dz_e/dz_a
    J = np.zeros((N, 4, 2), complex)
    J[n, loc[:, 0], 0] = 1
    J[n, loc[:, 1], 1] = 1
    J[n, ie, :] = dze
    # z_e,ab = -3 (Z_a^2 delta_ab + Z_e^2 z_e,a z_e,b) / Z_e^3
    Hs = -3 * (np.einsum('na,ab->nab', Zl ** 2, np.eye(2))
               + (Ze ** 2)[:, None, None] * dze[:, :, None] * dze[:, None, :]) / (Ze ** 3)[:, None, None]
    fe = 4 * Ze ** 3
    return dict(i0=i0, ie=ie, loc=loc, J=J, Hs=Hs, fe=fe)

# ----------------------------------------------------------------------------- monomials

def monomials(k):
    return [e for e in itertools.product(range(k + 1), repeat=4) if sum(e) == k]


HOL = [(), (0,), (1,), (0, 0), (0, 1), (1, 1)]   # holomorphic multi-indices used


def monomial_derivs(Z, E, ch, order=1):
    """m_D(z) for D in HOL (up to `order`), in local coords. Returns dict D -> (N, n_mon)."""
    N = len(Z)
    k = E.max()
    Zp = np.ones((N, 4, k + 1), complex)
    for e in range(1, k + 1):
        Zp[:, :, e] = Zp[:, :, e - 1] * Z
    cidx = np.arange(4)

    def mono(Eshift, coef):
        ok = (Eshift >= 0).all(1)
        Es = np.clip(Eshift, 0, None)
        val = np.prod(Zp[:, cidx[None, :], Es], axis=2)        # (N, n_mon)
        return val * (coef * ok)[None, :]

    out = {(): mono(E, np.ones(len(E)))}
    mc = np.stack([mono(E - np.eye(4, dtype=int)[c], E[:, c]) for c in range(4)], axis=2)  # (N,nm,4)
    J = ch['J']
    out[(0,)] = np.einsum('nic,nc->ni', mc, J[:, :, 0])
    out[(1,)] = np.einsum('nic,nc->ni', mc, J[:, :, 1])
    if order >= 2:
        mcd = np.zeros(mc.shape + (4,), complex)
        for c in range(4):
            for d in range(c, 4):
                Es = E - np.eye(4, dtype=int)[c] - np.eye(4, dtype=int)[d]
                coef = E[:, c] * (E[:, d] - (c == d))
                mcd[:, :, c, d] = mono(Es, coef)
                mcd[:, :, d, c] = mcd[:, :, c, d]
        mie = mc[np.arange(N), :, ch['ie']]                       # (N, nm)
        for (a, b) in [(0, 0), (0, 1), (1, 1)]:
            out[(a, b)] = (np.einsum('nicd,nc,nd->ni', mcd, J[:, :, a], J[:, :, b])
                           + mie * ch['Hs'][:, a, b][:, None])
    return out

# ----------------------------------------------------------------------------- invariant basis

class Basis:
    """G-invariant real bidegree (k,k) polynomials:  P = m(Z)^T C m(Zbar),
    C = sum_m c_m C^m,  C^m = indicator of an orbit of monomial pairs (alpha,beta),
    alpha = beta mod 4 componentwise, under S4 (simultaneous) and swap."""

    def __init__(self, k):
        self.k = k
        mons = monomials(k)
        self.E = np.array(mons)
        idx = {m: i for i, m in enumerate(mons)}
        byres = defaultdict(list)
        for m in mons:
            byres[tuple(x % 4 for x in m)].append(m)
        orbit_of, orbits = {}, []
        for lst in byres.values():
            for a in lst:
                for b in lst:
                    if (a, b) in orbit_of:
                        continue
                    orb = set()
                    for pm in itertools.permutations(range(4)):
                        pa = tuple(a[pm[i]] for i in range(4))
                        pb = tuple(b[pm[i]] for i in range(4))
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
        # FS^k = (sum |Z|^2)^k = sum_gamma multinom(k,gamma) |Z^gamma|^2
        c = np.zeros(self.M)
        for oid, orb in enumerate(orbits):
            a, b = orb[0]
            if a == b:
                c[oid] = math.factorial(k) / np.prod([math.factorial(x) for x in a])
        self.c_fs = c

    def C(self, c):
        nm = len(self.E)
        C = np.zeros((nm, nm))
        np.add.at(C, (self.ia, self.ib), c[self.oo])
        return C

    def features(self, mD, pairs, chunk=400):
        """F[(D,E)] : (N, M) complex,  F_m = m_D^T C^m conj(m_E)."""
        N = mD[()].shape[0]
        out = {}
        for (D, Eb) in pairs:
            F = np.zeros((N, self.M), complex)
            for s in range(0, N, chunk):
                X = mD[D][s:s + chunk][:, self.ia] * np.conj(mD[Eb][s:s + chunk][:, self.ib])
                F[s:s + chunk] = (self.S.T @ X.T).T
            out[(D, Eb)] = F
        return out

# ----------------------------------------------------------------------------- geometry from P

def set_partitions(lst):
    if not lst:
        yield []
        return
    first, rest = lst[0], lst[1:]
    for part in set_partitions(rest):
        yield [[first]] + part
        for i in range(len(part)):
            yield part[:i] + [[first] + part[i]] + part[i + 1:]


def logderiv(Pd, hol, ahol):
    """d^hol dbar^ahol log P via moment-cumulant formula. Pd[(D,E)] arrays, D,E sorted tuples."""
    slots = [('h', a) for a in hol] + [('a', b) for b in ahol]
    P0 = Pd[((), ())]
    res = 0
    for part in set_partitions(list(range(len(slots)))):
        term = (-1) ** (len(part) - 1) * math.factorial(len(part) - 1)
        for B in part:
            D = tuple(sorted(slots[i][1] for i in B if slots[i][0] == 'h'))
            Eb = tuple(sorted(slots[i][1] for i in B if slots[i][0] == 'a'))
            term = term * Pd[(D, Eb)] / P0
        res = res + term
    return res


def bilinear(mD, C, Ds):
    """Pd[(D,E)] = m_D^T C conj(m_E) for D,E in Ds."""
    U = {Eb: np.conj(mD[Eb]) @ C.T for Eb in Ds}
    return {(D, Eb): np.sum(mD[D] * U[Eb], axis=1) for D in Ds for Eb in Ds}


def metric(Pd):
    g = np.empty(Pd[((), ())].shape + (2, 2), complex)
    for a in range(2):
        for b in range(2):
            g[:, a, b] = logderiv(Pd, (a,), (b,))
    return g


def curvature(Pd):
    """Returns g (N,2,2), R[n,i,j,k,l] = R_{i jbar k lbar}, |R|^2 (hermitian norm), Ricci."""
    g = metric(Pd)
    N = g.shape[0]
    L3h = np.empty((N, 2, 2, 2), complex)   # d_i d_k dbar_q K   [i,k,q]
    L3a = np.empty((N, 2, 2, 2), complex)   # d_p dbar_j dbar_l K [p,j,l]
    L4 = np.empty((N, 2, 2, 2, 2), complex)  # d_i d_k dbar_j dbar_l K [i,j,k,l]
    for i in range(2):
        for k in range(2):
            for q in range(2):
                L3h[:, i, k, q] = logderiv(Pd, (i, k), (q,))
                L3a[:, i, k, q] = logderiv(Pd, (i,), (k, q))
            for j in range(2):
                for l in range(2):
                    L4[:, i, j, k, l] = logderiv(Pd, (i, k), (j, l))
    B = np.linalg.inv(np.transpose(g, (0, 2, 1)))           # B_{ip} = g^{i pbar}
    # R_{i jbar k lbar} = -L4 + g^{p qbar} d_k g_{i qbar} dbar_l g_{p jbar}
    R = -L4 + np.einsum('npq,nikq,npjl->nijkl', B, L3h, L3a)
    R2 = np.einsum('nijkl,npqrs,nip,njq,nkr,nls->n', R, np.conj(R), B, np.conj(B), B, np.conj(B)).real
    Ric = np.einsum('nijkl,nkl->nij', R, B)                  # g^{k lbar} R_{i jbar k lbar}
    return g, R, R2, Ric

# ----------------------------------------------------------------------------- data container

class Data:
    def __init__(self, Z, basis, order=1):
        self.Z = Z
        self.ch = charts(Z)
        self.mD = monomial_derivs(Z, basis.E, self.ch, order=order)
        # Fubini-Study reference metric (k=1, C = I)
        E1 = np.eye(4, dtype=int)
        m1 = monomial_derivs(Z, E1, self.ch, order=1)
        Pfs = bilinear(m1, np.eye(4), HOL[:3])
        self.gfs = metric(Pfs)
        self.detfs = np.linalg.det(self.gfs).real
        self.Pfs0 = Pfs[((), ())].real
        absO2 = 1 / np.abs(self.ch['fe']) ** 2               # |Omega|^2 in local coords
        self.logO = np.log(absO2)
        w = absO2 / self.detfs                                 # CY-measure weights
        self.w = w / w.sum()
