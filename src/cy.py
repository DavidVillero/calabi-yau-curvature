"""
Dimension-generic symmetric "algebraic" Ricci-flat metrics on Dwork-type hypersurfaces
    X_psi = { sum_{i<N} Z_i^N - N psi prod Z_i = 0 } in CP^{N-1},   n = N - 2 complex dims.
N = 4: quartic K3 family,  N = 5: quintic threefold family.
Symmetry used: S_N x (Z_N)^{N-1}/... (phases with sum = 0 mod N) x complex conjugation (psi real).
"""
import itertools, math
from collections import defaultdict
import numpy as np
import scipy.sparse as sp


class Family:
    def __init__(self, N, psi):
        self.N, self.n, self.psi = N, N - 2, float(psi)
        self.HOL = [()] + [(a,) for a in range(self.n)] + \
                   [(a, b) for a in range(self.n) for b in range(a, self.n)]
        self.HOL1 = self.HOL[:1 + self.n]

    # --- polynomial
    def f(self, Z):
        return np.sum(Z ** self.N, -1) - self.N * self.psi * np.prod(Z, -1)

    def grad(self, Z):
        N = self.N
        g = N * Z ** (N - 1)
        for c in range(N):
            g[:, c] -= N * self.psi * np.prod(np.delete(Z, c, axis=1), 1)
        return g

    def hess(self, Z):
        N = self.N
        H = np.zeros((len(Z), N, N), complex)
        for c in range(N):
            H[:, c, c] = N * (N - 1) * Z[:, c] ** (N - 2)
            for d in range(N):
                if d != c:
                    H[:, c, d] = -N * self.psi * np.prod(np.delete(Z, [c, d], axis=1), 1)
        return H

    # --- sampling (restricted Fubini-Study measure)
    def sample(self, n_lines, rng):
        N = self.N
        p = rng.standard_normal((n_lines, N)) + 1j * rng.standard_normal((n_lines, N))
        q = rng.standard_normal((n_lines, N)) + 1j * rng.standard_normal((n_lines, N))
        ts = np.exp(2j * np.pi * np.arange(N + 1) / (N + 1))
        vals = np.stack([self.f(p + t * q) for t in ts], 1)
        co = np.fft.fft(vals, axis=1) / (N + 1)
        a = co[:, :N] / co[:, N:N + 1]
        comp = np.zeros((n_lines, N, N), complex)
        comp[:, 1:, :-1] = np.eye(N - 1)
        comp[:, :, -1] = -a
        t = np.linalg.eigvals(comp)
        Z = (p[:, None, :] + t[:, :, None] * q[:, None, :]).reshape(-1, N)
        qq = np.repeat(q, N, axis=0)
        for _ in range(3):
            Z = Z - (self.f(Z) / np.sum(self.grad(Z) * qq, 1))[:, None] * qq
        return normalise(Z)

    # --- charts
    def charts(self, Z):
        N, n = self.N, self.n
        M = len(Z)
        idx = np.arange(M)
        g = self.grad(Z)
        H = self.hess(Z)
        i0 = np.argmax(np.abs(Z), 1)
        A = np.abs(g).copy()
        A[idx, i0] = -1
        ie = np.argmax(A, 1)
        mask = np.ones((M, N), bool)
        mask[idx, i0] = False
        mask[idx, ie] = False
        loc = np.nonzero(mask)[1].reshape(M, n)
        fe = g[idx, ie]
        fa = g[idx[:, None], loc]
        dze = -fa / fe[:, None]
        J = np.zeros((M, N, n), complex)
        for a in range(n):
            J[idx, loc[:, a], a] = 1
        J[idx, ie, :] = dze
        fab = H[idx[:, None, None], loc[:, :, None], loc[:, None, :]]
        fae = H[idx[:, None], loc, ie[:, None]]
        fee = H[idx, ie, ie]
        Hs = -(fab + fae[:, :, None] * dze[:, None, :] + fae[:, None, :] * dze[:, :, None]
               + fee[:, None, None] * dze[:, :, None] * dze[:, None, :]) / fe[:, None, None]
        return dict(i0=i0, ie=ie, loc=loc, J=J, Hs=Hs, fe=fe)

    def fs_det(self, Z, ch):
        """det of Fubini-Study metric d dbar log|Z|^2 in the chart."""
        J = ch['J']
        nz = np.sum(np.abs(Z) ** 2, 1)
        P = np.eye(self.N)[None] / nz[:, None, None] - np.einsum('na,nb->nab', np.conj(Z), Z) / nz[:, None, None] ** 2
        G = np.einsum('nca,ncd,ndb->nab', J, P, np.conj(J))
        return np.linalg.det(G).real

    # --- monomials and derivatives
    def monomial_derivs(self, Z, E, ch, order=1):
        N, n = self.N, self.n
        M = len(Z)
        k = E.max()
        Zp = np.ones((M, N, k + 1), complex)
        for e in range(1, k + 1):
            Zp[:, :, e] = Zp[:, :, e - 1] * Z
        cidx = np.arange(N)
        I = np.eye(N, dtype=int)

        def mono(Es, coef):
            ok = (Es >= 0).all(1)
            val = np.prod(Zp[:, cidx[None, :], np.clip(Es, 0, None)], axis=2)
            return val * (coef * ok)[None, :]

        out = {(): mono(E, np.ones(len(E)))}
        mc = np.stack([mono(E - I[c], E[:, c]) for c in range(N)], axis=2)
        J = ch['J']
        for a in range(n):
            out[(a,)] = np.einsum('nic,nc->ni', mc, J[:, :, a])
        if order >= 2:
            mcd = np.zeros(mc.shape + (N,), complex)
            for c in range(N):
                for d in range(c, N):
                    mcd[:, :, c, d] = mono(E - I[c] - I[d], E[:, c] * (E[:, d] - (c == d)))
                    mcd[:, :, d, c] = mcd[:, :, c, d]
            mie = mc[np.arange(M), :, ch['ie']]
            for a in range(n):
                for b in range(a, n):
                    out[(a, b)] = (np.einsum('nicd,nc,nd->ni', mcd, J[:, :, a], J[:, :, b])
                                   + mie * ch['Hs'][:, a, b][:, None])
        return out


def normalise(Z):
    i0 = np.argmax(np.abs(Z), axis=1)
    return Z / Z[np.arange(len(Z)), i0][:, None]


class Basis:
    """Real G-invariant bidegree-(k,k) polynomials P = m^T C conj(m)."""

    def __init__(self, N, k):
        self.N, self.k = N, k
        mons = [e for e in itertools.product(range(k + 1), repeat=N) if sum(e) == k]
        self.E = np.array(mons)
        idx = {m: i for i, m in enumerate(mons)}
        byres = defaultdict(list)
        for m in mons:
            byres[tuple((x - m[0]) % N for x in m)].append(m)
        perms = list(itertools.permutations(range(N)))
        orbit_of, orbits = {}, []
        for lst in byres.values():
            for a in lst:
                for b in lst:
                    if (a, b) in orbit_of:
                        continue
                    orb = set()
                    for pm in perms:
                        pa = tuple(a[i] for i in pm); pb = tuple(b[i] for i in pm)
                        orb.add((pa, pb)); orb.add((pb, pa))
                    for x in orb:
                        orbit_of[x] = len(orbits)
                    orbits.append(sorted(orb))
        self.M = len(orbits)
        ia, ib, oo = [], [], []
        for oid, orb in enumerate(orbits):
            for (a, b) in orb:
                ia.append(idx[a]); ib.append(idx[b]); oo.append(oid)
        self.ia, self.ib, self.oo = map(np.array, (ia, ib, oo))
        self.S = sp.csr_matrix((np.ones(len(oo)), (np.arange(len(oo)), self.oo)), shape=(len(oo), self.M))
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

    def features(self, mD, pairs, chunk=300):
        Mpts = mD[()].shape[0]
        out = {}
        for (D, Eb) in pairs:
            F = np.zeros((Mpts, self.M), complex)
            for s in range(0, Mpts, chunk):
                X = mD[D][s:s + chunk][:, self.ia] * np.conj(mD[Eb][s:s + chunk][:, self.ib])
                F[s:s + chunk] = (self.S.T @ X.T).T
            out[(D, Eb)] = F
        return out


# ---------------------------------------------------------------- geometry from P

def set_partitions(lst):
    if not lst:
        yield []
        return
    first, rest = lst[0], lst[1:]
    for part in set_partitions(rest):
        yield [[first]] + part
        for i in range(len(part)):
            yield part[:i] + [[first] + part[i]] + part[i + 1:]


_PARTS = {m: list(set_partitions(list(range(m)))) for m in range(1, 5)}


def logderiv(Pd, hol, ahol):
    slots = [('h', a) for a in hol] + [('a', b) for b in ahol]
    P0 = Pd[((), ())]
    res = 0
    for part in _PARTS[len(slots)]:
        term = (-1) ** (len(part) - 1) * math.factorial(len(part) - 1)
        for B in part:
            D = tuple(sorted(slots[i][1] for i in B if slots[i][0] == 'h'))
            Eb = tuple(sorted(slots[i][1] for i in B if slots[i][0] == 'a'))
            term = term * Pd[(D, Eb)] / P0
        res = res + term
    return res


def bilinear(mD, C, Ds):
    U = {Eb: np.conj(mD[Eb]) @ C.T for Eb in Ds}
    return {(D, Eb): np.sum(mD[D] * U[Eb], axis=1) for D in Ds for Eb in Ds}


def metric(Pd, n):
    g = np.empty(Pd[((), ())].shape + (n, n), complex)
    for a in range(n):
        for b in range(n):
            g[:, a, b] = logderiv(Pd, (a,), (b,))
    return g


def curvature(Pd, n):
    g = metric(Pd, n)
    M = g.shape[0]
    L3h = np.empty((M, n, n, n), complex)
    L3a = np.empty((M, n, n, n), complex)
    L4 = np.empty((M, n, n, n, n), complex)
    for i in range(n):
        for k in range(n):
            for q in range(n):
                L3h[:, i, k, q] = logderiv(Pd, (i, k), (q,))
                L3a[:, i, k, q] = logderiv(Pd, (i,), (k, q))
            for j in range(n):
                for l in range(n):
                    L4[:, i, j, k, l] = logderiv(Pd, (i, k), (j, l))
    B = np.linalg.inv(np.transpose(g, (0, 2, 1)))
    R = -L4 + np.einsum('npq,nikq,npjl->nijkl', B, L3h, L3a)
    R2 = np.einsum('nijkl,npqrs,nip,njq,nkr,nls->n', R, np.conj(R), B, np.conj(B), B, np.conj(B), optimize=True).real
    Ric = np.einsum('nijkl,nkl->nij', R, B)
    return g, R2, Ric


# ---------------------------------------------------------------- data, fit, evaluate

class Data:
    def __init__(self, fam, Z, basis, order=1):
        self.Z = Z
        self.ch = fam.charts(Z)
        self.mD = fam.monomial_derivs(Z, basis.E, self.ch, order=order)
        self.detfs = fam.fs_det(Z, self.ch)
        self.Pfs0 = np.sum(np.abs(Z) ** 2, 1)
        absO2 = 1 / np.abs(self.ch['fe']) ** 2
        self.logO = np.log(absO2)
        w = absO2 / self.detfs
        self.mOmega = w.mean()                       # E_FS[|Omega|^2 / det g_FS]
        self.w = w / w.sum()


def log_eta_and_jac(fam, F, c, data):
    n = fam.n
    PAIRS1 = [(D, E) for D in fam.HOL1 for E in fam.HOL1]
    P = {key: F[key] @ c for key in PAIRS1}
    P0 = P[((), ())].real
    g = metric(P, n)
    if (P0 <= 0).any():
        return None, None, False
    ev = np.linalg.eigvalsh(g)
    if (ev[:, 0] <= 0).any():
        return None, None, False
    detg = np.prod(ev, 1)
    logeta = np.log(detg) - data.logO
    Ginv = np.linalg.inv(g)
    dP0 = F[((), ())]
    J = np.zeros(dP0.shape, complex)
    for a in range(n):
        for b in range(n):
            Pa, Pb = P[((a,), ())], P[((), (b,))]
            dg = (F[((a,), (b,))] / P0[:, None]
                  - (P[((a,), (b,))] / P0 ** 2)[:, None] * dP0
                  - (F[((a,), ())] * Pb[:, None] + Pa[:, None] * F[((), (b,))]) / (P0 ** 2)[:, None]
                  + (2 * Pa * Pb / P0 ** 3)[:, None] * dP0)
            J += Ginv[:, b, a][:, None] * dg
    return logeta, J.real, True


def sigma(logeta, w):
    eta = np.exp(logeta - logeta.max())
    return np.sum(w * np.abs(eta / np.sum(w * eta) - 1))


def fit(fam, basis, train, iters=100, lam=1e-3, c0=None, verbose=False):
    PAIRS1 = [(D, E) for D in fam.HOL1 for E in fam.HOL1]
    F = train.F if hasattr(train, 'F') else basis.features(train.mD, PAIRS1)
    w = train.w
    Fv = (F[((), ())].real / train.Pfs0[:, None] ** basis.k) * np.sqrt(w)[:, None]
    U, s, Vt = np.linalg.svd(Fv, full_matrices=False)
    keep = s > 1e-9 * s[0]
    V = Vt[keep].T / s[keep]
    c = basis.c_fs.copy() if c0 is None else c0.copy()
    logeta, Jc, ok = log_eta_and_jac(fam, F, c, train)
    r = logeta - np.sum(w * logeta)
    loss = np.sum(w * r ** 2)
    hist = []
    for it in range(iters):
        Jm = Jc @ V
        Jm = Jm - np.sum(w[:, None] * Jm, 0)
        A = Jm.T @ (w[:, None] * Jm)
        gv = Jm.T @ (w * r)
        while True:
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12 * np.trace(A)), -gv)
            cn = c + V @ step
            le, Jn, ok = log_eta_and_jac(fam, F, cn, train)
            if ok:
                rn = le - np.sum(w * le)
                ln = np.sum(w * rn ** 2)
                if ln < loss:
                    c, logeta, Jc, r, loss = cn, le, Jn, rn, ln
                    lam = max(lam / 3, 1e-12)
                    break
            lam *= 10
            if lam > 1e8:
                break
        hist.append(loss)
        if verbose and it % 10 == 0:
            print(f'   it {it} loss {loss:.3e} sigma {sigma(logeta, w):.3e}', flush=True)
        if lam > 1e8 or (len(hist) > 6 and hist[-7] - loss < 1e-6 * loss):
            break
    return c


def evaluate(fam, basis, c, Z, chunk=500):
    """sigma, |Rm|^2 per point, CY weights, Ricci norm ratio."""
    C = basis.C(c)
    n = fam.n
    R2s, dets, dfs, absO, rics = [], [], [], [], []
    for s in range(0, len(Z), chunk):
        z = Z[s:s + chunk]
        ch = fam.charts(z)
        mD = fam.monomial_derivs(z, basis.E, ch, order=2)
        g, R2, Ric = curvature(bilinear(mD, C, fam.HOL), n)
        B = np.linalg.inv(np.transpose(g, (0, 2, 1)))
        rics.append(np.einsum('nij,npq,nip,njq->n', Ric, np.conj(Ric), B, np.conj(B)).real)
        R2s.append(R2); dets.append(np.linalg.det(g).real)
        dfs.append(fam.fs_det(z, ch)); absO.append(1 / np.abs(ch['fe']) ** 2)
    R2, detg, detfs, absO2, ric = map(np.concatenate, (R2s, dets, dfs, absO, rics))
    wfs = absO2 / detfs
    wfs = wfs / wfs.sum()
    wg = detg / detfs
    wg = wg / wg.sum()
    return dict(sigma=sigma(np.log(detg / absO2), wfs), R2=R2, wg=wg,
                meanR2=np.sum(wg * R2), ric_rel=np.sqrt(np.sum(wg * ric) / np.sum(wg * R2)))


class ConjDict(dict):
    """Stores F[(D,E)] for D <= E only; F[(E,D)] = conj(F[(D,E)])."""
    def __missing__(self, key):
        return np.conj(dict.__getitem__(self, (key[1], key[0])))


class DataF:
    """Training data holding only the order-1 features (built in chunks to save memory)."""

    def __init__(self, fam, Z, basis, chunk=800):
        half = [(D, E) for i, D in enumerate(fam.HOL1) for E in fam.HOL1[i:]]
        M = len(Z)
        self.F = ConjDict({key: np.empty((M, basis.M), complex) for key in half})
        logO, detfs = [], []
        for s in range(0, M, chunk):
            z = Z[s:s + chunk]
            ch = fam.charts(z)
            mD = fam.monomial_derivs(z, basis.E, ch, order=1)
            F = basis.features(mD, half)
            for key in half:
                dict.__getitem__(self.F, key)[s:s + len(z)] = F[key]
            logO.append(np.log(1 / np.abs(ch['fe']) ** 2))
            detfs.append(fam.fs_det(z, ch))
            del mD, F
        self.logO = np.concatenate(logO)
        self.detfs = np.concatenate(detfs)
        self.Pfs0 = np.sum(np.abs(Z) ** 2, 1)
        w = np.exp(self.logO) / self.detfs
        self.mOmega = w.mean()
        self.w = w / w.sum()
