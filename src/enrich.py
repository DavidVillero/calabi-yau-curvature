"""
Conifold-enriched fitting basis for the Dwork quintic near psi -> 1.

Kahler potential  K = log P(Z, Zbar) + sum_m a_m sum_{nodes j} phi_m(s_j),
    s_j = 1 - |<p_j, Z>|^2 / (|p_j|^2 |Z|^2)      (sin^2 of Fubini-Study distance to node p_j)
    phi_m'(s) = s^m (1 - s)^p Kp(s / eps_s)      (the (1-s)^p factor localises each term near its node)
Kp(t) = dK/dtau of the Candelas-de la Ossa (Stenzel) potential on sum w^2 = 1, t = tau = cosh r:
    Kp = (3 (sinh 2r - 2r) / 4)^(1/3) / sinh r.
By symmetry (S_5 acts irreducibly on the tangent space at a node) tau is proportional to s to leading order.
"""
import itertools, math
from fractions import Fraction
import numpy as np
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
from cy import _PARTS, logderiv, bilinear, metric, sigma, normalise

# ------------------------------------------------------------------ Kp(t): series near t = 1 + direct formula

def _series_coeffs(order=40):
    n = order + 1
    F = Fraction
    mul = lambda a, b: [sum(a[i] * b[k - i] for i in range(k + 1)) for k in range(n)]
    # A(x) = 3 (sinh 2r - 2r) / (4 r^3),  x = r^2
    A = [F(3, 4) * F(2 ** (2 * k + 3), math.factorial(2 * k + 3)) for k in range(n)]
    al = F(1, 3)
    g = [F(1)] + [F(0)] * (n - 1)
    for k in range(1, n):
        g[k] = sum((j * al - k + j) * A[j] * g[k - j] for j in range(1, k + 1)) / k
    B = [F(1, math.factorial(2 * k + 1)) for k in range(n)]       # sinh r / r
    inv = [F(1)] + [F(0)] * (n - 1)
    for k in range(1, n):
        inv[k] = -sum(B[j] * inv[k - j] for j in range(1, k + 1))
    G = mul(g, inv)                                                # Kp as a series in x
    # x(v): sum_{k>=1} x^k/(2k)! = v
    c = [F(0)] + [F(1, math.factorial(2 * k)) for k in range(1, n)]
    x = [F(0)] * n
    for _ in range(n):
        xp = [F(1)] + [F(0)] * (n - 1)
        acc = [F(0)] * n
        for k in range(2, n):
            xp = mul(xp, x) if k > 2 else mul(x, x)
            acc = [acc[i] + c[k] * xp[i] for i in range(n)]
        x = [2 * ((1 if i == 1 else 0) - acc[i]) for i in range(n)]
    out = [F(0)] * n
    xp = [F(1)] + [F(0)] * (n - 1)
    for k in range(n):
        out = [out[i] + G[k] * xp[i] for i in range(n)]
        xp = mul(xp, x)
    return np.array([float(q) for q in out])


_KC = jnp.array(_series_coeffs())
_VCUT = 0.4


def Kp(t):
    v = t - 1.0
    vs = jnp.minimum(v, _VCUT)
    ser = jnp.polyval(_KC[::-1], vs)
    r = jnp.arccosh(jnp.maximum(t, 1.0 + _VCUT))
    direct = (3 * (jnp.sinh(2 * r) - 2 * r) / 4) ** (1 / 3) / jnp.sinh(r)
    return jnp.where(v < _VCUT, ser, direct)


def make_phi_derivs(n_w, p=8):
    """Returns fn(s, eps) -> array (n_w, 4, ...) of phi_m^{(i)}(s), i = 1..4."""
    def f(s, eps, m):
        return s ** m * (1 - s) ** p * Kp(s / eps)
    fs = []
    for m in range(n_w):
        f0 = lambda s, eps, m=m: f(s, eps, m)
        f1 = jax.grad(f0); f2 = jax.grad(f1); f3 = jax.grad(f2)
        fs.append([f0, f1, f2, f3])

    @jax.jit
    def fn(s, eps):
        return jnp.stack([jnp.stack([jax.vmap(lambda x, g=g: g(x, eps))(s) for g in row]) for row in fs])
    return fn

# ------------------------------------------------------------------ jets

def _key(slots, idxs):
    return (tuple(sorted(slots[i][1] for i in idxs if slots[i][0] == 'h')),
            tuple(sorted(slots[i][1] for i in idxs if slots[i][0] == 'a')))


def _slots(D, E):
    return [('h', a) for a in D] + [('a', b) for b in E]


def faa(jet, dphi, D, E):
    """d^D dbar^E phi(u) = sum_partitions phi^{(|pi|)} prod d^B u.  dphi[m-1] = phi^{(m)}(u)."""
    slots = _slots(D, E)
    res = 0
    for part in _PARTS[len(slots)]:
        term = dphi[len(part) - 1]
        for B in part:
            term = term * jet[_key(slots, B)]
        res = res + term
    return res


_SUBS = {m: [[i for i in range(m) if (b >> i) & 1] for b in range(2 ** m)] for m in range(5)}


def leibniz(f, g, D, E):
    slots = _slots(D, E)
    m = len(slots)
    res = 0
    for T in _SUBS[m]:
        Tc = [i for i in range(m) if i not in T]
        res = res + f[_key(slots, T)] * g[_key(slots, Tc)]
    return res


class Enrichment:
    def __init__(self, fam, eps_s, n_w=2, morse=True, p=8):
        self.fam, self.eps, self.n_w = fam, float(eps_s), n_w
        N = fam.N
        zeta = np.exp(2j * np.pi / N)
        self.P = np.array([[1] + [zeta ** a for a in al]
                           for al in itertools.product(range(N), repeat=N - 1) if sum(al) % N == 0])
        self._phi = make_phi_derivs(n_w, p)
        self.morse = morse
        if morse:
            # real orthonormal basis of ones^perp, and Taylor data of psi(Z) = sum Z^N / (N prod Z) at the node
            Q, _ = np.linalg.qr(np.hstack([np.ones((N, 1)) / np.sqrt(N), np.eye(N)[:, :N - 1]]))
            self.e = Q[:, 1:].T                                   # (N-1, N) real
            p0 = jnp.ones(N) / jnp.sqrt(N)
            E = jnp.asarray(self.e)
            Psi = lambda y: (lambda Zv: jnp.sum(Zv ** N) / (N * jnp.prod(Zv)))(p0 + y @ E)
            H2 = np.asarray(jax.hessian(Psi)(jnp.zeros(N - 1)))
            self.lam = H2[0, 0] / 2
            assert np.allclose(H2, 2 * self.lam * np.eye(N - 1), atol=1e-9)
            self.T3 = np.asarray(jax.jacfwd(jax.hessian(Psi))(jnp.zeros(N - 1)))
            self.kappa = 1 / (3 * self.lam)

    def s(self, Z):
        N = self.fam.N
        h = Z @ np.conj(self.P).T / np.sqrt(N)
        B = np.sum(np.abs(Z) ** 2, 1)[:, None]
        s = 1 - np.abs(h) ** 2 / B
        if self.morse:
            l = np.stack([Z @ np.conj(self.P * self.e[i]).T for i in range(N - 1)])      # (N-1, M, J)
            dC = 0.5 * np.einsum('ibc,bmj,cmj->imj', self.T3, l, l)
            Nt = np.sum(h * dC * np.conj(h ** 2 * l), 0)
            s = s + self.kappa * Nt.real / B ** 3
        return s

    def _qjet(self, Z, ch, Ds):
        fam = self.fam
        N, n = fam.N, fam.n
        M = len(Z)
        Pc = np.conj(self.P)                                     # (J, N)
        idx = np.arange(M)
        hD, ZD = {(): Z @ Pc.T}, {(): Z}
        for a in range(n):
            hD[(a,)] = ch['J'][:, :, a] @ Pc.T
            ZD[(a,)] = ch['J'][:, :, a]
        pe = Pc[:, ch['ie']].T                                   # (M, J)
        for D in Ds:
            if len(D) == 2:
                hs = ch['Hs'][:, D[0], D[1]]
                hD[D] = hs[:, None] * pe
                z2 = np.zeros((M, N), complex)
                z2[idx, ch['ie']] = hs
                ZD[D] = z2
        A = {(D, E): hD[D] * np.conj(hD[E]) for D in Ds for E in Ds}
        B = {(D, E): np.sum(ZD[D] * np.conj(ZD[E]), 1)[:, None] for D in Ds for E in Ds}
        B0 = B[((), ())]
        dinv = [(-1) ** m * math.factorial(m) / B0 ** (m + 1) for m in range(1, 5)]
        invB = {((), ()): 1 / B0}
        for D in Ds:
            for E in Ds:
                if D or E:
                    invB[(D, E)] = faa(B, dinv, D, E)
        q = {(D, E): leibniz(A, invB, D, E) / N for D in Ds for E in Ds}
        if not self.morse:
            return q

        def linjet(V):                                           # V (J, N): form Z -> Z @ V^T
            out = {(): Z @ V.T}
            for a in range(n):
                out[(a,)] = ch['J'][:, :, a] @ V.T
            ve = V[:, ch['ie']].T
            for D in Ds:
                if len(D) == 2:
                    out[D] = ch['Hs'][:, D[0], D[1]][:, None] * ve
            return out

        def hprod(f, g):
            out = {}
            for D in Ds:
                m = len(D)
                acc = 0
                for T in _SUBS[m]:
                    acc = acc + f[tuple(D[i] for i in T)] * g[tuple(D[i] for i in range(m) if i not in T)]
                out[D] = acc
            return out

        hj = linjet(Pc / np.sqrt(N))
        lj = [linjet(Pc * self.e[i]) for i in range(N - 1)]
        h2 = hprod(hj, hj)
        ll = {}
        for b in range(N - 1):
            for c_ in range(b, N - 1):
                ll[(b, c_)] = hprod(lj[b], lj[c_])
        Nj = {(D, E): 0 for D in Ds for E in Ds}
        for i in range(N - 1):
            quad = {D: 0 for D in Ds}
            for b in range(N - 1):
                for c_ in range(b, N - 1):
                    coef = 0.5 * self.T3[i, b, c_] * (1 if b == c_ else 2)
                    if abs(coef) > 1e-13:
                        for D in Ds:
                            quad[D] = quad[D] + coef * ll[(b, c_)][D]
            Hi = hprod(hj, quad)
            Gi = hprod(h2, lj[i])
            for D in Ds:
                for E in Ds:
                    Nj[(D, E)] = Nj[(D, E)] + Hi[D] * np.conj(Gi[E])
        ReN = {(D, E): 0.5 * (Nj[(D, E)] + np.conj(Nj[(E, D)])) for D in Ds for E in Ds}
        d3 = [-3 / B0 ** 4, 12 / B0 ** 5, -60 / B0 ** 6, 360 / B0 ** 7]
        invB3 = {((), ()): 1 / B0 ** 3}
        for D in Ds:
            for E in Ds:
                if D or E:
                    invB3[(D, E)] = faa(B, d3, D, E)
        return {(D, E): q[(D, E)] - self.kappa * leibniz(ReN, invB3, D, E) for D in Ds for E in Ds}

    def derivs(self, Z, ch, order=1):
        """Phi_m derivatives summed over nodes: dict (D,E) -> (M, n_w), D, E non-empty."""
        fam = self.fam
        Ds = fam.HOL1 if order == 1 else fam.HOL
        q = self._qjet(Z, ch, Ds)
        s = 1 - q[((), ())].real
        dphi = np.asarray(self._phi(jnp.asarray(s.ravel()), self.eps)).reshape(self.n_w, 4, *s.shape)
        out = {}
        for D in Ds:
            for E in Ds:
                if D and E:
                    vals = []
                    for m in range(self.n_w):
                        dpsi = [(-1) ** (i + 1) * dphi[m, i] for i in range(4)]
                        vals.append(np.sum(faa(q, dpsi, D, E), axis=1))
                    out[(D, E)] = np.stack(vals, 1)
        return out

    def dd(self, Z, ch):
        n = self.fam.n
        d = self.derivs(Z, ch, order=1)
        X = np.empty((len(Z), self.n_w, n, n), complex)
        for a in range(n):
            for b in range(n):
                X[:, :, a, b] = d[((a,), (b,))]
        return X

# ------------------------------------------------------------------ curvature with enrichment

def curvature_enriched(fam, Pd, Phi, a):
    n = fam.n
    M = Pd[((), ())].shape[0]
    ex = lambda D, E: Phi[(tuple(sorted(D)), tuple(sorted(E)))] @ a
    g = np.empty((M, n, n), complex)
    L3h = np.empty((M, n, n, n), complex)
    L3a = np.empty((M, n, n, n), complex)
    L4 = np.empty((M, n, n, n, n), complex)
    for i in range(n):
        for k in range(n):
            g[:, i, k] = logderiv(Pd, (i,), (k,)) + ex((i,), (k,))
            for q in range(n):
                L3h[:, i, k, q] = logderiv(Pd, (i, k), (q,)) + ex((i, k), (q,))
                L3a[:, i, k, q] = logderiv(Pd, (i,), (k, q)) + ex((i,), (k, q))
            for j in range(n):
                for l in range(n):
                    L4[:, i, j, k, l] = logderiv(Pd, (i, k), (j, l)) + ex((i, k), (j, l))
    B = np.linalg.inv(np.transpose(g, (0, 2, 1)))
    R = -L4 + np.einsum('npq,nikq,npjl->nijkl', B, L3h, L3a)
    R2 = np.einsum('nijkl,npqrs,nip,njq,nkr,nls->n', R, np.conj(R), B, np.conj(B), B, np.conj(B), optimize=True).real
    Ric = np.einsum('nijkl,nkl->nij', R, B)
    return g, R2, Ric


def geom(fam, basis, c, enr, a, Z, order=2):
    """Returns dict with detg, logeta-ingredients, R2, Ricci norm^2 at points Z."""
    ch = fam.charts(Z)
    mD = fam.monomial_derivs(Z, basis.E, ch, order=order)
    C = basis.C(c)
    if order == 1:
        Pd = bilinear(mD, C, fam.HOL1)
        g = metric(Pd, fam.n) + np.einsum('nmab,m->nab', enr.dd(Z, ch), a)
        return dict(detg=np.linalg.det(g).real, absO2=1 / np.abs(ch['fe']) ** 2, detfs=fam.fs_det(Z, ch))
    Pd = bilinear(mD, C, fam.HOL)
    g, R2, Ric = curvature_enriched(fam, Pd, enr.derivs(Z, ch, order=2), a)
    B = np.linalg.inv(np.transpose(g, (0, 2, 1)))
    ric2 = np.einsum('nij,npq,nip,njq->n', Ric, np.conj(Ric), B, np.conj(B)).real
    return dict(detg=np.linalg.det(g).real, absO2=1 / np.abs(ch['fe']) ** 2, detfs=fam.fs_det(Z, ch),
                R2=R2, ric2=ric2)

# ------------------------------------------------------------------ fit

def fit_enriched(fam, basis, train, X, iters=120, lam=1e-3, c0=None, a0=None, verbose=False):
    """train: DataF (features F, logO, w, Pfs0).  X: (M, n_w, n, n) enrichment dd-bar at the same points."""
    n = fam.n
    PAIRS1 = [(D, E) for D in fam.HOL1 for E in fam.HOL1]
    F, w = train.F, train.w
    n_w = X.shape[1]
    Fv = (F[((), ())].real / train.Pfs0[:, None] ** basis.k) * np.sqrt(w)[:, None]
    U, sv, Vt = np.linalg.svd(Fv, full_matrices=False)
    keep = sv > 1e-9 * sv[0]
    V = Vt[keep].T / sv[keep]

    def lj(c, a):
        P = {key: F[key] @ c for key in PAIRS1}
        P0 = P[((), ())].real
        if (P0 <= 0).any():
            return None, None, False
        g = metric(P, n) + np.einsum('nmab,m->nab', X, a)
        ev = np.linalg.eigvalsh(g)
        if (ev[:, 0] <= 0).any():
            return None, None, False
        logeta = np.sum(np.log(ev), 1) - train.logO
        Ginv = np.linalg.inv(g)
        dP0 = F[((), ())]
        J = np.zeros(dP0.shape, complex)
        for i in range(n):
            for b in range(n):
                Pa, Pb = P[((i,), ())], P[((), (b,))]
                dg = (F[((i,), (b,))] / P0[:, None]
                      - (P[((i,), (b,))] / P0 ** 2)[:, None] * dP0
                      - (F[((i,), ())] * Pb[:, None] + Pa[:, None] * F[((), (b,))]) / (P0 ** 2)[:, None]
                      + (2 * Pa * Pb / P0 ** 3)[:, None] * dP0)
                J += Ginv[:, b, i][:, None] * dg
        Ja = np.einsum('nba,nmab->nm', Ginv, X).real
        return logeta, np.hstack([J.real @ V, Ja]), True

    c = basis.c_fs.copy() if c0 is None else c0.copy()
    a = np.zeros(n_w) if a0 is None else a0.copy()
    logeta, Jm, ok = lj(c, a)
    while not ok:
        a = a / 2
        logeta, Jm, ok = lj(c, a)
    r = logeta - np.sum(w * logeta)
    loss = np.sum(w * r ** 2)
    hist = []
    nv = V.shape[1]
    for it in range(iters):
        Jc = Jm - np.sum(w[:, None] * Jm, 0)
        A = Jc.T @ (w[:, None] * Jc)
        gv = Jc.T @ (w * r)
        while True:
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12 * np.trace(A)), -gv)
            cn, an = c + V @ step[:nv], a + step[nv:]
            le, Jn, ok = lj(cn, an)
            if ok:
                rn = le - np.sum(w * le)
                ln = np.sum(w * rn ** 2)
                if ln < loss:
                    c, a, logeta, Jm, r, loss = cn, an, le, Jn, rn, ln
                    lam = max(lam / 3, 1e-12)
                    break
            lam *= 10
            if lam > 1e8:
                break
        hist.append(loss)
        if verbose and it % 10 == 0:
            print(f'   it {it} loss {loss:.3e} a={a}', flush=True)
        if lam > 1e8 or (len(hist) > 8 and hist[-9] - loss < 1e-6 * loss):
            break
    return c, a, loss
