"""Critical points of the curvature density rho on X_psi: vectorised Newton, orbits, Morse indices."""
import numpy as np
import k3psi as kp

I4 = np.eye(4)
PAIRS = [(i, j) for i in range(4) for j in range(i + 1, 4)]


def unit(Z):
    return Z / np.linalg.norm(Z, axis=-1, keepdims=True)


def tangent_basis(P):
    """P (N,4) unit vectors on X. Returns W (N,4,2), orthonormal, tangent to X and orthogonal to P."""
    g = kp.grad(P)
    A = np.stack([P.conj(), g], 1)                    # (N,2,4)
    _, _, vh = np.linalg.svd(A)
    return np.conj(vh[:, 2:, :]).transpose(0, 2, 1)


def project(Z, iters=6):
    for _ in range(iters):
        g = kp.grad(Z)
        Z = Z - (kp.f(Z) / np.sum(np.abs(g) ** 2, 1))[:, None] * np.conj(g)
    return Z


def move(P, W, X):
    """P (N,4), W (N,4,2), X (N,4) real -> points on X."""
    d = X[:, :2] + 1j * X[:, 2:]
    return project(P + np.einsum('nca,na->nc', W, d))


def stencil(h):
    S = [np.zeros(4)]
    for i in range(4):
        S += [h * I4[i], -h * I4[i]]
    for (i, j) in PAIRS:
        for si in (1, -1):
            for sj in (1, -1):
                S.append(h * (si * I4[i] + sj * I4[j]))
    return np.array(S)                                  # (33,4)


def grad_hess(P, basis, c, h=2e-4):
    """rho, gradient and Hessian in local real coordinates at each P."""
    N = len(P)
    W = tangent_basis(P)
    S = stencil(h)
    ns = len(S)
    pts = move(np.repeat(P, ns, 0), np.repeat(W, ns, 0), np.tile(S, (N, 1)))
    r = kp.rho(kp.normalise(pts), basis, c).reshape(N, ns)
    f0 = r[:, 0]
    g = np.zeros((N, 4)); H = np.zeros((N, 4, 4))
    for i in range(4):
        fp, fm = r[:, 1 + 2 * i], r[:, 2 + 2 * i]
        g[:, i] = (fp - fm) / (2 * h)
        H[:, i, i] = (fp - 2 * f0 + fm) / h ** 2
    for n_, (i, j) in enumerate(PAIRS):
        b = 9 + 4 * n_
        H[:, i, j] = H[:, j, i] = (r[:, b] - r[:, b + 1] - r[:, b + 2] + r[:, b + 3]) / (4 * h * h)
    return f0, g, H, W


def newton(P, basis, c, iters=25, maxstep=0.08, mode='crit'):
    """mode 'crit': converge to nearest critical point; 'max'/'min': ascend / descend."""
    P = unit(P.copy())
    for it in range(iters):
        f0, g, H, W = grad_hess(P, basis, c)
        w, V = np.linalg.eigh(H)
        gt = np.einsum('nij,ni->nj', V, g)
        if mode == 'crit':
            lam = np.where(np.abs(w) > 1e-3, w, np.sign(w + 1e-30) * 1e-3)
        elif mode == 'max':
            lam = -np.maximum(np.abs(w), 1e-3)
        else:
            lam = np.maximum(np.abs(w), 1e-3)
        step = np.einsum('nij,nj->ni', V, -gt / lam)
        nrm = np.linalg.norm(step, axis=1)
        step *= np.minimum(1, maxstep / np.maximum(nrm, 1e-30))[:, None]
        P = unit(move(P, W, step))
    f0, g, H, W = grad_hess(P, basis, c)
    return P, f0, np.linalg.norm(g, axis=1), np.linalg.eigvalsh(H)


class Group:
    def __init__(self):
        self.Ms = kp.group()

    def images(self, p):
        p = p / np.linalg.norm(p)
        return np.concatenate([self.Ms @ p, self.Ms @ np.conj(p)])

    def stab(self, p, tol=1e-5):
        im = self.images(p)
        ov = np.abs(im @ np.conj(p / np.linalg.norm(p)))
        return int(np.sum(np.abs(ov - 1) < tol))

    def same_orbit(self, p, q, tol=1e-5):
        ov = np.abs(self.images(p) @ np.conj(q / np.linalg.norm(q)))
        return bool(np.any(np.abs(ov - 1) < tol))


def classify(P, vals, gn, ev, G, gtol=1e-5):
    """Deduplicate converged critical points into G-orbits."""
    found = []
    for p, v, g_, e in zip(P, vals, gn, ev):
        if g_ > gtol or not np.isfinite(v):
            continue
        if np.min(np.abs(e)) < 1e-4 * np.max(np.abs(e)):
            degenerate = True
        else:
            degenerate = False
        dup = False
        for x in found:
            if abs(x['rho'] - v) < 1e-5 * max(1, abs(v)) and G.same_orbit(p, x['p'], tol=1e-4):
                x['hits'] += 1
                dup = True
                break
        if not dup:
            s = G.stab(p)
            found.append(dict(p=p, rho=float(v), index=int(np.sum(e < 0)), eig=e, stab=s,
                              size=768 // s, hits=1, degenerate=degenerate))
    found.sort(key=lambda x: -x['rho'])
    return found
