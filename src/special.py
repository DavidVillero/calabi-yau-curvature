"""Symmetry group of the Fermat quartic and its points with non-trivial stabilisers."""
import itertools
import numpy as np

I4 = np.eye(4)


def group():
    """Holomorphic projective automorphisms Z -> M Z, M = P_sigma diag(i^a), a0 = 0 (1536)."""
    Ms = []
    for perm in itertools.permutations(range(4)):
        P = I4[list(perm)]
        for a in itertools.product(range(4), repeat=3):
            Ms.append(P @ np.diag(1j ** np.array((0,) + a)))
    return np.array(Ms)


def fermat(Z):
    return np.sum(Z ** 4, axis=-1)


def canon(Z):
    Z = np.asarray(Z, complex)
    i0 = np.argmax(np.abs(Z) - 1e-9 * np.arange(4))
    return Z / Z[i0]


def same_point(p, q, tol=1e-8):
    p = p / np.linalg.norm(p); q = q / np.linalg.norm(q)
    return abs(abs(np.vdot(p, q)) - 1) < tol


def eigenspaces(M, tol=1e-8):
    w, V = np.linalg.eig(M)
    spaces, used = [], np.zeros(4, bool)
    for i in range(4):
        if used[i]:
            continue
        cl = np.abs(w - w[i]) < tol
        used |= cl
        Q, _ = np.linalg.qr(V[:, cl])
        spaces.append(Q)
    return spaces


def proj_key(Q):
    Pm = Q @ Q.conj().T
    return tuple(np.round(Pm.flatten(), 6).tolist())


def intersect(Q1, Q2, tol=1e-8):
    A = np.vstack([I4 - Q1 @ Q1.conj().T, I4 - Q2 @ Q2.conj().T])
    u, s, vh = np.linalg.svd(A)
    s_full = np.r_[s, np.zeros(4 - len(s))]
    ns = vh.conj().T[:, s_full < tol]
    return ns


def line_cap_X(Q):
    """Points of the projective line span(Q[:,0], Q[:,1]) on X."""
    u, v = Q[:, 0], Q[:, 1]
    co = [sum(__import__('math').comb(4, j) * u[c] ** (4 - j) * v[c] ** j for c in range(4)) for j in range(5)]
    pts = []
    if abs(co[4]) < 1e-12:
        pts.append(v)
        co = co[:4]
    co = np.array(co)
    if np.max(np.abs(co)) < 1e-12:      # whole line lies on X
        return [u, v, u + v, u - v, u + 1j * v]
    nz = np.nonzero(np.abs(co) > 1e-12)[0]
    deg = nz.max()
    roots = np.roots(co[:deg + 1][::-1]) if deg > 0 else []
    for t in roots:
        pts.append(u + t * v)
    return pts


def candidate_points(Ms):
    subs = {}
    for M in Ms:
        if np.allclose(M, I4):
            continue
        for Q in eigenspaces(M):
            subs.setdefault(proj_key(Q), Q)
    S = list(subs.values())
    S1 = [Q for Q in S if Q.shape[1] == 1]
    S2 = [Q for Q in S if Q.shape[1] == 2]
    S3 = [Q for Q in S if Q.shape[1] == 3]
    for i in range(len(S3)):           # plane-plane intersections -> lines
        for j in range(i + 1, len(S3)):
            ns = intersect(S3[i], S3[j])
            if ns.shape[1] == 2:
                S2.append(ns)
            elif ns.shape[1] == 1:
                S1.append(ns)
    pts = []
    for Q in S1:
        pts.append(Q[:, 0])
    for Q in S2:
        pts.extend(line_cap_X(Q))
    pts = [canon(p) for p in pts if abs(fermat(p / np.linalg.norm(p))) < 1e-9]
    uniq = []
    for p in pts:
        if not any(same_point(p, q) for q in uniq):
            uniq.append(p)
    return uniq


def stabiliser(p, Ms, tol=1e-8):
    hol = [M for M in Ms if same_point(M @ p, p, tol)]
    anti = [M for M in Ms if same_point(M @ np.conj(p), p, tol)]
    return hol, anti


def tangent_fixed_dim(p, hol, anti):
    """Real dimension of the subspace of T_pX fixed by the whole stabiliser."""
    p = p / np.linalg.norm(p)
    grad = 4 * p ** 3
    A = np.vstack([p.conj()[None, :], grad[None, :]])
    _, _, vh = np.linalg.svd(A)
    W = vh[2:].conj().T                      # 4x2 basis of T_pX (orthogonal to p)
    def to_real(maps):
        mats = []
        for kind, M in maps:
            cols = []
            for basis_vec in [W[:, 0], W[:, 1], 1j * W[:, 0], 1j * W[:, 1]]:
                if kind == 'h':
                    lam = np.vdot(p, M @ p)
                    u = M @ basis_vec / lam
                else:
                    lam = np.vdot(p, M @ np.conj(p))
                    u = M @ np.conj(basis_vec) / lam
                u = u - np.vdot(p, u) * p
                cz = W.conj().T @ u
                cols.append(np.r_[cz.real, cz.imag])
            mats.append(np.array(cols).T)
        return mats
    mats = to_real([('h', M) for M in hol] + [('a', M) for M in anti])
    A = np.vstack([R - np.eye(4) for R in mats]) if mats else np.zeros((1, 4))
    s = np.linalg.svd(A, compute_uv=False)
    return int(np.sum(s < 1e-8))


def orbits(points, Ms):
    """Group points into G-orbits (holomorphic group plus conjugation)."""
    remaining = list(range(len(points)))
    orbs = []
    while remaining:
        i = remaining.pop(0)
        p = points[i]
        images = [M @ p for M in Ms] + [M @ np.conj(p) for M in Ms]
        members = [i]
        for j in list(remaining):
            if any(same_point(points[j], q) for q in images):
                members.append(j); remaining.remove(j)
        orbs.append(members)
    return orbs
