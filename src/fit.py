"""Levenberg-Marquardt fit of the invariant algebraic potential to the Monge-Ampere equation."""
import numpy as np
from k3metric import *

PAIRS1 = [(D, E) for D in HOL[:3] for E in HOL[:3]]


def log_eta_and_jac(F, c, data, need_jac=True):
    """log eta = log det g - log|Omega|^2 and its Jacobian wrt c (N x M)."""
    P = {key: F[key] @ c for key in PAIRS1}
    P0 = P[((), ())].real
    g = metric(P)
    detg = np.linalg.det(g).real
    if (P0 <= 0).any() or (detg <= 0).any() or (np.linalg.eigvalsh(g)[:, 0] <= 0).any():
        return None, None, False
    logeta = np.log(detg) - data.logO
    if not need_jac:
        return logeta, None, True
    Ginv = np.linalg.inv(g)
    Pa = [P[((a,), ())] for a in range(2)]
    Pb = [P[((), (b,))] for b in range(2)]
    dP0 = F[((), ())]
    J = np.zeros(dP0.shape, complex)
    for a in range(2):
        for b in range(2):
            dg = (F[((a,), (b,))] / P0[:, None]
                  - (P[((a,), (b,))] / P0 ** 2)[:, None] * dP0
                  - (F[((a,), ())] * Pb[b][:, None] + Pa[a][:, None] * F[((), (b,))]) / (P0 ** 2)[:, None]
                  + (2 * Pa[a] * Pb[b] / P0 ** 3)[:, None] * dP0)
            J += Ginv[:, b, a][:, None] * dg
    return logeta, J.real, True


def sigma(logeta, w):
    eta = np.exp(logeta - logeta.max())
    eb = np.sum(w * eta)
    return np.sum(w * np.abs(eta / eb - 1))


def fit(basis, train, val=None, iters=60, lam=1e-3, verbose=True, c0=None):
    F = basis.features(train.mD, PAIRS1)
    w = train.w
    # orthonormalised directions (removes polynomials vanishing on X)
    Fv = (F[((), ())].real / train.Pfs0[:, None] ** basis.k) * np.sqrt(w)[:, None]
    U, s, Vt = np.linalg.svd(Fv, full_matrices=False)
    keep = s > 1e-9 * s[0]
    V = Vt[keep].T / s[keep]
    c = basis.c_fs.copy() if c0 is None else c0.copy()
    c = c / np.sqrt(np.sum(w * (F[((), ())].real @ c / train.Pfs0 ** basis.k) ** 2))
    logeta, Jc, ok = log_eta_and_jac(F, c, train)
    r = logeta - np.sum(w * logeta)
    loss = np.sum(w * r ** 2)
    hist = []
    for it in range(iters):
        J = Jc @ V
        J = J - np.sum(w[:, None] * J, 0)
        A = J.T @ (w[:, None] * J)
        gvec = J.T @ (w * r)
        while True:
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12 * np.trace(A)), -gvec)
            cn = c + V @ step
            le, Jn, ok = log_eta_and_jac(F, cn, train)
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
        sig = sigma(logeta, w)
        hist.append((loss, sig))
        if verbose and (it % 5 == 0 or it == iters - 1):
            print(f'  it {it:3d}  loss {loss:.3e}  sigma_train {sig:.3e}  lam {lam:.1e}')
        if lam > 1e8 or (len(hist) > 5 and hist[-6][0] - loss < 1e-6 * loss):
            break
    return c, hist


def evaluate(basis, c, data, order=2):
    C = basis.C(c)
    Pd = bilinear(data.mD, C, HOL if order == 2 else HOL[:3])
    if order == 2:
        g, R, R2, Ric = curvature(Pd)
    else:
        g = metric(Pd); R2 = Ric = None
    detg = np.linalg.det(g).real
    logeta = np.log(detg) - data.logO
    out = dict(g=g, detg=detg, logeta=logeta, R2=R2, Ric=Ric,
               sigma=sigma(logeta, data.w))
    if order == 2:
        wg = detg / data.detfs
        wg = wg / wg.sum()
        out['wg'] = wg
        out['euler'] = 8 * basis.k ** 2 * 4 * np.sum(wg * R2) / 32   # (1/32pi^2) * Vol * <|Rm|^2>
        B = np.linalg.inv(np.transpose(g, (0, 2, 1)))
        ricn = np.einsum('nij,npq,nip,njq->n', Ric, np.conj(Ric), B, np.conj(B)).real
        out['ric_rel'] = np.sqrt(np.sum(wg * np.abs(ricn))) / np.sqrt(np.sum(wg * R2))
    return out
