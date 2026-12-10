"""Memory-bounded implementation hooks for the upstream quintic CLI at k >= 14.

Run with the same arguments as src/enrich_run.py from an isolated output
directory. All sampling, initialization and validation/peak searches use the
original entry point. The working directory receives the upstream pickle.
"""

import json
import os
from pathlib import Path
import runpy
import sys
import time

import numpy as np
from scipy.sparse import csr_matrix

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import cy
import enrich


_start = time.perf_counter()


def progress(message):
    print(f"[{time.perf_counter() - _start:8.1f} s] {message}", flush=True)


class BoundedBasis(cy.Basis):
    """Build orbit features in 64-point blocks and cache C in sparse form."""

    def features(self, mD, pairs, chunk=64):
        size = len(mD[()])
        result = {}
        for left, right in pairs:
            features = np.empty((size, self.M), dtype=np.complex128)
            for start in range(0, size, chunk):
                rows = slice(start, start + chunk)
                # An advanced index into the first dimension makes these arrays
                # contiguous: the orbit projector consumes (members, points).
                product = mD[left][rows].T[self.ia]
                conjugate = mD[right][rows].T[self.ib]
                np.conjugate(conjugate, out=conjugate)
                np.multiply(product, conjugate, out=product)
                del conjugate
                features[rows] = (self.S.T @ product).T
            result[left, right] = features
        return result

    def C(self, c):
        if not hasattr(self, "_cached_c") or not np.array_equal(c, self._cached_c):
            size = len(self.E)
            self._sparse_C = csr_matrix((c[self.oo], (self.ia, self.ib)), shape=(size, size))
            self._cached_c = c.copy()
        return self._sparse_C


class BoundedDataF(cy.DataF):
    def __init__(self, fam, Z, basis, chunk=256):
        progress(f"Training features: {len(Z)} points, {basis.M} coefficients")
        super().__init__(fam, Z, basis, chunk=chunk)
        progress("Training features ready; computing enrichment derivatives")


def numpy_coefficient_jacobian(F, P, Ginv):
    n = Ginv.shape[1]
    P0 = P[((), ())].real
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
    return np.ascontiguousarray(J.real)


def bounded_fit_enriched(fam, basis, train, X, iters=120, lam=1e-3,
                        c0=None, a0=None, verbose=False, *, row_block=512):
    """The upstream LM solve, with per-point metric and Jacobian work blocked."""
    n = fam.n
    pairs = [(left, right) for left in fam.HOL1 for right in fam.HOL1]
    features, w = train.F, train.w
    n_w = X.shape[1]
    if os.environ.get("CY_NATIVE_JACOBIAN") == "1":
        from native_jacobian import coefficient_jacobian
    else:
        coefficient_jacobian = numpy_coefficient_jacobian
    progress("Computing weighted feature SVD")
    Fv = (features[((), ())].real / train.Pfs0[:, None] ** basis.k) * np.sqrt(w)[:, None]
    U, sv, Vt = np.linalg.svd(Fv, full_matrices=False)
    keep = sv > 1e-9 * sv[0]
    V = Vt[keep].T / sv[keep]
    del U, Fv, Vt
    progress(f"SVD kept {V.shape[1]} of {len(sv)} directions; starting optimizer")

    def lj(c, a):
        c_complex = np.asarray(c, dtype=np.complex128)
        logeta = np.empty(len(w))
        projected = np.empty((len(w), V.shape[1] + n_w))
        for start in range(0, len(w), row_block):
            rows = slice(start, start + row_block)
            # Slice the ten stored Hermitian feature matrices before conjugating
            # to avoid materializing their lower halves for all training points.
            F = cy.ConjDict({key: block[rows] for key, block in features.items()})
            P = {key: F[key] @ c_complex for key in pairs}
            P0 = P[((), ())].real
            if (P0 <= 0).any():
                return None, None, False
            g = cy.metric(P, n) + np.einsum('nmab,m->nab', X[rows], a)
            ev = np.linalg.eigvalsh(g)
            if (ev[:, 0] <= 0).any():
                return None, None, False
            logeta[rows] = np.sum(np.log(ev), 1) - train.logO[rows]
            Ginv = np.linalg.inv(g)
            projected[rows, :V.shape[1]] = coefficient_jacobian(F, P, Ginv) @ V
            projected[rows, V.shape[1]:] = np.einsum('nba,nmab->nm', Ginv, X[rows]).real
        return logeta, projected, True

    # Copied from enrich.fit_enriched: initialization, global reductions,
    # positivity checks, damping schedule, and convergence test are retained.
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
    accepted = 0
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
                    accepted += 1
                    if accepted == 1 or accepted % 10 == 0:
                        progress(f"Accepted iteration {accepted}, training loss {loss:.9e}")
                    break
            lam *= 10
            if lam > 1e8:
                break
        hist.append(loss)
        if verbose and it % 10 == 0:
            print(f'   it {it} loss {loss:.3e} a={a}', flush=True)
        if lam > 1e8 or (len(hist) > 8 and hist[-9] - loss < 1e-6 * loss):
            break
    if lam > 1e8:
        reason = "damping limit"
    elif len(hist) > 8 and hist[-9] - loss < 1e-6 * loss:
        reason = "relative loss improvement threshold"
    else:
        reason = "iteration cap"
    progress(f"Fit complete after {accepted} accepted iterations, training loss {loss:.9e}; "
             f"stop reason: {reason}; validating and refining peak")
    return c, a, loss


if __name__ == "__main__":
    if len(sys.argv) < 4 or any(int(k) < 14 for k in sys.argv[2].split(",")):
        raise SystemExit("usage: bounded_fit.py psi degrees(>=14) n_w [eps_factor]")
    settings = json.loads(Path(__file__).with_name("kernel_settings.json").read_text())
    psi, degrees = float(sys.argv[1]), list(map(int, sys.argv[2].split(",")))
    reference = settings["reference_run"]
    use_reference = (psi == reference["psi"] and degrees == [reference["degree"]]
                     and len(sys.argv) == 4 and "WNEAR" not in os.environ)
    os.environ["CY_NATIVE_FEATURES"] = "1" if settings["native_features"] else "0"
    os.environ["CY_NATIVE_JACOBIAN"] = "1" if settings["native_jacobian"] and not use_reference else "0"
    progress(f"Native orbit features={os.environ['CY_NATIVE_FEATURES']}; "
             f"native coefficient Jacobian={os.environ['CY_NATIVE_JACOBIAN']}")
    if os.environ.get("CY_NATIVE_FEATURES") == "1":
        from native_features import features
        BoundedBasis.features = features
    cy.Basis = BoundedBasis
    cy.DataF = BoundedDataF
    enrich.fit_enriched = bounded_fit_enriched
    progress("Sampling global and near-node points")
    runpy.run_path(str(SRC / "enrich_run.py"), run_name="__main__")
