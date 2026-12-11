"""Fresh-start enriched quintic fits with a 20-accepted-step loss criterion.

Run from results-mac-2/pickles with the first Mac run's Python environment.
"""
import os
from functools import partial
from pathlib import Path
import pickle
import sys

import numpy as np

OUTPUT = Path(__file__).resolve().parent
PROJECT = OUTPUT.parent
# The original native adapters load their arm64 libraries relative to their own files.
sys.path.insert(0, str(PROJECT / "results-mac"))
sys.path.insert(0, str(PROJECT / "src"))
import bounded_fit
import cy
import enrich_run
from native_features import features as native_features
from native_jacobian import coefficient_jacobian

progress = bounded_fit.progress
WINDOW = 20
RTOL = 1e-4


def last_relative_change(losses):
    if len(losses) < WINDOW + 1:
        return None
    old, new = losses[-(WINDOW + 1)], losses[-1]
    return abs(old - new) / old if old != 0 else (0.0 if new == old else float("inf"))


def fit_converged(fam, basis, train, X, iters=600, lam=1e-3,
                  c0=None, a0=None, verbose=False, *, row_block=512, metadata):
    """The upstream LM solve, with per-point metric and Jacobian work blocked."""
    n = fam.n
    pairs = [(left, right) for left in fam.HOL1 for right in fam.HOL1]
    features, w = train.F, train.w
    n_w = X.shape[1]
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

    # Use the same initial coefficients, positivity recovery and LM update as the
    # first run. Store each accepted objective so the stopping rule is auditable.
    c = basis.c_fs.copy() if c0 is None else c0.copy()
    a = np.zeros(n_w) if a0 is None else a0.copy()
    logeta, Jm, ok = lj(c, a)
    while not ok:
        a = a / 2
        logeta, Jm, ok = lj(c, a)
    r = logeta - np.sum(w * logeta)
    loss = np.sum(w * r ** 2)
    losses = [float(loss)]
    nv = V.shape[1]
    reason = "iteration cap"
    converged = False
    while len(losses) - 1 < iters:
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
                    losses.append(float(loss))
                    break
            lam *= 10
            if lam > 1e8:
                break
        if lam > 1e8:
            reason = "damping limit"
            break
        accepted = len(losses) - 1
        change = last_relative_change(losses)
        if accepted == 1 or accepted % 10 == 0:
            progress(f"Accepted iteration {accepted}, training loss {loss:.12e}, last20rel={change}")
        if change is not None and change < RTOL:
            converged = True
            reason = "20-accepted-step relative loss threshold"
            break
    iterations = len(losses) - 1
    metadata.update(iterations=iterations, converged=converged, stop_reason=reason,
                    last20rel=last_relative_change(losses), training_loss=float(loss),
                    rank=nv, accepted_losses=losses)
    progress(f"Fit complete after {iterations} accepted iterations; training loss {loss:.12e}; "
             f"last20rel={metadata['last20rel']}; stop reason: {reason}; validating and refining peak")
    return c, a, loss


def main():
    if len(sys.argv) not in (4, 5):
        raise SystemExit("usage: converged_fit.py psi k n_w [eps_factor]")
    psi, degree, n_w = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    eps_factor = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    if degree not in (12, 14, 16, 18) or n_w != 3:
        raise ValueError("expected degree 12, 14, 16 or 18, with three enrichment terms")
    os.environ.update(MORSE="1", PDEC="8", WNEAR="0.3", A0="1")
    bounded_fit.BoundedBasis.features = native_features
    enrich_run.Basis = bounded_fit.BoundedBasis
    enrich_run.DataF = bounded_fit.BoundedDataF
    metadata = {}
    enrich_run.fit_enriched = partial(fit_converged, metadata=metadata)
    target = Path(f"enr_{psi}_{degree}_{n_w}_{eps_factor}_m1.pkl")
    if target.exists():
        raise FileExistsError(target)
    progress(f"Native bounded fitter; seed=5, n_w={n_w}, MORSE=1, PDEC=8, WNEAR=0.3, "
             f"A0=1, eps_factor={eps_factor}, cap=600, window=20, relative tolerance=1e-4")
    records = enrich_run.run(psi, [degree], n_w, eps_factor, seed=5)
    records[0].update(metadata, eps_factor=eps_factor)
    temporary = target.with_suffix(".pkl.partial")
    with temporary.open("xb") as f:
        pickle.dump(records, f)
        f.flush()
        os.fsync(f.fileno())
    temporary.rename(target)


if __name__ == "__main__":
    main()
