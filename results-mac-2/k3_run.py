"""Run the repo's quartic K3 scan with the run-2 training-loss stopping rule.

Usage: k3_run.py PSI DEGREE, with the working directory set to the new pickles
directory. For psi=0.8, a fresh psi=0.6 result at the same degree in that
directory supplies critical orbits as additional starts, as on the upstream
scan CLI. The optional --previous path selects an explicit continuation.
"""
import argparse
from collections import deque
import math
import os
from pathlib import Path
import pickle
import sys
import tempfile
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import gamma, hyp2f1

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "results-mac")]
import fit as original_fit
import k3psi as kp
import scan
from native_features import features
from native_jacobian import coefficient_jacobian

OriginalBasis = kp.BasisPsi
OriginalData = kp.Data
START = time.monotonic()
WINDOW = 20
TOLERANCE = 1e-4
MAX_EPOCHS = 600


def progress(message):
    print(f"[{time.monotonic() - START:8.1f} s] {message}", flush=True)


def prediction(psi):
    """The closed_form.py hypergeometric basis and normalized K3 ratio in NOTES."""
    x = 1 - psi ** 4
    alpha = (1 + np.sqrt(2)) * np.pi / (4 * np.sqrt(2)) * (gamma(3/8) / gamma(7/8))**2
    f0 = hyp2f1(1/8, 1/8, 1/2, x)
    f1 = hyp2f1(5/8, 5/8, 3/2, x)
    ratio = f0 / (np.sqrt(x) * f1)
    return (2 * alpha / np.pi * ratio - np.pi / (4 * alpha * ratio))**2


class SparseBasis(OriginalBasis):
    def C(self, c):
        if not hasattr(self, "_coefficients") or not np.array_equal(c, self._coefficients):
            self._coefficients = c.copy()
            self._matrix = csr_matrix((c[self.oo], (self.ia, self.ib)),
                                      shape=(len(self.E), len(self.E)))
        return self._matrix


class ScanData:
    """Bound the temporary monomial workspace and normalize all weights globally."""
    def __init__(self, Z, basis, order=1):
        self.Z = Z
        if order == 2:
            return  # evaluate_scan builds validation jets one block at a time
        rows = len(Z)
        self.F = {pair: np.empty((rows, basis.M), dtype=np.complex128)
                  for pair in original_fit.PAIRS1}
        self.Pfs0 = np.empty(rows)
        self.logO = np.empty(rows)
        self.w = np.empty(rows)
        for i in range(0, rows, 256):
            block = slice(i, i + 256)
            d = OriginalData(Z[block], basis, order=1)
            local = features(basis, d.mD, original_fit.PAIRS1, chunk=400)
            for pair, values in local.items():
                self.F[pair][block] = values
            self.Pfs0[block] = d.Pfs0
            self.logO[block] = d.logO
            self.w[block] = (1 / np.abs(d.ch["fe"])**2) / d.detfs
        self.w /= self.w.sum()


def projected_loss_jacobian(data, c, V):
    """The K3 fit.py positivity checks and coefficient Jacobian with bounded rows."""
    n = len(data.Z)
    logeta = np.empty(n)
    projected = np.empty((n, V.shape[1]))
    c_complex = np.asarray(c, dtype=np.complex128)
    for i in range(0, n, 512):
        rows = slice(i, i + 512)
        F = {pair: values[rows] for pair, values in data.F.items()}
        P = {pair: values @ c_complex for pair, values in F.items()}
        g = kp.metric(P)
        det = np.linalg.det(g).real
        if (np.any(P[((), ())].real <= 0) or np.any(det <= 0)
                or np.any(np.linalg.eigvalsh(g)[:, 0] <= 0)):
            return None
        logeta[rows] = np.log(det) - data.logO[rows]
        projected[rows] = coefficient_jacobian(F, P, np.linalg.inv(g)) @ V
    return logeta, projected


def fit_scan(basis, train, *, verbose=False, iters=None):
    # scan.run passes its fixed 100-iteration cap here. The run-2 rule replaces it.
    F0 = train.F[(), ()].real
    w = train.w
    scale = train.Pfs0 ** basis.k
    Fv = (F0 / scale[:, None]) * np.sqrt(w)[:, None]
    U, s, Vt = np.linalg.svd(Fv, full_matrices=False)
    keep = s > 1e-9 * s[0]
    V = Vt[keep].T / s[keep]
    del U, Fv, Vt
    c = basis.c_fs.copy()
    c /= np.sqrt(np.sum(w * (F0 @ c / scale)**2))
    first = projected_loss_jacobian(train, c, V)
    if first is None:
        raise ValueError("Initial K3 metric fails positivity")
    logeta, J = first
    r = logeta - np.sum(w * logeta)
    loss = np.sum(w * r**2)
    recent = deque([loss], maxlen=WINDOW + 1)
    accepted_losses = [float(loss)]
    lam = 1e-3
    accepted = 0
    last20rel = None
    reason = "iteration cap"
    progress(f"Starting training with {basis.M} coefficients and rank {V.shape[1]}")
    while accepted < MAX_EPOCHS:
        centered = J - np.sum(w[:, None] * J, 0)
        A = centered.T @ (w[:, None] * centered)
        gv = centered.T @ (w * r)
        while lam <= 1e8:
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12 * np.trace(A)), -gv)
            cn = c + V @ step
            trial = projected_loss_jacobian(train, cn, V)
            if trial is not None:
                le, Jn = trial
                rn = le - np.sum(w * le)
                ln = np.sum(w * rn**2)
                if ln < loss:
                    c, logeta, J, r, loss = cn, le, Jn, rn, ln
                    lam = max(lam / 3, 1e-12)
                    break
            lam *= 10
        else:
            reason = "LM damping limit"
            break
        accepted += 1
        recent.append(loss)
        accepted_losses.append(float(loss))
        if len(recent) == WINDOW + 1:
            last20rel = float(abs(recent[0] - loss) / recent[0])
        if accepted == 1 or accepted % 20 == 0:
            progress(f"Accepted {accepted}, loss {loss:.10e}, relative 20-step change {last20rel}")
        if last20rel is not None and last20rel < TOLERANCE:
            reason = "relative loss improvement threshold"
            break
    basis.diagnostics = dict(iterations=accepted, training_loss=float(loss),
                             converged=reason == "relative loss improvement threshold",
                             stop_reason=reason, last20rel=last20rel, rank=V.shape[1],
                             accepted_losses=accepted_losses)
    progress(f"Fit ended after {accepted} accepted iterations: {reason}, training loss {loss:.10e}")
    return c, basis.diagnostics


def evaluate_scan(basis, c, data):
    """Recombine the original scan.evaluate observables over the validation sample."""
    rows = len(data.Z)
    R2 = np.empty(rows)
    w = np.empty(rows)
    wg = np.empty(rows)
    logeta = np.empty(rows)
    for i in range(0, rows, 256):
        s = slice(i, i + 256)
        d = OriginalData(data.Z[s], basis, order=2)
        v = original_fit.evaluate(basis, c, d)
        R2[s] = v["R2"]
        logeta[s] = v["logeta"]
        wg[s] = v["detg"] / d.detfs
        w[s] = (1 / np.abs(d.ch["fe"])**2) / d.detfs
    w /= w.sum()
    wg /= wg.sum()
    return dict(R2=R2, sigma=original_fit.sigma(logeta, w), euler=basis.k**2 * np.sum(wg * R2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("psi", type=float)
    parser.add_argument("degree", type=int)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    out = Path(f"psi{args.psi}_k{args.degree}_k3.pkl")
    if out.exists():
        raise FileExistsError(out)
    previous = None
    if args.previous is None and args.psi == 0.8:
        candidate = Path(f"psi0.6_k{args.degree}_k3.pkl")
        if candidate.is_file():
            args.previous = candidate
    if args.previous is not None:
        with args.previous.open("rb") as stream:
            prior, = pickle.load(stream)
        if prior.get("family") != "K3" or prior["k"] != args.degree:
            raise ValueError("Previous orbit seed file must be a K3 fit at the same degree")
        previous = prior["found"]
        progress(f"Continuation starts from {args.previous} (psi={prior['psi']})")
    else:
        progress("No previous-psi continuation file; using the 300 validation starts")

    # These names are replaced only in this process. scan.run itself handles
    # sample generation, random/top/bottom starts, Newton and orbit classification.
    diagnostics = {}
    def fitting_hook(basis, train, **kwargs):
        coeffs, info = fit_scan(basis, train, **kwargs)
        diagnostics.update(info)
        return coeffs, info
    kp.Data = ScanData
    kp.BasisPsi = SparseBasis
    scan.fit = fitting_hook
    scan.evaluate = evaluate_scan
    progress(f"K3 psi={args.psi} k={args.degree}, seed=5, 3000 training and 3000 validation lines, "
             f"240 random plus 30 high/30 low starts and {len(previous or [])} previous orbits")
    rec = scan.run(args.psi, args.degree, prev=previous, seed=5, ntrain=3000, nrand=240)
    if not rec["found"]:
        raise RuntimeError("K3 search found no classified critical orbit")
    # Also include the validation sample: its maximum still furnishes a realizable
    # value when the Newton search fails to find a higher nearby critical point.
    refined = max(orbit["rho"] for orbit in rec["found"])
    peak = max(refined, rec["rmax"])
    rec.update(family="K3", setup="k3", peak=float(peak), refined_peak=float(refined),
               peak_source="critical orbit" if refined >= rec["rmax"] else "validation sample",
               previous_file=str(args.previous) if args.previous else None,
               pred=float(prediction(args.psi)), **diagnostics)
    progress(f"K3 peak {peak:.9f}, prediction {rec['pred']:.9f}, global validation sigma {rec['sigma']:.6e}, "
             f"peak source {rec['peak_source']}")
    if not all(math.isfinite(rec[k]) for k in ("peak", "pred", "sigma", "training_loss")):
        raise ValueError("Non-finite K3 result")
    with tempfile.NamedTemporaryFile(dir=out.parent, prefix=out.name+".", delete=False) as stream:
        tmp = Path(stream.name)
        pickle.dump([rec], stream)
    os.replace(tmp, out)


if __name__ == "__main__":
    main()
