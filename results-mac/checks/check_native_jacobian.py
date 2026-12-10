"""Check the fused Jacobian against statements extracted from the upstream fitter."""
import ast
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT.parent / "src"
sys.path[:0] = [str(ROOT), str(SRC)]
from native_jacobian import coefficient_jacobian
from cy import Basis, ConjDict, DataF, Family, metric

tree = ast.parse((SRC / "enrich.py").read_text())
fit = next(f for f in tree.body if getattr(f, "name", None) == "fit_enriched")
lj = next(f for f in fit.body if getattr(f, "name", None) == "lj")
start = next(i for i, node in enumerate(lj.body) if ast.unparse(node).startswith("dP0 = "))
end = next(i for i, node in enumerate(lj.body) if ast.unparse(node).startswith("Ja = "))
reference = compile(ast.Module(body=lj.body[start:end], type_ignores=[]), "src/enrich.py", "exec")


def check(name, F, P, Ginv, repeats=1):
    namespace = dict(np=np, F=F, P=P, Ginv=Ginv, n=Ginv.shape[1], P0=P[(), ()].real)
    t0 = time.perf_counter()
    for _ in range(repeats):
        exec(reference, namespace)
    ref_sec = (time.perf_counter() - t0) / repeats
    want = namespace["J"].real
    t0 = time.perf_counter()
    for _ in range(repeats):
        got = coefficient_jacobian(F, P, Ginv)
    native_sec = (time.perf_counter() - t0) / repeats
    diff = np.max(np.abs(want-got))
    norm = np.max(np.abs(want))
    print(f"{name}: {want.shape}, max abs {diff:.3e}; max abs / peak {diff/norm:.3e}; "
          f"exact values {np.sum(want == got)}/{want.size}; "
          f"NumPy {ref_sec:.4f} s; native {native_sec:.4f} s")
    assert got.dtype == np.float64 and got.flags.c_contiguous
    assert np.array_equal(got, coefficient_jacobian(F, P, Ginv))
    assert np.array_equal(want.view(np.uint64), got.view(np.uint64)), "different binary64 patterns"


rng = np.random.default_rng(874)
for n, nr, m in [(1, 5, 23), (3, 255, 492)]:
    keys = [()] + [(i,) for i in range(n)]
    F = ConjDict()
    for i, key in enumerate(keys):
        for other in keys[i:]:
            v = rng.normal(size=(m,nr)) + 1j * rng.normal(size=(m,nr))
            if key == other:
                v.imag[:] = 0.
            # Exercise strided and contiguous inputs.
            F[key, other] = v.T if n == 1 else v.T.copy()
    c = rng.normal(size=m)
    P = {(a,b): F[a,b] @ c for a in keys for b in keys}
    P[(), ()] = 1 + np.abs(P[(), ()])
    v = rng.normal(size=(nr,n,n)) + 1j*rng.normal(size=(nr,n,n))
    Ginv = np.swapaxes(v.conj(),1,2) @ v + np.eye(n)
    check(f"seeded Hermitian n={n}", F, P, Ginv, repeats=3)
    if n == 1:
        check("expanded lower-half and transposed inverse", dict((key,F[key]) for key in P), P,
               np.swapaxes(Ginv,1,2))

fam = Family(5,0.9)
basis = Basis(5,6)
z = fam.sample(7,rng)
F = DataF(fam,z,basis).F
c = basis.c_fs * (1 + .001*rng.normal(size=basis.M))
P = {(a,b): F[a,b] @ c for a in fam.HOL1 for b in fam.HOL1}
Ginv = np.linalg.inv(metric(P,3))
check("Dwork quintic k=6 psi=.9", F, P, Ginv)
print("All checks passed.")
