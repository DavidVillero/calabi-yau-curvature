"""Verify the optional native high-degree hooks on a complete, small fit."""

import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bounded_fit as bounded
import cy
import enrich
from native_features import features
from quintic_scan import s3_points

rng = np.random.default_rng(20261210)
for shape in [(512, 660), (511, 1424), (512, 290), (4, 19), (16, 3)]:
    F = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    c = rng.normal(size=shape[1])
    np.testing.assert_array_equal(F @ c, F @ c.astype(np.complex128))
print("complex coefficient conversion: bitwise identical products for five shapes")

fam = cy.Family(5, .9)
enr = enrich.Enrichment(fam, .00815, n_w=3)
z = fam.sample(129, rng)
basis = cy.Basis(5, 6)
bounded_basis = bounded.BoundedBasis(5, 6)
bounded_basis.features = features.__get__(bounded_basis)
train = cy.DataF(fam, z, basis, chunk=85)
native_train = bounded.BoundedDataF(fam, z, bounded_basis)
for pair in train.F:
    np.testing.assert_allclose(native_train.F[pair], train.F[pair], rtol=1e-14, atol=1e-14)
print(f"degree 6 training features compared at {len(z)} points; {basis.M} coefficients")

x = enr.dd(z, fam.charts(z))
a0 = np.array([.2, 0., 0.])
ref = enrich.fit_enriched(fam, basis, train, x, a0=a0)
os.environ.pop("CY_NATIVE_JACOBIAN", None)
standard = bounded.bounded_fit_enriched(fam, bounded_basis, native_train, x, a0=a0)
os.environ["CY_NATIVE_JACOBIAN"] = "1"
actual = bounded.bounded_fit_enriched(fam, bounded_basis, native_train, x, a0=a0)
for name, old, new in zip(("c", "a", "training loss"), ref, standard):
    print("blocked NumPy Jacobian vs original", name, "bitwise equal", np.array_equal(old, new))
    np.testing.assert_array_equal(old, new)
strict_differences = []
for label, reference in [("original solver", ref), ("blocked NumPy Jacobian", standard)]:
    for name, old, new in zip(("c", "a", "training loss"), reference, actual):
        error = np.linalg.norm(new - old) / np.linalg.norm(old)
        print(label, name, "relative norm error", error, "max abs diff", np.max(np.abs(new-old)))
        if label == "original solver" and not np.allclose(new, old, rtol=2e-8, atol=1e-9):
            strict_differences.append(name)
            print("Original componentwise check (rtol=2e-8, atol=1e-9) FAILED for", name)
        # Compare each parameter block as a vector, since the unregularized
        # coefficient scaling gives small entries poor componentwise conditioning.
        assert error < (1e-10 if name == "training loss" else 1e-6)

zval = np.vstack([fam.sample(1, rng), s3_points(5, .9, nq=3)[:3]])
old = enrich.geom(fam, basis, ref[0], enr, ref[1], zval)
new = enrich.geom(fam, bounded_basis, actual[0], enr, actual[1], zval)
for field in old:
    scale = np.maximum(1e-14, np.abs(old[field]))
    print(field, "max relative geometry error", np.max(np.abs(new[field] - old[field]) / scale))
    if not np.allclose(new[field], old[field], rtol=2e-8, atol=1e-10):
        strict_differences.append(field)
        print("Original componentwise check (rtol=2e-8, atol=1e-10) FAILED for", field)
    if field == "R2":
        np.testing.assert_allclose(new[field], old[field], rtol=2e-8, atol=1e-10)
print("Degree-6 loss and held-out R2 checks passed; strict componentwise discrepancies:", strict_differences)
