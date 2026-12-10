"""Apple Dispatch implementation of cy.Basis.features, parallel over points."""

import ctypes
from pathlib import Path

import numpy as np
from numpy.ctypeslib import ndpointer


_lib = ctypes.CDLL(str(Path(__file__).with_suffix(".dylib")))
_compute = _lib.orbit_features
_complex_matrix = ndpointer(dtype=np.complex128, ndim=2, flags="C_CONTIGUOUS")
_compute.argtypes = [
    ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int,
    ndpointer(dtype=np.uintp, ndim=1, flags="C_CONTIGUOUS"),
    ndpointer(dtype=np.int32, ndim=2, flags="C_CONTIGUOUS"),
    _complex_matrix, _complex_matrix, _complex_matrix,
]
_compute.restype = None


def features(self, mD, pairs, chunk=300):
    """Return the same per-orbit complex sums without allocating product cubes."""
    if not hasattr(self, "_native_member_index"):
        # Upstream assigns consecutive members of each orbit to consecutive rows.
        # A stable grouping also preserves its within-orbit order for unsorted rows.
        members = np.column_stack((self.ia, self.ib)).astype(np.int32)
        if np.any(self.oo[1:] < self.oo[:-1]):
            members = members[np.argsort(self.oo, kind="stable")]
        offsets = np.empty(self.M + 1, dtype=np.uintp)
        offsets[0] = 0
        np.cumsum(np.bincount(self.oo, minlength=self.M), out=offsets[1:])
        self._native_member_index = (offsets, members)
    offsets, members = self._native_member_index
    rows, n_monomials = mD[()].shape
    pairs = tuple(pairs)
    keys = {key for pair in pairs for key in pair}
    arrays = {key: np.ascontiguousarray(mD[key], dtype=np.complex128) for key in keys}
    if n_monomials != len(self.E) or any(a.shape != (rows, n_monomials) for a in arrays.values()):
        raise ValueError("Monomial derivative array shape does not match basis")
    result = {}
    for left, right in pairs:
        out = np.empty((rows, self.M), dtype=np.complex128)
        for start in range(0, rows, chunk):
            end = min(rows, start + chunk)
            # The installed arm64 NumPy reuses the temporary conjugated right
            # operand for multiply at >= 256 KiB. This reverses the operands
            # and selects the other FMA for the imaginary component.
            reuse_conjugate = (end - start) * len(members) * 16 >= 256 * 1024
            _compute(end - start, n_monomials, self.M, reuse_conjugate, offsets, members,
                     arrays[left][start:end], arrays[right][start:end], out[start:end])
        result[left, right] = out
    return result
