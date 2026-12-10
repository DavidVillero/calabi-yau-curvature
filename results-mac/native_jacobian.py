"""Native, row-parallel version of the coefficient Jacobian in enrich.fit_enriched."""
import ctypes as ct
from pathlib import Path

import numpy as np


_library = ct.CDLL(str(Path(__file__).with_suffix(".dylib")))
_kernel = _library.coefficient_jacobian
_pointer_list = ct.POINTER(ct.c_void_p)
_kernel.argtypes = [ct.c_size_t] * 3 + [_pointer_list, ct.c_void_p, ct.c_void_p, ct.c_void_p,
                                        _pointer_list, _pointer_list, _pointer_list, _pointer_list,
                                        ct.c_void_p, ct.c_void_p]
_kernel.restype = None


def _complex_array(value, shape):
    value = np.require(value, dtype=np.complex128, requirements=["C", "A"])
    if value.shape != shape:
        raise ValueError(f"expected shape {shape}, got {value.shape}")
    return value


def _pointers(arrays):
    # The caller retains the owner list until the synchronous dispatch_apply returns.
    return (ct.c_void_p * len(arrays))(*(a.ctypes.data for a in arrays))


def coefficient_jacobian(F, P, Ginv):
    """Return C-contiguous float64 J.real from full or upper-Hermitian feature maps."""
    inverse = np.require(Ginv, dtype=np.complex128, requirements=["C", "A"])
    if inverse.ndim != 3 or inverse.shape[1] != inverse.shape[2]:
        raise ValueError("expected inverse metrics with shape (points, dim, dim)")
    points, dim, _ = inverse.shape
    shape = np.shape(F[(), ()])
    if len(shape) != 2 or shape[0] != points:
        raise ValueError("expected coefficient features with shape (points, coefficients)")
    out = np.empty(shape, dtype=np.float64)
    if out.size == 0:
        return out
    keys = [()] + [(i,) for i in range(dim)]
    arrays = []
    signs = []
    for left in keys:
        for right in keys:
            if (left, right) in F:
                arrays.append(_complex_array(F[left, right], shape))
                signs.append(1)
            else:
                arrays.append(_complex_array(F[right, left], shape))
                signs.append(-1)
    signs = np.array(signs, dtype=np.int8)
    p0 = _complex_array(P[(), ()], (points,)).real
    den2 = p0 ** 2
    den3 = p0 ** 3
    inv1, inv2 = 1.0 / p0, 1.0 / den2
    p_left = [_complex_array(P[key, ()], (points,)) for key in keys[1:]]
    p_right = [_complex_array(P[(), key], (points,)) for key in keys[1:]]
    second, fourth = [], []
    for i, left in enumerate(keys[1:]):
        for b, right in enumerate(keys[1:]):
            mixed = _complex_array(P[left, right], (points,))
            second.append(mixed / den2)
            fourth.append(2 * p_left[i] * p_right[b] / den3)
    _kernel(points, shape[1], dim, _pointers(arrays), signs.ctypes.data,
            inv1.ctypes.data, inv2.ctypes.data, _pointers(p_left), _pointers(p_right),
            _pointers(second), _pointers(fourth), inverse.ctypes.data, out.ctypes.data)
    return out
