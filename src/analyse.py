"""Curvature density on the Fermat quartic: special points, global extrema, convergence in k."""
import numpy as np, pickle, time, sys
from scipy.optimize import minimize
from k3metric import *
from fit import evaluate
from special import group, same_point, canon, fermat

coeffs = {}
for f in ['coeffs_1_2_4_6_8.pkl', 'coeffs_10_12.pkl']:
    coeffs.update(pickle.load(open(f, 'rb')))
info = pickle.load(open('special_points.pkl', 'rb'))
Ms = group()
labels = 'ABCDEF'


def rho(Z, k, chunk=1500):
    """Normalised curvature density |Rm|^2 / <|Rm|^2>  (mean 1 w.r.t. Ricci-flat volume)."""
    b = BASES.setdefault(k, Basis(k))
    C = b.C(coeffs[k])
    out = []
    for s in range(0, len(Z), chunk):
        z = Z[s:s + chunk]
        ch = charts(z)
        mD = monomial_derivs(z, b.E, ch, order=2)
        g, R, R2, Ric = curvature(bilinear(mD, C, HOL))
        out.append(k * k * R2 / 24)
    return np.concatenate(out)


BASES = {}


def move(z, delta):
    """Move single point z by delta in its chart, staying on X."""
    ch = charts(z[None])
    loc, ie = ch['loc'][0], ch['ie'][0]
    Z = z.copy()
    Q0 = -(np.sum(Z ** 4) - Z[ie] ** 4)
    Z[loc] += delta
    Q = -(np.sum(Z ** 4) - Z[ie] ** 4)
    Z[ie] *= (Q / Q0) ** 0.25
    return normalise(Z[None])[0]


def refine(z, k, sign, h=1e-6):
    """BFGS on +/- rho in the local chart of z; gradient by batched central differences."""
    E = np.vstack([np.eye(4), -np.eye(4)]) * h
    def fg(x):
        X = np.vstack([x[None], x[None] + E])
        pts = np.array([move(z, v[:2] + 1j * v[2:]) for v in X])
        vals = sign * rho(pts, k)
        return vals[0], (vals[1:5] - vals[5:]) / (2 * h)
    r = minimize(fg, np.zeros(4), jac=True, method='BFGS', options=dict(gtol=1e-7, maxiter=200))
    return move(z, r.x[:2] + 1j * r.x[2:]), sign * r.fun, np.linalg.norm(r.jac)


def dedupe_orbits(Zs, tol=1e-3):
    keep = []
    for z in Zs:
        zz = z / np.linalg.norm(z)
        imgs = [M @ zz for M in Ms] + [M @ np.conj(zz) for M in Ms]
        if not any(any(abs(abs(np.vdot(q / np.linalg.norm(q), y)) - 1) < tol for y in imgs) for q in keep):
            keep.append(z)
    return keep


ALL_SPECIAL = []
for lab, x in zip(labels, info):
    p = x['p']
    for M in Ms:
        for q in (M @ p, M @ np.conj(p)):
            ALL_SPECIAL.append((lab, canon(q)))


def nearest_special(z):
    best = (None, 9)
    zz = z / np.linalg.norm(z)
    for lab, q in ALL_SPECIAL:
        d = np.arccos(min(1, abs(np.vdot(zz, q / np.linalg.norm(q)))))
        if d < best[1]:
            best = (lab, d)
    return best


if __name__ == '__main__':
    np.set_printoptions(precision=5, suppress=True)
    ks = [8, 10, 12]
    print('== curvature density at the special orbits (rho = |Rm|^2 / mean) ==')
    reps = np.array([x['p'] for x in info])
    vals = {k: rho(reps, k) for k in ks}
    for i, x in enumerate(info):
        print(f"{labels[i]}  orbit {x['orbit']:4d}  |Stab| {x['stab_h'] + x['stab_a']:3d}   "
              + '  '.join(f'k={k}: {vals[k][i]:.6f}' for k in ks))
    # symmetry check: rho constant on each orbit
    k = 12
    for i, x in enumerate(info):
        p = x['p']
        imgs = normalise(np.array([M @ p for M in Ms[::97]] + [M @ np.conj(p) for M in Ms[::97]]))
        r = rho(imgs, k)
        assert np.ptp(r) < 1e-8 * r.mean(), (labels[i], np.ptp(r))
    print('orbit-invariance check passed')

    print('\n== global search, k=12 ==', flush=True)
    rng = np.random.default_rng(7)
    t = time.time()
    Z = sample_points(20000, rng)                      # 80k points
    r = rho(Z, 12)
    print(f'{len(Z)} points in {time.time() - t:.0f}s;  sampled max {r.max():.6f}  min {r.min():.6f}', flush=True)
    pickle.dump(dict(Z=Z, r=r), open('sample_rho_k12.pkl', 'wb'))
    for sign, name in [(-1, 'MAX'), (1, 'MIN')]:
        order = np.argsort(sign * r)[:60]
        starts = dedupe_orbits(Z[order], tol=2e-2)
        print(f'{name}: {len(starts)} distinct orbits among 60 most extreme samples', flush=True)
        for z0 in starts:
            z, val, gn = refine(z0, 12, sign)
            lab, d = nearest_special(z)
            print(f'   rho = {val:.6f}  |grad| {gn:.1e}  nearest special {lab}  FS-dist {d:.2e}  z = {np.round(canon(z), 4)}', flush=True)
