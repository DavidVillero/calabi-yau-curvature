import numpy as np, time, pickle, sys
import k3psi as kp
from fit import fit, evaluate
from crit import *

def desc(p):
    z = kp.normalise(p[None])[0]
    return np.array2string(np.sort(np.abs(z)), precision=3, floatmode='fixed')

def node_dist(p):
    p = p / np.linalg.norm(p); best = 9
    for a1 in range(4):
        for a2 in range(4):
            q = np.array([1, 1j**a1, 1j**a2, 1j**((-a1 - a2) % 4)]) / 2
            best = min(best, np.arccos(min(1, abs(np.vdot(q, p)))))
    return best

def run(psi, k, prev=None, nrand=int(__import__('os').environ.get('NRAND', 240)), seed=0, ntrain=3000, verbose=True):
    kp.set_psi(psi)
    rng = np.random.default_rng(seed)
    t = time.time()
    b = kp.BasisPsi(k)
    tr = kp.Data(kp.sample_points(ntrain, rng), b, order=1)
    c, _ = fit(b, tr, verbose=False, iters=100)
    Zva = kp.sample_points(3000, rng)
    ev = evaluate(b, c, kp.Data(Zva, b, order=2))
    r = k * k * ev['R2'] / 24
    G = Group()
    starts = [Zva[rng.choice(len(Zva), nrand, replace=False)]]
    starts.append(Zva[np.argsort(-r)[:30]]); starts.append(Zva[np.argsort(r)[:30]])
    if prev is not None:
        starts.append(np.array([x['p'] for x in prev]))
    P, v, gn, eg = newton(np.concatenate(starts), b, c)
    found = classify(P, v, gn, eg, G)
    morse = sum((-1) ** x['index'] * x['size'] for x in found)
    if verbose:
        print(f'\npsi={psi:.3f} k={k} M={b.M}  sigma={ev["sigma"]:.1e}  euler={ev["euler"]:.2f}  sampled rho range [{r.min():.4f}, {r.max():.4f}]  ({time.time()-t:.0f}s)')
        for x in found:
            print(f"   rho={x['rho']:10.5f}  index={x['index']}  size={x['size']:4d}  hits={x['hits']:3d}  |Z| sorted={desc(x['p'])}  node-dist={node_dist(x['p']):.3f}" + ('  DEGENERATE' if x['degenerate'] else ''))
        print(f'   Morse sum = {morse}   (critical orbits: {len(found)}, converged {int(np.sum(gn<1e-5))}/{len(gn)})', flush=True)
    return dict(psi=psi, k=k, c=c, sigma=ev['sigma'], euler=ev['euler'], found=found, morse=morse, rmax=r.max(), rmin=r.min())

if __name__ == '__main__':
    k = int(sys.argv[1]); psis = [float(x) for x in sys.argv[2:]]
    out = []; prev = None
    for psi in psis:
        res = run(psi, k, prev)
        prev = res['found']; out.append(res)
        pickle.dump(out, open(f'scan_k{k}_{len(psis)}.pkl', 'wb'))
