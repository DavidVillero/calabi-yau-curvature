"""Enriched fits on the Dwork quintic: python3 enrich_run.py psi k1,k2 n_w [eps_factor]"""
import numpy as np, time, pickle, sys, os
from scipy.optimize import minimize
from cy import Family, Basis, DataF, sigma, normalise
from enrich import Enrichment, fit_enriched, geom
from quintic_scan import s3_points, project
from vanishing_period import predict


def near_node_points(fam, eps_s, n_per_scale, rng, scales=(0.25, 1, 4, 16, 64)):
    """Points of X near the node [1:...:1] at several distance scales (not a known measure)."""
    N = fam.N
    out = []
    for sc in scales:
        d2 = sc * eps_s
        got = 0
        while got < n_per_scale:
            m = 4000
            p = np.ones((m, N)) + np.sqrt(d2 / 2) * (rng.standard_normal((m, N)) + 1j * rng.standard_normal((m, N)))
            q = rng.standard_normal((m, N)) + 1j * rng.standard_normal((m, N))
            ts = np.exp(2j * np.pi * np.arange(N + 1) / (N + 1))
            co = np.fft.fft(np.stack([fam.f(p + t * q) for t in ts], 1), axis=1) / (N + 1)
            comp = np.zeros((m, N, N), complex)
            comp[:, 1:, :-1] = np.eye(N - 1)
            comp[:, :, -1] = -co[:, :N] / co[:, N:N + 1]
            t = np.linalg.eigvals(comp)
            Z = (p[:, None, :] + t[:, :, None] * q[:, None, :]).reshape(-1, N)
            qq = np.repeat(q, N, axis=0)
            for _ in range(3):
                Z = Z - (fam.f(Z) / np.sum(fam.grad(Z) * qq, 1))[:, None] * qq
            s = 1 - np.abs(Z.sum(1)) ** 2 / (N * np.sum(np.abs(Z) ** 2, 1))
            Z = Z[s < 8 * d2]
            out.append(Z[:n_per_scale - got])
            got += len(out[-1])
    return normalise(np.vstack(out))


def chunked(fn, Z, chunk=400):
    parts = [fn(Z[i:i + chunk]) for i in range(0, len(Z), chunk)]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def refine(fam, r2fun, z0, iters=300):
    u = z0 / np.linalg.norm(z0)
    g = fam.grad(z0[None])[0]
    _, _, vh = np.linalg.svd(np.stack([u.conj(), g]))
    Wt = vh[2:].conj().T
    pt = lambda v: normalise(project(fam, (u + 0.01 * Wt @ (v[:fam.n] + 1j * v[fam.n:]))[None]))
    r = minimize(lambda v: -r2fun(pt(v))[0], np.zeros(2 * fam.n), method='Nelder-Mead',
                 options=dict(maxiter=iters, xatol=1e-6, fatol=1e-10))
    return -r.fun


def run(psi, ks, n_w, eps_factor=1.0, n_lines=4000, n_near=500, seed=5):
    fam = Family(5, psi)
    rng = np.random.default_rng(seed)
    Zs3 = s3_points(5, psi, nq=6)
    enr = Enrichment(fam, 0.01, n_w=max(n_w, 1), morse=bool(int(os.environ.get('MORSE', 1))), p=int(os.environ.get('PDEC', 8)))
    eps_s = enr.s(Zs3)[:, 0].mean()
    enr.eps = eps_s * eps_factor
    Ztr_fs, Ztr_nr = fam.sample(n_lines, rng), near_node_points(fam, eps_s, n_near, rng)
    Zva_fs, Zva_nr = fam.sample(600, rng), near_node_points(fam, eps_s, 150, rng)
    Ztr = np.vstack([Ztr_fs, Ztr_nr])
    pred = predict(5, psi, n_lines=20000)[0]
    # amplitude of the conifold core implied by the global volume normalisation (for class k = 1)
    ch_fs = fam.charts(Ztr_fs)
    m_omega = np.mean(1 / np.abs(ch_fs['fe']) ** 2 / fam.fs_det(Ztr_fs, ch_fs))
    P_all = enr.P; enr.P = P_all[:1]
    chs = fam.charts(Zs3)
    kap_model = np.mean(np.linalg.det(enr.dd(Zs3, chs)[:, 0]).real * np.abs(chs['fe']) ** 2)
    enr.P = P_all
    a_unit = (1 / m_omega / kap_model) ** (1 / 3)
    print(f'psi={psi}: eps_s={enr.eps:.5f}  core amplitude estimate a = {a_unit:.3f} * k', flush=True)
    res = []
    enr_p = int(os.environ.get('PDEC', 8))
    for k in ks:
        t0 = time.time()
        b = Basis(5, k)
        tr = DataF(fam, Ztr, b)
        wn = float(os.environ.get('WNEAR', 0.3))
        w = np.concatenate([(1 - wn) * tr.w[:len(Ztr_fs)] / tr.w[:len(Ztr_fs)].sum(),
                            wn * np.ones(len(Ztr_nr)) / len(Ztr_nr)])
        tr.w = w
        X = np.concatenate([enr.dd(Ztr[i:i + 2000], fam.charts(Ztr[i:i + 2000])) for i in range(0, len(Ztr), 2000)])
        if n_w == 0:
            X = X[:, :0]
        a0 = np.zeros(X.shape[1]); a0[:1] = float(os.environ.get('A0', 1.0)) * a_unit * k
        c, a, loss = fit_enriched(fam, b, tr, X, a0=a0[:X.shape[1]])
        a_full = a if n_w else np.zeros(1)
        g1 = lambda Z: geom(fam, b, c, enr, a_full, Z, order=1)
        g2 = lambda Z: geom(fam, b, c, enr, a_full, Z, order=2)
        v = chunked(g1, Zva_fs)
        wfs = v['absO2'] / v['detfs']; wfs /= wfs.sum()
        le = np.log(v['detg'] / v['absO2'])
        sig = sigma(le, wfs)
        mean = np.sum(wfs * le)
        vn = chunked(g1, Zva_nr)
        core = np.abs(np.log(vn['detg'] / vn['absO2']) - mean)
        s3 = chunked(g2, Zs3, chunk=200)
        norm = 120 / k ** 2
        rho = s3['R2'] / norm
        top = np.argsort(-rho)[:2]
        peak = max(refine(fam, lambda Z: g2(Z)['R2'], Zs3[i]) for i in top) / norm
        ric = np.sqrt(s3['ric2'] / s3['R2']).max()
        rec = dict(psi=psi, k=k, n_w=n_w, a_unit=a_unit, p=enr_p, eps=enr.eps, a=a, c=c, sigma=sig, core_max=core.max(), core_rms=np.sqrt(np.mean(core ** 2)),
                   s3_min=rho.min(), s3_max=rho.max(), peak=peak, pred=pred, ric=ric)
        res.append(rec)
        print(f"psi={psi} k={k:2d} n_w={n_w} eps_s={enr.eps:.5f} a={np.round(a, 4)}  sigma={sig:.1e}  core |dlog eta| rms {rec['core_rms']:.1e} max {rec['core_max']:.1e}  "
              f"S3 rho [{rho.min():.3f}, {rho.max():.3f}]  peak {peak:.3f}  predicted {pred:.3f}  |Ric|/|Rm| on S3 {ric:.1e}  ({time.time() - t0:.0f}s)", flush=True)
    return res


if __name__ == '__main__':
    psi = float(sys.argv[1]); ks = [int(x) for x in sys.argv[2].split(',')]; n_w = int(sys.argv[3])
    ef = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    res = run(psi, ks, n_w, ef)
    pickle.dump(res, open(f'enr_{psi}_{sys.argv[2].replace(",", "_")}_{n_w}_{ef}_m{os.environ.get("MORSE", 1)}.pkl', 'wb'))
