"""
Period test:  rho_max  ~  ( int_X Omega ^ Omegabar ) / ( 8 |int_S Omega|^2 )
for the family sum Z^4 - 4 psi prod Z = 0, S = vanishing 2-sphere at the node [1:1:1:1].

Derivation: near a node the Ricci-flat metric is Eguchi-Hanson, |Rm|^2_max = 384/a^4 on the
bolt, bolt area A = pi a^2, and int_K3 |Rm|^2 = 32 pi^2 * 24.  Hence
rho_max = |Rm|^2_max * Vol / int|Rm|^2 = Vol / (2 A^2),  and A^2 = 4 Vol |pi_S|^2 / int Omega^Omegabar.
"""
import numpy as np
import k3psi as kp
from k3metric import monomial_derivs, bilinear, metric, HOL


def omega_norm(psi, n_lines=60000, seed=0):
    """int_X Omega ^ Omegabar (absolute value) by Monte Carlo, Omega = dz_a dz_b / f_e in patch Z_i0 = 1.
    Returns value and standard error."""
    kp.set_psi(psi)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(6):
        Z = kp.sample_points(n_lines // 6, rng)
        ch = kp.charts(Z)
        gfs = metric(bilinear(monomial_derivs(Z, np.eye(4, dtype=int), ch, order=1), np.eye(4), HOL[:3]))
        vals.append(1 / np.abs(ch['fe']) ** 2 / np.linalg.det(gfs).real)
    v = np.concatenate(vals)
    # samples follow the Fubini-Study measure; Vol_FS = int (omega_B^2/2) = 2 pi^2, omega_B = (i/2) ddbar log|Z|^2
    # Omega^Omegabar = 4 |Omega_12|^2 d^4x
    return 8 * np.pi ** 2 * v.mean(), 8 * np.pi ** 2 * v.std() / np.sqrt(len(v))


def faff(x, psi):
    """affine f, gradient in patch Z0 = 1; x (...,3) complex."""
    pr = x[..., 0] * x[..., 1] * x[..., 2]
    f = 1 + np.sum(x ** 4, -1) - 4 * psi * pr
    g = 4 * x ** 3
    g[..., 0] -= 4 * psi * x[..., 1] * x[..., 2]
    g[..., 1] -= 4 * psi * x[..., 0] * x[..., 2]
    g[..., 2] -= 4 * psi * x[..., 0] * x[..., 1]
    return f, g


def sphere_period(psi, nth=48, nph=96, dpsi=0.002, psi0=0.9995):
    """int_S Omega over the vanishing sphere  x = 1 + t(n) n,  n in S^2 (real unit vectors),
    t(n) the root of f(1 + t n) = 0 continued from t ~ i sqrt(eps/Q(n)) at psi -> 1."""
    xg, wg = np.polynomial.legendre.leggauss(nth)
    th = np.arccos(xg)
    ph = (np.arange(nph) + 0.5) * 2 * np.pi / nph
    TH, PH = np.meshgrid(th, ph, indexing='ij')
    n = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)], -1)
    n_th = np.stack([np.cos(TH) * np.cos(PH), np.cos(TH) * np.sin(PH), -np.sin(TH)], -1)
    n_ph = np.stack([-np.sin(TH) * np.sin(PH), np.sin(TH) * np.cos(PH), 0 * TH], -1)
    Q = 6 * np.sum(n ** 2, -1) - 4 * (n[..., 0] * n[..., 1] + n[..., 0] * n[..., 2] + n[..., 1] * n[..., 2])
    t = 1j * np.sqrt(4 * (1 - psi0) / Q)
    path = list(np.arange(psi0, psi, -dpsi)) + [psi]
    maxres = 0
    for p in path:
        for _ in range(30):
            x = 1 + t[..., None] * n
            fv, g = faff(x, p)
            t = t - fv / np.sum(g * n, -1)
        x = 1 + t[..., None] * n
        fv, g = faff(x, p)
        maxres = max(maxres, np.abs(fv).max())
    # continuity diagnostic: largest jump of t between neighbouring grid points
    jump = max(np.abs(np.diff(t, axis=0)).max(), np.abs(t - np.roll(t, 1, axis=1)).max()) / np.abs(t).mean()
    gn = np.sum(g * n, -1)
    t_th = -t * np.sum(g * n_th, -1) / gn
    t_ph = -t * np.sum(g * n_ph, -1) / gn
    a = t[..., None] * n_th + t_th[..., None] * n
    b = t[..., None] * n_ph + t_ph[..., None] * n
    N = np.conj(g)
    M = np.stack([a, b, N], -1)
    om = np.linalg.det(M) / np.sum(g * N, -1)              # Omega(d_theta, d_phi)
    # d(cos theta) = -sin(theta) d theta  ->  d theta = w / sin(theta) at Gauss nodes
    per = np.sum(om * (wg / np.sin(th))[:, None]) * (2 * np.pi / nph)
    return per, maxres, jump


if __name__ == '__main__':
    print(' psi     int Omega^Omegabar     |pi_S|        pi_S^2/(1-psi)   rho_pred   (res, jump)')
    for psi in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99]:
        W, dW = omega_norm(psi)
        per, res, jump = sphere_period(psi)
        per2, _, _ = sphere_period(psi, nth=64, nph=128)
        pred = W / (8 * abs(per) ** 2)
        print(f'{psi:5.2f}   {W:9.4f} +/- {dW:.4f}   {abs(per):.6f} ({abs(per2):.6f})   {abs(per)**2/(1-psi):8.5f}   {pred:9.4f}   ({res:.0e}, {jump:.2f})', flush=True)
