"""
Curvature of the Stenzel (Ricci-flat) metrics on the affine quadrics
    Q_n = { w_1^2 + ... + w_{n+1}^2 = 1 } in C^{n+1},
n = 2: Eguchi-Hanson,  n = 3: Candelas-de la Ossa deformed conifold.

Potential K(tau), tau = sum |w|^2 = cosh r, with  d/dr (u'(r)^n) = sinh^{n-1} r  (Stenzel),
K'(tau) = u'(r) / sinh r.

Returns the scale- and normalisation-invariant constant
    C_n = |Rm|^2_max * (kappa |Pi|^2)^(2/n),
kappa = det g / |Omega|^2 (constant), Omega = dw_1..dw_n / (2 w_{n+1}), Pi = int_{S^n} Omega,
with |Rm|^2 the hermitian norm used in k3metric.curvature.
"""
import numpy as np
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)


def kp_of_tau(n):
    def kp(tau):
        r = jnp.arccosh(tau)
        if n == 2:
            up = jnp.sqrt(2 * (jnp.cosh(r) - 1))
        else:
            up = (3 * (jnp.sinh(2 * r) - 2 * r) / 4) ** (1 / 3)
        return up / jnp.sinh(r)
    return kp


def make_metric(n):
    kp = kp_of_tau(n)
    kpp = jax.grad(kp)

    def wfull(x):
        z = x[:n] + 1j * x[n:]
        last = jnp.sqrt(1 - jnp.sum(z ** 2))
        return z, last

    def tau(x):
        z, last = wfull(x)
        return jnp.sum(z.real ** 2 + z.imag ** 2) + last.real ** 2 + last.imag ** 2

    dtau = jax.grad(tau)
    htau = jax.hessian(tau)

    def g(x):
        t = tau(x)
        d = dtau(x)
        H = htau(x)
        da = 0.5 * (d[:n] - 1j * d[n:])                 # d_a tau
        Hxx, Hxy, Hyx, Hyy = H[:n, :n], H[:n, n:], H[n:, :n], H[n:, n:]
        tab = 0.25 * (Hxx + Hyy + 1j * (Hxy - Hyx))      # d_a dbar_b tau
        return kp(t) * tab + kpp(t) * jnp.outer(da, jnp.conj(da))
    return g, wfull


def wirt(D, n):
    """Real-coordinate derivative array (last axis 2n) -> (d_a, dbar_a) along last axis."""
    hol = 0.5 * (D[..., :n] - 1j * D[..., n:])
    ahol = 0.5 * (D[..., :n] + 1j * D[..., n:])
    return hol, ahol


def curvature_at(x, n, g, wfull):
    G = np.asarray(g(x))
    dG = np.asarray(jax.jacfwd(g)(x))                  # [i,j,real]
    ddG = np.asarray(jax.jacfwd(jax.jacfwd(g))(x))     # [i,j,real,real]
    dh, dah = wirt(dG, n)                              # d_k g_{i jbar} [i,j,k]
    # d_k dbar_l g_{i jbar}
    t = 0.5 * (ddG[..., :n] + 1j * ddG[..., n:])       # dbar_l on last axis
    t2 = 0.5 * (t[..., :n, :] - 1j * t[..., n:, :])    # d_k on second to last
    ddg = t2                                          # [i,j,k,l]
    B = np.linalg.inv(G.T)                             # B_{ip} = g^{i pbar}
    # R_{i jbar k lbar} = -d_k dbar_l g_{i jbar} + g^{p qbar} d_k g_{i qbar} dbar_l g_{p jbar}
    R = -np.transpose(ddg, (0, 1, 2, 3)) + np.einsum('pq,iqk,pjl->ijkl', B, dh, dah)
    R2 = np.einsum('ijkl,pqrs,ip,jq,kr,ls->', R, np.conj(R), B, np.conj(B), B, np.conj(B)).real
    Ric = np.einsum('ijkl,kl->ij', R, B)
    z, last = wfull(x)
    detg = np.linalg.det(G).real
    absO2 = 1 / abs(2 * complex(last)) ** 2
    return R2, detg / absO2, np.abs(Ric).max() / np.sqrt(R2)


def point(n, r):
    """Point with tau = cosh r:  w_1 = i sinh(r/2)..., chosen as w = (i a, 0.., b), b^2 - a^2 = 1."""
    a = np.sqrt((np.cosh(r) - 1) / 2)
    x = np.zeros(2 * n)
    x[n] = a                       # Im w_1 = a  -> w_1 = i a, w_{n+1} = sqrt(1 + a^2)
    return x


if __name__ == '__main__':
    A = {2: 4 * np.pi, 3: 2 * np.pi ** 2}               # area of unit S^n
    for n in (2, 3):
        g, wfull = make_metric(n)
        Pi = 0.5 * A[n]                                 # int_{S^n} Omega for epsilon = 1
        rs = np.array([0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4, 0.6, 0.8, 1.2, 2.0])
        out = np.array([curvature_at(point(n, r), n, g, wfull) for r in rs])
        print(f'n={n}:  r, |Rm|^2, kappa, |Ric|/|Rm|')
        for r, (R2, kap, ric) in zip(rs, out):
            print(f'   {r:5.2f}  {R2:12.6f}  {kap:.8f}  {ric:.1e}')
        # extrapolate |Rm|^2 to the zero section r = 0 with a polynomial in r^2
        m = rs <= 0.3
        coef = np.polyfit(rs[m] ** 2, out[m, 0], 3)
        R2max = coef[-1]
        kap = out[:, 1].mean()
        C = R2max * (kap * Pi ** 2) ** (2 / n)
        print(f'   |Rm|^2 at zero section ~ {R2max:.6f};  kappa spread {np.ptp(out[:,1])/kap:.1e};  C_{n} = {C:.5f}')
        if n == 2:
            print(f'   C_2 / (24 pi^2) = {C / (24 * np.pi ** 2):.6f}')
