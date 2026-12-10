"""Contributed by an independent AI-assisted review (Dec 2026).

Check the three quintic predictions without a metric fit or a project import.

Run: python -m pip install mpmath
     python verify_periods.py

The real branch 0 < psi < 1, the unquotiented Dwork hypersurface, its chosen
single node, and the raw affine residue dz1 dz2 dz3 / (dF/dz4) are assumed.
See periods.md for the Fermat normalization and cycle orientation.
"""
import mpmath as mp

mp.mp.dps = 40


def mass(psi):
    """Aleshkin–Belavin (32), (48) in the repository's FS-mean convention."""
    total = mp.mpf(0)
    for ell in range(1, 5):
        a = mp.mpf(ell) / 5
        term = (5 * psi) ** (ell - 1) / mp.factorial(ell - 1)
        sigma = term
        for k in range(10000):
            term *= ((k + a) * 5 * psi) ** 5 / mp.rf(5 * k + ell, 5)
            sigma += term
            if abs(term) < mp.mpf("1e-38"):
                break
        else:
            raise ArithmeticError("Series did not converge at this precision.")
        gamma_ratio = mp.gamma(a) / mp.gamma(1 - a)
        total += (-1) ** (ell - 1) * gamma_ratio ** 5 * abs(sigma) ** 2
    return mp.factorial(3) / 5 ** 5 * total


def vanishing_period(psi):
    """Modulus of fundamental-period discontinuity normalized at a single node."""
    upper = [mp.mpf(j) / 5 for j in range(1, 5)]
    period = mp.hyper(upper, [1, 1, 1], psi ** -5)
    return 16 * mp.pi ** 3 / 625 * abs(mp.im(period)) / psi


if __name__ == "__main__":
    constant = mp.mpf(24) / 5 * (2 * mp.pi ** 2) ** (mp.mpf(4) / 3)
    print("psi       |Pi|             m_Omega        rho_pred       gap %")
    for psi_str, measured in [(".8", "35.363"), (".9", "93.654"), (".95", "240.727")]:
        psi = mp.mpf(psi_str)
        pi_cycle = vanishing_period(psi)
        mass_omega = mass(psi)
        prediction = constant * (mass_omega / pi_cycle ** 2) ** (mp.mpf(2) / 3) / 120
        gap = 100 * (mp.mpf(measured) / prediction - 1)
        print(psi_str, *(mp.nstr(v, 14) for v in (pi_cycle, mass_omega, prediction, gap)))
