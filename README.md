# calabi-yau-curvature

Numerical Ricci-flat (Calabi–Yau) metrics on the quartic K3 surface and the quintic threefold, and a
parameter-free formula that predicts their peak curvature near conifold points from two period integrals.

Yau's theorem guarantees these metrics exist, but no closed form is known for any compact example.
This repository computes them numerically and tests how well the local Eguchi–Hanson and
Candelas–de la Ossa models, sized by periods of the holomorphic form Ω, predict the maximum of |Rm|².

## Main result

Let ρ = |Rm|² / ⟨|Rm|²⟩ (peak curvature relative to its average) and S the vanishing sphere of the
family. Near a node:

```
K3 (quartic):    ρ_max ≈ ∫Ω∧Ω̄ / (8 |∫_S² Ω|²)
CY3 (quintic):   ρ_max ≈ C₃ (m_Ω / |∫_S³ Ω|²)^(2/3) / 120,   C₃ = (24/5)(2π²)^(4/3)
```

The constants come from the local models alone; nothing is fitted.

**Quartic family** Σ Zᵢ⁴ − 4ψ ∏ Zᵢ = 0 (16 nodes at ψ = 1):

| ψ   | measured | predicted | gap   |
|-----|----------|-----------|-------|
| 0.5 | 5.97     | 5.90      | 1.2%  |
| 0.6 | 7.96     | 7.92      | 0.55% |
| 0.7 | 11.35    | 11.29     | 0.48% |
| 0.8 | 18.15    | 18.07     | 0.44% |

**Quintic family** Σ Zᵢ⁵ − 5ψ ∏ Zᵢ = 0 (125 conifold points at ψ = 1), conifold-enriched fits, degree 12:

| ψ    | measured | predicted | gap  |
|------|----------|-----------|------|
| 0.8  | 35.36    | 35.09     | 0.8% |
| 0.9  | 93.65    | 92.81     | 0.9% |
| 0.95 | 240.7    | 239.3     | 0.6% |

The quintic values fall toward the prediction as the polynomial degree increases, so they are upper
bounds. Near the nodes the fitted metrics have |Ric|/|Rm| of 0.5–1.2%, so the remaining gap is within the
accuracy of the numerics.

Also included: the critical points of |Rm|² on the Fermat quartic (maximum on an orbit of 192 points with
all |Zᵢ| equal, minimum at the 24 most symmetric points), and how they reorganise along the family.
The Morse count Σ(−1)^index = 24 = χ(K3) holds throughout.

## Checks

- Euler number of K3 from ∫|Rm|²: 23.92 ± 0.07 (exact 24)
- c₂·H of the quintic from ∫|Rm|²: 49.7 (exact 50)
- Sphere period vs hypergeometric closed form: agrees to 8 digits
- Finite-difference checks of the metric, Ricci and conifold terms (`test_*.py`)

## Layout

- `src/` — all code and fitted coefficients (`*.pkl`). Run scripts from inside `src/`.
- `logs/` — output of the scans and fits reported above.
- `NOTES.md` — the full working log: methods, every table, and what changed along the way.

Key files:

| File | Purpose |
|------|---------|
| `k3metric.py`, `fit.py` | Symmetric algebraic metrics on the Fermat quartic, Monge–Ampère fit, exact curvature |
| `special.py`, `analyse.py`, `hessian.py` | Symmetric points, curvature extrema, Morse indices |
| `k3psi.py`, `crit.py`, `scan.py` | Quartic family and critical-point tracking |
| `periods.py`, `closed_form.py`, `vanishing_period.py` | Period integrals and the prediction |
| `local_models.py` | Curvature of Eguchi–Hanson and Candelas–de la Ossa metrics |
| `cy.py`, `quintic_scan.py` | Dimension-generic fits, quintic peak search |
| `enrich.py`, `enrich_run.py` | Conifold-enriched basis for ψ close to 1 |

## Running

Requires Python 3.10+ (`pip install -r requirements.txt`). Everything runs on a CPU; a 2-core machine
was used throughout.

```
cd src
python3 test_geometry.py               # finite-difference checks
python3 run_fits.py 1 2 4 6 8          # Fermat quartic fits
python3 analyse.py                     # curvature extrema (writes sample_rho_k12.pkl, ~3 min)
python3 hessian.py                     # Morse indices and Euler check
python3 scan.py 10 0.0 0.3 0.6 0.8     # quartic family scan
python3 closed_form.py                 # periods and the K3 prediction
python3 enrich_run.py 0.9 8,10 3       # quintic, conifold-enriched fit (degree 12 needs ~3 GB RAM)
```

## Status

This is numerical evidence, not a proof. The physics behind the local models is classical
(Gibbons–Pope, Page, Kobayashi, Hein–Sun and others); the explicit formula along these families and its
quantitative test appear to be new, but have not been reviewed by specialists. Corrections and pointers to
prior work are welcome via issues.

The code, derivations and literature search were done with Claude (Anthropic).

## License

MIT
