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
| 0.5 | 5.971    | 5.902     | +1.18% |
| 0.6 | 7.959    | 7.915     | +0.56% |
| 0.7 | 11.346   | 11.291    | +0.49% |
| 0.8 | 18.148   | 18.069    | +0.44% |

**Quintic family** Σ Zᵢ⁵ − 5ψ ∏ Zᵢ = 0 (125 conifold points at ψ = 1), conifold-enriched fits, default
settings, by degree (degree 14 and 16 run natively on an Apple M1 Mac mini; see `results-mac/`):

| ψ    | predicted | degree 12 | degree 14 | degree 16 | gap at 16 |
|------|-----------|-----------|-----------|-----------|-----------|
| 0.8  | 35.048    | 35.363    | 35.318    | 35.262    | +0.61% |
| 0.9  | 92.668    | 93.654    | 93.369    | 92.984    | +0.34% |
| 0.95 | 238.915   | 240.727   | 240.192   | 239.912   | +0.42% |

With default settings the gap shrinks with degree at every ψ. At ψ = 0.9, degree 16, changing one setting
moves the peak much more than that: the enrichment width (`eps_factor` 0.7 → 1.4) gives 92.08 to 94.00
(−0.64% to +1.44%), which brackets the prediction; the near-node weight (`WNEAR` 0.15 → 0.6) gives 92.92
to 93.09. All degree-16 fits stopped at the optimizer's 120-iteration cap, so those peaks may still move.

![Quintic gap by degree](assets/quintic-gap-by-degree.png)

**Converged fits and width sweep** (`results-mac-2/`, same Mac). Fits were rerun until the training loss changed by
less than 10⁻⁴ (relative) over 20 accepted steps, with a 600-step cap:

- At ψ = 0.9 the default gap keeps shrinking with degree among converged fits: +0.67% (k = 14), +0.42% (k = 16),
  **+0.18% (k = 18)**. Converging the earlier capped degree-16 fits moved their peaks by at most 0.36 (0.39 points).
- At ψ = 0.9 the spread across enrichment widths 0.5–1.4 fell from 3.7% of the prediction at degree 14 to 2.0% at
  degree 16. Both ranges contain the prediction, and the two degree curves cross near it (between widths 0.85 and 1,
  at a gap of roughly +0.1% to +0.2%; the degree-16 fit at width 0.85 narrowly missed the loss criterion).
- ψ = 0.8 is unresolved: all three degree-16 fits hit the 600-step cap and sit +0.53% to +0.95% above the prediction.
  At ψ = 0.95 only the default fit converged (+0.42%); the two width variants stalled.

![Quintic width sweep](assets/quintic-width-sweep.png)

**K3 degree check.** Plain fits at degrees 10, 12 and 14 (each stops at the Levenberg–Marquardt damping limit
after 7–11 steps, with validation residuals 10⁻⁵ to 2×10⁻⁷):

| ψ   | predicted | k = 10   | k = 12   | k = 14   |
|-----|-----------|----------|----------|----------|
| 0.6 | 7.9150    | +0.56%   | +0.49%   | +0.48%   |
| 0.8 | 18.0692   | +1.53%   | +0.46%   | +0.17%   |

At ψ = 0.8, nearer the pinch, the gap keeps falling with degree; at ψ = 0.6 it levels off near +0.5%. That pattern
is what a finite-distance correction that vanishes at the pinch would look like, but two ψ values cannot establish it.


Predictions use exact periods: the vanishing-sphere period from the ₄F₃ fundamental period and
m_Ω from the analytic Hodge pairing (`src/verify_periods.py`). "Measured" is the largest curvature found
on one particular fitted metric (K3: degree 10, degree 12 at ψ = 0.8; quintic: conifold-enriched, degree 16).

These are comparisons with fitted metrics, not error bars on the exact Ricci-flat peak. The fitted values
are **not** upper bounds: at ψ = 0.7 the enriched peak rose with degree (19.71 → 19.83), and a fit at
ψ = 0.95 using a different radial profile in place of the conifold one gave 238.10, *below* the
prediction. At degree 16 the spread between fitting setups (about 2% at ψ = 0.9) is several times the
remaining gap, so neither its size nor its sign should be read as geometry.

Also included: candidate critical points of |Rm|² on the Fermat quartic (largest value found on an orbit
of 192 points with all |Zᵢ| equal, smallest at the 24 most symmetric points, a ratio of about 15 in |Rm|²
or 3.9 in |Rm|), and how they reorganise along the family. The signed Morse count of the orbits found was
24 = χ(K3) at every scan point with ψ ≤ 0.7, but not at ψ ≥ 0.8, where the searches were incomplete. A
symmetric point is forced to be critical only when its stabiliser fixes no tangent direction; that holds
for the six orbits listed in `NOTES.md`, not for every point with symmetry.

## Checks

- Euler number of K3 from ∫|Rm|²: 23.92 ± 0.07 (exact 24)
- c₂·H of the quintic from ∫|Rm|²: 49.7 (exact 50)
- Sphere period: quadrature agrees with the ₄F₃ closed form to 2×10⁻⁹ (quintic) and 8 digits (K3)
- m_Ω: Monte Carlo sits about 0.2% above the analytic Hodge pairing; predictions use the analytic value
- Finite-difference checks of the metric, Ricci and conifold terms, with assertions
  (`test_geometry.py`, `test_enrich.py`)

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

Requires Python 3.10+ (`pip install -r requirements.txt`). Everything runs on a CPU. The original results used a 2-core,
7 GB machine; the degree-14 and 16 quintic fits in `results-mac/` ran natively on an Apple M1 Mac mini
(8 cores, 16 GB), using multicore C kernels for the feature and Jacobian steps (degree 16 needs ~7 GB).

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

This is numerical evidence, not a proof, and the comparison has no error bar on the exact metric.

Prior work is closer than this repository first claimed. Headrick and Wiseman (hep-th/0506129, Fig. 5)
compared the numerical curvature maximum on a Kummer K3 quantitatively with an area-matched Eguchi–Hanson
metric. Cui and Gray (arXiv:1912.11068) measured curvature maxima on both of these Dwork families. Benabida
(2026) proves polyhomogeneous expansions for smoothings of Calabi–Yau conifolds, which makes the leading
ratio ρ_max/ρ_pred → 1 a candidate corollary. What appears to be new here is the explicit period-normalised
benchmark along these two families, not the underlying idea.

Open question: after the period dependence is removed, does a finite-distance correction survive a change of
numerical method (radial profile, width, search start)? On the quintic at ψ = 0.9, not so far: the converged gap
falls to +0.18% at degree 18, and the setup spread shrinks with degree around the prediction. On K3 a gap of about
+0.5% persists at ψ = 0.6, away from the pinch; mapping it across ψ is the next step. Corrections and pointers are welcome via issues.

The code, derivations and literature search were done with Claude (Anthropic). An independent AI-assisted
review (Dec 2026) checked the constants, periods and curvature code, and found the errors listed in
`NOTES.md` under Errata. The same reviewer ran the higher-degree quintic fits in `results-mac/`
(reports in `results-mac/REPORT.md` and `results-mac-2/REPORT.md`).

## License

MIT
