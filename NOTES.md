# Errata (10 Dec 2026, after independent review)

The working log below is kept as written. These corrections take precedence over it:

1. **"Upper bounds" is wrong.** Fitted peaks are not upper bounds on the exact peak. The enriched ψ = 0.7
   peak rose with degree, and a rational-profile fit at ψ = 0.95 gave 238.10, below the prediction.
   Fit-to-fit variation is comparable to the reported gaps.
2. **Predictions now use exact periods.** m_Ω from the analytic Hodge pairing (Monte Carlo was ~0.2% high).
   Quintic gaps become +0.90%, +1.06%, +0.76% at ψ = 0.8, 0.9, 0.95 (predictions 35.048, 92.668, 238.915).
3. **Morse count.** Σ(−1)^index·size = 24 held for ψ ≤ 0.7 only; at ψ = 0.8 it was −360, 24, −480 at
   degrees 8, 10, 12, and −1,632 at ψ = 0.9 (degree 12, incomplete search).
4. **Symmetric points.** Only points whose stabiliser fixes no tangent direction are forced to be critical.
   Points on curves such as Z₃ = 0 have symmetry but need not be critical.
5. **"15 times"** refers to |Rm|², not |Rm| (about 3.9).
6. **test_enrich.py** used a reference potential without the (1−s)⁸ cutoff and had no assertions; fixed.
7. **Novelty.** Headrick–Wiseman's comparison was quantitative (Fig. 5), and Cui–Gray measured curvature
   maxima on both Dwork families. See README, Status.

# Curvature extrema of the Ricci-flat metric on the Fermat quartic K3

X = {Z0⁴ + Z1⁴ + Z2⁴ + Z3⁴ = 0} ⊂ CP³, Kähler class 2π·H.

## Method
- Kähler potential K = log P, where P is a real bidegree-(k,k) polynomial invariant under
  G = (Z4³ ⋊ S4) × complex conjugation. Fitted by Levenberg–Marquardt to the Monge–Ampère
  equation det g = const·|Ω|². This is the "optimal metrics" approach of Headrick and Nassar.
- Points are sampled by intersecting random lines with X, giving restricted Fubini–Study
  measure, then reweighted to the Calabi–Yau measure.
- Curvature comes exactly from the fitted potential, using analytic derivatives up to order
  (2,2) and the moment–cumulant formula for derivatives of log P.
- ρ = |Rm|² / ⟨|Rm|²⟩ is the curvature density normalised to mean 1. ∫|Rm|² gives χ = 24.

## Accuracy
| k  | params | σ (MA residual, validation) | Euler number | ‖Ric‖/‖Rm‖ |
|----|--------|-----------------------------|--------------|------------|
| 4  | 6      | 1.7e-3                      | 24.03        | 2.6e-2     |
| 8  | 32     | 1.6e-5                      | 24.02        | 8.0e-4     |
| 12 | 137    | 2.2e-7                      | 24.02        | 2.3e-5     |
| 14 | 259    | 5.9e-8                      | 23.83        | 6.8e-6     |

The Euler numbers are Monte Carlo estimates from 8k points, with an error of about ±0.2.
With 80k points at k=12 the estimate is 23.92 ± 0.07.

## Result: critical orbits of ρ (k=12; agrees with k=14 to ≤2.4e-4)
| orbit | size | representative                  | \|Stab\| | ρ      | Morse index |
|-------|------|---------------------------------|----------|--------|-------------|
| A     | 24   | [1:ζ:0:0], ζ⁴=−1                | 128      | 0.1947 | 0 (global min) |
| B     | 128  | [1:ω:ω²:0], ω³=1                | 24       | 0.2801 | 2 |
| C     | 192  | [1:1:ζ:ζ'], ζ⁴=ζ'⁴=−1           | 16       | 2.8958 | 4 (global max) |
| D     | 192  | [1:c:c:0], c⁴=−1/2              | 16       | 0.2722 | 1 |
| E     | 256  | [1:c:c:c], c⁴=−1/3              | 12       | 1.7542 | 2 |
| F     | 384  | [1:u:v:w], (u⁴,v⁴,w⁴)=(i,−1,−i) | 8        | 2.8219 | 3 |

Morse check: Σ(−1)^index·size = 24 + 128 + 192 − 192 + 256 − 384 = 24 = χ(K3).

## Run
    python3 test_geometry.py       # finite-difference checks of g and Ricci
    python3 run_fits.py 1 2 4 6 8  # fits; writes coeffs_*.pkl
    python3 run_fits.py 10 12
    python3 find_special.py        # points with non-trivial stabilisers; special_points.pkl
    python3 analyse.py             # ρ at special orbits and global search (~3 min)
    python3 hessian.py             # Morse indices, Euler check, FS comparison
    python3 verify_k14.py          # independent k=14 fit (~2 min)

Requires only numpy and scipy.

## Part 2: the family ΣZᵢ⁴ − 4ψ∏Zᵢ = 0 (0 ≤ ψ < 1)
Files: k3psi.py (family geometry, reduced symmetry group of order 768), crit.py (vectorised
Newton search for critical points of ρ, orbit classification), scan.py (driver).

    python3 scan.py 8 0.0 0.1 0.2 ...     # degree 8 scan, ~80 s per ψ
    python3 scan.py 10 0.0 0.3 0.6 0.8    # degree 10 check, ~160 s per ψ

Logs: scan8.log, scan10.log. Peak curvature ρ_max (k=8 unless noted):

| ψ     | 0    | 0.1  | 0.2  | 0.3  | 0.4  | 0.5  | 0.6  | 0.7   | 0.8 (k=10) |
|-------|------|------|------|------|------|------|------|-------|-----|
| ρ_max | 2.90 | 2.99 | 3.29 | 3.83 | 4.69 | 5.98 | 7.98 (7.96 at k=10) | 11.48 | 18.33 |

- Morse sum is 24 at every ψ ≤ 0.7 (k=8) and at ψ = 0.8 (k=10).
- From ψ ≈ 0.4 the four highest critical orbits lie on 16 small spheres around the future nodes,
  with 12 maxima, 24 saddles and 6 + 8 minima per sphere (12 − 24 + 14 = 2 = χ(S²)).
- Degree 8 is unreliable for ψ ≥ 0.8 (spurious critical points in the flat region, Morse sum off).

## Part 3: finishing the scan, and the period formula
Extra runs: scan8b.log (fine ψ steps), scan10b.log (degree 10), scan12.log (degree 12 at ψ = 0.8, 0.9;
only 100 random starts, so its critical-point list is incomplete and its Morse sum is not meaningful).

Rearrangements of critical points (degree 8): one between ψ = 0.025 and 0.030, one between 0.32 and 0.34.
Morse sum is 24 at every ψ ≤ 0.7 at degree 10.

### Prediction (periods.py, closed_form.py)
Near a node the metric is Eguchi-Hanson: |Rm|²_max = 384/a⁴, bolt area A = πa², and ∫_K3 |Rm|² = 768π². So

    ρ_max ≈ Vol/(2A²) = ∫_X Ω∧Ω̄ / (8 |∫_S Ω|²),   S = vanishing sphere.

With w = ψ⁴, F0 = ₂F₁(1/8,1/8;1/2;1−w), F1 = ₂F₁(5/8,5/8;3/2;1−w):

    |∫_S Ω| = π/(4√2) · √(1−w) · F0 · F1                    (matches numerical integration to 8 digits)
    ∫_X Ω∧Ω̄ = (α F0² − π²/(8α) · (1−w) F1²)²,  α = (1+√2)π/(4√2) · Γ(3/8)²/Γ(7/8)²
                                                           (matches Monte Carlo within its 0.03% error; guessed, not derived)
    ρ_pred = ( (2α/π) R − π/(4αR) )²,  R = F0 / (√(1−w) F1)

| ψ      | 0    | 0.1  | 0.2  | 0.3  | 0.4  | 0.5  | 0.6  | 0.7   | 0.8   |
|--------|------|------|------|------|------|------|------|-------|-------|
| ρ_max measured | 2.896 | 2.992 | 3.290 | 3.828 | 4.688 | 5.971 | 7.959 | 11.346 | 18.148 |
| ρ_pred         | 2.000 | 2.412 | 2.940 | 3.632 | 4.571 | 5.902 | 7.915 | 11.291 | 18.069 |
| difference     | 45%   | 24%   | 12%   | 5.4%  | 2.6%  | 1.2%  | 0.55% | 0.48%  | 0.44%  |

Measured values are degree 10, except ψ = 0.8 (degree 12; degrees 8 and 10 give 18.96 and 18.33).
At ψ = 0.85 and 0.9 the fits are not converged (25.7 and 39.8 measured against 24.86 and 38.45 predicted).

## Part 4: the quintic threefold (Dwork family ΣZᵢ⁵ − 5ψ∏Zᵢ = 0)
Files: local_models.py (curvature of Eguchi-Hanson and Candelas-de la Ossa/Stenzel metrics, via jax),
cy.py (dimension-generic symmetric metric fitting), vanishing_period.py (S² / S³ periods, prediction),
quintic_scan.py (fits + peak search on the vanishing S³). Logs: qA.log, qC.log, qD.log, qE.log.

### Prediction
Local model near each of the 125 nodes: deformed conifold with the Candelas-de la Ossa metric. With
κ = det g/|Ω|², Π = ∫_{S³} Ω, the invariant C_n = |Rm|²_max (κ|Π|²)^{2/n} is universal:

    C_2 = 24π²  (Eguchi-Hanson; reproduces the K3 formula exactly)
    C_3 = (24/5)(2π²)^{4/3} ≈ 256.06   (max on the zero-section S³, |Rm|² = 24/5 at κ = 4, Π = π²)

    ρ_max ≈ C_3 (m_Ω / |Π|²)^{2/3} / 120,   m_Ω = E_FS[|Ω|²/det g_FS],  ρ = |Rm|² / mean

The 120 is fixed by c₂·H = 50 (checked numerically: 49.7 at ψ = 0).

### Measured peak ρ (on the vanishing S³, refined by local maximisation)
| ψ   | k=8   | k=10  | k=12  | k=14  | extrapolated | predicted | gap |
|-----|-------|-------|-------|-------|--------------|-----------|-----|
| 0   | 4.087 | 4.083 |       |       | 4.08         | 2.604     | 57% (peak not on S³) |
| 0.2 | 4.702 | 4.697 |       |       | 4.70         | 3.958     | 19% |
| 0.4 | 7.044 | 6.988 | 6.971 |       | 6.96         | 6.534     | 6.6% |
| 0.5 | 9.349 | 9.208 |       |       | ~9.14        | 8.819     | ~3.6% |
| 0.6 | 13.381| 12.995| 12.866|       | ~12.80       | 12.548    | ~2% |
| 0.7 | 21.494| 20.344| 19.886|       | ~19.6        | 19.420    | ~1% |
| 0.8 | 43.767| 39.209| 37.070| 36.193| ~35.6 ± 0.5  | 35.091    | ~1.4% ± 1.5% |
| 0.9 | 156.97| 130.41|       |       | not converged| 92.81     | — |

Extrapolation assumes geometric convergence in k; at ψ = 0.8 the k=14 value came out 0.1 above what
the k ≤ 12 extrapolation predicted, so the extrapolated values carry roughly 1% uncertainty.
The sampled c₂·H estimate becomes noisy for ψ ≥ 0.7 (curvature concentrated in a small region).

## Part 5: conifold-enriched basis, pushing the quintic test to ψ = 0.95
Files: enrich.py (enrichment functions, jets, fit), enrich_run.py (driver), test_enrich.py, test_morse*.py,
test_local.py, test_aniso.py, diag.py. Logs: e3.log – e7.log.

    python3 enrich_run.py <psi> <k1,k2,...> <n_w>      # e.g. enrich_run.py 0.9 8,10,12 3

Ansatz: K = log P + Σ_m a_m Σ_{125 nodes j} φ_m(s̃_j), with φ_m'(s) = s^m (1−s)^8 Kp(s/ε_s).
- Kp is dK/dτ of the Candelas–de la Ossa potential (series near τ = 1, closed form beyond).
- s̃_j = sin² of the Fubini–Study distance to node j, corrected to cubic order by the holomorphic Morse
  coordinates of ψ(Z) = ΣZ⁵/(5∏Z) at the node. This cuts the angular mismatch of the local model about 5×.
- ε_s = mean of s̃ on the vanishing S³ (equals (1−ψ)/12.5 to within 4%).
- (1−s)^8 localises each term. Without it the 125 far fields swamp the polynomial part and the fit fails.
- Training set: Fubini–Study samples plus extra points near one node at five distance scales (30% of the weight).

Peak ρ on the vanishing S³ (refined), enriched fits with n_w = 3:

| ψ    | k=8    | k=10   | k=12   | predicted | gap at k=12 | plain polynomial fit, k=12 |
|------|--------|--------|--------|-----------|-------------|----------------------------|
| 0.8  | 35.81  | 35.43  | 35.36  | 35.09     | 0.8%        | 37.07                      |
| 0.9  | 95.74  | 94.60  | 93.65  | 92.81     | 0.9%        | 115.3                      |
| 0.95 | 246.3  | 241.9  | 240.7  | 239.3     | 0.6%        | not attempted              |

Fit quality at k=12: σ = 3–6e-4, core |Δ log η| rms about 1e-3, |Ric|/|Rm| on the S³ 0.5–1.2%.
So the curvature itself is only good to roughly 1%, and the remaining gap is within that.
At ψ = 0.7 the enriched fits give 19.71 (k=8) and 19.83 (k=10) against 19.42 predicted (about 2%);
the earlier "~1%" at ψ = 0.7 came from extrapolating plain fits and was probably optimistic.
