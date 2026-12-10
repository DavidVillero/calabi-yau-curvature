# Quintic curvature fits on Apple M1

**All 11 fits completed. The default gap shrank at each degree for all three ψ values. At ψ = 0.9 the degree-16 setup spread was about six times the remaining default gap.** Every projected run was below six hours. The longest measured run took 7 min 4 s, and the largest peak RSS was 6.67 GiB.

[Results CSV](results.csv) · [Run logs](logs/) · [Fitted coefficients](pickles/) · [Validation checks](checks/)

## Degree dependence and fitting setup

- At ψ = 0.8, the absolute gap shrank. Signed gaps were +0.8977% (k=12, repository) → +0.7694% (k=14) → +0.6106% (k=16).
- At ψ = 0.9, the absolute gap shrank. Signed gaps were +1.0661% (k=12) → +0.7569% (k=14) → +0.3419% (k=16).
- At ψ = 0.95, the absolute gap shrank. Signed gaps were +0.7581% (k=12, repository) → +0.5344% (k=14) → +0.4171% (k=16).

**At ψ = 0.9, k = 16, the absolute default gap (0.3419%) is smaller than the observed setup range (2.0733%).** The default and all four variants span ρ = 92.07690 (eps0.7) to 93.99815 (eps1.4). The observed interval contains the exact-period prediction (92.66758). Relative to the default, the signed gap shifts down by up to 0.9793 and up by up to 1.0940 percentage points. All percentages use the period prediction as denominator.

- Varying only the enrichment width (`eps_factor`) gave ρ = 92.07690 to 93.99815, including the default.
- Varying only the near-node training weight (`WNEAR`) gave ρ = 92.91544 to 93.08515, including the default.

The ψ = 0.9 runs share seed 5 and the same training and validation points. Each variant changes one parameter. The setup spread at ψ = 0.8 and 0.95 remains unmeasured.

The optimizer reached its 120-iteration limit for 2 of 3 fits at degree 14 (default at ψ = 0.8, 0.9) and all 7 completed fits at degree 16. These peaks may still depend on the iteration budget. [Optimizer logs](logs/)

Finite-degree fits and the tested setup variations cannot establish the infinite-degree peak, a physical correction to the period prediction, or a statistical error bar.

## Completed runs

| ψ | Degree | Setup | Fitted peak ρ | Predicted ρ | Gap | Fit residual σ | Wall time (s) | Peak RSS (GiB) |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|
| 0.9 | 12 | [default](logs/psi0.9_k12_default.log) | 93.655523 | 92.667584 | +1.06611% | 0.000433107 | 240.26 | 2.242 |
| 0.8 | 14 | [default](logs/psi0.8_k14_default.log) | 35.317865 | 35.048190 | +0.76944% | 0.000162254 | 423.59 | 3.148 |
| 0.9 | 14 | [default](logs/psi0.9_k14_default.log) | 93.368953 | 92.667584 | +0.75687% | 0.000285005 | 145.06 | 3.428 |
| 0.95 | 14 | [default](logs/psi0.95_k14_default.log) | 240.192303 | 238.915479 | +0.53443% | 0.000346334 | 135.99 | 3.266 |
| 0.8 | 16 | [default](logs/psi0.8_k16_default.log) | 35.262199 | 35.048190 | +0.61062% | 9.24333e-05 | 268.36 | 6.455 |
| 0.9 | 16 | [default](logs/psi0.9_k16_default.log) | 92.984379 | 92.667584 | +0.34186% | 0.000178519 | 264.07 | 6.438 |
| 0.95 | 16 | [default](logs/psi0.95_k16_default.log) | 239.912052 | 238.915479 | +0.41712% | 0.000249803 | 267.86 | 6.334 |
| 0.9 | 16 | [eps0.7](logs/psi0.9_k16_eps0.7.log) | 92.076903 | 92.667584 | -0.63742% | 0.000157988 | 274.05 | 6.522 |
| 0.9 | 16 | [eps1.4](logs/psi0.9_k16_eps1.4.log) | 93.998145 | 92.667584 | +1.43584% | 0.000316941 | 274.86 | 6.673 |
| 0.9 | 16 | [wnear0.15](logs/psi0.9_k16_wnear0.15.log) | 93.085154 | 92.667584 | +0.45061% | 0.00014955 | 272.06 | 6.457 |
| 0.9 | 16 | [wnear0.6](logs/psi0.9_k16_wnear0.6.log) | 92.915436 | 92.667584 | +0.26746% | 0.0002277 | 267.91 | 6.515 |

The signed gap is 100 × (fitted peak − predicted peak) / predicted peak. The prediction uses the exact-period calculation in `verify_periods.py`. The fitter normalizes ρ by dividing |Rm|² by 120/k². The peak search starts from the two highest sampled points on the vanishing S³ and refines each locally on the quintic with Nelder–Mead. A peak elsewhere could be higher. The fit residual σ is the weighted mean absolute deviation of the normalized volume ratio from one on the global validation sample. A small σ gives no bound on the error in peak curvature. The CSV records elapsed seconds and peak resident memory in bytes.

The degree-12 comparisons at ψ = 0.8 and 0.95 use the full-precision peaks in the repository’s archived coefficients (35.362813 and 240.726589). The degree-12 comparison at ψ = 0.9 uses the Mac reproduction. The table and CSV contain only completed Mac fits. [ψ = 0.8 archive](../src/enr_0.8_10_12_3_1.0_m1.pkl) · [ψ = 0.95 archive](../src/enr_0.95_12_3_1.0_m1.pkl)

## Machine and environment

Mac mini (Macmini9,1), Apple M1, eight CPU cores (four performance and four efficiency), 16 GiB unified memory. macOS 27.2.1, native arm64 Python 3.13.18.

## Validation

- Both test_geometry.py and test_enrich.py exited successfully and printed “all checks passed.” The logs are in checks/.
- The independent 40-digit period calculation gives 35.048189625719, 92.667583626574 and 238.91547902903 at ψ = 0.8, 0.9 and 0.95.
- NumPy 2.5.5 reports Accelerate for BLAS and LAPACK. JAX 0.12.1 evaluated 1 + 2⁻⁴⁰ in float64 on CpuDevice(0) and retained the increment. SciPy is 1.18.1.
- The reproduction passes if the refined peak lies within 0.10 of 93.65. This tolerance is about one tenth of the archived gap to the period prediction.
- Degree 12 at ψ = 0.9 gave 93.655523 against 93.65 (difference +0.005523). The reproduction passed.
- The final audit matched every CSV peak, prediction, gap, residual, wall time and peak RSS to its source. All 11 pickles contain finite coefficients. The tracked repository files and clone revision passed the final integrity check. [Output audit](checks/output_audit.log)

## Runtime projections and skips

- ψ = 0.8, k = 14, default — 0.28 h, from the measured 240.3 s at ψ = 0.9, k = 12 multiplied by 4.25.
- ψ = 0.9, k = 14, default — 0.08 h, from the measured 423.6 s at ψ = 0.8, k = 14 multiplied by 0.65.
- ψ = 0.95, k = 14, default — 0.04 h, from the measured 145.1 s at ψ = 0.9, k = 14 multiplied by 1.05.
- ψ = 0.8, k = 16, default — 0.29 h, from the measured 423.6 s at ψ = 0.8, k = 14 multiplied by 2.49.
- ψ = 0.9, k = 16, default — 0.05 h, from the measured 268.4 s at ψ = 0.8, k = 16 multiplied by 0.65.
- ψ = 0.95, k = 16, default — 0.08 h, from the measured 264.1 s at ψ = 0.9, k = 16 multiplied by 1.05.
- ψ = 0.9, k = 16, eps0.7 — 0.07 h, from the measured 264.1 s at ψ = 0.9, k = 16 multiplied by 1.00.
- ψ = 0.9, k = 16, eps1.4 — 0.07 h, from the measured 264.1 s at ψ = 0.9, k = 16 multiplied by 1.00.
- ψ = 0.9, k = 16, wnear0.15 — 0.07 h, from the measured 264.1 s at ψ = 0.9, k = 16 multiplied by 1.00.
- ψ = 0.9, k = 16, wnear0.6 — 0.07 h, from the measured 264.1 s at ψ = 0.9, k = 16 multiplied by 1.00.

## Implementation notes

- Fresh checkout at cebd02b1102318c483598f8e3965e8fbafb2ae38. The dependency manifest is requirements.txt at the repository root. It was installed into code/.venv for arm64.
- The reproduction uses the original src/enrich_run.py with its working directory in results-mac/pickles/ because relative output from src/ would overwrite the archived coefficients. Logs and fitted pickles share a filename stem.
- One fit runs at a time with access to all eight cores and system-managed memory. VECLIB_MAXIMUM_THREADS=8, OMP_NUM_THREADS=8, JAX_PLATFORMS=cpu and JAX_ENABLE_X64=1. Peak memory is the Mac time utility’s maximum resident set size.
- Default settings are three enrichment terms, seed 5, MORSE=1, PDEC=8, WNEAR=0.3, A0=1 and eps_factor=1. Table predictions come from checks/verify_periods.log. The native driver and its raw pickles also report a Monte Carlo prediction.
- The degree-14 and degree-16 training feature matrices alone occupy 2.21 and 4.77 GiB. The higher-degree runner in bounded_fit.py constructs training derivatives in 256-point blocks, evaluates the Jacobian in 512-point blocks, releases unused SVD arrays and caches the sparse polynomial coefficient matrix for the peak search. These changes reduce temporary memory on the 16 GiB Mac. Sampling, weights, SVD cutoff, optimizer stopping rules and search starts follow the repository code.
- native_features.c builds each point’s orbit sums independently using Apple’s multicore Dispatch library. On this arm64 NumPy build, the feature check found identical values at degrees 5, 10, 12, 14 and 16. A separate held-out check of sparse evaluation with archived degree-12 coefficients found a maximum relative curvature difference of 1.02 × 10⁻¹³. See checks/native_features.log and checks/bounded_fit_validation.log.
- Runtime estimates scale measured time by the number of monomial pairs (27,590, 76,680 and 190,605 at degrees 12, 14 and 16). When ψ differs, estimates also apply the relative degree-12 times in the repository logs. Each new default measurement recalibrates subsequent estimates. A variant at the same ψ and degree uses the measured default time.
- The polynomial solve retains directions above the repository’s relative singular-value threshold of 10⁻⁹. At ψ = 0.9 the default fits retained 339 of 660 directions at degree 14 and 588 of 1,424 at degree 16. The degree comparison includes this regularization and the iteration budget.
- The original NumPy fitter ran [ψ = 0.9, k = 12, default](logs/psi0.9_k12_default.log).
- The row-blocked NumPy Jacobian served as the higher-degree reference for [ψ = 0.8, k = 14, default](logs/psi0.8_k14_default.log).
- The corrected native Jacobian ran every other completed higher-degree fit in the table. It evaluates independent points across CPU cores and reproduces this Mac’s NumPy complex multiplication order. The tested Jacobian entries agreed bit-for-bit. On 645 points at degree 6 the fitted coefficients and training loss also agreed exactly. [Jacobian check](checks/native_jacobian.log) · [Whole-fit check](checks/native_bounded_fit_candidate.log)
