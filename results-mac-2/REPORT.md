# Quintic peak curvature after extended fitting

Finished all 26 fits in the requested priority order, including degree 18 and all six K3 scans. Every single-run projection was below six hours.

[Results CSV](results.csv) · [Per-run logs](logs/) · [Fitted coefficients](pickles/) · [Validation checks](checks/)

## Does the width spread shrink at ψ = 0.9?

**Across the matched converged widths 0.5, 0.7, 1, 1.2, 1.4, the degree-16 spread is 45.01% smaller.** Degree 14 gives Δρ = 3.431853 (3.7034% of prediction) and degree 16 gives Δρ = 1.887227 (2.0366%). The full six-width convergence comparison is unresolved (6/6 at degree 14, 5/6 at degree 16 met the loss criterion).

| Degree | Completed widths | Widths meeting the criterion | Observed range, all completed fits | Observed Δρ |
|---:|:---|:---|:---|---:|
| 14 | 0.5, 0.7, 0.85, 1, 1.2, 1.4 | 0.5, 0.7, 0.85, 1, 1.2, 1.4 | 91.446728 to 94.878582 | 3.431853 |
| 16 | 0.5, 0.7, 0.85, 1, 1.2, 1.4 | 0.5, 0.7, 1, 1.2, 1.4 | 92.113862 to 94.001090 | 1.887227 |

The observed range across all six returned fits is smaller at degree 16. That comparison includes fits that stopped before satisfying the loss criterion.

![Signed peak gap against enrichment width at degrees 14 and 16](width-sweep.png)

The spread is the maximum minus the minimum fitted peak over the indicated widths. The fits at a given ψ reuse seed 5 and the same training and validation samples. These ranges measure sensitivity to the chosen widths on those samples. A statistical error bar and evidence of convergence to the exact peak would require additional information.

## Degree 16 against the earlier iteration cap

For 4 matched fits meeting the new criterion, the signed changes in ρ range from +0.000006 to +0.358815. The first-run fits below stopped at 120 iterations. Peak changes use the same ψ, degree and width on both sides.

| ψ | Width | First-run peak | New peak | Change in ρ | Change in gap (percentage points) | New fit converged |
|---:|---:|---:|---:|---:|---:|:---:|
| 0.9 | 0.7 | 92.076903 | 92.435719 | +0.358815 | +0.3872 | yes |
| 0.9 | 1 | 92.984379 | 93.060116 | +0.075737 | +0.0817 | yes |
| 0.9 | 1.4 | 93.998145 | 94.001090 | +0.002944 | +0.0032 | yes |
| 0.8 | 1 | 35.262199 | 35.279769 | +0.017569 | +0.0501 | no |
| 0.95 | 1 | 239.912052 | 239.912058 | +0.000006 | +0.0000 | yes |

## Default gap by degree

- At ψ = 0.8, k=12 +0.8977% (archive) → k=14 +0.7694% (first run) → k=16 +0.6607% (iteration cap). A degree trend among fits meeting this run’s criterion is unresolved.
- At ψ = 0.9, k=12 +1.0661% (damping limit) → k=14 +0.6741% (loss criterion met) → k=16 +0.4236% (loss criterion met) → k=18 +0.1817% (loss criterion met). Across criterion-meeting degrees 14, 16, 18, the absolute gap shrank.
- At ψ = 0.95, k=12 +0.7581% (archive) → k=14 +0.5344% (first run) → k=16 +0.4171% (loss criterion met). A degree trend among fits meeting this run’s criterion is unresolved.

Earlier comparison points use the archived degree-12 coefficients or the first Mac run’s stopping rule. The signed gap is 100 × (fitted peak − prediction) / prediction. [First Mac report](../results-mac/REPORT.md)

## Does the converged degree-16 range contain the prediction?

- At ψ = 0.8, the prediction is 35.048190. All 3 returned fits span 35.233024 to 35.379873, excluding the prediction. None met the loss criterion, so a converged bracket remains unresolved.
- At ψ = 0.9, the prediction is 92.667584. All 6 returned fits span 92.113862 to 94.001090, including the prediction. The 5 criterion-meeting peaks span 92.113862 to 94.001090, including the prediction.
- At ψ = 0.95, the prediction is 238.915479. All 3 returned fits span 236.269573 to 247.833716, including the prediction. Only width 1 met the loss criterion (ρ = 239.912058), leaving a converged bracket unresolved.

Finite-degree fits, a fixed enrichment family and a local peak search leave the exact infinite-degree peak unknown. Meeting the relative training-loss threshold gives no bound on curvature error.

## Quintic runs

| ψ | Degree | Setup | Iterations | Converged | Stop reason | Peak ρ | Prediction | Gap | Fit residual σ | Wall (s) | Peak RSS (GiB) |
|---:|---:|:---|---:|:---:|:---|---:|---:|---:|---:|---:|---:|
| 0.9 | 12 | [default](logs/psi0.9_k12_default.log) | 43 | no | damping limit | 93.655523 | 92.667584 | +1.0661% | 0.000433107 | 79.18 | 2.218 |
| 0.9 | 16 | [eps0.7](logs/psi0.9_k16_eps0.7.log) | 379 | yes | 20-accepted-step relative loss threshold | 92.435719 | 92.667584 | -0.2502% | 0.000122746 | 640.59 | 6.405 |
| 0.9 | 16 | [default](logs/psi0.9_k16_default.log) | 529 | yes | 20-accepted-step relative loss threshold | 93.060116 | 92.667584 | +0.4236% | 0.000174109 | 843.32 | 6.121 |
| 0.9 | 16 | [eps1.4](logs/psi0.9_k16_eps1.4.log) | 174 | yes | 20-accepted-step relative loss threshold | 94.001090 | 92.667584 | +1.4390% | 0.00031578 | 338.88 | 6.506 |
| 0.8 | 16 | [default](logs/psi0.8_k16_default.log) | 600 | no | iteration cap | 35.279769 | 35.048190 | +0.6607% | 7.05601e-05 | 977.09 | 6.316 |
| 0.95 | 16 | [default](logs/psi0.95_k16_default.log) | 132 | yes | 20-accepted-step relative loss threshold | 239.912058 | 238.915479 | +0.4171% | 0.000249799 | 277.80 | 6.045 |
| 0.9 | 14 | [eps0.5](logs/psi0.9_k14_eps0.5.log) | 102 | yes | 20-accepted-step relative loss threshold | 91.446728 | 92.667584 | -1.3175% | 0.000260531 | 127.53 | 3.856 |
| 0.9 | 14 | [eps0.7](logs/psi0.9_k14_eps0.7.log) | 140 | yes | 20-accepted-step relative loss threshold | 92.071422 | 92.667584 | -0.6433% | 0.000227392 | 152.47 | 4.195 |
| 0.9 | 14 | [eps0.85](logs/psi0.9_k14_eps0.85.log) | 241 | yes | 20-accepted-step relative loss threshold | 92.655644 | 92.667584 | -0.0129% | 0.000242218 | 210.80 | 3.932 |
| 0.9 | 14 | [default](logs/psi0.9_k14_default.log) | 267 | yes | 20-accepted-step relative loss threshold | 93.292282 | 92.667584 | +0.6741% | 0.000288735 | 224.60 | 3.886 |
| 0.9 | 14 | [eps1.2](logs/psi0.9_k14_eps1.2.log) | 184 | yes | 20-accepted-step relative loss threshold | 94.143655 | 92.667584 | +1.5929% | 0.000443505 | 182.91 | 3.872 |
| 0.9 | 14 | [eps1.4](logs/psi0.9_k14_eps1.4.log) | 132 | yes | 20-accepted-step relative loss threshold | 94.878582 | 92.667584 | +2.3859% | 0.00058652 | 146.68 | 3.912 |
| 0.9 | 16 | [eps0.5](logs/psi0.9_k16_eps0.5.log) | 358 | yes | 20-accepted-step relative loss threshold | 92.113862 | 92.667584 | -0.5975% | 0.000124997 | 642.64 | 6.442 |
| 0.9 | 16 | [eps0.85](logs/psi0.9_k16_eps0.85.log) | 481 | no | damping limit | 92.743523 | 92.667584 | +0.0819% | 0.000141152 | 776.87 | 6.353 |
| 0.9 | 16 | [eps1.2](logs/psi0.9_k16_eps1.2.log) | 226 | yes | 20-accepted-step relative loss threshold | 93.490995 | 92.667584 | +0.8886% | 0.000237636 | 413.25 | 6.512 |
| 0.8 | 16 | [eps0.7](logs/psi0.8_k16_eps0.7.log) | 600 | no | iteration cap | 35.233024 | 35.048190 | +0.5274% | 4.43006e-05 | 965.04 | 6.129 |
| 0.8 | 16 | [eps1.4](logs/psi0.8_k16_eps1.4.log) | 600 | no | iteration cap | 35.379873 | 35.048190 | +0.9464% | 0.00010226 | 953.23 | 6.239 |
| 0.95 | 16 | [eps0.7](logs/psi0.95_k16_eps0.7.log) | 239 | no | damping limit | 236.269573 | 238.915479 | -1.1075% | 0.000229022 | 447.55 | 6.640 |
| 0.95 | 16 | [eps1.4](logs/psi0.95_k16_eps1.4.log) | 131 | no | damping limit | 247.833716 | 238.915479 | +3.7328% | 0.000850762 | 290.43 | 6.443 |
| 0.9 | 18 | [default](logs/psi0.9_k18_default.log) | 184 | yes | 20-accepted-step relative loss threshold | 92.835993 | 92.667584 | +0.1817% | 0.000116309 | 2102.67 | 8.005 |

Iterations count accepted optimizer steps. Convergence requires a relative training-loss change below 10⁻⁴ over 20 accepted steps. A cap or stalled optimizer without that threshold is recorded as unconverged. The cap is 600. The reported σ is the global validation residual. Quintic predictions use the exact periods. The CSV stores wall time in seconds and maximum resident set size in bytes.

The degree-12 reproduction at ψ = 0.9 yielded ρ = 93.655523, a difference of +0.005523 from the 93.65 benchmark.

## K3 degree check

- At ψ = 0.6, the closed-form prediction is 7.914981. The signed peak gaps were k=10 +0.5580% → k=12 +0.4894% → k=14 +0.4770%. None of the returned fits met the loss criterion.
- At ψ = 0.8, the closed-form prediction is 18.069236. The signed peak gaps were k=10 +1.5265% → k=12 +0.4614% → k=14 +0.1722%. None of the returned fits met the loss criterion.

The scan reports the larger of the highest refined critical-orbit value and the validation-sample maximum. Other starting points might find a higher peak.

| ψ | Degree | Setup | Iterations | Converged | Stop reason | Peak ρ | Prediction | Gap | Fit residual σ | Wall (s) | Peak RSS (GiB) |
|---:|---:|:---|---:|:---:|:---|---:|---:|---:|---:|---:|---:|
| 0.6 | 10 | [k3](logs/psi0.6_k10_k3.log) | 7 | no | LM damping limit | 7.959144 | 7.914981 | +0.5580% | 1.07601e-05 | 41.52 | 0.653 |
| 0.8 | 10 | [k3](logs/psi0.8_k10_k3.log) | 7 | no | LM damping limit | 18.345065 | 18.069236 | +1.5265% | 0.000200337 | 42.30 | 0.653 |
| 0.6 | 12 | [k3](logs/psi0.6_k12_k3.log) | 8 | no | LM damping limit | 7.953715 | 7.914981 | +0.4894% | 1.44393e-06 | 69.69 | 1.286 |
| 0.8 | 12 | [k3](logs/psi0.8_k12_k3.log) | 11 | no | LM damping limit | 18.152614 | 18.069236 | +0.4614% | 3.89656e-05 | 71.98 | 1.281 |
| 0.6 | 14 | [k3](logs/psi0.6_k14_k3.log) | 10 | no | LM damping limit | 7.952738 | 7.914981 | +0.4770% | 2.36029e-07 | 114.25 | 2.288 |
| 0.8 | 14 | [k3](logs/psi0.8_k14_k3.log) | 10 | no | LM damping limit | 18.100347 | 18.069236 | +0.1722% | 7.5489e-06 | 118.44 | 2.266 |

## Machine and environment

Mac mini (Macmini9,1), Apple M1 with 8 CPU cores (4 performance and 4 efficiency), 16 GiB unified memory, macOS 27.2.1. Native arm64 Python 3.13.18 in the first run’s virtual environment, NumPy 2.5.5 with Apple Accelerate, SciPy 1.18.1 and JAX 0.12.1 with float64 on CPU.

## Validation

- Fast-forwarded to ffcd2e6be2482457d5e1c7cdac4b137bb49f1aa8. Eleven incoming logs differed from the local originals. The pull preserved the working copies, and SHA-256 verification passed for all 53 files in results-mac/.
- Reused the eight-core Apple M1 Mac mini with 16 GiB unified memory, macOS 27.2.1, arm64 Python 3.13.18. NumPy 2.5.5 reports Apple Accelerate BLAS and LAPACK, SciPy is 1.18.1, and JAX 0.12.1 passed a compiled CPU float64 precision check.
- Verified exact-period predictions of 35.048189625719, 92.667583626574 and 238.91547902903 at ψ = 0.8, 0.9 and 0.95.
- A deterministic 225-point regression matched the original bounded fitter’s coefficients and training objective bit for bit through four accepted iterations. Window boundary checks also passed. [Stopping-rule check](checks/stopping_rule.log)
- New-rule degree-12 ψ = 0.9 reproduction: 93.655523, difference +0.005523 from 93.65. It used 43 accepted steps (damping limit).
- The final audit verified all 26 table rows against their logs and coefficient pickles, checked the accepted-loss histories, predictions, timing and memory, and found all 53 original results-mac/ files byte-identical to the pre-pull copies. Archived step-120 objectives matched at their published precision wherever the comparison was available. [Final audit](checks/final_audit.log)

## Implementation and sampling

- The fits use the first run’s arm64 Python environment, bounded fitter, sparse curvature evaluation and native feature and Jacobian kernels. New runner and reporting code live in results-mac-2/.
- The new quintic test compares accepted losses twenty steps apart, including the initial loss as step zero. It stops at a relative change below 0.0001 or at 600 accepted iterations. Damping-limit stalls are recorded separately. The seed, point counts, enrichment terms, weights, initialization, SVD cutoff, trial-step acceptance and peak search follow the original protocol.
- Quintic defaults are seed 5, n_w=3, MORSE=1, PDEC=8, WNEAR=0.3 and A0=1. Each run starts from the Fubini–Study coefficients. Matched runs are reused across priorities. Enrichment width is varied one factor at a time.
- Reported quintic predictions come from verify_periods.py. The upstream fit record also contains a Monte Carlo prediction under the key pred. The CSV uses the independently verified exact-period value. The quintic residual is the validation-sample volume-ratio error σ. The fitted peak is the larger of two local searches initialized on the vanishing sphere.
- Wall time includes the full fit process. Peak memory is the maximum resident set size in bytes measured with macOS /usr/bin/time -lp. Each run has all eight CPU cores available.
- The original LM damping ceiling is 10⁸. When the solver exhausted its decreasing-step search, the run received a damping-limit stop and a convergence flag of no. Rejected steps never count toward the 20 accepted iterations. At degree 16 and ψ = 0.9, width 0.85 ended with a relative change of 0.000120407, just above the 0.0001 threshold. Its observed peak lies inside the range established by the five widths that passed.
- Degree 18 finished in 2,102.67 s (35 min 3 s). Its measured maximum resident set was 8.595 GB and macOS reported a peak memory footprint of 13.291 GB. The memory eligibility test used projected peak RSS on a decimal GB scale. The process retained 814 of 2,904 polynomial directions.
- The K3 runner calls the repository scan with seed 5, 3,000 training lines, 3,000 validation lines, and 300 initial search points. At each degree, the ψ = 0.8 search adds the ψ = 0.6 critical orbits as starts. The K3 wrapper batches training and validation, reuses the native kernels, records every accepted loss, and tests the same 20-step rule. The reported peak is the highest sampled or orbit-refined curvature. Its predictions evaluate the hypergeometric functions in closed_form.py using the normalization in NOTES.md. The small K3 fixtures reproduced the reference coefficient updates and loss history. [K3 validation](checks/k3_validation.log) · [Loss-history check](checks/k3_loss_history.log)

## Projections and run decisions

- Degree-12 reproduction — 20.0 min from 5 × 240.26 s in the first run.
- psi0.9_k16_eps0.7 — 22.8 min (5 × 274.05 s for the first-run eps0.7 at this ψ and degree).
- psi0.9_k16_default — 22.0 min (5 × 264.07 s for the first-run default at this ψ and degree).
- psi0.9_k16_eps1.4 — 22.9 min (5 × 274.86 s for the first-run eps1.4 at this ψ and degree).
- psi0.8_k16_default — 22.4 min (5 × 268.36 s for the first-run default at this ψ and degree).
- psi0.95_k16_default — 22.3 min (5 × 267.86 s for the first-run default at this ψ and degree).
- psi0.9_k14_eps0.5 — 12.1 min (5 × 145.06 s for the first-run default at this ψ and degree).
- psi0.9_k14_eps0.7 — 12.1 min (5 × 145.06 s for the first-run default at this ψ and degree).
- psi0.9_k14_eps0.85 — 12.1 min (5 × 145.06 s for the first-run default at this ψ and degree).
- psi0.9_k14_default — 12.1 min (5 × 145.06 s for the first-run default at this ψ and degree).
- psi0.9_k14_eps1.2 — 12.1 min (5 × 145.06 s for the first-run default at this ψ and degree).
- psi0.9_k14_eps1.4 — 12.1 min (5 × 145.06 s for the first-run default at this ψ and degree).
- psi0.9_k16_eps0.5 — 22.0 min (5 × 264.07 s for the first-run default at this ψ and degree).
- psi0.9_k16_eps0.85 — 22.0 min (5 × 264.07 s for the first-run default at this ψ and degree).
- psi0.9_k16_eps1.2 — 22.0 min (5 × 264.07 s for the first-run default at this ψ and degree).
- psi0.8_k16_eps0.7 — 22.4 min (5 × 268.36 s for the first-run default at this ψ and degree).
- psi0.8_k16_eps1.4 — 22.4 min (5 × 268.36 s for the first-run default at this ψ and degree).
- psi0.95_k16_eps0.7 — 22.3 min (5 × 267.86 s for the first-run default at this ψ and degree).
- psi0.95_k16_eps1.4 — 22.3 min (5 × 267.86 s for the first-run default at this ψ and degree).
- Degree-18 memory gate — peak RSS of 4.1721 GB and 6.5720 GB in matched ψ = 0.9 default runs at degrees 14 and 16. Linear extrapolation in symmetry-reduced coefficient count (660, 1,424, 2,904) gives 11.2210 GB (decimal). The threshold is strictly below 14 GB. Eligible.
- psi0.9_k18_default — 66.3 min (degree-16 default wall × (2904/1424)² × 600/529 steps).
- psi0.6_k10_k3 — 15.2 min (six times the archived 152 s degree-10 scan at ψ = 0.6).
- psi0.8_k10_k3 — 0.7 min (41.5 s measured at ψ = 0.6, degree 10 × 1.00).
- psi0.6_k12_k3 — 3.5 min (41.5 s measured at ψ = 0.6, degree 10 × 5.01).
- psi0.8_k12_k3 — 1.2 min (69.7 s measured at ψ = 0.6, degree 12 × 1.00).
- psi0.6_k14_k3 — 4.8 min (69.7 s measured at ψ = 0.6, degree 12 × 4.16).
- psi0.8_k14_k3 — 1.9 min (114.2 s measured at ψ = 0.6, degree 14 × 1.00).
