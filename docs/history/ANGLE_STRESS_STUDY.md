# Continuous-angle stress test of the 3/4 observable reward

Completed 13 November 2026. The continuous search improves actual convergence on all ten fresh Hamiltonians. It also exposes small late-stage disagreements between patch and full-system losses. No NN was constructed or trained; the next planned milestone is an NN prototype trained with this evaluator and checked against full-system convergence on held-out manageable systems.

## Question

The preceding Krylov/thermal study compared a fixed set of 128 product states. An optimizer can search between those samples and may discover preparations with an attractive approximate reward but poor full-system behavior. This study continuously optimizes every Ry angle and measures whether the resulting choices exploit patch errors.

The task remains the open Ising chain with J=1, global hx in [0.2,1], local hz_i in [0.1,0.3], beta=0.75 and the same Gaussian KMS sampler. Proposals are P/sqrt(3); the reward endpoint is tau=4 in per-site time units. Actual success remains the global trace-distance crossing at epsilon=0.01. The patch uses three neighbors on each side for dynamics and four for its independently computed thermal references.

## Continuous objective and exact gradient

For initial state psi_theta=⊗_i Ry(theta_i)|0>, the loss is the mean squared thermal expectation error of all single-site Pauli observables and adjacent-pair Pauli products. Cached evolved operators permit exact differentiation of this finite-patch objective without a new dynamics simulation for every angle.

For a local product ket psi and its site derivative d_k psi,

\[
f_j(\theta)=\operatorname{Re}\langle\psi|B_j|\psi\rangle,
\qquad
\partial_k f_j=2\operatorname{Re}\langle\partial_k\psi|B_j|\psi\rangle,
\]

\[
\partial_k Q=\frac2M\sum_j(f_j-g_j)\partial_k f_j.
\]

The local factors are (cos(theta/2),sin(theta/2)) and derivatives (-sin(theta/2),cos(theta/2))/2. For this real Ry family, replacing a Hermitian B_j by its real part is exact: the imaginary part is antisymmetric and contributes zero to the quadratic form. This simplification is restricted to the stated real-product ansatz; it is not a general approximation for complex states.

Gradient tests compare against independent parameter shifts of each observable expectation and finite differences of the final MSE. The scalar squared loss does not itself obey the same elementary two-point parameter-shift rule.

## Frozen search protocol

The frozen design has six fresh six-spin and four fresh eight-spin Hamiltonians. Each objective receives the same eight starts: field alignment, interacting mean-field preparation, zero, plus, and four seeded full-torus Sobol states. Angles are optimized over the whole periodic domain, not restricted to the positive quadrant.

Two searches are run independently: one minimizes the deployable 3/4 patch loss; the other minimizes the full-system observable loss computed with matrix-free Krylov evolution. Both use analytic gradients and the same hard cap of 250 joint value/gradient requests per start, including the initial state. The best visited state is retained even if the solver stops without convergence. Multiplying cost and gradient by 1e6 only conditions the optimizer; stored losses remain unscaled physical values.

The optimizer is L-BFGS-B with no angle bounds. A wrapper enforces the request cap independently of library stopping behavior. See the [SciPy L-BFGS-B documentation](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html) for the library's objective and gradient stopping criteria. Equal evaluation caps provide matched search opportunities, not equal wall time or a proof of global optimality.

Each objective selects its own winner by its own loss. Both winners and all per-start endpoints are frozen before any actual convergence time is computed. The searches do not exchange candidate states. Full-system and patch losses are subsequently evaluated on the saved paths and endpoints for diagnosis, without changing the selections.

Direct GKLS trajectories measure actual convergence times for all eight patch endpoints, all eight starts, and the full-system objective's selected winner, deduplicating exactly equivalent canonical controls. Thus per-start operational statistics are available for patch optimization, while the full-objective operational check covers its selected winner only. The best measured initial seed is a diagnostic baseline, not an oracle used for selection.

The full-system optimizer is a finite-budget comparator for the observable loss. It is neither a direct convergence-time optimizer nor a certified optimal state-preparation teacher.

## Distinct failure modes

1. Spatial reward reversal: patch loss decreases while full-system loss increases. This directly exposes the finite-patch approximation.
2. Operational reversal: patch loss decreases while actual convergence time worsens relative to the same start.
3. Full-surrogate failure: the full-system endpoint loss decreases while actual convergence time worsens. This can occur even without spatial approximation.

The study reports per-start and selected-winner behavior separately, numerical margins, worst cases, baseline comparisons and setup/search/validation costs. An unsuccessful individual start is not automatically a failure of the deployed multistart winner; an attractive mean does not eliminate harmful tails.

## Actual convergence results

All times below are direct full-system GKLS trajectory crossings of D(rho(t),sigma)=0.01, in the fixed per-site sampler time units. Lower is better. The full-reward column is the time of the state selected by the independent full-system observable-loss optimizer; it is not a minimum-time oracle.

| Case | hx | Patch-selected time | Full-reward-selected time | Field-aligned time | Mean-field time | Patch time excess over full-reward choice |
|---|---:|---:|---:|---:|---:|---:|
| n06_h000 | 0.58867 | 5.32962 | 5.24250 | 12.91565 | 19.56026 | +1.66% |
| n06_h001 | 0.25635 | 7.70967 | 7.57917 | 7.74195 | 25.48825 | +1.72% |
| n06_h002 | 0.74443 | 4.54830 | 4.54439 | 10.97147 | 16.79168 | +0.09% |
| n06_h003 | 0.45855 | 6.27651 | 6.15414 | 10.91993 | 21.37664 | +1.99% |
| n06_h004 | 0.72699 | 4.72208 | 4.72567 | 11.24708 | 17.37253 | -0.08% |
| n06_h005 | 0.93691 | 3.90306 | 3.84414 | 9.32539 | 14.03390 | +1.53% |
| n08_h000 | 0.41828 | 9.01803 | 8.36063 | 16.86484 | 27.33412 | +7.86% |
| n08_h001 | 0.89538 | 4.65563 | 4.57930 | 12.66058 | 16.97456 | +1.67% |
| n08_h002 | 0.64914 | 6.10963 | 5.76088 | 16.52821 | 21.28313 | +6.05% |
| n08_h003 | 0.35020 | 9.49385 | 8.98672 | 12.98106 | 28.24269 | +5.64% |

Full site-dependent fields, initial angles, selected angles and every optimizer query are in `results/angle_study_v1/records/`. The small negative excess on n06_h004 is allowed: minimizing an endpoint observable loss need not minimize the trace-distance hitting time.

| Summary | Six spins, 6 Hamiltonians | Eight spins, 4 Hamiltonians |
|---|---:|---:|
| Mean time excess versus full-reward choice | 1.152% | 5.307% |
| Worst time excess versus full-reward choice | 1.988% | 7.863% |
| Mean time reduction versus field alignment | 46.06% | 49.91% |
| Mean time reduction versus mean field | 71.84% | 69.31% |
| Selected states faster than both physical baselines | 6/6 | 4/4 |
| Patch endpoints faster than their own initial states | 48/48 | 32/32 |

These are means of per-Hamiltonian ratios, not ratios of mean times. Field alignment was the fastest of all eight measured initial seeds on every case; this is a retrospective diagnostic, not a truth-based selection rule. The weakest selected improvement over field alignment is only 0.417%, on n06_h001. There is useful average performance, with a case where the simple preparation was already good.

## Does optimization exploit patch error?

Yes, in a limited but measurable sense. Comparing only the initial and final states would miss it: all 80 runs finish with lower patch loss, lower full-system loss and shorter actual convergence time than their respective starting states. No seed-to-endpoint reward/time failure occurs at the declared 5% time-worsening threshold, and in fact every endpoint is faster without needing that tolerance.

The saved paths reveal late disagreements. We reconstruct the sequence of best-so-far patch-loss states, including line-search queries that improve that loss; they need not be accepted optimizer iterations. A meaningful reversal requires both a patch-loss decrease and a full-loss increase larger than 1e-12 + 1e-4 times the respective previous loss. Comparisons use the last margin-exceeding patch incumbent so that small cumulative changes are not discarded. All 80 paths contain such transitions: 464 among the 48 six-spin paths and 502 among the 32 eight-spin paths. These are diagnostic counts within correlated optimization paths, not independent statistical trials; the margin defines numerical resolution, not statistical significance.

| Spatial-bias diagnostic | Six spins | Eight spins |
|---|---:|---:|
| Paths with a meaningful late reversal | 48/48 | 32/32 |
| Selected final full-loss excess over best earlier patch-incumbent full loss: median | 0.451% | 0.459% |
| Same selected-path excess: worst | 4.562% | 1.598% |
| Full loss of patch winner / full loss of full-reward winner: median | 1.03080 | 1.10856 |
| Same ratio: worst | 1.12566 | 1.15880 |

For all paths, including those not selected, the largest final loss excess over the best patch incumbent is 9.789% at n=6 and 5.325% at n=8. Thus the outcome is mild observed exploitation, with useful final operational behavior on this sample. The full-loss difference between independently optimized winners includes different finite-budget basins as well as approximation error; it is not a certified global suboptimality gap.

The earlier intermediate states were not subjected to extra hitting-time searches. Therefore these late loss reversals are evidence of spatial reward disagreement, not proof that each corresponding step worsens actual convergence time. All full-system information in this analysis was evaluated after the selections were frozen and never fed back into optimization. The supplementary analysis and its provenance are in `results/angle_study_analysis_v1/`.

## Computational cost

The completed production run took 390.90 seconds (6.52 minutes), including both optimizers, all offline cross-evaluations and 170 direct trajectories. All 160 optimizer runs reported convergence; none reached its 250-call cap. There were 12,505 joint value/gradient evaluations in total, with at most 189 in one run. Solver convergence is local numerical convergence and does not establish a global minimum.

Median seconds per Hamiltonian on this machine, with numerical-library threads fixed to one:

| Work | Six spins | Eight spins |
|---|---:|---:|
| Patch dynamics + thermal setup | 0.296 | 3.373 |
| Patch search, all eight starts | 0.107 | 0.306 |
| Full-system observable setup | 0.437 | 19.158 |
| Full-system reward search, all eight starts | 0.053 | 0.396 |
| Direct trajectory validation, 17 states | 2.050 | 71.273 |

Setup estimates include standalone problem construction rather than benefitting from the shared cache used during this comparison. Copying the cached real operators into the differentiable objective adds median 0.001/0.010 seconds for the patch method and 0.002/0.063 seconds for the full method at n=6/8. Offline cross-reward analysis adds 0.027/0.369 seconds. Tiny full-system cases can be faster per search than patch evaluation because a single operator group has less Python overhead; the setup and large-system memory distinction remains central.

The real-Ry gradient reuses cached local operators and simulates no new trajectory per query. This is the reusable ingredient for NN training. Full-system trajectories here are a validation cost, not a requirement for evaluating every training loss.

## Scope and next NN milestone

This test supports proceeding to a small network that predicts one real Ry angle per site and is trained through the differentiable patch loss. A shared local architecture is a reasonable next candidate for variable chain lengths. The validation target should remain actual convergence time on independent full-system cases; reducing the training loss alone is not sufficient evidence of progress.

The present data do not establish large-n accuracy. At n=6, 52.38% of the dynamic observables and 90.48% of the thermal references already use the entire chain; at n=8 these fractions fall to 10.34% and 37.93%. This makes the eight-spin check more informative, while it remains a small-system experiment. Fixed buffers bound dynamic patch sizes by eight spins and thermal patch sizes by ten spins. Earlier n=20 cost measurements demonstrate feasibility of local evaluation, but neither those costs nor the current test certify global trace-distance convergence at n=20 or higher. The numerical Krylov error estimate does not bound spatial truncation error. No novelty or NN advantage is claimed before training and held-out testing.

No NN or training dataset was created in this turn. All previous studies, datasets and checkpoints remain unchanged.

## Verification and files

Eleven focused tests pass: six for analytic gradients/feature consistency and five for search budgets, scaling, reward-only selection and validation scope. Every production trajectory passed trace, Hermiticity, positivity and crossing checks at the unchanged 1e-7 threshold. The largest direct-ODE versus full-Krylov endpoint discrepancy is 8.512e-11. Maximum trace error is 6.440e-14; maximum Hermiticity residual is 2.250e-8. Independent provenance and representative complex-GKLS replay are recorded in `results/angle_study_v1/independent_audit.json`.

The main audit verifies all 43 production artifact hashes, eight source hashes, all 160 optimization histories and the reward-only selections, with new parameters disjoint from 56 prior design cases. Both partially completed pre-revision optimization histories reproduce exactly. An independent complex-GKLS replay of the two selected states in the worst eight-spin case agrees with the cached features within 2.661e-11 and with the saved crossing threshold within 2.974e-14. A second audit independently reconstructs all 80 incumbent paths and their numerical margins directly from the raw arrays; its record is `results/angle_study_analysis_v1/independent_audit.json`. Both audits pass. These numerical checks are not interval-arithmetic certificates.

| File | Role |
|---|---|
| `warmstart/angle_study/objective.py` | Cached product-state observables and analytic angle gradients; the differentiable physics objective for later training. |
| `warmstart/angle_study/benchmark.py` | Fresh design, matched searches, frozen selections and direct convergence-time validation. |
| `configs/angle_study_v1.json` | Fixed physical regime, budgets, tolerances and output location. |
| `warmstart/angle_study/analysis_results.py` | Offline analysis of late path reversals, selected-state performance and cost. |
| `warmstart/angle_study/audit_results.py` | Independent consistency/provenance checks and representative full-system replay. |
| `warmstart/angle_study/audit_analysis.py` | Independent reconstruction of the supplementary late-path diagnostics from raw histories. |
| `warmstart/angle_study/plot_results.py` | Scientific PNG/PDF figure from frozen production and supplemental analysis. |
| `tests/test_angle_objective.py`, `tests/test_angle_protocol.py` | Gradient and protocol verification. |
| `results/angle_study_v1/` | Frozen configuration, design, manifest, ten case records, optimizer histories and trajectory data. |
| `results/angle_study_analysis_v1/` | Separately fingerprinted supplemental diagnostics. |

Run reproduction in the project directory with `python3 -m warmstart.angle_study.benchmark --config configs/angle_study_v1.json`, after choosing a fresh output directory in a copied configuration. The runner intentionally refuses to overwrite the completed results. Analysis and audit use `python3 -m warmstart.angle_study.analysis_results` and `python3 -m warmstart.angle_study.audit_results`; figure generation uses `python3 -m warmstart.angle_study.plot_results`.

![Actual convergence, late reward bias and endpoint checks](../../results/angle_study_v1/figures/angle_stress_test.png)

## Numerical revision before the completed run

The first attempt stopped at the fifth initial state of `n06_h001`: the direct trajectory's Hermiticity residual was 1.241e-7, just above the unchanged 1e-7 acceptance threshold. Trace, positivity and crossing checks passed. Independent replays with ODE tolerances tightened by 10 and 100 agreed on the crossing time within 1.4e-10 and both passed. The production ODE tolerances were therefore tightened globally from rtol=2e-10/atol=2e-12 to rtol=2e-12/atol=2e-14. No acceptance threshold, Hamiltonian, starting state, reward, optimization budget or selection rule changed. The stopped attempt is preserved in `results/angle_study_v1_aborted_validation/`; it is not counted as a completed experiment. This correction addresses numerical integration error, not spatial patch bias.
