# Short-time local rewards for learned initial states

Completed 13 November 2026. Twelve predeclared rewards were compared on 96 four-qubit instances, including 48 untouched audit cases. Observable reuse reduces repeated evaluation cost, and progressive screening preserved the near-best candidates in this sample. Late local errors are promising, especially at beta=0.75, but the selected reward has substantial errors at beta=1.5 and is not a reliable standalone replacement for actual convergence-time evaluation across the full box. No NN was trained.

## Question and physical task

Can a score computed from a few local measurements at prescribed times select useful product-state preparations, while avoiding a full convergence-time calculation for every proposed control?

The reference problem is the four-qubit open Ising chain with J=1, global transverse field hx, four independently varied longitudinal fields hz_i, the existing normalized Gaussian KMS sampler, and trace-distance threshold epsilon=0.01. The controls are four independent Ry angles. The exact dense reference is used to validate proposed rewards; it is not a scalable implementation for large n.

The study keeps three questions separate:

- Does a local reward select preparations with short actual convergence times?
- Does the reward remain useful when an optimizer deliberately improves it?
- Does reusing evolved observables reduce repeated evaluation cost, including its precomputation cost?

## Frozen comparison design

The configuration and experiment implementation are in `configs/reward_study_v1.json` and `warmstart/reward_study/benchmark.py`. There are 32 fresh Hamiltonians, split into 16 development and 16 audit groups. Each group contains beta=0.75, 1.125 and 1.5; all temperatures remain in the same split. The field ranges are hx in [0.2,1] and each hz_i in [0.1,0.3].

Each instance has a fixed pool of 128 product-state candidates combining physical preparations, shared rotations and space-filling independent angles. Candidate generation does not consult actual convergence times. The best time within this pool is an achieved comparison reference, not a global optimum or teacher certificate.

Observations occur at fixed times 0,2,4,8,16 in the existing generator normalization. Times are not chosen from an instance's gap or its true convergence time. Development data select one primary reward by the mean logarithm of its selected-time ratio to the best pool time. The selection is frozen before audit instances are evaluated. Other predeclared rewards are reported as comparisons, not used for post-audit retuning.

The measured features are all three single-site Pauli expectations and all nine adjacent-pair Pauli products: 39 observables. They determine each neighboring two-qubit reduced state. Thermal reference features come from the exact small-system Gibbs state and are therefore not free in a larger-system application.

## Exact observable reuse

The backend in `warmstart/reward_study/observables.py` uses

\[
B_j(t)=e^{t\mathcal L^\dagger}(O_j),\qquad
\langle O_j\rangle_{t,\theta}=\operatorname{Tr}[B_j(t)\rho_\theta].
\]

The evolved observables are cached once per complete generator and reused across proposed angles. The identity is exact; the present cache is computed using the dense reference spectrum. Complex-state and Y-observable checks against direct matrix-exponential evolution test the adjoint/vectorization convention independently. Neighboring reduced states are also compared with direct partial traces.

This tests the usefulness of observable reuse. A future large-n implementation would need compact operator representations or controlled spatial truncations instead of dense spectral construction. [Heisenberg-picture DMRG](https://arxiv.org/abs/0808.0666) and [local-observable approximation for short-range Markovian dynamics](https://arxiv.org/abs/1111.4210) provide relevant methods, subject to their representation and locality conditions. Our filtered sampler also requires accounting for its quasi-local tails.

## Evaluation and interpretation

Selection regret is `t_selected / min_pool(t) - 1`. Report its typical value, upper tail and worst observed value, together with the fraction of selections within 5% of the pool best. Statistical resampling keeps the three temperatures of each Hamiltonian together.

Progressive screening follows 128 candidates at time 4, 64 survivors at time 8 and 32 survivors at time 16. Counts of feature evaluations and ideal continued evolution time are budget models; they are not measured wall-time savings. In particular, this schedule uses more single-time contractions than evaluating all 128 candidates only at time 16. Report retention of near-best candidates and inspect a fixed random subset of rejected candidates.

An exploitation test on eight predeclared audit instances optimizes the frozen primary reward from four prescribed starts, with 200 objective calls per start. True convergence times are evaluated after the proxy outputs are fixed. An actual-time optimizer receives the same per-start call budget as an offline comparator. Retaining the starting preparations prevents a failed optimizer from discarding an already achieved result. Solver termination and achieved objective values remain explicit.

Local agreement does not generally certify global convergence. The maximal neighboring-block trace distance is a lower bound on the global distance, so it can witness failure but cannot certify success by itself. If all short-time proxies fail the physical tests, the correct outcome is to revise reward design before training an NN.

## Results

The complete frozen run took 19.49 seconds, excluding implementation and separate verification. Its configuration, source fingerprints, design and frozen development selection are stored in [results/reward_study_v1](../../results/reward_study_v1). The study evaluated 12,288 fixed candidate preparations. Its primary reward was selected on the 48 development cases before evaluating the 48 audit cases.

### Primary reward and candidate selection

The development-selected reward is the negative mean squared error of all 39 local Pauli expectations at time 16:

\[
r(\theta)=-\frac1{39}\sum_{j=1}^{39}
\left(\operatorname{Tr}[B_j(16)\rho_\theta]-\operatorname{Tr}[O_j\sigma_\beta]\right)^2.
\]

The implementation minimizes its negative. The single-site and adjacent-pair observables, times, target and sampler are the ones fixed above. The word "local" describes the measured O_j, not strict spatial support of its evolved B_j(16).

All table entries below use the **audit** cases. Excess time means `100*(t_selected/min_pool(t)-1)`. The denominator is the best of 128 candidates, not a numerical global optimum. The primary reward remains the development choice even though two other predeclared comparisons happen to have slightly lower audit means.

| Reward used to select a preparation | Mean excess | Median excess | 90th percentile | Worst excess | Within5% of pool best |
|---|---:|---:|---:|---:|---:|
| Single-site moment MSE, t8 | 39.17% | 7.88% | 111.80% | 222.48% | 21/48 |
| Single-site moment MSE, t16 | 19.52% | 4.48% | 60.82% | 128.11% | 25/48 |
| All 39 local moments MSE, t8 | 21.93% | 0.00% | 73.31% | 147.95% | 26/48 |
| **All 39 local moments MSE, t16: frozen primary** | **13.29%** | **0.00%** | **50.02%** | **121.92%** | **31/48** |
| Maximum adjacent-pair distance, t8 | 21.30% | 2.91% | 70.80% | 147.95% | 25/48 |
| Maximum adjacent-pair distance, t16 | 11.66% | 0.00% | 41.16% | 121.92% | 31/48 |
| Mean maximum pair error, t4/8/16 | 24.83% | 2.35% | 73.31% | 171.07% | 25/48 |
| Peak maximum pair error, t4/8/16 | 128.75% | 95.34% | 302.95% | 458.12% | 9/48 |
| Initial local stationarity residual | 295.74% | 281.42% | 464.47% | 534.59% | 0/48 |
| Largest initial local-error drop, t0 to2 | 312.48% | 314.84% | 550.18% | 884.62% | 0/48 |
| Extrapolated local crossing time, t4 to8 | 17.93% | 1.87% | 70.80% | 128.53% | 28/48 |
| Extrapolated local crossing time, t8 to16 | 12.28% | 0.00% | 47.89% | 121.92% | 32/48 |

The primary finds the exact pool winner on 25/48 cases and a state within 5% on 31/48. Its geometric-mean time ratio is 1.10975, with exploratory95% Hamiltonian-group bootstrap interval[1.07015,1.15431]. It beats field alignment on 47/48 cases, with geometric-mean speedup2.555. The comparison interval is conditional on the development-selected reward and these candidate pools.

### Temperature dependence

This is an exploratory breakdown of the same48 audit cases, not a new reward selection or a new independent test.

| beta J | Cases | Primary mean excess | Primary worst excess | Within5% of pool best |
|---|---:|---:|---:|---:|
| 0.75 | 16 | 0.56% | 5.43% | 15/16 |
| 1.125 | 16 | 4.14% | 17.17% | 11/16 |
| 1.50 | 16 | 35.17% | 121.92% | 5/16 |

This supports investigating the warmer regime first, but choosing a future training domain using this breakdown requires fresh final-test data. It does not establish any theorem-level high-temperature condition for beta=0.75.

The latest observation time 16 is not uniformly "short": its ratio to the pool-best convergence time has median 0.702, minimum 0.252 and maximum 1.194. In12/48 audit cases, time 16 is at or after the best candidate's actual convergence. More time points did not automatically improve ranking: equally weighting early errors degraded the score in this experiment.

### Progressive screening

The fixed128->64->32 screening stages retain **every candidate within 5% of the pool best in all 48 audit cases**. The final time 16 maximum-pair-distance ranking chooses exactly the same state as evaluating that endpoint for all 128 candidates. Its mean excess is 11.66%, with worst 121.92%; thus the observed weakness is the final local ranking, not loss of near-best states during these screening stages.

The schedule uses 224 candidate-timepoint contractions versus 384 for measuring all candidates at all three windows. Eight additional endpoint contractions audit rejected candidates. Under an ideal continued-trajectory model, the schedule costs 1024 evolution-time units versus 2048 for all 128 candidates to time 16, plus rejected-candidate audit effort. These are cost models, not measured wall-time savings. An endpoint-only cached-observable calculation needs just128 contractions, so it can be cheaper than the progressive schedule. Full offline features were collected in this experiment to audit both approaches.

### Deliberate optimization of the primary reward

On eight predeclared audit instances, four starts receive at most200 calls each. The proxy-selected winner is chosen by the frozen reward before its actual time is revealed. The comparator optimizes actual convergence time under the same per-start cap. Both are budgeted numerical searches, not certified optima.

- The selected proxy solution is on average9.95% slower than the direct optimizer's selected solution; median 9.39%, worst 21.83%.
- One of 32 starts improves its reward while worsening true convergence by 24.76%: audit_h005_b02, zero-state start, time 30.1583->37.6257. This particular run is not the final proxy-selected winner. It still demonstrates that optimizing the reward can move in the wrong physical direction.
- The final proxy-selected winner improves on its own initial seed in all eight cases.
- Proxy optimization uses 6400 requested calls and 0.340 seconds total; direct optimization uses 6378 calls and 3.553 seconds. These loop times exclude common generator construction, operator precomputation and subsequent validation. The query caps are matched; exact consumed counts and solver termination are retained.

### Computational saving and validation

Across all 96 cases, the median ratio of direct-state feature-query time to cached-observable feature-query time is 3.12. Both single-query benchmarks use the same eight states and all five observation times, including density validation. Median per-candidate times obtained from the respective batch totals are approximately0.088 ms cached and 0.275 ms direct. Observable precomputation costs a median 3.85 ms per generator, in addition to the common dense generator construction of about 22.95 ms. The audit-case median break-even point is approximately21 repeated preparations per generator under this implementation.

Batching is a separate optimization: all 128 candidates' cached features take a median 1.40 ms, plus1.77 ms for the pair-distance reconstructions. Their actual hitting times take a median 71.96 ms. These are local implementation timings, not scaling laws or quantum gate-cost estimates.

All112 recorded direct-generator checks pass, including the optimized selections. The maximum threshold residual is 1.283e-12 and maximum direct/spectral state discrepancy1.213e-14. Pool checks share a computed result when primary and pool-best indices coincide; the count is labelled checks, not distinct state evolutions. The focused numerical and protocol suites contain13 passing tests, including complex-state/Y-observable checks, partial traces, grouped splitting, no truth-based candidate selection, objective budgets and selection-before-audit ordering. A separate [independent audit](../../results/reward_study_v1/independent_audit.json) passed: it checked 204 artifact hashes and five source hashes, recomputed all 147,456 reward values and grouped statistics, and independently replayed the 112 checked states at 336 time points.

### Interpretation and next step

The computational shortcut is useful in this small-system implementation. Late local errors are substantially better rewards than initial velocity or small stationarity residuals in the tested family. The warmer subset is promising, and progressive screening successfully preserves good candidates here. The coldest subset and the optimizer counterexample prevent treating the current primary reward as a reliable global-convergence objective over the full parameter box.

The next reward-development step should compare temperature-aware longer checks or more informative observables on development data, or define a deliberately narrower fixed-beta study. Any new choice informed by this audit needs a fresh held-out assessment. A subsequent NN should be judged using actual physical performance wherever that remains accessible, rather than its training reward alone.

Larger-n feasibility remains conditional: this implementation still builds a dense spectrum and exact Gibbs targets. Extending it requires compact Heisenberg operators or controlled buffered patches, affordable local thermal references, a consistent clock across sizes, and evidence that the local reward remains informative about the chosen global goal. A four-qubit success does not establish those conditions.

## Files and reproducibility

- [Frozen configuration](../../configs/reward_study_v1.json): domain, split, pool, twelve rewards, selection, budgets and tolerances.
- [Observable backend](../../warmstart/reward_study/observables.py): Heisenberg reuse, thermal features and pair-state reconstruction.
- [Experiment runner](../../warmstart/reward_study/benchmark.py): frozen development/audit comparison, optimization stress test and numerical checks.
- [Plot helper](../../warmstart/reward_study/plot_results.py): renders saved results without reselection or simulation.
- [Independent audit helper](../../warmstart/reward_study/audit_results.py): reconstructs scores, selections, grouped statistics and original-generator checks from saved artifacts.
- [Observable tests](../../tests/test_reward_observables.py) and [protocol tests](../../tests/test_reward_protocol.py): independent numerical and selection safeguards.
- [Complete summary](../../results/reward_study_v1/summary.json): full tables; per-case JSON and feature NPZ files remain alongside it.
- [PNG figure](../../results/reward_study_v1/figures/reward_comparison.png) and [PDF figure](../../results/reward_study_v1/figures/reward_comparison.pdf).

The run command is `python3 -m warmstart.reward_study.benchmark --config configs/reward_study_v1.json` from the project directory. The completed output is intentionally protected against overwrite; reproduction requires a copied configuration with a new output directory. Use one BLAS thread as recorded in the manifest. No original training datasets or model weights were changed.
