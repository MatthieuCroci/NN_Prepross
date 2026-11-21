# Frozen six-to-eight-qubit transfer test

Completed and independently audited 13 November 2026. The protocol was fixed before evaluating eight-qubit outcomes. All 32 cases, 288 full-system trajectories, six focused transfer tests and the independent provenance/statistics and physical replay audit pass.

The frozen six-qubit model retains useful improvements over simple states, but does not retain its six-qubit accuracy against optimized controls. It is 35.57% faster than field alignment on average across cases and 22.92% faster than the fixed window-RBF transfer heuristic. However, it is 27.88% slower than direct patch optimization and 22.92% slower than even a single optimized shared angle; it loses both comparisons on all 32 cases. This supports learning useful preparations, but does not justify assuming accurate zero-shot transfer to substantially larger chains. No retraining or refinement was performed.

## Completed convergence-time comparison

Times are full-system numerical hitting times to global trace distance 0.01 from Gibbs, in the unchanged per-site sampler units. Ratios are calculated for each Hamiltonian and then averaged; they are not ratios of the displayed means. Lower is better. NN wins use relative tolerance 1e-4.

| Method | Mean actual time | Mean time / patch-reference time | NN wins / losses / ties against method |
|---|---:|---:|---:|
| Frozen NN, direct six-to-eight-site transfer | 8.804740 | 1.278823 | — |
| Frozen RBF, three overlapping six-site windows | 12.059710 | 1.686010 | 29 / 3 / 0 |
| Eight-start patch-reward optimizer | 7.094002 | 1.000000 | 0 / 32 / 0 |
| Eight-start full-system-reward optimizer | 6.723774 | 0.951397 | 0 / 32 / 0 |
| Patch-optimized single shared angle | 7.406650 | 1.041458 | 0 / 32 / 0 |
| Field-aligned product state | 14.036698 | 2.098628 | 30 / 2 / 0 |
| Interacting mean-field state | 22.674197 | 3.251451 | 32 / 0 / 0 |
| All zero | 22.679575 | 3.251962 | 32 / 0 / 0 |
| All plus | 21.207815 | 3.026405 | 32 / 0 / 0 |

| Comparator | Mean NN time / comparator time | Median ratio | 90th percentile | Worst ratio | NN slowdowns greater than 5% |
|---|---:|---:|---:|---:|---:|
| Window RBF | 0.770775 | 0.706446 | 0.947162 | 1.557106 | 2 / 32 |
| Patch optimizer | 1.278823 | 1.233048 | 1.509010 | 1.807617 | 32 / 32 |
| Full-system optimizer | 1.342498 | 1.300712 | 1.557255 | 1.845914 | 32 / 32 |
| Shared angle | 1.229205 | 1.181369 | 1.477822 | 1.679068 | 30 / 32 |
| Field alignment | 0.644339 | 0.580025 | 0.813192 | 1.210363 | 2 / 32 |

The exploratory paired-bootstrap 95% intervals for the geometric NN/comparator time ratios are [1.216510,1.329407] against patch optimization, [1.166566,1.278441] against the shared angle and [0.586573,0.679371] against field alignment. Each uses 5,000 fixed-seed resamples. These are descriptive uncertainty estimates for this sampled design, not guarantees outside it.

## Interpretation and observed failures

The NN beats field alignment on 30/32 cases and mean field, zero and plus on all 32. Useful preprocessing behavior therefore survives this change of length. However, the loss to optimized controls is substantial and systematic. At six sites the NN mean time / patch-reference ratio was 0.995164 on its own held-out sample; here it is 1.278823. These are distinct samples at distinct sizes, not a paired size-scaling curve.

The transferred NN's mean patch-loss ratio to the eight-spin patch optimizer is 3.522906, with a worst ratio of 16.471119. Its mean full-observable-loss ratio to the full-system optimizer is 3.583359. This shows that it fails to reproduce good eight-spin controls even for the declared reward. The degradation cannot be explained solely by the patch reward's mismatch with actual convergence time. Five-round context and boundary effects are plausible contributors, but this experiment does not isolate their causal roles or prove insufficient network capacity.

Patch-optimized states take 5.15% longer than full-reward-optimized states on average across cases, at worst 9.63%. This difference between the two finite-budget optimized references is separate from the larger frozen-NN deficit; it does not isolate spatial truncation from its interaction with numerical optimization. Both references remain best-found observable-loss optimizers, not minimum-time oracles.

The worst relative loss to patch optimization is n08_h004 (hx=0.983170): NN time 7.619745, patch time 4.215355, full-reward time 4.127897 and shared-angle time 4.538081. The NN is 80.76% slower than the patch reference there. Its poor patch loss on this case confirms an actual transfer error under the training objective.

| Case where NN loses to field alignment | hx | NN time | Field time | Patch-reference time | Full-reward-reference time | NN excess over field |
|---|---:|---:|---:|---:|---:|---:|
| n08_h002 | 0.250971 | 10.750426 | 9.222157 | 9.590600 | 9.003545 | 16.57% |
| n08_h021 | 0.280127 | 10.156948 | 8.391655 | 8.907051 | 8.142482 | 21.04% |

The NN has lower patch and full-observable loss than field alignment on all 32 cases, including these two slower cases. Low finite-time local-moment loss remains an imperfect substitute for fast global trace-distance convergence. No failing or unfavorable case was removed.

## Measured cost and recommended next step

| Work | Cost |
|---|---:|
| Single frozen NN prediction, warmed CPU | 0.299 ms |
| Single window-RBF prediction, warmed CPU | 0.218 ms |
| Batch of 32 NN predictions | 0.740 ms |
| Batch of 32 window-RBF predictions | 1.708 ms |
| Patch setup plus eight-start search, median per Hamiltonian | 6.735 s |
| Patch search after operators are prepared, median | 0.479 s |
| Shared-angle search after operators are prepared, median | 0.0178 s |
| Full-state validation of all nine methods, median per Hamiltonian | 71.36 s |
| Reference preparation stage, two workers | 741.23 s |
| Physical validation stage, two workers | 1,161.94 s |
| Complete production run | 1,904.26 s (31.74 min) |

Inference timings exclude physics and were measured before the two-worker simulation. Per-case setup, search and trajectory times were measured during that two-worker workload; hardware contention makes them workload-specific. The reported patch setup includes independently accounted problem-building work when a problem was shared with the full-system reference. CPU seconds are separate from sampler-time units. No new NN training cost was incurred.

The real operator cache needed for differentiable eight-spin patch rewards is 8,859,648 bytes per Hamiltonian (about 8.45 MiB), excluding temporary arrays and original complex caches. Storing 512 such raw caches alone would take about 4.22 GiB. This favors streaming or batching caches as training sizes grow; simply allocating a larger NN does not address that cost.

The next proposed experiment is to keep this shared architecture and train or fine-tune on multiple sizes, initially six and eight, then test on fresh held-out eight-spin instances and a new larger-size transfer set. This would test whether exposure to the changed geometry repairs the substantial reward error without conflating it with a bigger model. Larger-n training remains a reasonable research direction, but the current frozen transfer result is not sufficient evidence to skip that step. No further training was performed as part of this transfer test.

## Verification and saved artifacts

All six focused transfer tests pass. All 288 trajectories meet the physical checks and reach the fixed trace-distance threshold. One all-zero trajectory, n08_h002, failed the initial physical-state check and passed the predeclared tighter tolerance (rtol=2e-13, atol=2e-15); the state and acceptance thresholds were unchanged. The complete retry ledger is preserved.

All 64 selected multistart references report convergence. Among all 256 patch runs, one reaches its evaluation cap; among all 256 full-reward runs, two do. None of those capped runs is selected. No reference is claimed to be globally optimal.

The selected six-spin checkpoint, its choices, prior experiment artifacts and all frozen sources are unchanged. Learned predictions were fixed before eight-spin physics; every baseline's controls were fixed before any hitting-time calculation. The independent audit verifies 200 transfer artifact entries, 16 frozen source entries and 1,251 preserved previous NN artifact entries; it reconstructs the design, predictions, rewards, time statistics, bootstrap results and numerical retry ledger. A separate closing check also verifies 2,030 artifact/source entries across the transfer and earlier project studies.

Across all 288 production trajectories, the largest full-ODE versus Krylov endpoint error is 1.1011e-11, trace error 7.9048e-14, Hermiticity residual 6.7471e-8 and crossing residual 2.2552e-17. The smallest checked density-matrix eigenvalue is positive, 1.9488e-8. The physical acceptance tolerance remains 1e-7.

The independent complex physical-basis audit replays NN, patch-reference and field-aligned states for n08_h004 and n08_h021, selected by the predeclared worst-comparison rule. All six trajectories pass: maximum endpoint discrepancy 6.1908e-12, threshold residual 9.2523e-13, Gibbs-target discrepancy 3.2197e-15, stationarity residual 2.3612e-15, Hermiticity residual 2.7528e-15 and trace error 1.5544e-14. Nearby times bracket each reported crossing, and all inspected density matrices are positive. The audit takes 187.20 seconds beyond the production run. These are numerical validations, not interval-arithmetic certificates. The saved record is `results/transfer_n8_v1/independent_audit.json`.

| File | Role |
|---|---|
| `configs/transfer_n8_v1.json` | Frozen physics, sample size, transfer rules and numerical protocol. |
| `warmstart/transfer_n8/benchmark.py` | Frozen-checkpoint inference, window RBF, reference optimization, two-stage freezing and full-state evaluation. |
| `tests/test_transfer_n8.py` | Transfer symmetry, unchanged weights, window assembly, fresh design, freeze ordering and physical-error rejection. |
| `warmstart/transfer_n8/audit_results.py` | Independent provenance/statistics reconstruction and complex physical-basis replay. |
| `warmstart/transfer_n8/plot_results.py` | Verified scientific comparison figure. |
| `results/transfer_n8_v1/learned_predictions.npz` | The 32 NN and window-RBF predictions frozen before test physics. |
| `results/transfer_n8_v1/predictions.npz` | All nine methods' angles, local/full features, targets and rewards. |
| `results/transfer_n8_v1/times.npz`, `summary.json` | Actual convergence times and aggregate comparisons. |
| `results/transfer_n8_v1/prepared/`, `records/` | Per-case optimizer and trajectory diagnostics with hashes. |

Reproduce from the project directory with `python3 -m warmstart.transfer_n8.benchmark --workers 2`. Existing completed output is protected; `--resume` verifies and returns the completed result. New experiments need distinct configurations and output paths. The original six-spin model remains in `runs/patch_nn_n6_v1/selected.pt`.

![Frozen transfer compared with the optimized shared angle and all baselines](../../results/transfer_n8_v1/figures/transfer_comparison.png)

The [PDF figure](../../results/transfer_n8_v1/figures/transfer_comparison.pdf) is available for export. Both figures were generated from the completed frozen results and visually inspected; their hashes and source provenance are saved in `figures/plot_provenance.json`.

## Question and fixed scope

Does the already-trained six-qubit network predict useful preparations for eight spins without any retraining, fine-tuning, angle refinement or new model selection?

Use the same open Ising family, H = -sum_i Z_i Z_{i+1} - hx sum_i X_i - sum_i hz_i Z_i, with J=1, hx in [0.2,1], site fields in [0.1,0.3] and beta=0.75. The Gaussian KMS sampler, local XYZ/sqrt(3) proposals, coherent correction and per-site time normalization are unchanged. A new, fixed 32-case randomized Latin-hypercube design is checked against prior eight-spin cases and their reflections.

The selected six-spin checkpoint is loaded unchanged. Its existing shared-weight `forward_chain` core receives hx and eight site fields and outputs eight independent real Ry angles. Input normalization, five message-passing rounds and all 10,561 parameters are unchanged. The checkpoint SHA-256 is e0835fda86f9e123cad6b75554d2e668f45bfa38fa13d33cd9e5642a7e38d630.

## Comparators and success measure

The nine methods are the transferred NN, a window-transferred six-spin RBF, eight-start patch-reward optimization, eight-start full-system-reward optimization, a patch-optimized shared angle, field alignment, interacting mean field, all-zero and all-plus states.

The RBF retains the six-spin training labels and previously selected settings. Its input dimension cannot directly change. A predeclared transfer rule applies it to all three overlapping six-site windows and averages the predicted unit phasors for each covered output site. A phasor magnitude at most 1e-12 falls back to field alignment. This is a heuristic transfer baseline, not an interpolator trained or selected on eight-spin data.

The 3/4 patch loss is the mean squared mismatch of all 87 single-site and adjacent-pair Pauli expectations at time four, using dynamics buffer three and thermal-reference buffer four. The corresponding reward is the negative loss. All optimization budgets and numerical settings match the six-spin experiment. Optimized references are finite-budget best-found controls for observable losses, not certified minimum-time preparations.

Actual performance is the full-system hitting time to global trace distance 0.01 from Gibbs. Learned predictions are frozen before any eight-spin test physics is generated. All baseline preparations are frozen before any hitting-time comparisons. Full-system outcomes cannot select or refine any test preparation. Report paired times, means and tails, wins/losses/ties, observable-loss errors, numerical checks and CPU costs separately from physical sampler times.

## Numerical and scaling checks

The experiment uses the existing matrix-free Krylov observable evolution and direct density-matrix GKLS trajectory integration. Same-state numerical retries use the previously fixed tighter tolerances; physical acceptance thresholds are unchanged. Independent complex physical-basis trajectories replay NN, patch-reference and field-aligned states for the worst NN/patch and worst NN/field cases, deduplicating case identities, as declared before testing.

This tests one increase in length within the same parameter range, temperature and sampler. At six sites the five message-passing rounds see the whole chain. At eight sites the outer four outputs no longer see every distant field. Nevertheless, the central four outputs still see the full chain, and many reward patches remain full-system patches. Success would support testing larger chains; it would not establish asymptotic accuracy, cheap global convergence certification or the need for a larger network.

The geometry changes measurably: dynamics-buffer-three patches cover the full chain for 33/63 observables at n=6 and 9/87 at n=8. Thermal-buffer-four patches cover it for 57/63 and 33/87 respectively. At larger n the largest dynamical patches remain eight sites and thermal patches ten sites. This bounds the local matrix dimensions, but storing evolved operators for many Hamiltonians still has a substantial cost. Full-system density-matrix evolution and trace-distance verification retain exponential size dependence and are used here only as a validation reference.

The window RBF creates artificial open boundaries at each six-site window. Its comparison tests this specified transfer rule, not every possible interpolation strategy. Exploratory paired bootstraps describe variation across the sampled Hamiltonians; the Latin-hypercube design does not make the usual independent-sample bootstrap an exact design-based confidence guarantee.

The frozen configuration is `configs/transfer_n8_v1.json`. New code and outputs are isolated under `warmstart/transfer_n8/` and `results/transfer_n8_v1/`. Earlier checkpoints and experiment artifacts remain unchanged.
