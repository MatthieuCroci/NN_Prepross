# Larger thermal patches and matrix-free Krylov dynamics

Completed 13 November 2026. Both independent audits passed. Larger thermal patches materially improve the reward, and matrix-free Krylov preprocessing removes the full-Liouvillian spectral bottleneck. The most promising tested combination uses three neighbors for dynamics and four for thermal references. Its eight-spin convergence-time ratios to the full-reward choice are 1.0 and 1.02654, while a six-spin outlier remains 16.06% slower. A paired 20-spin run needs about 33.1 seconds of setup and 0.100 seconds per 128 candidate states. These are promising finite-sample results, not established reliability at arbitrary n. No NN was trained.

## Question and scope

The previous buffered-patch study found that the exact local-observable reward selected useful initial states, but small open-boundary patches could reorder the best preparations. More accurate thermal targets improved some failures. This experiment separates the thermal-reference region from the dynamical region and replaces a full Liouvillian eigendecomposition by Krylov evaluation of evolved observables.

The physical family remains the open Ising chain with J=1, global transverse field hx in [0.2,1], local longitudinal fields hz_i in [0.1,0.3], beta=0.75, and the Gaussian KMS sampler. All proposals use P/sqrt(3), preserving the per-site rate. The endpoint is tau=4, equivalent to the old total-rate time t=n*tau. Candidates are product Ry rotations, with 128 fixed physical/grid/Sobol preparations per instance. No early checks, screening policy or neural network is introduced.

The minimized loss is the mean squared error of all single-site Pauli expectations and adjacent-pair Pauli products relative to their thermal values. For observable O_j, choose independent buffers b_dyn and b_th around its support:

\[
\widetilde Q(\theta)=\frac1M\sum_j
\left[\operatorname{Tr}\!\left(e^{\tau\mathcal L_{P_j}^{\dagger}}O_j\,
\rho_{\theta,P_j}\right)
-\operatorname{Tr}(O_j\sigma_{\beta,T_j})\right]^2,
\]

where P_j is the dynamic patch, T_j the thermal-reference patch, and each patch retains the Hamiltonian fields and bonds inside its open interval. Different observable patches need not define a jointly consistent global state. This is a local moment loss, not a trace-distance certificate.

## Numerical method and separation of errors

The dynamic patch is represented by its Hamiltonian, filtered jump matrices, coherent correction and Gibbs probabilities. The new path must not construct a 4^m-by-4^m Liouvillian or diagonalize its full spectrum. It applies the generator directly to m-spin matrices.

For the KMS transform S(X)=sigma^(1/4) X sigma^(1/4), the parent operator A=-S^-1 L S is Hermitian positive semidefinite in exact arithmetic. Thus

\[
e^{\tau\mathcal L^\dagger}O
=S^{-1}e^{-\tau A}S(O).
\]

A reorthogonalized Lanczos Krylov basis approximates the action of this exponential using a small projected matrix. Stopping checks must account for the recurrence defect and amplification by S^-1, not merely a small final projected residual. Floating-point error estimates are not formal interval-arithmetic certificates; direct spectral and differential-equation comparisons provide independent numerical checks. The underlying Krylov projection approach is described in [Saad, Analysis of Some Krylov Subspace Approximations to the Matrix Exponential Operator](https://epubs.siam.org/doi/10.1137/0729014).

The Gibbs probabilities in S belong to the dynamic patch. The independently enlarged thermal region changes only the reward target, not the dynamic patch's generator or its KMS transform. Its target generally differs from the dynamic patch's stationary value. Both approximations must therefore be checked at the fixed observation time; they do not define a new sampler having the larger thermal reference as an exact stationary state.

For a Lanczos recurrence AQ=QT+gamma*q_next*e_k^T+R, the implemented stopping estimate bounds the physical Frobenius error by

\[
\frac{\|S(O)\|_F}{\sqrt{p_{\min}}}
\left[\gamma\int_0^\tau |e_k^T e^{-sT}e_1|\,ds
+\|R\|_F\tau e^{\tau\max(0,-\lambda_{\min}(T))}\right].
\]

Here p_min is the smallest dynamic-patch Gibbs probability. The scalar integral is evaluated with a small augmented Metzler matrix exponential; the two-pass reorthogonalization corrections supply the recurrence-defect term. A successive-approximation check is also required. The configured tolerance is 1e-9 + 1e-9*||O||_F, with at most 80 basis vectors. Failure to meet the stopping test raises an error rather than publishing a score. This controls numerical exponential-action error under the KMS-parent assumptions, not spatial truncation or the reliability of the reward as a global convergence proxy.

Three errors remain distinct:

1. Numerical error in applying the exponential on a fixed patch.
2. Dynamic truncation error from replacing the full-chain generator by a patch generator.
3. Thermal-reference error from replacing the full-chain Gibbs expectation by a finite-region value.

Krylov addresses the computational cost of the first operation; it does not remove either spatial truncation error. Larger static regions may improve thermal values at lower cost than increasing the dynamic region, because the static problem uses a 2^m-dimensional Hamiltonian rather than a 4^m-dimensional Liouvillian.

## Frozen comparisons

Use fresh Hamiltonians and keep all controls and score definitions independent of actual convergence times. Report every predeclared buffer combination, rather than retuning a reward after seeing its test outcomes. Compare numerical agreement with the old spectral patch method, full-ranking correlation, overlap among the best candidates, the exact reward of the selected state, actual trace-distance convergence time, and setup/query/memory cost. Count setup for each new Hamiltonian separately from the cost amortized over many candidate states.

Dense exact references are used only on manageable chains. Larger-chain cost demonstrations alone do not establish accurate rankings. If a full-system matrix-free reference is affordable at an additional size, label it as a reference without spatial truncation, distinguish its numerical tolerance from analytical exactness, and state whether convergence times were evaluated for all candidates or only selected states.

The main design uses eight fresh Hamiltonians at each of n=4,5,6, seed 2026111311. Its eight ordered methods are (b_dyn,b_th)=(1,1),(1,3),(1,4),(2,2),(2,3),(2,4),(3,3),(3,4). Every method is reported; none is designated a newly validated winner after seeing these results. All 128 convergence times are computed for each main-study instance. One dense full reference is reused across methods, and the matching spectral patch method checks numerical equivalence and provides a paired cost baseline.

The fixed practical criteria are mean Spearman correlation >=0.98, mean overlap of the best 13 candidates >=0.8, mean selected-time ratio to the exact-reward choice <=1.05, and worst ratio <=1.15, separately at every size/method. They are empirical criteria, not confidence statements or theoretical guarantees.

The separate supplement uses two fresh eight-spin Hamiltonians, seed 2026111312. It evaluates the full-system Krylov endpoint reward for all 128 candidates, then checks actual times only for the frozen winners of (2,2),(2,4),(3,3),(3,4), two explicitly nondeployable exact-thermal-target diagnostics, the full-reward winner, and the field-aligned baseline. Duplicate choices share a trajectory. The best convergence time over all 128 candidates is not available at n=8. Selections and hashes are saved before any direct trajectory is evaluated.

The direct trajectories solve the real matrix GKLS equation with DOP853, rtol=2e-10 and atol=2e-12, and locate the global trace-distance 0.01 crossing with events. An independent audit rebuilds the complex GKLS algebra for a representative eight-spin replay. No full Liouvillian matrix or eigenspectrum is constructed at n=8.

The main scaling runs use (2,4) at n=10,20,40. A paired n=20 (3,4) run reuses the exact same Hamiltonian and candidate controls from the hashed main record. Neither large-chain measurement claims ranking or convergence-time accuracy.

## Ranking and convergence-time results

The main run completed in 137.95 seconds, and the supplement, including its paired 20-spin cost case, in 98.26 seconds. These timings exclude coding, tests, pilots, independent audits and plotting.

Time excess below is 100*(t_method_choice/t_full_reward_choice-1), averaged over Hamiltonians. Full-ranking correlation and best-13 overlap are available in the raw summary. The main exact observable reward itself has mean time excess over the best of 128 candidates of 0.88%, 0.17% and 1.84% at n=4,5,6. Its six-spin worst case is 10.51%; the underlying observable objective is still a surrogate for global convergence.

| Dynamic buffer | Thermal buffer | n=4 mean excess | n=5 mean excess | n=6 mean excess | n=6 worst excess |
|---|---:|---:|---:|---:|---:|
| 1 | 1 | 38.87% | 75.57% | 84.76% | 123.91% |
| 1 | 3 | 79.82% | 98.65% | 88.07% | 160.52% |
| 1 | 4 | 79.82% | 103.03% | 89.31% | 160.52% |
| 2 | 2 | 0.65% | 23.14% | 30.51% | 67.51% |
| 2 | 3 | 0.22% | 2.61% | 5.42% | 21.83% |
| 2 | 4 | 0.22% | 1.78% | 4.09% | 29.18% |
| 3 | 3 | 0.00% | 3.68% | 6.03% | 17.18% |
| 3 | 4 | 0.00% | 1.19% | 2.01% | 16.06% |

At n=6, (3,4) has mean Spearman correlation 0.999071 and best-13 overlap 94.23%. It meets the mean correlation, overlap and mean time criteria, but narrowly misses the worst-time threshold: 16.06% versus the fixed 15% limit. (2,4) has correlation 0.989934 and overlap 83.65%, but its worst time penalty is 29.18%. These are improvements with a remaining near-minimum ranking tail, rather than a uniform accuracy guarantee.

Full-chain coverage remains important: for (3,4), the dynamic/thermal full-chain observable fractions are 100%/100% at n=4, 88.24%/100% at n=5 and 52.38%/90.48% at n=6. Much of the small-size agreement is exact by construction; the eight-spin checks are more informative about genuinely truncated regions.

## Eight-spin checks

The two instances have transverse fields hx=0.7184597141 and hx=0.5398573526, with fresh local longitudinal fields. Their full-reward choices converge at tau=6.23478204 and tau=9.12959100. The table shows each instance separately because two Hamiltonians cannot establish a reliable population success rate.

| Dynamic / thermal buffers | Case A rank correlation | Case A time excess | Case B rank correlation | Case B time excess |
|---|---:|---:|---:|---:|
| 2 / 2 | 0.968349 | 89.15% | 0.955703 | 65.61% |
| 2 / 4 | 0.986575 | 20.72% | 0.986089 | 0.00% |
| 3 / 3 | 0.992006 | 0.00% | 0.984498 | 2.65% |
| 3 / 4 | 0.998180 | 0.00% | 0.996635 | 2.65% |

For (3,4), overlap among the best 13 states is 12/13 and 13/13. The chosen states have actual convergence times 6.23478204 and 9.37185343; the field-aligned baselines take 15.02224670 and 16.99845519. These are actual relaxation-time comparisons for the selected preparations, without a claim that the full-reward choice is the fastest possible state.

Only 10.34% of dynamic observables and 37.93% of thermal observables use the full eight-spin chain for (3,4). The dynamic calculation therefore mostly uses smaller regions here. The nondeployable three-neighbor/exact-thermal-target diagnostic selects the full-reward winner in both cases; the corresponding two-neighbor diagnostic has penalties 20.72% and 5.67%. More accurate thermal values can still help, while two-neighbor dynamic errors remain substantive.

Nine unique selected-state trajectories were evaluated across the two cases. Their endpoint features agree with the full-system Krylov calculation within 8.563e-12. These direct checks validate numerical evolution; they do not turn two examples into established accuracy at n=20 or n=40.

## Numerical agreement and preprocessing cost

Krylov versus the spectral method on identical patches agrees within 1.351e-10 over the main-study feature arrays. This is much smaller than the observed spatial truncation errors. Krylov therefore changes evaluation cost while reproducing the intended finite-patch dynamics.

Median setup estimates below include each required patch build and observable precomputation, for the same Hamiltonians and observable geometry. Shared reference caches are not presented as free standalone setup: their original measured unique-interval build times are summed. Tiny patches can favor dense diagonalization; the advantage appears as patches grow.

| Chain size | Dynamic buffer | Spectral setup | Krylov setup |
|---|---:|---:|---:|
| 4 | 1 | 0.0164 s | 0.0385 s |
| 5 | 2 | 0.2821 s | 0.0968 s |
| 6 | 1 | 0.0434 s | 0.0756 s |
| 6 | 2 | 10.9371 s | 0.1705 s |
| 6 | 3 | 10.9608 s | 0.2937 s |

For six-spin buffer-two dynamics this is approximately a 64-fold setup reduction, based on the ratio of medians. It is not a quantum runtime speedup or an end-to-end NN advantage.

Measured large-chain costs for (2,4), one Hamiltonian per size:

| n | Dynamics setup | Thermal setup | Combined setup | Cached query, 128 states | Evolved operator payload |
|---|---:|---:|---:|---:|---:|
| 10 | 0.458 s | 0.168 s | 0.626 s | 27.1 ms | 3.47 MiB |
| 20 | 1.190 s | 1.490 s | 2.680 s | 74.2 ms | 9.57 MiB |
| 40 | 2.662 s | 4.104 s | 6.766 s | 168.5 ms | 21.76 MiB |

The paired 20-spin (3,4) calculation uses the same fields and 128 angles:

| Method | Dynamics setup | Thermal setup | Combined setup | Cached query, 128 states | Evolved operator payload |
|---|---:|---:|---:|---:|---:|
| 2 / 4 | 1.190 s | 1.490 s | 2.680 s | 74.2 ms | 9.57 MiB |
| 3 / 4 | 31.615 s | 1.445 s | 33.060 s | 99.9 ms | 133.90 MiB |

The slight thermal timing difference is ordinary variation in two executions of the same static calculation. Setup is paid per new Hamiltonian and can be reused across many candidate preparations. The table measures query cost for a full batch of 128 states, not individual scalar calls. Array payload excludes workspace, Python overhead and process memory outside the stored operators. Retaining caches for many distinct Hamiltonians simultaneously would require correspondingly more memory.

## Scaling interpretation and decision

The deployment path constructs no full-chain state or Hamiltonian at n=20/40. A fixed buffer bounds local matrix sizes: dynamics uses at most 2+2*b_dyn spins and static references at most 2+2*b_th. The number of regions grows linearly with chain length at fixed buffers. This is a concrete route to large-n evaluation, but the required buffer for a given ranking accuracy may grow with temperature, time, model and system size.

Matrix-free evolution removes a 4^m-by-4^m matrix and its full spectral decomposition. It still uses dense 2^m-by-2^m jump/observable matrices and O(k*4^m) Lanczos basis storage. Thus it removes one exponential bottleneck but not the exponential dependence on patch width. Larger static regions also remain exponential in their local Hilbert dimension. Any future end-to-end claim must count setup, retained caches, query cost and physical preparation cost.

The combined larger-thermal/Krylov strategy is substantially more promising than the first same-buffer study. It has an implemented large-chain cost path, near-reference choices in the two eight-spin checks, and a remaining six-spin outlier. It is not yet certified or statistically established as robust at large n. The recommended next test before NN training is to optimize continuously against this reward on fresh manageable instances and check whether optimization can exploit the remaining approximation errors, followed by broader size validation. No such new optimization study or NN training was performed here.

## Verification, artifacts and reproduction

Fourteen tests passed: seven numerical backend tests, four main-protocol tests and three supplemental tests. They cover complex/Y observables, real/complex GKLS agreement, KMS Hermiticity, conditioned stopping estimates, identity preservation, explicit iteration-cap failure, independent thermal regions, bounded large-chain allocations, fixed candidates, frozen selections and direct convergence events before/after the observation horizon.

The main independent audit verified 57 artifact hashes, six source hashes, all 576 variant ranking comparisons, error decompositions, acceptance criteria, geometry and numerical stopping conditions. The supplement audit verified 11 artifact hashes, six source hashes, all 12 ranking comparisons, selected-state-only timing, oracle labels and paired 20-spin provenance. An independently rebuilt complex eight-spin GKLS calculation reproduced endpoint features within 1.202e-11 and the convergence threshold within 1.348e-11. Both audits passed and preserved frozen outputs. All earlier frozen studies remain unchanged.

- [backend.py](../../warmstart/krylov_patch/backend.py): matrix-free generator, Lanczos evolution, local product contractions and independent thermal targets.
- [benchmark.py](../../warmstart/krylov_patch/benchmark.py): main n=4,5,6 comparisons and n=10,20,40 cost tests.
- [supplemental.py](../../warmstart/krylov_patch/supplemental.py): full-system n=8 references, frozen selected-state trajectories and paired n=20 wider dynamics.
- [Main configuration](../../configs/krylov_patch_v1.json) and [supplemental configuration](../../configs/krylov_patch_n8_v1.json): fixed designs, buffer combinations, tolerances and seeds.
- [audit_results.py](../../warmstart/krylov_patch/audit_results.py): independent reconstruction and representative physical replay; [main audit](../../results/krylov_patch_v1/independent_audit.json) and [supplemental audit](../../results/krylov_patch_n8_v1/independent_audit.json).
- [plot_results.py](../../warmstart/krylov_patch/plot_results.py): figures from verified saved outputs; [main figure](../../results/krylov_patch_v1/figures/krylov_thermal_comparison.png) and [supplemental figure](../../results/krylov_patch_n8_v1/figures/krylov_n8_supplement.png). PDF versions are stored beside the PNGs.
- [Backend tests](../../tests/test_krylov_patch_backend.py), [main protocol tests](../../tests/test_krylov_patch_protocol.py), and [supplemental tests](../../tests/test_krylov_patch_supplemental.py).

Production entry points from the project directory:

```sh
python3 -m warmstart.krylov_patch.benchmark --config configs/krylov_patch_v1.json
python3 -m warmstart.krylov_patch.supplemental --config configs/krylov_patch_n8_v1.json
```

Both runners set single-thread numerical libraries and refuse nonempty output directories. For an independent rerun, copy the configurations and change their output_directory fields; the supplemental scaling_case.main_results must point to the corresponding completed main run. Render verified saved results with `python3 -B -m warmstart.krylov_patch.plot_results --supplement-dir results/krylov_patch_n8_v1`.
