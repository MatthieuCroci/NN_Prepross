# Buffered patches for the observable reward

Study completed 13 November 2026; independent result audit passed. The observable reward remains useful when evaluated exactly, but neither tested nonzero buffer is robust across n=4,5,6. A one-neighbor implementation evaluates chains through n=40 cheaply, with unvalidated large-chain accuracy. Do not use this patch approximation as the NN training reward yet. No NN was trained.

## Purpose and fixed objective

The user chose to stop pursuing early-velocity rewards and progressive screening. This study keeps a single finite-time observable reward and asks whether a bounded patch can evaluate it cheaply while preserving the ranking of initial product states. The intended application is many-spin chains; dense full-system calculations are validation references only.

The model is the open Ising chain

\[
H=-\sum_{i=1}^{n-1} Z_i Z_{i+1}-h_x\sum_i X_i-\sum_i h_{z,i}Z_i,
\qquad \beta=0.75,\quad J=1.
\]

The global transverse field lies in [0.2,1], and each longitudinal field lies in [0.1,0.3]. The initial state is a product of independent Ry rotations of zero states. The sampler uses the existing Gaussian filter, local XYZ proposals, and KMS coherent correction.

There are M=3n+9(n-1) observables: the three Pauli operators on every site and the nine Pauli products on every adjacent pair. The exact loss, which is minimized, is

\[
Q(\theta)=\frac1M\sum_{j=1}^{M}
\left(\operatorname{Tr}[e^{\tau\mathcal L^\dagger}O_j\rho_\theta]
-\operatorname{Tr}[O_j\rho_\beta]\right)^2.
\]

The reward is -Q. This local loss remains a surrogate for the original goal: global trace-distance convergence time at tolerance 0.01.

## Rate normalization and time

All new generators use proposal operators P/sqrt(3), including every finite patch. The previous full-chain convention used P/sqrt(3n), so L_site=n L_old, including the coherent correction. Consequently

\[
e^{\tau\mathcal L_{\rm site}}=e^{t\mathcal L_{\rm old}},
\qquad t=n\tau.
\]

The fixed endpoint is tau=4: exactly the previous t=16 at n=4. At larger n this keeps the rate and elapsed evolution per site comparable, rather than holding a total-rate clock fixed while slowing every spin. This is a change of units, not a claimed algorithmic acceleration. A patch of m sites uses the original per-site rates, never an extra normalization by m.

## Patch construction

For each observable, expand its support by b sites on each side and clip at the physical endpoints. Retain the fields and bonds wholly inside this interval, build the same filtered sampler on that open interval, and evolve only the central observable. The patch supplies its own Gibbs expectation. Candidate evaluation contracts the cached evolved operator with the initial product state restricted to this interval.

The deployed patch path therefore needs neither a full-chain state vector nor a full-chain Gibbs state. It supports arbitrary chain length as long as the largest required patch fits the numerical backend. Here the dense patch builder is restricted to at most six spins. For the adjacent-pair observables, the maximum patch size is 2+2b; singles use at most 1+2b.

The patch approximation changes filtered jumps and the coherent correction as well as removing boundary bonds. These filtered generators are quasi-local, not strictly nearest-neighbor generators. Rebuilding a patch is therefore an approximation to be measured, not an exact restriction of the global dynamics.

## Validation design

Fresh Hamiltonians and fixed 128-state candidate pools are generated independently of the earlier reward study. Candidate preparation uses physical starts and space-filling angle samples; neither reward values nor convergence times choose the candidates. All requested buffers are reported without retuning the reward horizon.

The fixed design has 12 four-spin, eight five-spin and four six-spin Hamiltonians, with buffers b=0,1,2. There is also one timing-only instance at each of n=10,20,40, using b=1. The seed is 2026111310. The 128 preparations comprise eight physical starts, 24 shared-angle grid points, 64 Sobol points in the positive quadrant, and 32 Sobol points over the full angle torus.

Before production, the practical acceptance criteria were fixed separately for every n/buffer: mean Spearman correlation at least 0.98, mean overlap of the best 13 candidates at least 0.8, mean convergence-time ratio relative to the exact-reward winner at most 1.05, and worst ratio at most 1.15. These are empirical engineering criteria, not statistical confidence statements or a large-n theorem. All buffers are reported, including failures.

The comparison separates:

1. Exact dynamics and exact thermal reference: the reference loss.
2. Patch dynamics and patch thermal reference: the deployable approximation.
3. Patch dynamics and exact thermal reference: a dynamics-error diagnostic that is not deployable at large n.
4. Exact dynamics and patch thermal reference: a target-error diagnostic that is not deployable at large n.

We measure feature error, thermal-reference error, residual error, rank correlations, overlap of the 13 best candidates, and the exact loss and actual convergence time of the selected candidate. Rank correlation alone cannot establish useful state selection.

Buffers may contain the whole system in small chains. The fraction of observables with full-chain patches is therefore reported explicitly. Exact full-system agreement is an implementation check, not evidence for truncation accuracy.

Large-chain runs measure setup, cached evaluation, and stored operator costs only. Without an independent reference they cannot establish ranking accuracy or global convergence.

## Error interpretation

Write r_j=f_j-g_j for exact residuals and e_j for the patch residual error. With the normalized Euclidean norm, ||x||_M^2=M^-1 sum_j |x_j|^2,

\[
|\widetilde Q-Q|\leq2\|r\|_M\|e\|_M+\|e\|_M^2.
\]

If |Q-Qtilda|<=eta uniformly on a candidate pool, minimizing the approximate loss incurs at most 2eta excess exact loss on that pool. A measured pool error provides an a posteriori pool check only; it does not bound unseen inputs or global trace distance.

Dynamics and thermal-reference errors can partially cancel in the residual. All three are reported so that cancellation is visible. Increasing the buffer nests supports, but does not mathematically require monotone improvement of every ranking metric. Features associated with different patches need not be jointly consistent with a single physical state; the MSE is well-defined, but these mixed features must not be interpreted as a reconstructed physical marginal or a trace distance.

## What scaling would require

At fixed buffer, temperature and time, the number of required intervals and central observables is linear in n. Each dense patch computation still has exponential cost in patch width. Cached evaluation is particularly inexpensive for product initial states; this does not cover arbitrary entangled preparations.

For a patch of m spins, the dense spectral builder diagonalizes a matrix of dimension 4^m: its leading eigensolver work is O(64^m) and matrix storage O(16^m). Retained evolved observable operators have O(4^m) entries each. The deployment path releases patch spectra after precomputation, so it need not retain a dense spectrum for every interval. A fixed-width cost linear in n can nevertheless have an expensive constant; setup cost must be counted for every new Hamiltonian, while cached queries amortize it over candidate states for that Hamiltonian.

Locality results motivate this strategy, but they do not provide a numerical accuracy certificate for the present finite buffers. Longer evolution, lower temperature, stronger spreading, or tighter required accuracy may require larger patches. Nor does accurate evaluation of a local loss certify global Gibbs convergence. See [Barthel and Kliesch, quasi-local Markovian dynamics](https://arxiv.org/abs/1111.4210) and [Ding, Li and Lin, quasi-local filtered Gibbs samplers, Section 3.4](https://arxiv.org/html/2404.05998v5#S3.SS4).

## Results: state ranking and actual convergence

All 27 planned instances completed in 61.56 seconds, including the expensive exact references. The exact portion contains 24 Hamiltonians and 3,072 candidate preparations. The three larger instances are timing demonstrations only. Configuration, design and source hashes were saved before production; all three buffers and all diagnostics are reported without selecting or retuning a method on the results.

The table compares the deployable patch loss to the exact observable loss. Time excess is 100*(t_patch_choice/t_exact_reward_choice-1), averaged over Hamiltonians; it is not the error in the numerical value of the reward. Spearman correlation compares the full 128-state rankings. Top overlap compares the best 13 candidates.

| n | Cases | Buffer b | Mean Spearman | Mean top-13 overlap | Mean time excess | Worst time excess | All preset criteria pass? |
|---|---:|---:|---:|---:|---:|---:|---|
| 4 | 12 | 0 | 0.8775 | 53.85% | 135.62% | 197.66% | No |
| 4 | 12 | 1 | 0.9723 | 66.67% | 48.82% | 95.54% | No |
| 4 | 12 | 2 | 0.9971 | 87.18% | 2.02% | 17.07% | No: worst time |
| 5 | 8 | 0 | 0.8639 | 39.42% | 167.62% | 217.58% | No |
| 5 | 8 | 1 | 0.9454 | 53.85% | 96.93% | 129.57% | No |
| 5 | 8 | 2 | 0.9896 | 71.15% | 28.38% | 73.19% | No |
| 6 | 4 | 0 | 0.8268 | 38.46% | 148.63% | 173.65% | No |
| 6 | 4 | 1 | 0.9200 | 42.31% | 108.56% | 121.49% | No |
| 6 | 4 | 2 | 0.9784 | 57.69% | 18.46% | 68.93% | No |

The exact observable loss itself selects states with mean actual-time excess over the best candidate in the pool of 1.16%, 0.95% and 0.54% at n=4,5,6, respectively. Its corresponding worst excesses are 6.91%, 4.00% and 1.74%. These finite-pool results support retaining the observable objective while improving its approximate evaluator. They do not establish an optimum over continuous angles or high-n generalization.

At b=2 the fractions of observables whose patches span the whole chain are 84.62%, 41.18% and 14.29% for n=4,5,6. Much of the favorable four-spin result is therefore exact by construction. At b=1 this fraction is 23.08% for n=4 and zero for n>=5. The six-spin sample has only four Hamiltonians and cannot support a precise population failure-rate estimate.

A concrete failure is n05_h000 with b=2. The patch chooses the field-aligned state (candidate 3), whose actual convergence time is tau=8.14780548. The exact reward chooses candidate 86, with tau=4.70460211. The patch loss ranks these as 0.00007978 and 0.00011493, respectively, whereas their exact losses are 0.00013318 and 0.00002961. Thus the approximation reverses the preference and causes a 73.19% time penalty despite a high overall ranking correlation.

## Diagnosing the approximation

Both dynamic and thermal-reference errors matter, and their cancellation is imperfect. These diagnostic losses are not deployable high-n methods because one ingredient is supplied by the exact global reference.

| n | b=2 patch dynamics + patch target: mean time excess | Patch dynamics + exact target | Exact dynamics + patch target |
|---|---:|---:|---:|
| 4 | 2.02% | 2.14% | 9.51% |
| 5 | 28.38% | 1.10% | 34.55% |
| 6 | 18.46% | 7.41% | 59.02% |

More accurate targets substantially help b=2 on the five-spin sample and partially help on six spins, but are not a universal cure. At b=1, substituting exact targets leaves mean penalties of 86.43%, 100.91% and 106.64% at n=4,5,6. In several settings, replacing just one approximate ingredient removes a helpful cancellation and worsens selection.

Mean per-instance residual RMSE for b=1 grows from 0.02330 at n=4 to 0.02871 at n=5 and 0.03359 at n=6. At b=2 these values are 0.00716, 0.01108 and 0.01388. These are expectation-value errors, not trace-distance bounds. Small absolute errors are still consequential when distinguishing very small near-equilibrium losses.

## Cost and large-chain execution

These larger-chain measurements all use b=1, with maximum four-spin patches. They show computational feasibility, not reliable high-n rankings. Each row is one Hamiltonian and one 128-state batch, so the timings are descriptive observations, not precision performance estimates.

| Chain size | Unique intervals | Measured setup | Cached query for 128 states | Stored evolved operators |
|---|---:|---:|---:|---:|
| 10 | 17 | 0.112 s | 3.40 ms | 0.289 MiB |
| 20 | 37 | 0.247 s | 7.67 ms | 0.669 MiB |
| 40 | 77 | 0.535 s | 16.05 ms | 1.431 MiB |

The evaluator does not construct a full-system density matrix, Hamiltonian or Gibbs state in these rows. Dense spectra are discarded interval by interval, and only the evolved patch operators are retained. Reported operator bytes exclude temporary eigensolver workspace and Python overhead; they are not peak process memory.

The accuracy gain from a larger buffer has a substantial setup cost in the present dense implementation. At n=6, median standalone setup estimates are 0.048 s for b=1 and 10.967 s for b=2, versus 10.492 s for the exact full-chain observable cache. Corresponding 128-state query times are 1.70 ms, 8.26 ms and 26.89 ms. Standalone estimates sum measured unique-interval construction times and the measured Heisenberg precomputation. The exact comparison shares spectra between methods, so incremental cache acquisition is recorded separately and is not presented as standalone setup cost.

The result is therefore not yet a cheap and robust large-n reward: the cheapest width fails already on five and six spins, and the more expensive width still has substantial errors. Simply increasing the buffer is not an established scalable solution.

## Verification and files

Nine backend tests and seven protocol tests passed before production. They check the n-fold rate relation with the immutable sampler, full-chain features against original-generator evolution including complex phases and Y observables, analytic product moments, patch-only allocations at n=20, field restrictions, covering-buffer equality, the optimized reference evaluator, candidate independence from truth, ranking/tie handling, target/dynamics decompositions and the fixed acceptance criteria.

The full run stores all features, targets, candidate controls, candidate labels, scores, true hitting times and costs. Its manifest hashes the configuration, design, four physics/runner source files and output artifacts. The independent audit verified 57 artifact hashes, four source hashes, all 216 variant ranking comparisons, reward/error decompositions, aggregate statistics, all acceptance criteria, clock conversions and patch geometry. All checks passed; no results or selections were changed.

Representative physical checks used the immutable original-generator matrix exponential at n=4 and independent matrix-form GKLS integration at n=5 and n=6. The latter did not construct or diagonalize a full Liouvillian. Maximum endpoint-feature disagreement was 5.81e-12, and maximum hitting-time threshold residual was 2.96e-12. The n05_h000 failure described above was explicitly replayed for both competing initial states. These checks establish numerical consistency; passing them does not make the failing patch approximation accurate.

- [backend.py](../../warmstart/patch_study/backend.py): bounded dense patch construction, reusable evolved observables, local product contractions and cost diagnostics.
- [benchmark.py](../../warmstart/patch_study/benchmark.py): fresh fixed designs, candidates, exact comparisons, diagnostic swaps and ranking statistics.
- [patch_study_v1.json](../../configs/patch_study_v1.json): fixed temperature, clock, buffers, seeds, sizes and acceptance criteria.
- [test_patch_backend.py](../../tests/test_patch_backend.py) and [test_patch_protocol.py](../../tests/test_patch_protocol.py): independent numerical and experiment checks.
- [summary.json](../../results/patch_study_v1/summary.json): completed numerical summary; raw per-instance files are in its neighboring records directory.
- [audit_results.py](../../warmstart/patch_study/audit_results.py) and [independent_audit.json](../../results/patch_study_v1/independent_audit.json): independent reconstruction and representative direct evolution checks.
- [plot_results.py](../../warmstart/patch_study/plot_results.py): renders verified saved outputs without recomputing physics or selecting another reward.
- [PNG figure](../../results/patch_study_v1/figures/patch_comparison.png) and [PDF figure](../../results/patch_study_v1/figures/patch_comparison.pdf): ranking, convergence-time and cost comparisons.

Reproduction from the project directory:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m warmstart.patch_study.benchmark --config configs/patch_study_v1.json
```

The runner refuses to overwrite nonempty outputs. To reproduce independently, copy the configuration and change only output_directory, then pass the copied configuration. Replot with `python3 -B -m warmstart.patch_study.plot_results`.

## Decision and next experiment

Keep the observable objective and postpone NN training. The current open-boundary patch approximation fails the practical accuracy criteria. The diagnostic substitutions motivate testing a more accurate thermal reference computed with a separately chosen, possibly larger static patch, while independently improving dynamic patch accuracy. Static thermal calculations diagonalize a 2^m Hamiltonian, whereas the present dynamic builder diagonalizes a 4^m superoperator; those buffer sizes need not be identical.

For cheaper dynamic preprocessing, a candidate next method is applying the patch generator directly with Krylov or tensor-network evolution rather than computing its full spectrum. That would address setup cost but would not, by itself, correct the boundary approximation. Both changes need fresh ranking and selected-state validation before providing NN rewards. No such refinement or NN training was performed in this study.
