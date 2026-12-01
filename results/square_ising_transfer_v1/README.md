# Warm-to-cold transfer on the quantum Ising lattice

A 158-parameter network beat phase-balanced thermal mean field on all 16 held-out Hamiltonians at inverse temperature 0.25. At inverse temperature 1 it beat the same baseline on one of those 16 Hamiltonians. Direct optimization on a separate cold pilot improved all six cases. These are finite-lattice results from a single training seed.

## What was measured

The open lattice has Hamiltonian $H=-\sum_{\langle ij\rangle}J_{ij} Z_i Z_j-\sum_i g_i X_i$, with independent uniform couplings in [0.7, 1.3] and fields in [0.05, 0.45]. The mean coupling sets the energy unit. For each initial density matrix the recorded time is the first solution of $\tfrac12\|\rho(t)-e^{-\beta H}/Z\|_1\leq 0.01$. Contractivity ensures it stays below the threshold thereafter. Time is continuous CKG evolution time with local Pauli proposals $X_i,Y_i,Z_i$ divided by $\sqrt{3}$. There is no conversion to machine seconds.

The solver uses the pinned simulation repository (revision 851a8562b39f8592105384adbbb05bbb4269068c) for its site operators and Gibbs reference. The added Gaussian CKG generator retains the coherent correction and all cross-frequency terms, with filter parameters $\sigma_E=\sigma_\gamma=\omega_\gamma=1/\beta$. The default finite-jump generator in the simulator defines a different dynamics. Every state used here stays in the space of real symmetric matrices, and the eigensolver retains both symmetry sectors of that space, including the component occupied by the all-up start. Exact finite-system evolution here means evaluation of this full semigroup up to floating-point error. [CKG, Eqs. 66–70](https://arxiv.org/html/2311.09207v2)

## Preparation and separation of the data

- **Preparations.** The NN and mean field both prepare a product of local mixed spins with Bloch components $(x_i,0,z_i)$, followed by an equal mixture with its global spin flip. One shared fair coin picks the branch. Up to one independent random draw and one local $R_y$ rotation per site prepare its mixed qubit. The rotations have depth one if applied in parallel. The all-up, maximally mixed and fair all-up/all-down starts are separate controls.
- **Cold pilot.** At $\beta=1$, three independent Hamiltonians at each size were optimized using four starts. The objective was the exact trace distance at the time mean field reaches 0.01. The optimizer used the adjoint evolution of the trace-distance gradient. Each resulting state's crossing time was computed separately. This direct optimization is a numerical reference within the specified preparation family. The gate to training required a median time reduction of at least 10% at each size and wins on at least four of six cases.
- **Fast-side training.** Twenty-four other Hamiltonians (16 four-spin and eight six-spin) supplied two optimizer-prepared labels each. For every Hamiltonian one inverse temperature was sampled from [0.16, 0.27] and one from [0.32, 0.43]. The label search included mean field and a tilted ordered start. The NN learned the branch Bloch components by minimizing squared error to these labels. It applied the same 10-input, 12-hidden-unit map to each site and predicted a correction to mean field. Eight additional Hamiltonians at two temperatures selected epoch 220 out of 350. The pilot cases and test cases supplied no fit or validation examples.
- **Frozen tests.** Eight fresh Hamiltonians at each size were each evaluated twice, at $\beta=0.25$ and 1, with identical bonds and fields. NN weights were frozen for all 32 evaluations.

## Crossing times

Entries are medians over eight independent Hamiltonians per row. The last column pairs the two starts on each instance before taking the median. Positive entries indicate a time saving.

| Lattice | Inverse temperature | All up | Fully mixed | Fair up/down | Phase-balanced mean field | Frozen NN | NN wins | Median paired saving |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 × 2 | 0.25 | 11.82 | 3.41 | 4.80 | 3.31 | 1.22 | 8/8 | 63.2% |
| 2 × 3 | 0.25 | 14.38 | 4.15 | 6.17 | 4.08 | 2.62 | 8/8 | 34.6% |
| 2 × 2 | 1.00 | 909.16 | 83.00 | 39.94 | 12.08 | 19.21 | 1/8 | −61.2% |
| 2 × 3 | 1.00 | 1497.63 | 112.31 | 55.96 | 30.19 | 33.85 | 0/8 | −8.7% |

On the separate cold pilot, median crossing times fell from 12.55 to 1.86 on four spins, and from 29.56 to 1.90 on six spins with direct optimization. In 45 of 48 training examples, the mean-field branch had zero longitudinal polarization to numerical accuracy. On the cold held-out examples the mean-field branch had average longitudinal polarization about 0.95–0.96. This shift in the inputs is a plausible explanation for the transfer failure. Both sizes are small, and a 2 × 3 strip does not measure large-square mixing-time scaling.

Median classical parameter-generation time across each held-out group was 0.12–0.22 ms for the NN including mean field, against 0.04–0.12 ms for mean field alone. These machine timings and the CKG time units measure different operations. No hardware end-to-end speedup was measured.

## Numerical checks and reproduction

An independent full complex-space matrix exponential with frequency quadrature checks four-spin propagation. The six-spin generator action agreed with explicit frequency quadrature to within $6.2\times10^{-14}$ on a disordered example. At zero transverse field the full density agreed with an independent classical population generator to the same accuracy through time 500. The auxiliary benchmark with uniform bonds and a weak uniform field $g/J=0.005$ is stored separately from the transfer dataset. The uniform weak-field theorem concerns worst-case asymptotic mixing on growing squares. [Reference checks](reference_checks.json) · [Slow-mixing theorem, Corollary 5.20](https://arxiv.org/html/2411.04300v3#S5.SS4)

Run the following from the repository root with its simulation submodule initialized and NumPy, SciPy, CPU PyTorch, and Matplotlib installed.

```sh
python3 experiments/square_ising_transfer.py all
python3 experiments/check_square_ising_limits.py
```

The driver reuses finished pilot and teacher records and evaluates the frozen checkpoint on every test invocation. For an independent rerun use a fresh output directory with `--output` as shown by `--help`. The [paired transfer figure](frozen_transfer.png), [cold pilot figure](cold_direct_pilot.png), [aggregates](aggregate.json), [checkpoint](model.pt), [fit history](fit.json), and [102 individual case records](cases/) are stored here.
