# First three-qubit preprocessing benchmark

12 November 2026. Exploratory numerical results, with no NN training.

**Outcome:** local rotations offer useful, instance-dependent control on some of these examples. The strongest improvements beyond the tested simple preparations occur at moderate temperature. A one-parameter shared rotation already captures most of those improvements. The experiment also exposes a failure of the initially proposed spectral loss as a proxy for the chosen relaxation-time objective. These findings justify a small prediction experiment with strong classical comparators, not a claim that an NN is already necessary.

## Setup and comparisons

All six instances use the open three-site mixed-field Ising Hamiltonian with J=1 and the Gaussian KMS sampler specified in the project brief. The local Pauli proposals are divided by sqrt(3n). The generator is held fixed within each comparison. The task is to reach trace distance epsilon=0.01 from the Gibbs state. Reported times are Lindbladian evolution times in this convention, without preparation or simulation gate costs.

The six parameter triples were fixed before the main run. The comparison includes all-zero, all-one, all-plus, all-minus, external-field-aligned products, the maximally mixed state, a balanced mixture of all-zero and all-one, and the product of single-site thermal states. Mixed starts are practical competitors outside the permitted pure-state ansatz; they are identified explicitly.

An additional interacting mean-field baseline was added after the initial results. It minimizes the product-state energy including ZZ bonds, using seven initial guesses. It requires classical optimization, but no Lindbladian evolution or relaxation-time optimization. It proved essential to avoid exaggerating the apparent opportunity at low temperature. These are the best tested baselines, not the best possible classical rules.

The main experiment used:

- A two-angle shared product ansatz and a six-angle independent product ansatz, with respectively 10 and 12 starts for spectral-loss optimization. L-BFGS-B used analytic PyTorch gradients, at most 300 iterations per start.
- The weighted spectral loss at times {0.5, 0.75, 1} times the best of the original eight baseline hitting times. Adding mean field later did not retroactively change these horizons.
- Separate Powell refinement of the actual hitting time, with three starts for each ansatz and at most 2,400 evaluations per start. This distinguishes spectral-loss performance from operational performance.
- A random search over 64 product states per instance.

Saved candidates are achievable states, not certified global optima. Convergence flags and budgets are retained in the JSON. The main six-case run took about 7.7 seconds on the local CPU, excluding subsequent diagnostics. Direct optimization is already cheap at this size.

## Actual relaxation times

Lower is better. The last column is the best baseline time divided by the best achieved product-state time. Mean-field preparation is included in the baseline selection.

| Case | (hx/J, hz/J, beta J) | Best baseline | Baseline time | Shared Ry time | Best local-product time | Ratio |
|---|---|---|---:|---:|---:|---:|
| 1 | (0.3, 0, 1) | Balanced zero/one mixture | 10.826 | 13.620 | 13.620 | 0.795 |
| 2 | (0.3, 0, 3) | Interacting mean field | 447.017 | 437.964 | 435.586 | 1.026 |
| 3 | (0.3, 0.2, 1) | Field-aligned product | 27.791 | 11.838 | 11.362 | 2.446 |
| 4 | (0.3, 0.2, 3) | All-zero product | 88.729 | 74.119 | 65.235 | 1.360 |
| 5 | (0.9, 0.2, 1) | Field-aligned product | 20.245 | 9.735 | 9.719 | 2.083 |
| 6 | (0.9, 0.2, 3) | Interacting mean field | 12.732 | 16.551 | 11.890 | 1.071 |

Case 1 gives no advantage over the all-plus pure product, and a cheap mixed state is faster. At hz=0, symmetry can explain suppression of odd modes by all-plus or balanced mixtures; the relevant slow sector can nevertheless change with temperature.

Cases 3 and 5 are the clearest opportunities: about 59% and 52% less evolution time than the best tested baselines. The shared single-angle control captures almost all of their improvement. Case 4 gives a smaller and more sensitive improvement. Cases 2 and 6 offer only about 2.6% and 6.6% beyond mean-field preparation.

In particular, case 6 improves from all-zero's 467.168 to 11.890, but the mean-field start already reaches 12.732. Describing this as a 39-fold advantage requiring learning would be misleading.

## What the spectral objective got wrong

The candidate selected by minimum spectral loss is recorded separately from candidates selected by hitting time. In case 4, spectral optimization reduces F from about 4.3485 for all-zero to 0.01846, but makes the actual hitting time worse: 88.729 becomes 513.669. Direct hitting-time refinement reaches 65.235.

This does not invalidate the bound D <= sqrt(F)/2. It demonstrates that minimizing its loose upper bound need not minimize the operational objective. At low temperature the Gibbs weighting can heavily penalize residual components that matter little to the selected trace-distance tolerance. The relative weights and chosen time horizons also affect the tradeoff.

The target accuracy matters. In case 6, the state optimized for epsilon=0.01 takes 299.294 to reach epsilon=0.001, whereas the spectral-loss state takes 227.801. In case 3 the analogous times are 36.206 and 19.523. These are evaluations of the same prepared states at a tighter tolerance, without reoptimization. There is no uniformly fastest state established by this experiment.

For the best case-6 state, the physical trace-norm amplitude of its slowest residual is about 0.00409: below 0.01, but above 0.001. The looser threshold can therefore conceal a surviving slow tail. Partial-mode norms are explanatory diagnostics; they are not additive distances or general lower bounds because residual modes can cancel.

**Revised training recommendation:** use actual trace-distance performance at the desired accuracy to select and validate preparations. Directly optimized solutions can serve as teachers; a differentiable finite-time trace-distance objective is another candidate. The spectral loss remains a useful diagnostic or possible auxiliary term, but this experiment does not support using it alone as the default objective. Any replacement training objective still requires validation.

## How much control complexity is needed?

A follow-up one-dimensional scan over a shared Ry angle, followed by scalar local refinement, reproduces all six shared-two-angle results. Its selected angles in radians are approximately

`[1.57080, 0.21236, 1.04425, 0.01641, 1.20051, 0.58718]`.

Thus parameter-dependent preparation matters, but a six-output NN is not yet justified. A one-angle predictor, compared against interpolation or a simple fitted rule, is a reasonable next learning test. Separate endpoint and middle angles are a possible extension suggested by several optimized states. A mean-field fallback is especially strong in cases 2 and 6.

Cross-evaluating each optimized state on all six instances shows that none of these six fixed recipes works uniformly well. This is only an in-sample diagnostic; it does not exclude a different universal compromise state or establish a smooth, learnable control map.

## Sensitivity and numerical checks

After seeing the results, we tested 128 independent Gaussian perturbations of all six rotation angles at each of two standard deviations. This is a sensitivity experiment, not a hardware noise model or a held-out learning test.

- At 0.01 radians, case 3 has median time 11.396 and 90th percentile 11.633; case 5 has 9.735 and 9.791. Their gains are not confined to a single numerically exact angle vector.
- At 0.05 radians, case 4 becomes fragile: median 85.099, 90th percentile 408.612, versus the unrotated baseline 88.729.
- Case 6 at 0.05 radians has median 13.360 and 90th percentile 16.470. Its large improvement over all-zero persists, but its small edge over mean field does not persist at the median under this perturbation model.

The selected full-control states were checked with the matrix exponential of the original nonsymmetrized Lindbladian at their reported hitting times. The largest discrepancy from spectral evolution was below 9e-15 in Frobenius norm. All 12 automated tests pass, including the energy/gradient checks for the new mean-field baseline. These checks support the numerical conclusions at these instances; they are not rigorous floating-point certificates or a general theorem.

## Artifacts and next experiment

- [Main results, angles and optimizer records](../../results/first_benchmark.json).
- [Mean-field comparison, shared-angle scan and sensitivity data](../../results/first_benchmark_robustness.json).
- [Comparison figure](../../results/first_benchmark.png) and [PDF](../../results/first_benchmark.pdf).

The smallest justified next step is to sample a modest parameter grid around the two moderate-temperature successes, optimize a shared Ry angle, and test whether a small predictor beats interpolation on held-out parameters. Use the actual tolerance-dependent relaxation time for evaluation. Include strong fixed, field-aligned and mean-field fallbacks. No claim of NN performance or larger-system benefit follows from these six instances.
