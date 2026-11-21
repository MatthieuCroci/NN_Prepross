# Frozen test: convergence-time comparisons on 64 reserved examples

Completed 13 November 2026. **The NN generalizes well within this fixed three-qubit task and improves substantially over the eight tested simple preparations. A smooth interpolator predicts better preparations than this NN, however. The present experiment supports reusable optimized initialization, but does not establish an NN-specific advantage.**

## Frozen protocol

The test set contains 64 examples: 16 previously unseen Hamiltonian field pairs, each at beta J in {0.75,1,1.25,1.5}. These are new field pairs within the existing parameter box, not unseen temperatures or larger systems.

The Hamiltonian, sampler, proposal normalization, all-zero initial state, shared-Ry preparation family for the predictors, and epsilon=0.01 are unchanged. Each convergence time is the first time the full-state trace distance to the Gibbs state reaches 0.01.

Before producing test predictions, the evaluation:

1. Verified the frozen dataset, code and NN checkpoint fingerprints.
2. Retained NN seed 11, epoch 1300, without retraining or further model selection.
3. Fitted all interpolation candidates using the 256 training labels only.
4. Selected the smooth interpolator by mean validation t/t_teacher from eight choices: thin-plate-spline or cubic radial-basis kernels, with smoothing in {0,1e-6,1e-4,1e-2}. The winner was **cubic RBF, smoothing 1e-4**.
5. Evaluated the eight fixed simple preparation recipes on validation. The field-aligned pure product was the best validation rule among the shared-angle, pure, and overall simple groups.
6. Wrote the selected identities, complete validation scores, fitting/selection IDs and source fingerprints to disk, then loaded the test split for prediction.

No test outcome was used to alter these choices. The frozen protocol is [configs/test_v1.json](../../configs/test_v1.json), and the pre-test selection record is [selection.json](../../runs/shared_ry_test_v1/selection.json).

All interpolation methods use the same fixed physical-input normalization as the NN and interpolate cos(theta),sin(theta) to respect periodicity. [SciPy's RBF implementation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.RBFInterpolator.html) uses all training points and a degree-one polynomial here. The separate [linear interpolator](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.LinearNDInterpolator.html) uses nearest-neighbor fallback outside the training convex hull; this occurred on 16 of 64 test examples. The RBF required no numerical fallback, though it can evaluate beyond the training convex hull within the specified physical box.

## Convergence times

In the table, the teacher is the previously generated best-found shared-angle solution, not a certified global optimum. The ratio is computed separately for each example before taking its summary. Therefore the mean ratio need not equal the ratio of the mean times.

Times are in the fixed generator's Lindbladian time units, **not wall-clock seconds**.

| Preparation or predictor | Mean time | Mean t/t_teacher | Median ratio | 90th-percentile ratio | Worst ratio |
|---|---:|---:|---:|---:|---:|
| Numerical teacher | 14.085 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| NN | 14.250 | 1.007877 | 1.002204 | 1.016347 | 1.110810 |
| Cubic RBF | 14.107 | 1.001005 | 1.000045 | 1.003917 | 1.008263 |
| Linear + nearest fallback | 15.046 | 1.061548 | 1.001084 | 1.089397 | 2.975066 |
| Nearest training angle | 21.717 | 1.384916 | 1.052725 | 2.501747 | 4.670023 |
| All zero | 71.510 | 4.712666 | 4.184248 | 7.949309 | 12.143162 |
| All plus | 77.400 | 4.939110 | 3.839707 | 8.581672 | 19.844354 |
| All one | 98.530 | 6.428425 | 5.126105 | 10.542852 | 22.037280 |
| Field-aligned pure product | 44.147 | 2.866028 | 2.532415 | 4.771182 | 10.706852 |
| Interacting mean-field pure product | 73.275 | 4.832245 | 4.196143 | 8.059953 | 12.571072 |
| Maximally mixed | 84.042 | 5.419775 | 4.299308 | 8.823655 | 20.245016 |
| On-site thermal product | 72.702 | 4.629753 | 3.589297 | 8.025347 | 18.226216 |
| Balanced all-zero/all-one mixture | 72.926 | 4.698601 | 3.643527 | 7.831117 | 18.016236 |

The field-aligned angle is atan2(h_x,h_z). The interacting mean-field baseline minimizes the full Ising product-state energy with seven starts and independent site angles; it does not optimize relaxation time or free energy. The on-site thermal baseline ignores ZZ interactions. The balanced mixture is a classical mixture, not a GHZ state. The three mixed preparations and the independent-angle mean-field family are identified separately because they exceed the NN's shared-angle pure-state control family.

![Frozen test comparison](../../results/shared_ry_test_v1/test_comparison.png)

## What the comparisons show

**The NN reproduces the teacher accurately on these new Hamiltonian fields.** Mean overhead is 0.788%, median 0.220%, and 90th percentile 1.635%. It passes the provisional median<=5% and 90th-percentile<=15% overhead targets. Its worst case is less uniform: **11.081% overhead**.

**The cubic RBF is the stronger predictor in this experiment.** Its mean overhead is 0.100%, 90th percentile 0.392%, and worst overhead 0.826%. It converges faster than the NN in 59 cases; the NN wins four, with one numerical tie. Both predictors use the same training labels; neither uses new spectral data at inference. This result is consistent with a low-dimensional target map that smooth interpolation handles well. It does not imply that an NN could never improve under a different regime or architecture, but the current NN has not earned that claim.

**Adapted preparation is useful compared with the tested simple rules.** The NN is faster than each of the eight simple preparations on every test example. Relative to field alignment, the simple rule chosen on validation, the paired median speedup is 2.532 and the geometric-mean speedup is 2.473. The mean per-example fraction of evolution time saved is 53.7%. The smooth interpolator achieves at least as compelling a preparation result overall.

Paired uncertainty summaries resample whole field-pair groups, retaining their four temperatures. The following are exploratory 95% percentile-bootstrap intervals, with 5000 resamples:

| Baseline compared with NN | Geometric mean t_baseline/t_NN | Group-bootstrap interval |
|---|---:|---:|
| Field alignment | 2.473 | [2.180, 2.816] |
| All zero | 4.142 | [3.347, 5.102] |
| Cubic RBF | 0.9933 | [0.9886, 0.9965] |
| Linear + fallback | 1.038 | [0.9996, 1.0917] |
| Nearest training angle | 1.258 | [1.102, 1.471] |

Ratios above one favor the NN. These are geometric-mean speedup intervals, not confidence intervals for arithmetic-mean times. With only 16 field groups from this sampling design, treat them as exploratory and conditional on the already selected models. They do not include training, architecture-selection or sampling-design uncertainty. The linear comparison does not show a uniformly favorable NN result: the NN wins 28 cases, loses 35, and ties one, while its average advantage is influenced by the linear method's tail failures.

## A concrete worst NN case

For h_x/J=0.2998483, h_z/J=0.1118286 and beta J=1.5:

| Method | Angle (radians) | Convergence time |
|---|---:|---:|
| Teacher | 1.03218759 | 27.87247 |
| NN | 1.02439556 | 30.96103 |
| Cubic RBF | 1.03364864 | 27.94500 |

An angular error of only about 0.00779 radians costs the NN approximately 11.1% in relaxation time here. This illustrates why checkpoint selection and final assessment use physical convergence time, not angular accuracy alone. The case is a post-test diagnostic, not a reason to tune on this test set.

## Classical prediction costs

Measured on the current CPU with one Torch/BLAS thread, after warm-up, including input checks and normalization but excluding model loading, fitting and physical evaluation:

| Predictor | Median one-input latency | Median 64-input batch time | Batch time per input |
|---|---:|---:|---:|
| NN | 44.83 microseconds | 62.38 microseconds | 0.975 microseconds |
| Cubic RBF | 18.17 microseconds | 86.42 microseconds | 1.350 microseconds |
| Linear | 17.96 microseconds | 217.88 microseconds | 3.404 microseconds |
| Nearest neighbor | 12.54 microseconds | 34.75 microseconds | 0.543 microseconds |

The NN is faster than this RBF implementation for a batch of 64, while the RBF is faster for a single query and more accurate in the physical objective. These small implementation-dependent timings do not establish asymptotic advantages. Both share offline teacher-data costs; the NN additionally required its previously measured 22-second training run. No end-to-end quantum resource comparison has been performed.

## Numerical reliability and provenance

All **832 direct physical checks** passed: 13 methods across 64 test examples. The maximum trace-distance threshold residual was 1.07e-12, and the maximum Frobenius discrepancy between spectral and original-Lindbladian evolution was 4.66e-14. No shared-angle prediction improved enough on its teacher to trigger a teacher re-search. Ratios below one would be retained and audited, not clipped.

All **79 automated tests** passed before the final evaluation. The full selection/comparison run took approximately 3.39 seconds in the current environment. An independent audit reproduced all method summaries and paired bootstrap comparisons from saved arrays, verified selection-ID separation and fingerprints, and checked that the 512 simple-state times agree with their earlier cached data-generation results to within 3.54e-9.

The dataset, teacher code and trained-model artifacts remain unchanged. Their earlier test-pending metadata describe those historical stages; this completed test is recorded in its own versioned run.

New code and records:

- [warmstart/benchmark_test.py](../../warmstart/benchmark_test.py): validation selection, frozen test evaluation, numerical verification, paired statistics and timing.
- [warmstart/interpolation.py](../../warmstart/interpolation.py): periodic RBF, linear and nearest-neighbor predictors.
- [warmstart/comparison_states.py](../../warmstart/comparison_states.py): eight fixed physical state recipes.
- [warmstart/plot_test.py](../../warmstart/plot_test.py): figure generation from the frozen outputs.
- [configs/test_v1.json](../../configs/test_v1.json): predeclared protocol.
- [runs/shared_ry_test_v1](../../runs/shared_ry_test_v1): selection record, per-instance CSV/NPZ predictions and times, state-preparation details, physical checks, timing and summary statistics.
- New checks are in tests/test_interpolation.py, tests/test_comparison_states.py and tests/test_final_evaluation.py.

Reproduction:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -m warmstart.benchmark_test --config configs/test_v1.json
python3 -m warmstart.plot_test --run runs/shared_ry_test_v1
```

The benchmark refuses to overwrite the existing run. To reproduce it, copy the protocol and select a fresh output directory under runs/. Do not reinterpret a new run with changed model choices as an untouched test.

## Defensible conclusion and next research decision

We have demonstrated numerically that cheap shared rotations can substantially reduce relaxation time for this particular three-qubit sampler family, that their settings can be predicted accurately at new field pairs, and that the current small NN can learn this map.

We have not demonstrated that the NN is preferable to smooth interpolation. The RBF is the accuracy benchmark to beat in this regime. Initialization leaves the generator and its spectral gap unchanged. We also have no evidence yet of transfer to new temperatures, larger n, different sampler prescriptions, a specific slow-mode-cancellation mechanism, novelty, or net quantum resource savings.

The useful next research question is whether reusable initialization remains valuable in a harder but still verifiable regime. Any new architecture, data generation or model selection should use training/validation data and eventually a fresh test set. The present 64 examples are now observed evidence and must not be repeatedly reused as an untouched final test.
