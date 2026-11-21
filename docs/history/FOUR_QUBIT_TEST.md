# Four-qubit NN: frozen final-test results

Completed 13 November 2026. The unchanged four-qubit, two-angle NN was evaluated on all 64 reserved examples. Its mean convergence-time ratio to the frozen numerical teacher is **1.016869**, versus **1.004254** for validation-selected cubic RBF interpolation. RBF is faster on 59 examples, the NN on four, with one numerical tie. The NN generalizes well in this domain, but this experiment establishes no NN advantage over interpolation.

## Test definition and frozen choices

The test contains 16 previously reserved Hamiltonian field pairs, each at beta J = 0.75, 1.0, 1.25 and 1.5. The system has four qubits, open uniform nearest-neighbor Ising coupling J=1, the fixed gaussian_kms_v1 sampler, and trace-distance threshold epsilon=0.01. The NN predicts edge/bulk Ry angles applied as [edge, bulk, bulk, edge]. This tests new field pairs at the existing temperature nodes and system size.

The 1,250-parameter NN checkpoint remains seed 11, epoch 1,850. Its bytes were checked against the saved SHA-256. Each interpolator fits only the 256 training examples using componentwise cosine/sine targets and fixed input normalization. The RBF kernel and smoothing were selected by actual mean validation time from two kernels and four smoothing values: cubic and smoothing 0.01 won. Field alignment was the validation-selected simple rule. The selection file and its hash were written before loading test features for prediction. No method was retuned after test evaluation.

## Main results

Each entry is a statistic of the 64 per-instance ratios **t_method / t_frozen_teacher**. Smaller is better; 1.01 means 1% longer evolution. This mean of ratios is not a ratio of pooled mean times. The teacher is a checked best-found numerical reference within the two-angle ansatz, not a certified global optimum.

| Preparation or predictor | Mean ratio | Median | 90th percentile | Worst |
|---|---:|---:|---:|---:|
| Two-angle numerical teacher | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| NN, 1,250 parameters | 1.016869 | 1.009094 | 1.047834 | 1.072038 |
| Cubic RBF interpolation, smoothing 0.01 | 1.004254 | 1.001387 | 1.012105 | 1.041649 |
| Linear interpolation | 1.007972 | 1.001942 | 1.024717 | 1.064315 |
| Nearest-neighbor prediction | 1.392529 | 1.096367 | 2.096970 | 3.916925 |
| Optimized shared Ry angle | 1.019294 | 1.010512 | 1.057455 | 1.108585 |
| Field-aligned pure product | 4.057981 | 3.216374 | 7.718600 | 14.511773 |
| All-zero pure product | 4.386423 | 4.288547 | 6.162664 | 7.737174 |
| All-plus pure product | 5.517569 | 4.316980 | 9.318921 | 17.394526 |
| All-one pure product | 6.790954 | 5.484573 | 10.568039 | 18.872915 |
| Interacting mean-field pure product | 4.852493 | 4.299821 | 6.919741 | 9.742047 |
| Maximally mixed | 5.932620 | 4.834745 | 9.701943 | 18.357265 |
| Product of onsite thermal states | 5.292196 | 4.286023 | 8.945733 | 16.524028 |
| Equal classical mixture of all-zero/all-one | 5.207769 | 4.146818 | 8.599952 | 15.921585 |

The NN has mean/median/90th-percentile/worst overheads of **1.69% / 0.91% / 4.78% / 7.20%** relative to the stored teacher. Its predeclared median <=1.05 and p90 <=1.15 targets both pass. Linear interpolation also has a lower mean ratio than the NN.

The optimized shared-angle row is an instancewise numerical control reference, not an inexpensive predictor. The field-aligned preparation uses theta=atan2(hx,hz). Interacting mean field minimizes the product-state energy, including ZZ bonds, with four independent local Ry angles and seven starts; it does not optimize relaxation time. Mixed-state recipes have different preparation resources. All comparisons concern subsequent Lindbladian evolution time, not total quantum gate cost.

## Paired comparisons with the NN

Here speedup means t_comparator / t_NN: values above one favor the NN. Ties use the predeclared 1e-6 * max(1,t_comparator,t_NN) tolerance.

| Comparator | NN wins / losses / ties | Geometric-mean speedup | Exploratory 95% group-bootstrap interval | Mean fraction of time saved by NN |
|---|---:|---:|---:|---:|
| Cubic RBF interpolation, smoothing 0.01 | 4 / 59 / 1 | 0.987737 | [0.983492, 0.991868] | -1.255% |
| Linear interpolation | 12 / 52 / 0 | 0.991337 | [0.986913, 0.995661] | -0.896% |
| Optimized shared Ry angle | 34 / 30 / 0 | 1.002309 | [0.995977, 1.008920] | 0.204% |
| Field-aligned pure product | 64 / 0 / 0 | 3.255782 | [2.934964, 3.650929] | 62.902% |
| All-zero pure product | 64 / 0 / 0 | 4.062394 | [3.578615, 4.601154] | 73.303% |

The NN beats field alignment on all 64 cases, with a geometric-mean evolution-time speedup of **3.26**. Against the optimized shared-angle reference, it wins 34 cases and loses 30, and its average relative time saving is only **0.204%**. That comparison's interval spans one; there is no clear systematic benefit from the NN's second angle in this test regime. The RBF comparison favors interpolation.

The intervals resample whole Hamiltonian field-pair groups, keeping their four temperatures together: 16 groups, 5,000 resamples. They are exploratory and conditional on the selected methods; they do not include training uncertainty. These results establish neither larger-system generalization nor an NN-specific or net quantum resource advantage.

## Numerical teacher qualifications

Two frozen RBF predictions were faster than their stored teacher labels. All times replay and direct-generator checks pass. A separate post-test local refinement, using the existing Nelder-Mead policy and the teacher/RBF/NN candidates, found better numerical references:

| Test instance | Stored teacher time | RBF time | NN time | Newly achieved reference |
|---|---:|---:|---:|---:|
| test_h003_b03 | 29.85381919 | 29.59447503 | 30.14153043 | 29.49981160 |
| test_h008_b03 | 31.40517004 | 31.39898662 | 31.44941261 | 31.36437009 |

The stored labels are 1.2000% and 0.1301% above these newly achieved values. This is finite search accuracy in the teacher controls, not a failure of physical evolution. The diagnostic is not a global-optimum certificate. It changes no frozen label, prediction, metric, or selection and is not used to selectively rescore the benchmark. The main table deliberately retains the original frozen denominator.

## Verification, runtime and artifacts

All **153 automated tests** pass. All **896 direct-generator checks** (14 methods times 64 cases) pass: maximum trace-distance threshold residual 1.621e-12 and direct-versus-spectral state discrepancy 6.690e-14. Both teacher references reproduce their stored times. All interpolation fallback counts are zero.

An independent read-only audit reproduced every summary metric and all 13 paired bootstrap comparisons. It checked 805 recorded artifact hashes, 36 recorded source entries, the configuration/checkpoint/selection links, the split identities, and exact agreement of the 64-row, 31-column CSV with the NPZ. The data and original training run remain unchanged; their historical test-pending flags are preserved. The separate test manifest records completion.

The complete validation-selection and test run took 18.56 seconds locally. Median single-input prediction times were NN 0.044834 ms and RBF 0.038375 ms, excluding loading, fitting and physics. These are measurements of this implementation and environment, not scaling claims.

- [Frozen test configuration](../../configs/edge_bulk_test_v1.json)
- [Evaluation implementation](../../warmstart/edge_bulk/benchmark_test.py)
- [Two-angle interpolation implementation](../../warmstart/edge_bulk/interpolation.py)
- [Frozen validation selection](../../runs/edge_bulk_n4_test_v1/selection.json)
- [Complete summary](../../runs/edge_bulk_n4_test_v1/summary.json)
- [Per-instance CSV](../../runs/edge_bulk_n4_test_v1/predictions.csv)
- [Numeric predictions archive](../../runs/edge_bulk_n4_test_v1/predictions.npz)
- [Original-generator checks](../../runs/edge_bulk_n4_test_v1/physical_checks.json)
- [Teacher recheck diagnostic](../../results/edge_bulk_n4_test_v1/teacher_recheck.json)
- [Training report and inference example](FOUR_QUBIT_NN.md)

The test is now observed. Any further architecture or training changes informed by these results require a fresh held-out evaluation for an unbiased final comparison.
