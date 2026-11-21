# Six-qubit NN trained with the 3/4 observable reward

Completed 13 November 2026: training, held-out testing and both independent audits passed. The six-qubit NN beats validation-selected interpolation on 51/64 held-out cases, with a small mean per-case convergence-time improvement of 0.436%. It closely matches the best-found patch reference, predicts states cheaply and remains restricted to this sampler, temperature and parameter box. Most of the physical benefit is already available from a single optimized shared angle. All earlier studies and trained models remain frozen.

## Physical task and interface

The open chain is H = -sum_i Z_i Z_{i+1} - hx sum_i X_i - sum_i hz_i Z_i, with J=1, n=6, hx in [0.2,1] and each hz_i in [0.1,0.3]. Beta is fixed at 0.75. The Gaussian KMS sampler, local XYZ proposals divided by sqrt(3), coherent correction and per-site clock remain exactly those of the preceding angle study.

NN input is the seven real Hamiltonian parameters [hx,hz_0,...,hz_5]. Its output is six angles theta_i, preparing tensor_i Ry(theta_i)|0>. Neither the Lindbladian matrix nor a thermal reference is needed at inference. Boundary features are computed from the chain adjacency. Temperature and sampler prescription are fixed experiment settings, not additional learned inputs.

The training loss uses dynamics buffer three and thermal-reference buffer four at tau=4:

\[
Q_p(\theta)=\frac{1}{M}\sum_{j=1}^M
\left[f_{p,j}^{(3)}(\theta,4)-g_{p,j}^{(4)}\right]^2,
\quad M=3n+9(n-1)=63.
\]

The features are all single-site Pauli expectations and adjacent-pair Pauli products. Cached real parts of the evolved Hermitian observables give exact values and derivatives for the real-Ry product ansatz; this numerical simplification is not valid for arbitrary complex preparations. Q is a loss, so lower is better and the corresponding reward is -Q.

Physical success is the full-system trace-distance crossing

\[
t_\epsilon(\theta)=\inf\{t\geq0:\tfrac12\|e^{t\mathcal L_p}(\rho_\theta)-\sigma_p\|_1\leq0.01\}.
\]

All hitting times use direct matrix GKLS integration. Full-system observable references use matrix-free Krylov evolution. No full Liouvillian matrix or full Liouvillian eigendecomposition is required.

## Architecture and training protocol

The implemented chain message-passing network has shared site weights, reflection equivariance, hidden width 32, five message-passing rounds and 10,561 trainable parameters. A learned unbounded residual is added to the field-aligned angle atan2(hx,hz_i). The output head starts at zero, so each training seed begins at the same field-aligned preparation. The other weights are independently initialized. Shared weights allow the same computational form to accept other lengths later; training only at six sites does not establish accurate extrapolation.

Fresh, disjoint parameter splits contain 512 training, 64 validation and 64 final-test Hamiltonians. The test split was reserved until weights and interpolation choices were frozen. Earlier development Hamiltonians are excluded.

Training first imitates finite-budget patch-optimized angles for 200 epochs, using mean 1-cos(theta_pred-theta_label). It then performs 1,000 epochs of direct differentiation through the cached patch loss. Each training-instance loss is divided by max(Q_field,1e-12), fixed before training, to avoid letting different raw scales across Hamiltonians dominate. These positive fixed weights do not alter an individual instance's loss minimizer. Seeds 11,29,47 are declared in advance. Adam uses batch size 32, warmup learning rate 1e-3, and physics learning rate 3e-4 with cosine decay to 3e-5. Optimizer moments reset between stages; gradient norm is clipped at 10. Everything runs in CPU float64 with one numerical-library thread and deterministic Torch algorithms.

Full-system validation convergence times select the checkpoint and seed, using mean t_NN/t_patch_reference across all 64 validation cases. The fixed schedule checks the initial model, the end of warmup and every 100 physics epochs: 12 checks per seed, 36 total. Exact ties retain the earliest checkpoint, then the earliest configured seed. Full-system dynamics provide validation, not training gradients.

The patch reference is obtained from the same eight-start, 250-evaluation-per-start optimization used in the preceding study. It is a numerical optimizer of Q, not a certified optimal angle label or a minimum-convergence-time oracle. Supervised warm-up is assistance from that optimizer; the subsequent physics loss permits the network to move away from its labels.

## Comparisons and separation of data

The final held-out comparison includes nine methods: the frozen NN, validation-selected circular RBF interpolation, direct patch-reward optimization, direct full-system-reward optimization, field alignment, mean field, zero, plus and patch-optimized shared-angle preparation. The shared-angle reference searches a 64-point full-circle grid and refines its grid-local minima; it measures the value of six controls over one common angle and is also a best-found numerical reference.

Interpolation uses training labels only, with their reflected Hamiltonians and controls added as known-symmetry augmentation. Predictions average the direct and reflected cos/sin components before atan2. Linear/cubic kernels and smoothing values 0,1e-4,1e-2 form six predeclared candidates, selected by validation convergence times. All input scaling uses the fixed physical bounds. Checkpoint and interpolation selection use validation data only. All final predictions and reward-based reference choices are frozen before testing their convergence times. No final-test result may trigger retraining or hyperparameter changes in this run.

The records include individual times, paired ratios, means/medians/tails, wins/losses, reward errors, construction/training/validation/inference costs and numerical failures. Prior study results are not substituted for fresh held-out comparisons. The prototype supports later larger-chain testing; its measured advantage over this interpolation baseline does not establish a general neural-network advantage or scalable global convergence.

## Results, verification and file map

The 576 training/validation caches and assisted labels were generated in 190.31 seconds using two workers, occupying approximately 367.9 MiB including metadata. The test design was fixed at the same time, but test caches, labels, rewards and trajectories remained absent until both NN and interpolation choices were frozen. Exact and reflected Hamiltonian identities are disjoint across splits and prior development designs.

Of 4,608 teacher optimization runs, 4,569 reported convergence and 39 stopped with a line-search `ABNORMAL` status; none exhausted the 250-call cap. Nineteen selected references use such a run (18 training, one validation). Their raw gradient norms are at most 3.18e-11. Eighteen of the nineteen agree with a converged run to 3e-14 relative reward and 1.73e-7 radians per angle. The other training label, train_h241, has 0.163% lower reward than its best converged alternative and a gradient norm of 4.68e-12. These are retained best-found controls, not certified optima; no label was refined or reselected after inspecting these flags.

Twenty-two focused tests pass. They independently check the Torch reward and gradient against the immutable NumPy reference, finite differences, angular periodicity, normalization, gradient flow through the NN, reflection with nonzero message-passing weights, safe checkpoint round-trip, dataset locks, split/hash integrity, and a miniature training run with the declared checkpoint/tie rules. Final-evaluation tests also verify reflection-aware interpolation, fixed-state numerical retries and the required choice/prediction-freeze order.

All three training runs completed. Their selected checkpoints are:

| Seed | Physics epoch | Total epoch | Validation mean time / patch reference | Validation worst ratio | Validation mean Q / patch-reference Q |
|---|---:|---:|---:|---:|---:|
| **11, selected** | **500** | **700** | **0.994674** | **1.005763** | **1.007075** |
| 29 | 700 | 900 | 0.996862 | 1.006088 | 1.004986 |
| 47 | 400 | 600 | 0.996111 | 1.008521 | 1.007438 |

The selected weights are `runs/patch_nn_n6_v1/selected.pt`. They were frozen before final evaluation and remain unchanged. The fact that seed 29 has a lower average validation observable loss but a worse convergence-time ratio illustrates why selection uses actual times. A time ratio below one against the patch reference is possible because that reference minimizes a surrogate observable loss.

The three runs took 1,390.02 seconds (23.17 minutes) for training and checkpoint validation: 1,043.18 seconds in training updates and 338.07 seconds in physical validation. Cache loading took a further 5.65 seconds and initial validation-reference preparation 9.69 seconds. Interpolation selection uses the same 64 validation Hamiltonians; the chosen configuration is linear RBF with smoothing 0.01, with mean validation time ratio 0.998943. Neither the selected checkpoint nor the interpolation settings changed after test generation.

## Frozen held-out results

All 64 test Hamiltonians were evaluated for all nine methods. The 576 full-system trajectories reached trace distance 0.01 and passed the physical checks. Times are in the fixed per-site sampler units. A method's ratio is calculated against the patch-reference time on the same Hamiltonian and then averaged; a ratio of means is a different statistic.

| Method | Mean actual time | Mean time / patch reference | Median ratio | Worst ratio |
|---|---:|---:|---:|---:|
| **NN** | **5.423823** | **0.995164** | **0.995948** | **1.003240** |
| Selected reflected RBF | 5.449509 | 0.999561 | 1.000155 | 1.027662 |
| Eight-start patch-reward reference | 5.448957 | 1.000000 | 1.000000 | 1.000000 |
| Eight-start full-system-reward reference | 5.386777 | 0.989804 | 0.988934 | 1.009835 |
| Patch-optimized shared angle | 5.478968 | 1.004873 | 1.004786 | 1.047941 |
| Field alignment | 10.304592 | 1.982601 | 2.212123 | 2.651035 |
| Interacting mean field | 19.017532 | 3.520198 | 3.538813 | 3.822793 |
| All zero | 19.112089 | 3.541257 | 3.572402 | 3.834017 |
| All plus | 17.311236 | 3.176788 | 3.160697 | 3.634830 |

The two multistart references optimize their respective observable losses under finite budgets. Neither is a certified minimum-time preparation. The shared-angle comparator also optimizes the patch loss, not actual time.

| Paired comparison | NN wins / losses / ties | Mean NN time / comparator time |
|---|---:|---:|
| RBF interpolation | 51 / 12 / 1 | 0.995637 |
| Patch-reward reference | 58 / 5 / 1 | 0.995164 |
| Full-system-reward reference | 19 / 44 / 1 | 1.005507 |
| Shared-angle reference | 52 / 12 / 0 | 0.990530 |
| Field alignment | 61 / 3 / 0 | 0.551423 |
| Mean field | 64 / 0 / 0 | 0.283258 |
| All zero | 64 / 0 / 0 | 0.281654 |
| All plus | 64 / 0 / 0 | 0.314186 |

The declared tie tolerance is relative 1e-4 (0.01%). Against interpolation, the NN's mean per-case time reduction is 0.436%. The geometric time ratio is 0.995617, with exploratory paired-Hamiltonian bootstrap 95% interval [0.994120,0.997126], corresponding to approximately 0.287%–0.588% lower geometric mean time. The bootstrap uses 5,000 resamples with a fixed seed; it describes this held-out sample and is not a distribution-free guarantee for other Hamiltonian families or sizes.

The NN's mean per-case time reduction is 44.86% versus field alignment and 71.67% versus mean field. The incremental reduction versus an optimized shared angle is only 0.947%. This experiment supports learned amortization and a small advantage over this interpolation baseline; it does not establish that six controls are essential or that a large physical gain is uniquely neural. The comparison evaluates the complete teacher-assisted, physics-refined NN pipeline, rather than isolating architecture from the use of additional physics gradients.

## Reward interpretation and observed failures

The NN never improves on the patch optimizer's patch loss in these 64 cases: mean Q_NN/Q_patch=1.007253, worst=1.047541. Yet its actual time is lower in 58 cases. This is possible because minimizing finite-time local-observable mismatch does not minimize the global trace-distance hitting time. The held-out result should not be described as the NN finding a better minimum of its teacher's objective.

The NN is on average 0.551% slower than the full-system-reward choice and at worst 2.476% slower. It is not uniformly better than the cheap field baseline. The three counterexamples are:

| Case | hx | NN time | Field time | Patch-reference time | Full-reward-reference time | NN time excess over field |
|---|---:|---:|---:|---:|---:|---:|
| test_h013 | 0.306724 | 7.068214 | 6.903352 | 7.132555 | 6.937389 | 2.388% |
| test_h057 | 0.335283 | 6.562155 | 6.045561 | 6.599577 | 6.449089 | 8.545% |
| test_h059 | 0.332627 | 7.055187 | 6.818258 | 7.074838 | 6.987194 | 3.475% |

Both reward-optimized references are also slower than field alignment on these cases. Therefore improving the NN's imitation of its patch teacher would not by itself remove this failure; the observable reward remains an imperfect operational objective even when evaluated without spatial truncation.

The next useful experiment is a controlled six-to-eight-spin transfer check with the same shared architecture, followed by eight-spin fine-tuning if needed. No larger-size NN accuracy was tested here. At six sites five message-passing rounds see the whole chain, and many reward patches include the whole system. Larger-size training still needs a cache-memory plan and independent checks of how local rewards track global convergence. The new evidence supports that next experiment, rather than a claim that large-n training or global certification is solved.

## Cost and practical use

| Work | Measured cost |
|---|---:|
| Train/validation cache and label generation, two workers | 190.31 s |
| Three training seeds plus checkpoint validation | 1,390.02 s |
| Additional cache loading and initial validation references | 15.34 s |
| Final validation-selected RBF and held-out comparison | 245.12 s |
| Single NN prediction, warmed CPU | 0.281 ms |
| Single RBF prediction, warmed CPU | 0.0613 ms |
| Batch of 64 NN predictions | 0.918 ms |
| Batch of 64 RBF predictions | 1.118 ms |
| Per-Hamiltonian cold patch setup and eight-start optimization, test median | 0.560 s |
| Eight-start patch search with operators already prepared, test median | 0.151 s |

The NN avoids per-query operator construction and optimization and is about 2,000 times faster than the measured cold patch-control search in this six-spin setting. Interpolation is about 4.58 times faster than the NN for a single prediction; the NN has a modest batch advantage. Both predictors are cheap. This is a small physical-accuracy improvement over interpolation, not an unqualified inference-speed improvement over it.

The selected checkpoint is 94,999 bytes; raw trainable parameters occupy 84,488 bytes in float64. The selected RBF fit takes about 0.059 s after its settings are chosen, retaining approximately 418 kB of measured NumPy arrays; its dense fitting-system matrix payload estimate is 8.4 MB, not peak RSS.

The 245.12-second final stage comprises 68.05 s of RBF validation/selection, 37.61 s of test-cache generation, 46.45 s of prediction/reference preparation and 92.91 s of direct test trajectories. Research validation costs are separate from deployment inference. An illustrative classical-control break-even calculation, charging all three NN training seeds, validation and data generation, is roughly 2,850 new queries versus repeated cold eight-start optimization; if operators are already cached, the corresponding estimate is about 10,600 queries. These are workload-dependent amortization estimates and do not compare total hardware quantum runtime. Sampler time units and CPU seconds are distinct quantities.

From the project directory, inference requires only the model code and checkpoint:

```python
import numpy as np
from warmstart.patch_nn.model import load_model, predict_angles

model, metadata = load_model("runs/patch_nn_n6_v1/selected.pt")
x = np.array([[0.6, 0.12, 0.18, 0.24, 0.27, 0.20, 0.14]])
theta = predict_angles(model, x)[0]  # Six independent Ry angles, in radians.
print(theta)
```

The ordinary `forward`/prediction interface and experiment driver are deliberately fixed to six spins. The model's separate `forward_chain` core reuses the same shared weights at other lengths; its availability is structural, not evidence of accurate transfer.

## Final verification

All 22 focused tests and both result audits pass. The provenance audit verifies 1,381 artifact entries, frozen sources, all 36 validation checkpoints, checkpoint/RBF selection, exact replay of saved predictions and the final selection/prediction freeze sequence. Every one of the 576 test trajectories passes its checks, with zero numerical retries. The largest full-ODE versus Krylov endpoint error is 3.083e-11, trace error 3.875e-14, Hermiticity residual 2.153e-8 and crossing residual 2.950e-17.

The independent physical audit reconstructs complex jumps and the coherent term in the physical spin basis for the predeclared worst NN/patch and NN/RBF comparison cases. Replaying NN, RBF and patch-reference states gives six independent trajectories: maximum endpoint discrepancy 6.075e-12, saved-time threshold residual 2.513e-13, Gibbs-target error 1.610e-15 and stationarity residual 1.717e-15. Nearby times bracket the threshold and every checked density matrix is positive. These are numerical checks, not interval-arithmetic certificates.

The test patch references preserve six nonconverged line-search statuses among 512 runs, including three selected references; the full-reward search has four among 512, including two selected references. None reached its evaluation cap. The best-achieved controls and their numerical diagnostics are retained without post-test refinement. Their finite-budget status remains explicit in the comparison.

Audit records are `results/patch_nn_n6_v1_audit/provenance_metrics.json`, `results/patch_nn_n6_v1/independent_physics_audit.json` and the earlier cached-teacher review in `results/patch_nn_development/teacher_status_audit.json`.

## Implementation map and figures

| File | Purpose |
|---|---|
| `warmstart/patch_nn/model.py` | The NN body, normalization, shared message-passing layers, safe checkpoint loading and prediction. |
| `warmstart/patch_nn/objective.py` | Batched differentiable 3/4 reward using cached real operators. |
| `warmstart/patch_nn/data.py` | Fresh splits, cached physics, assisted labels and locked final-test generation. |
| `warmstart/patch_nn/training.py` | Supervised warmup, physics refinement, checkpoint history and validation-based model selection. |
| `warmstart/patch_nn/evaluate.py` | Full-system validation, interpolation selection, frozen test predictions and actual-time comparisons. |
| `warmstart/patch_nn/baselines.py` | Best-found single shared-angle patch reference. |
| `warmstart/patch_nn/audit_results.py`, `audit_physics.py` | Independent provenance/metric reconstruction and complex full-system physical replay. |
| `warmstart/patch_nn/plot_results.py` | Verified scientific plots of held-out comparisons and training/validation progress. |
| `configs/patch_nn_n6_v1.json` | Frozen physics, architecture, splits, optimizer budgets, training settings and numerical tolerances. |
| `datasets/patch_nn_n6_v1/` | Design, labels, operator caches and separate training/test manifests. |
| `runs/patch_nn_n6_v1/` | Per-seed histories/checkpoints and the validation-selected model. |
| `results/patch_nn_n6_v1/` | Held-out predictions, times, comparisons and final provenance. |

The workflow is `python3 -m warmstart.patch_nn.data --workers 2`, then `python3 -m warmstart.patch_nn.training`, then `python3 -m warmstart.patch_nn.evaluate`. The generation/training/evaluation entry points refuse to overwrite completed artifacts. A new experiment needs a new output directory and configuration rather than modifying this frozen run.

![Held-out NN and baseline comparison](../../results/patch_nn_n6_v1/figures/heldout_comparison.png)

![Training and validation curves with detailed zooms](../../results/patch_nn_n6_v1/figures/training_progress.png)
