# Mixed-size neural initialization through twenty spins

Started 13 November 2026; training, the frozen held-out test and all verification completed on 14 November 2026. The NN accurately learns the patch objective, while RBF remains faster on most n8 global-time checks. The provenance audit and all six independent complex trajectory replays passed.

## Fixed physical task

Open Ising chains with n in {6,8,12,16,20}, J=1, beta=0.75, hx in [0.2,1] and individual longitudinal fields hz_i in [0.1,0.3]. The Gaussian KMS sampler, local XYZ/sqrt(3) proposals, coherent correction and per-site clock are unchanged. Each output angle prepares Ry(theta_i)|0> on one qubit.

The objective is the mean squared error of all single-site and neighboring-pair Pauli expectations at time four: dynamics buffer three, thermal-reference buffer four. The corresponding reward is its negative. This is approximate local-observable error, not a global convergence-time oracle. At n=6 and n=8 the final test also measures actual full-system hitting times to global trace distance 0.01. At n=12,16,20 it reports reward performance only.

## Cost pilot and implementation choice

Three fresh Hamiltonians, reserved exclusively for cost measurement, were evaluated sequentially with one numerical-library thread. Their parameters are excluded from the production design.

| Spins | Setup including real-cache conversion | Median analytic value plus gradient | Real operator payload |
|---|---:|---:|---:|
| 8 | 4.316 s | 0.560 ms | 8.449 MiB |
| 12 | 17.397 s | 1.427 ms | 27.949 MiB |
| 20 | 43.851 s | 3.034 ms | 66.949 MiB |

At n20 the existing Torch forward/backward takes 25.865 ms for the raw objective. Its value agrees exactly with the analytic calculation and its gradient differs by at most 1.73e-18. The n8 finite-difference error is 8.26e-13. All cached roundtrips and 78 source/artifact hash checks pass. The complete bounded pilot takes 68.02 seconds. These are three timing examples, not an accuracy or worst-runtime guarantee.

Training uses exact analytic first derivatives of the cached quadratic observable functions, supplied to PyTorch through a custom autograd operation. The network still receives the physical objective's true first derivative. No operator matrices require gradients. Readonly float64 memory maps avoid constructing or copying a full reward cache for each update; a bounded cache limits retained mappings. Packing all operators for one Hamiltonian into one file reduces repeated file-opening overhead.

Concretely, each cached evolved observable gives a prediction m_a(theta)=v_a(theta)^T O_a(t) v_a(theta) on its patch, and Q(theta) is the mean of [m_a(theta)-m_a^thermal]^2 over observables. The analytic derivative of this expression is passed through theta=NN(H). These derivatives are exact for the declared cached-patch objective; the patch approximation to full-system physics remains. Warmup imitates numerical reference angles, while the second stage directly minimizes this differentiable physical loss. No binary success/failure reinforcement-learning estimator is needed.

The full dataset contains about 8.54 GiB of raw real operators, plus metadata. The disk initially had about 21 GiB free; generation reserves at least 4 GiB free and preserves every prior experiment. Cache timing in the pilot was measured after writing, with the operating-system cache warm. Sustained training costs are reported below; no isolated cold-disk benchmark was performed.

## Completed training-data generation

The 224 training and 40 validation cases took 3,399.82 seconds (56.66 minutes) with two workers. The independent data audit passed 1,060 artifact-hash checks, source/design/freshness checks, all Lanczos diagnostics and every saved optimizer-history check. Direct contractions of the saved operators reproduced teacher/field/shared costs with maximum absolute error 5.04e-18. No test physics was generated during this stage.

| Spins | Cases | Median physical setup | Median teacher search | Median total per case | Real cache per case |
|---|---:|---:|---:|---:|---:|
| 6 | 72 | 0.485 s | 0.167 s | 0.657 s | 1.230 MiB |
| 8 | 72 | 6.268 s | 0.493 s | 6.826 s | 8.449 MiB |
| 12 | 40 | 26.969 s | 2.453 s | 29.557 s | 27.949 MiB |
| 16 | 40 | 46.366 s | 4.551 s | 51.389 s | 47.449 MiB |
| 20 | 40 | 66.668 s | 6.382 s | 73.896 s | 66.949 MiB |

These are concurrent two-worker production timings; the earlier pilot was sequential. Of 2,112 optimizer starts, 224 reached the fixed call cap, including three selected labels. Their best-point gradient norms were 1.02e-10 to 2.22e-10. One additional selected n6 run reported abnormal termination with best-point gradient norm 4.82e-12. All selected controls retained the best visited state and outperformed both field alignment and the independently optimized shared-angle reference on this dataset. This verifies finite-budget labels, not convergence or global optimality of every reference search. Details are in `results/mixed_nn_data_v1_audit/audit.json`.

## Architecture and training protocol

The model is a shared chain message-passing network of width 64 and depth eight, with 74,817 trainable parameters. Node inputs include the normalized transverse and longitudinal fields, degree, bounded nearest-boundary distance and chain length. A shared mean-pooled context MLP broadcasts aggregate information at every round. Shared maps and reflection-invariant features preserve chain-reflection equivariance. The output is a residual on the field-aligned Ry angle, initialized with a zero output head.

| Size | Train | Validation | Reserved final test |
|---|---:|---:|---:|
| 6 | 64 | 8 | 8 |
| 8 | 64 | 8 | 8 |
| 12 | 32 | 8 | 16 |
| 16 | 32 | 8 | 16 |
| 20 | 32 | 8 | 16 |
| Total | 224 | 40 | 64 |

Each size has fresh parameters; no cross-size parent-chain prefixes are shared. Reflected duplicates and all prior design parameters, including the pilot, are excluded. Test fields can be fixed in the design, but test caches and reference optimization are withheld until the model and baseline choices are frozen.

Two declared seeds, 11 and 29, each receive 200 epochs of circular supervised warmup on finite-budget optimized angles, then 600 epochs of direct physical-loss training. Adam uses batch size eight, initial warmup learning rate 1e-3 and physics learning rate 3e-4 decaying to 3e-5. Moments reset between stages; gradient norm is clipped at ten. Homogeneous-size batches use fixed weights N_total/(5*N_size), so the intended aggregate objective gives each size equal weight despite different training counts.

The per-instance physical loss is Q/max(Q_field,1e-12), with Q_field fixed before training. Validation uses the mean of the five size-specific average normalized losses. Checkpoints are evaluated initially, after warmup and every 50 physics epochs: 14 checks per seed, 28 total. Exact ties retain the earliest checkpoint and then the earliest configured seed. Actual-time test results do not select checkpoints or change the schedule.

## Completed training and checkpoint selection

Both seeds completed 200 assisted warmup and 600 direct physics epochs. Total training and validation time was **5,256.18 seconds (87.60 minutes)**. Seed 11 took 46.42 minutes and seed 29 took 41.02 minutes. Their best checkpoints were both at physics epoch 600, with equal-size validation losses 0.10907368 and 0.10911720 respectively. Seed 11 was selected before any held-out physics was generated.

The selected model's mean per-Hamiltonian validation loss ratio to the patch optimizer, averaged equally across sizes, is 1.00616865. This is validation evidence and does not replace the final test. Warmup already achieved most of the reduction from field alignment; physics refinement provides a smaller subsequent improvement.

| Seed | Warmup updates | Physics updates | Metric evaluation | Total seed wall time |
|---|---:|---:|---:|---:|
| 11 | 21.94 s | 2632.82 s | 121.73 s | 2785.42 s |
| 29 | 18.17 s | 2324.92 s | 110.32 s | 2460.91 s |

For the selected seed, physics refinement reduced mean normalized validation loss by 0.569% relative to warmup. Mean excess above the finite-budget teacher fell from 1.847% to 0.617%. Most learning was already achieved in warmup; the considerably more expensive physics stage supplied the final accuracy improvement. These are reward metrics, not measured convergence-time gains.

| Spins | Selected validation Q / field Q | Mean excess above patch optimizer |
|---|---:|---:|
| 6 | 0.161539 | 0.332% |
| 8 | 0.175867 | 0.864% |
| 12 | 0.047432 | 0.905% |
| 16 | 0.120389 | 0.468% |
| 20 | 0.040142 | 0.514% |

The two seeds differ by only 0.0399% in their best selection scores. Both selected epoch 600; this does not prove that further training would be unhelpful.

Actual streaming epochs cost substantially more than the resident single-Hamiltonian pilot: every full physics epoch accesses about 5.053 GiB of operators. The 512 MiB logical mapping cache bounds retained mappings; it does not bound the operating system's page cache or measure resident memory. Checkpoint I/O was a small fraction of runtime. Timing counters cannot separate operator arithmetic from mapped-page faults or host contention occurring inside contractions.

## Baselines and final evaluation

The nine methods are the new NN, the frozen six-spin NN applied through its chain interface, a separate same-size RBF, eight-start patch optimization, a patch-optimized shared angle, field alignment, interacting mean field, all-zero and all-plus states. Each RBF uses only training labels of its own size, with reflection augmentation/symmetrization and fixed linear kernel and smoothing 0.01. The NN pools data across sizes; this difference is part of the comparison.

Patch references use the existing eight starts and 250-call-per-start budget. They retain the best visited state, including the seed. They are numerical best-found controls, not certified global minima or minimum-time teachers. The shared-angle reference uses the existing full-circle grid and refinement procedure. All final preparations precede reward and actual-time comparisons.

At all five sizes, report reward ratios, paired wins and losses, tails, gaps to numerical references, and inference/setup/optimization costs. At n6/n8 also evaluate all nine physical hitting times and verify trajectory endpoints against full-system Krylov evolution. The first four n20 test cases receive a predeclared time-six reward check with the same buffers, without refinement or reselection. This is a horizon-sensitivity diagnostic and does not certify spatial truncation accuracy. An independent audit verifies provenance, statistics and representative complex physical-basis trajectories.

## Completed held-out comparison

The fixed test contains 64 fresh Hamiltonians: eight each at n6/n8 and sixteen each at n12/n16/n20. No test outcome changed the model, reference budgets, RBF settings or predictions. All 144 production full-system trajectories passed their checks with zero retries. The separate provenance/metric audit and all six independent complex physical replays passed.

Q is the positive 3/4 observable loss (the training reward is its negative). Lower Q is better. Hitting times below are in the fixed per-site generator units, to full-system trace distance 0.01; they are not CPU seconds.

| Method | n20 mean Q / field Q | n6 mean hitting time | n8 mean hitting time |
|---|---:|---:|---:|
| New mixed-size NN | 0.123315 | 5.379371 | 6.970602 |
| Frozen six-spin NN | 0.304274 | 5.354056 | 8.716793 |
| Same-size RBF | 0.143872 | 5.386327 | 6.873737 |
| Patch optimizer | 0.123064 | 5.379198 | 6.966255 |
| Optimized shared angle | 0.225497 | 5.408192 | 7.203340 |
| Field alignment | 1.000000 | 10.784865 | 14.179405 |
| Mean field | 12.314249 | 18.823107 | 22.417247 |
| All zero | 12.244943 | 18.933481 | 22.436660 |
| All plus | 10.181758 | 16.499718 | 20.688342 |

### Accuracy of the learned patch objective

| Spins | NN mean Q / field Q | Mean NN excess above patch optimizer | NN reward wins / ties / losses against RBF |
|---|---:|---:|---:|
| 6 | 0.095442 | 1.014% | 8 / 0 / 0 |
| 8 | 0.111521 | 0.265% | 8 / 0 / 0 |
| 12 | 0.117955 | 0.592% | 15 / 1 / 0 |
| 16 | 0.100815 | 0.340% | 16 / 0 / 0 |
| 20 | 0.123315 | 0.323% | 16 / 0 / 0 |

At n20 the NN is 0.323% above the finite-budget patch optimizer on average across per-instance ratios, with a worst excess of 1.108%. It beats RBF, shared-angle control and the frozen six-spin NN on loss in all 16 cases. RBF is 45.971% above the patch optimizer on the same mean-ratio metric. Mean paired NN/RBF loss ratio is 0.774514, a 22.55% reduction. This differs from dividing the two aggregate means in the first table. Across all sizes, NN reward wins against RBF are 63, with one tie and no losses.

The NN pools training information across all five sizes; each RBF uses only same-size training labels and fixed interpolation settings. The legacy NN differs in both architecture and training distribution. These comparisons do not isolate a universal architectural advantage. Since n20 was included in training, its test measures new-Hamiltonian generalization at a trained size, not unseen-size transfer.

### Actual convergence-time findings

| Size | Comparison | Mean per-instance time(NN) / time(control) | NN wins / ties / losses |
|---|---|---:|---:|
| 6 | Same-size RBF | 1.000349 | 3 / 0 / 5 |
| 6 | Patch optimizer | 0.999254 | 4 / 0 / 4 |
| 6 | Optimized shared angle | 0.994798 | 5 / 0 / 3 |
| 6 | Field alignment | 0.499774 | 8 / 0 / 0 |
| 8 | Same-size RBF | 1.019206 | 1 / 0 / 7 |
| 8 | Patch optimizer | 1.000836 | 4 / 0 / 4 |
| 8 | Optimized shared angle | 0.967903 | 8 / 0 / 0 |
| 8 | Field alignment | 0.513076 | 7 / 0 / 1 |

Across the 16 small-system tests the NN has a mean paired time ratio of 0.506425 to field alignment (15 wins, one loss), 0.981351 to shared-angle control (13 wins, three losses), 1.000045 to patch optimization (eight wins, eight losses), and 1.009778 to RBF (four wins, twelve losses). Thus the NN accurately reproduces the patch optimizer and substantially improves over simple preparations, while RBF still wins most actual-time comparisons. At n8 the NN is 1.92% slower than RBF in the mean per-instance ratio and loses on seven of eight cases. At n6 this ratio is only 0.035% worse, and the ratio of aggregate mean times has the opposite sign: these statistics weight Hamiltonians differently.

The worst field-alignment comparison is test_n08_h004: NN time 9.491258882 versus field time 9.315967028, a 1.882% slowdown. The exploratory paired bootstrap interval for the geometric NN/RBF ratio is [0.99064, 1.00942] at n6 and [1.00119, 1.03561] at n8; each uses only eight Hamiltonians. No broad statistical or out-of-family guarantee follows.

**Scientific implication:** the NN now accurately reproduces the best-found 3/4 references; the reward-to-global-time mismatch remains a demonstrated limitation. RBF has worse patch loss but faster global convergence on most n8 tests. A larger NN alone does not address that mismatch. At n20 the experiment establishes local-reward quality and cheap prediction, while global Gibbs-convergence speed remains unverified.

### Longer-time diagnostic at n20

The unchanged controls on the first four predeclared n20 test cases were re-evaluated at tau=6 with the same buffers and thermal targets. NN beats RBF/shared/legacy/field on loss in all four cases. Mean NN Q/Qfield is 0.154907 at tau=4 and 0.100194 at tau=6. Mean paired NN/RBF loss ratio changes from 0.651927 to 0.826093, so its advantage persists but shrinks. The nine-method rank correlations are 0.9833, 1, 0.9667 and 1. At tau=6, NN beats the tau4-optimized teacher in two cases and loses in two; no tau6-optimal reference was computed. This is a four-case horizon check, not a spatial-error audit or a global n20 convergence certificate.

### Costs, reference budgets and verification

Test-cache generation took 18.05 minutes. Total active final-evaluation time, including generation, comparisons, horizon checks and the recovery described below, was 34.31 minutes. At n20, measured warm single-instance prediction took 0.618 ms for the NN, 0.246 ms for the legacy NN and 0.0375 ms for RBF. Thus RBF is faster to predict, although all are cheap. The n20 test reference cost median 56.75 seconds of physical setup and 4.61 seconds of eight-start angle optimization; those two medians describe separate costs. Offline data generation and training must also be charged when judging any amortized benefit.

All test Lanczos calculations and shared-angle refinements converged. Of 512 test optimizer starts, 94 reached the fixed call cap; two supplied selected n20 references (h000 and h009). One unselected n6 run reported abnormal termination. Every selected reference retained its best visited state and beat field alignment and the shared-angle reference. The minimum test field loss is 1.82646e-4, so the 1e-12 normalization floor never activates. Full reference diagnostics are in `results/mixed_nn_data_v1_audit/test_reference_summary.json`.

The initial two spawned evaluation workers could not initialize OpenMP shared memory inside the sandbox and exited before any comparison record completed. The identical two-worker evaluation was resumed in an approved environment; no source, configuration, checkpoint or prediction changed. The frozen prediction hash is cba1ae9e67b96b4cf4f8917bc0976933db033340d53a55225b17891d8b167c4d. Separate initial/resume logs preserve the incident.

Twenty-three focused tests passed across data, model/gradient, training, evaluator, audit and interface paths. The actual selected-checkpoint CLI, Python API and interactive checks also passed. Independent reconstruction verified 855 saved summary statistics with zero discrepancy, every comparison/horizon sidecar hash and all win/loss counts. The full provenance audit reproduced all nine predictions and independently contracted all 64 x 9 cached feature vectors. Maximum saved endpoint discrepancy is 2.123e-11; the largest Hermiticity error is 2.959e-8, within the declared 1e-7 production tolerance.

All six independent complex physical-basis replays passed: NN, patch-optimizer and field-aligned states on the two n8 cases with the worst NN/optimizer and NN/field time ratios. They verify the threshold crossings from both sides. Maximum endpoint-feature disagreement was 7.989e-12, threshold residual 1.400e-12, Hermiticity error 1.703e-13 and trace error 2.510e-14; the replayed endpoint states had positive minimum eigenvalues. These two-case replays took 148.91 seconds. All required audit checks passed and no production files changed. Full records are in `results/mixed_nn_v1_audit/audit.json` and `physical_replay.json`.

![Mixed-size results](../../results/mixed_nn_v1/figures/mixed_size_results.png)

The figure is also available as `results/mixed_nn_v1/figures/mixed_size_results.pdf`; regenerate it with `python3 -m warmstart.mixed_nn.plot_results`.

## User interface and files

`main.py` is the editable entry point. Its DEFAULT_INPUT dictionary controls the no-argument example. Prediction accepts uniform fields through command-line flags or per-site fields through JSON; it returns one angle per site and the initial product-state energy. It does not invent a convergence-time estimate. The checkpoint is loaded once for repeated Python or interactive predictions. Inputs outside the training box/size range require an explicit extrapolation flag; beta and J stay fixed.

```sh
python3 main.py
python3 main.py predict --n 20 --hx 0.6 --hz 0.2
python3 main.py predict --input examples/mixed_nn_site_fields.json --json
python3 main.py interactive
```

```python
from main import WarmStartPredictor

predictor = WarmStartPredictor()
result = predictor.predict(hx=0.6, hz_sites=[0.2] * 20)
angles = result["angles_rad"]
```

These commands were exercised with the actual selected checkpoint. Command-line JSON and Python API angles agreed exactly, the interactive default prediction and exit succeeded, and reflected inputs reversed the output angles within 8.89e-16 radians. The demonstration and verification report are in `results/mixed_nn_demo_v1/`. The pipeline commands are `python3 main.py data`, `python3 main.py train` and `python3 main.py test`, with `--config` and `--resume` options. Completed scientific artifacts are protected against accidental overwrite.

| Location | Purpose |
|---|---|
| `main.py` | Editable input, command-line/interactive prediction, Python helper and workflow commands. |
| `examples/mixed_nn_uniform.json`, `mixed_nn_site_fields.json` | Uniform-field and site-specific input examples. |
| `configs/mixed_nn_v1.json` | Declared physics, architecture, splits, budgets, selection and tests. |
| `warmstart/mixed_nn/benchmark_cost.py` | Bounded pre-training cost and gradient benchmark. |
| `warmstart/mixed_nn/model.py` | Network body and safe checkpoint loading. |
| `warmstart/mixed_nn/objective.py` | Exact analytic gradient adapter and streamed differentiable reward. |
| `warmstart/mixed_nn/data.py` | Fresh designs, packed caches, references and test-data locks. |
| `warmstart/mixed_nn/training.py` | Warmup, physics training, validation, history and selected weights. |
| `warmstart/mixed_nn/evaluate.py`, `audit_results.py` | Frozen held-out comparisons and independent verification. |
| `datasets/mixed_nn_v1/` | Cached physical training, validation and final-test data. |
| `runs/mixed_nn_v1/` | Training histories and selected.pt. |
| `results/mixed_nn_v1/` | Held-out results, diagnostics and figures. |
| `warmstart/mixed_nn/plot_results.py` | Reproducible static PNG/PDF summary figure. |
| `results/mixed_nn_data_v1_audit/` | Independent data/reference quality and cost summaries. |
| `results/mixed_nn_v1_audit/` | Full provenance, feature/metric reconstruction and independent physical replay audit. |
| `results/mixed_nn_demo_v1/` | Actual-checkpoint JSON example and interface verification. |
| `tests/test_mixed_nn_*.py` | The 23 focused data, gradient, training, evaluation, audit and interface tests. |

The previous transfer result motivated explicit size information and mixed-size training. Neither a larger model nor these extra inputs guarantee transfer to n50. This experiment tests fresh-Hamiltonian generalization through n20; since n20 is included in training, success there is not an unseen-size transfer result.

For a new architecture or training experiment, use a new versioned configuration and output directories. Existing v1 artifacts deliberately reject incompatible changes. Use `--resume` only after the earlier process has stopped; prediction through the CLI/API does not retrain the model.

## Frozen n20 local-relaxation curves, 14 November 2026

No retraining or new dynamics at another chain length were performed. The first four reserved n20 cases (h000--h003) were selected without choosing on the new curves. Each compares the frozen NN, all-zero, maximally mixed I/2^20 and 64 random pure product states. Each random qubit is independent and uniform on the Bloch sphere, including complex phases; this is not the Haar ensemble on the full 20-qubit space.

The plotted error E(t) is the root mean square of 231 single-site and nearest-neighbour Pauli expectation errors against the fixed thermal-buffer-four targets. It equals sqrt(Q(t)). Dynamics use buffer three, with time points 0, 0.25, ..., 8. Times use the existing per-site clock. The random band is the empirical 5--95% range of state errors, not uncertainty in the patch approximation.

| Case | NN E(4) | Random median E(4) | Mixed E(4) | All-zero E(4) | NN sampled threshold bracket | Baseline threshold |
|---|---:|---:|---:|---:|---|---|
| test_n20_h000 | 0.004181 | 0.078782 | 0.076587 | 0.090107 | 2.75--3 | Not reached by 8 |
| test_n20_h001 | 0.014658 | 0.108355 | 0.102797 | 0.114904 | 5--5.25 | Not reached by 8 |
| test_n20_h002 | 0.004447 | 0.091033 | 0.088282 | 0.087641 | 2.75--3 | Not reached by 8 |
| test_n20_h003 | 0.006118 | 0.098669 | 0.092234 | 0.094837 | 3--3.25 | Not reached by 8 |

The threshold is E=0.01, declared before the curve calculation. Its bracket is between the last grid point above threshold and the next grid point, with every subsequent sampled point through t=8 below threshold. It does not certify continuous-time settling between samples or persistence after t=8. None of the 256 random states or the eight fixed baseline preparations reached the threshold on this grid. NN error is below every sampled random state at both t=4 and t=8.

In all four cases the NN starts with larger local error than all-zero and maximally mixed states, yet overtakes both by t=0.5 and stays better at all later sampled times. The companion plot E(t)/E(0) also shows lower relative error for the NN than all 256 random states at t=4 and t=8. This demonstrates an inversion of the relaxation ordering in the approximate local metric; it does not establish global Mpemba behaviour or identify a suppressed Lindbladian eigenmode.

The two patch sizes have different equilibrium expectations. The RMS difference between buffer-three equilibrium moments and buffer-four references ranges from 0.00603 to 0.00802. This is the asymptotic mismatch of this patch construction, not a bound on spatial approximation error relative to the full chain. The NN can dip below it and rise later; a small patch reward alone cannot certify global Gibbs convergence.

The calculation took 187.67 seconds. All 924 observable Krylov projections passed the declared tolerances (maximum basis size 40). Twenty-four checks against the original single-time complex observable solver agree within 2.11e-11. Analytic time-zero Bloch moments agree within 9.78e-14. The 1,848 saved NN/all-zero time-four moments agree with the frozen prior experiment within 1.178e-11. Source, data and checkpoint checks passed; training code and weights remained unchanged.

For stronger n20 evidence, keep these preparations fixed and compare time-to-accuracy on all reserved Hamiltonians while enlarging the dynamics/reference patches. That would test robustness of the local benefit. Global convergence needs an independent full-chain calculation with controlled errors. Locally purified tensor networks are a candidate: [Werner et al., PRL 116, 237201](https://arxiv.org/abs/1412.5746) give a positive-state approach with trace-norm error control. Applying it to this energy-filtered Gibbs sampler would still require an efficient representation of its filtered jumps, a thermal reference, and explicit truncation-error checks; the cited method does not establish affordability for this sampler. No such full-chain calculation was implemented here.

Artifacts and entry points:

- [Absolute-error figure](../../results/n20_local_curves_v1/n20_local_relaxation.pdf) and [relative-error figure](../../results/n20_local_curves_v1/n20_relative_relaxation.pdf), both also saved as PNG.
- `results/n20_local_curves_v1/`: frozen protocol, angles/phases, all observable curves, summaries, numerical diagnostics and audit.
- `warmstart/mixed_nn/local_curves.py`: reproducible dynamics and absolute-error plot; `--plot-only` redraws saved curves without simulation.
- `warmstart/mixed_nn/audit_local_curves.py`: independent saved-data audit and relative-error plot.

Four trained model versions are saved (multiple seed checkpoints are alternatives within a version): the n3 shared-angle model, n4 two-angle edge/bulk model, n6 per-site-angle model, and mixed-size n6/8/12/16/20 per-site-angle model. The last is the current model.
