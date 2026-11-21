# Four-qubit NN with edge and bulk rotations

Completed 13 November 2026. The new 1,250-parameter NN is trained and validation-selected: seed 11, epoch 1,850. On the 64 validation examples its mean hitting-time ratio to the numerical two-angle teacher is **1.01631**. It is faster than the optimized shared-angle reference on 46 examples and slower on 18. The subsequent 64-example frozen final test is now complete; see [FOUR_QUBIT_TEST.md](FOUR_QUBIT_TEST.md). This document retains the training and validation record. The earlier three-qubit dataset, model and test remain separate.

## Physical task

The input is the physical triple `(hx/J, hz/J, beta*J)`. The fixed open chain has four qubits,

\[
H=-J\sum_{i=1}^{3}Z_iZ_{i+1}-h_x\sum_{i=1}^{4}X_i-h_z\sum_{i=1}^{4}Z_i,
\qquad J=1.
\]

The network returns two angles in radians, `(theta_edge, theta_bulk)`, which prepare

\[
|\psi\rangle=
\left[R_y(\theta_{\mathrm{edge}})\otimes R_y(\theta_{\mathrm{bulk}})
\otimes R_y(\theta_{\mathrm{bulk}})\otimes R_y(\theta_{\mathrm{edge}})\right]|0000\rangle.
\]

Thus the two ends share one rotation and the two interior sites share the other. This is a restricted reflection-symmetric product-state family, not two Bloch angles shared by every qubit and not an arbitrary four-qubit state. Reflection symmetry of the problem does not prove this pure-product restriction is optimal. Preparation uses four local rotations, with ideal parallel depth one; adding an independently chosen angle does not add another rotation layer.

The sampler remains `gaussian_kms_v1`, with local XYZ proposals divided by `sqrt(3n)`, the Gaussian filter and its KMS coherent correction. The numerical jump operators depend on the input Hamiltonian and temperature. See [SAMPLER_CHOICE.md](SAMPLER_CHOICE.md) for the complete convention. Initial-state optimization does not change this generator or its spectral gap. Cross-size relaxation times are not interpreted as an algorithmic scaling result.

The objective remains the actual trace-distance hitting time,

\[
t_{\epsilon}(p;\theta_e,\theta_b)=
\inf\left\{t\geq0:\frac12\left\|e^{t\mathcal L_p}(\rho_{\theta_e,\theta_b})-\sigma_p\right\|_1\leq\epsilon\right\},
\qquad\epsilon=0.01.
\]

Suppressing slow modes can help this objective, but the labels do not explicitly cancel one selected mode. They optimize the resulting convergence time, which includes the effects of all modes and their amplitudes.

## Data and numerical teacher

The physical box is unchanged: `hx/J in [0.2, 1.0]`, `hz/J in [0.1, 0.3]`, `beta*J in [0.75, 1.5]`. A new seeded Latin hypercube supplies 96 field pairs. All four temperature nodes, `{0.75, 1.0, 1.25, 1.5}`, for each pair stay together in one split:

| Split | Field pairs | Examples |
|---|---:|---:|
| Training | 64 | 256 |
| Validation | 16 | 64 |
| Reserved test | 16 | 64 |

For each instance the teacher scans the full two-angle torus on 24-by-24 and 48-by-48 grids and refines local basins with periodic Powell searches. It retains earlier candidates, checks agreement of achieved times, and uses a 96-by-96 fallback if the two searches disagree. The numerical agreement tolerance is `1e-4 * max(1, t)`. A best shared-angle reference is also found using 360- and 720-interval circular searches, with a further refinement if needed. Shared-angle solutions are explicit candidates for the larger control family.

Both the chosen two-angle solution and the shared-angle reference are checked independently using the matrix exponential of the original Lindbladian before, at, and after their predicted threshold crossings. Failed exploratory refinements are retained in diagnostics; an unresolved winning solution is rejected after using the fallback search budget. Alternative local minima within 1% of the winning time are saved. Grid agreement and local refinement are evidence of a stable best-found solution, not a certificate of the global minimum.

The baseline numerical records live in `data/edge_bulk_n4_v1/`. Cases whose finest baseline searches disagree receive an additional, explicitly versioned numerical refinement: 192-by-192 and, if needed, 384-by-384 grids, supplemented by Nelder-Mead searches from five distinct good candidates. The physical objective and acceptance tolerances remain unchanged. The same extension policy applies to unresolved labels in every split, without using NN predictions or test performance.

The final training dataset lives in `data/edge_bulk_n4_v2/` and is ready: all 384 records passed. Its assembly preserves every original record byte and leaves all accepted baseline calculations unchanged. It adds refined labels for four unresolved cases and records both their original and extended computational provenance. Thus search effort is adaptive; this is not a uniformly high-resolution or globally certified optimization dataset.

NPZ arrays are `features` (N by 3), `theta` (N by 2), `teacher_time`, `shared_time`, `id` and `group_id`. CSV files provide readable copies; JSON records preserve full numerical diagnostics. Configuration, grouped design, source hashes and artifact hashes are retained. Incomplete or rejected labels block training export.

## Training protocol

The classical PyTorch MLP is `3 -> 32 -> 32 -> 2`: 1,250 trainable parameters, tanh hidden activations, float64 CPU execution. Its fixed normalization maps the prescribed physical bounds to `[-1,1]`. Outputs are unrestricted real angles; preparations are periodic modulo `2*pi`.

We use supervised imitation of the numerical teacher, with the circular loss

\[
\mathcal L_{\rm angle}(w)=\frac{1}{2N}\sum_{j=1}^{N}\sum_{a\in\{e,b\}}
\left[1-\cos\left(f_w(p_j)_a-\theta^\star_{j,a}\right)\right].
\]

Adam uses learning rate 0.001, batch size 32, and 3,000 epochs for each of seeds 11, 23 and 47. Every 50 epochs, including initialization, the actual validation hitting times are calculated. Checkpoint and seed selection minimize the mean validation ratio `t_NN/t_teacher`. The selected checkpoint is reloaded and its 64 validation predictions undergo independent original-generator checks.

This separates the inexpensive differentiable training loss from the physical success criterion. Circular loss handles the angular branch cut; it does not handle distinct nearly equivalent physical minima automatically. Validation can therefore reveal errors that a low angle loss alone misses. Reinforcement learning is not needed for this first two-output experiment because a numerical teacher is available.

The new test data received numerical and packaging audits only during the training stage. They were not predicted, scored, or used for checkpoint selection at that stage. Validation results are selection data, not a final estimate on unseen test instances.

## Local commands and files

Run commands from `/Users/mattycroci/Desktop/Phd_research/LLM_NN/LLM_NN_gpt`:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -m warmstart.edge_bulk.generate_data --config configs/edge_bulk_n4_v1.json --workers 4
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -m warmstart.edge_bulk.refine_data --config configs/edge_bulk_n4_v2.json --workers 2
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -m warmstart.edge_bulk.train --config configs/edge_bulk_n4_v2.json
MPLCONFIGDIR=/tmp/codex-edge-bulk-matplotlib XDG_CACHE_HOME=/tmp python3 -m warmstart.edge_bulk.plot_training --run-dir runs/edge_bulk_n4_v2 --output-dir results/edge_bulk_n4_v2
```

The generator resumes only an exactly matching frozen dataset. The trainer refuses to overwrite an existing run. To reproduce training, copy the configuration, use a new output directory, and include `expected_dataset_config_sha256` from the frozen dataset manifest; do not change its physical specification.

`python3 -m warmstart.edge_bulk.finish_pipeline` coordinates continuation of this particular v2 experiment after its baseline generator has been started. It waits for the existing generator, assembles the audited data, trains, and plots validation results. It does not launch a duplicate generator or overwrite an incomplete training run. Use the same thread/cache environment settings as above.

| File or directory | Role |
|---|---|
| `configs/edge_bulk_n4_v1.json` | Frozen baseline physics, control and teacher-generation specification |
| `configs/edge_bulk_n4_v2.json` | Same learning task, with explicit numerical refinement and final dataset/run paths |
| `warmstart/edge_bulk/controls.py` | Four-site preparation, cached hitting-time evaluation and direct-generator checks |
| `warmstart/edge_bulk/teacher.py` | Two-angle optimization and numerical label checks |
| `warmstart/edge_bulk/generate_data.py` | Grouped design, parallel resumable generation and export |
| `warmstart/edge_bulk/refine_teacher.py` | Extended numerical search for unresolved baseline labels |
| `warmstart/edge_bulk/refine_data.py` | Final dataset assembly with preserved original records and provenance audit |
| `warmstart/edge_bulk/data.py` | Strict loading, normalization and dataset integrity audit |
| `warmstart/edge_bulk/model.py` | The actual NN body, circular loss, checkpoint loading and inference |
| `warmstart/edge_bulk/train.py` | Seeded training, physical validation and checkpoint selection |
| `warmstart/edge_bulk/plot_training.py` | Training/validation figures and comparisons with the shared-angle reference |
| `warmstart/edge_bulk/finish_pipeline.py` | Resume coordinator for baseline completion, dataset audit, training and plotting |
| `data/edge_bulk_n4_v1/` | Preserved baseline teacher-generation records |
| `data/edge_bulk_n4_v2/` | Complete audited teacher data, split arrays and original/refined provenance |
| `runs/edge_bulk_n4_v2/` | New weights, histories and validation checks |
| `tests/test_edge_bulk_*.py` | New physics/control, data, model and training tests |

The original `warmstart/physics.py` and one-angle evaluator in `warmstart/teacher.py` are reused unchanged. The earlier three-qubit pipeline and its frozen provenance are preserved.

## Execution results

Before the initial generation attempt, all 120 automated tests passed. After the verification-provenance correction and the additional refinement/assembly checks, the complete suite passes all 137 tests. Two development examples passed the teacher checks:

| `(hx/J, hz/J, beta*J)` | Two-angle teacher time | Shared-angle teacher time |
|---|---:|---:|
| `(0.6, 0.2, 1.0)` | 17.25697 | 17.48071 |
| `(0.2, 0.1, 1.5)` | 66.58757 | 68.66755 |

These two development checks are not held-out learning results.

### Completed data and training

The baseline generation completed 384 records in 1,758.6 seconds (29.3 minutes), using four worker processes with one BLAS thread each. Of these, 380 passed directly. Three training records and one reserved-test record required the fixed extended numerical audit. All four subsequently passed, so no scheduled example was dropped. The final `data/edge_bulk_n4_v2/manifest.json` has status `ready`, with zero unresolved rejections. The preserved v1 manifest intentionally retains `needs_review` as the baseline generation's historical outcome.

All three 3,000-epoch NN runs completed. Training, physical validation and the selected checkpoint's direct-generator checks together took **32.5 seconds** in this environment; numerical teacher generation dominated the offline cost.

| Seed | Selected epoch within seed | Mean validation time / teacher | 90th percentile | Worst case |
|---:|---:|---:|---:|---:|
| **11** | **1,850** | **1.016306** | **1.033139** | **1.225168** |
| 23 | 1,550 | 1.022432 | 1.066983 | 1.176502 |
| 47 | 2,300 | 1.018550 | 1.049121 | 1.112243 |

The predeclared selection criterion is the mean validation time ratio, so seed 11 is selected even though seed 47 has a better worst case. The selected model's median ratio is 1.006184. Equivalently, it is 1.63% slower than the teacher on average, 0.62% slower at the median, and 3.31% slower at the 90th percentile. The worst example is 22.52% slower, so good average accuracy does not imply uniformly accurate control. Both provisional validation targets pass.

Against the best-found **one-angle preparation for the same four-qubit instance**, the selected NN is faster on 46/64 validation examples and slower on 18/64, using a relative tie tolerance of `1e-6`. The mean of the per-example ratio `t_NN/t_shared` is 0.984488: an average relative time reduction of **1.55%**. The median reduction is 0.46%. The underlying two-angle teacher has more room for improvement: the mean `t_shared/t_two_angle_teacher` is 1.033257. Thus the learned second angle yields a modest average benefit over optimized shared-angle preparation in this validation sample, with failures on individual examples.

These are **checkpoint-selected validation results**, not final-test results. They establish neither an NN advantage over interpolation nor size generalization or net quantum resource savings. The subsequent evaluation froze this checkpoint and the validation-selected comparison methods before predicting the reserved 64 examples. It compared the two-angle teacher, interpolation fitted on training only, optimized shared-angle preparation, and simple physical initial states; the complete results are in FOUR_QUBIT_TEST.md.

All 64 selected validation predictions pass direct evolution using the original Lindbladian. The largest threshold residual is `6.91e-13`, and the largest direct-versus-spectral matrix discrepancy is `6.44e-15`, against verification tolerances of `1e-8`.

An independent read-only audit verified all 798 recorded data/run artifact hashes and 18 source-fingerprint entries, the preserved original/refined record chain, and checkpoint selection from all three training histories. Reloaded weights reproduce the saved validation predictions bit-for-bit, and recomputed ratios reproduce the reported metrics exactly. No test prediction artifacts were found. The earlier three-qubit data, weights, test outputs and their source fingerprints were also checked and remain unchanged.

The final saved verification summary is [final_audit.json](../../results/edge_bulk_n4_v2/final_audit.json), including resolution of the teacher-recheck trigger described below.

### Teacher recheck after selection

The selected run correctly flagged `validation_h015_b03`: its NN time, 25.47130783, is slightly below the frozen teacher label, 25.47751689. A supplemental local search seeded with the NN and teacher candidates gives 25.47045960; both this new preparation and the NN prediction pass independent original-generator checks. The NN is 0.0033% slower than that improved reference. This resolves the apparent better-than-teacher result as finite numerical search accuracy, not a violation of optimality.

The recheck is stored in [teacher_recheck.json](../../results/edge_bulk_n4_v2/teacher_recheck.json). It did not change the dataset, weights, checkpoint selection or frozen reported metrics. The run's original `teacher_recheck_needed` flag remains preserved as the historical trigger; this document and the separate diagnostic record its resolution. None of these numerical references is a certified global optimum.

### Use the selected model

The NN body is [model.py](../../warmstart/edge_bulk/model.py), the training loop is [train.py](../../warmstart/edge_bulk/train.py), and the selected weights are [best.pt](../../runs/edge_bulk_n4_v2/best.pt).

```python
import numpy as np
from warmstart.edge_bulk.model import load_model, predict_angles

model, metadata = load_model("runs/edge_bulk_n4_v2/best.pt")
angles = predict_angles(model, np.array([[0.6, 0.2, 1.0]]))
# [[0.82516012, 1.04498155]] radians: edge angle, bulk angle
# Apply Ry with site angles [edge, bulk, bulk, edge] to |0000>.
```

Pass physical parameters; normalization is internal. Inference calls no simulator, eigensolver or optimization routine. The input domain remains the stated box, while validation covered new field pairs at the same four temperature nodes, not unseen system sizes or a continuum of new temperatures.

The training and validation figure is available as [PNG](../../results/edge_bulk_n4_v2/training_validation.png) and [PDF](../../results/edge_bulk_n4_v2/training_validation.pdf). [validation_summary.json](../../results/edge_bulk_n4_v2/validation_summary.json) contains the full reported comparisons.

### Preserved development history

An initial generation attempt was interrupted after 17 records because a later shared-angle search lost the verification provenance of an exactly retained earlier optimum. Its records and original source snapshots remain under `results/edge_bulk_n4_development/initial_generation_attempt/`. The new teacher was corrected to inherit verification only for exactly matching angles and objective values from a previously successful checked refinement. No numerical tolerance was relaxed. The previously rejected instance then passed with unchanged angles and time. The production dataset is generated afresh from the corrected source; the interrupted attempt supplies no training labels.
