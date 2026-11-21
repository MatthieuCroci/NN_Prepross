# Dataset card: shared_ry_n3_v1

Generated and audited locally on 13 November 2026. **Dataset status: ready and unchanged; its reserved test has now been evaluated.** No NN existed at data generation. The later trained model and validation-selected comparisons were frozen before test prediction. The NN generalizes well to these held-out field pairs, while cubic RBF interpolation is more accurate. See [FIRST_NN.md](FIRST_NN.md) and [FINAL_TEST.md](FINAL_TEST.md).

## Task and fixed conventions

For each input triple p=(h_x/J,h_z/J,beta J), predict a single angle theta and prepare

\[
|\psi(\theta)\rangle=[R_y(\theta)|0\rangle]^{\otimes3},
\qquad R_y(\theta)=e^{-i\theta Y/2}.
\]

The three-qubit open-chain Hamiltonian is

\[
H=-J(Z_1Z_2+Z_2Z_3)-h_x\sum_{i=1}^3 X_i-h_z\sum_{i=1}^3 Z_i,
\qquad J=1.
\]

The sampler is Gaussian KMS v1: local XYZ seeds normalized by sqrt(3n), the fixed Gaussian thermal filter, and the associated coherent correction. Its formula and rationale are in [SAMPLER_CHOICE.md](SAMPLER_CHOICE.md). The numerical jumps are rebuilt from H and beta for each example. The selected prescription is a reference choice, not a proven fastest sampler.

The teacher seeks a small actual relaxation time

\[
t_\epsilon(p,\theta)=\inf\{t\ge0:
\tfrac12\|e^{t\mathcal L_p}(|\psi(\theta)\rangle\langle\psi(\theta)|)
-\sigma_p\|_1\le\epsilon\},\qquad \epsilon=0.01.
\]

The target is the best-found angle, with the achieved time stored separately. There is no additional variable initial-state input. Changing the initial state leaves this instance's generator and spectral gap unchanged.

## Domain and split

| Input | Range or sampled values |
|---|---|
| h_x/J | [0.2, 1.0] |
| h_z/J | [0.1, 0.3] |
| beta J | {0.75, 1.0, 1.25, 1.5} |

Ninety-six field pairs are drawn with a seeded Latin-hypercube design. Each field pair has all four temperatures.

| Split | Field pairs | Examples |
|---|---:|---:|
| Training | 64 | 256 |
| Validation | 16 | 64 |
| Test | 16 | 64 |
| Total | 96 | 384 |

All temperatures of a field pair remain in one split. Physical field pairs, not just group names, were checked for overlap. The separate 16-case development pilot contains eight box corners and eight interior points, with no field-pair overlap with the final dataset. The pilot is not final test data.

This split tests predictions at unseen field pairs at the four sampled temperatures. It does not, by itself, test interpolation at other temperatures or transfer to other system sizes.

## Teacher generation and acceptance

Each instance is built once. Its Gibbs state, generator and Hermitian reference representation are checked numerically. The angle search uses full-period grids with 360 and 720 intervals, refinement of every detected local minimum including the periodic seam, and explicit simple/physical candidates. Candidates found by a previous scan are retained if they remain better. Angles are wrapped into [-pi, pi).

Acceptance requires agreement of successive teacher times within 1e-4 times max(1,t), successful refinements, and the stated numerical validity checks. A failed agreement would trigger a 1440-interval scan; no instance required it. Minima within 1% of the best achieved time and sampled time curves are retained for future ambiguity analysis.

The final state is checked using a matrix exponential of the original unsymmetrized Liouvillian at the reported threshold and nearby times. This check tests agreement with spectral evolution, trace distance, trace preservation, Hermiticity and positivity. Numerical checks do not constitute interval-arithmetic proofs or a global-optimization certificate.

All 16 pilot cases and all 384 final examples were accepted. No rejected records remain. The final dataset took approximately 97.7 seconds to generate locally with two workers and one BLAS thread per worker; this is an observation for this environment, not a scaling estimate.

Numerical maxima over the 384 final examples:

| Diagnostic | Maximum observed |
|---|---:|
| Frobenius error, direct versus spectral state evolution | 2.18e-15 |
| Absolute trace-distance residual at threshold | 2.00e-12 |
| Absolute teacher-time difference between angle-grid audits | 1.13e-6 |
| Generator-construction error relative to the resolved gap | 2.38e-14 |

Four training/validation records have the optional `winner_is_refined_minimum` flag set to false: `train_h013_b02`, `train_h013_b03`, `train_h022_b03`, and `validation_h008_b03`. They retain a slightly better evaluated candidate while a successful refined solution is approximately 1e-9–1e-8 radians away; the corresponding time difference is approximately 1e-7–1e-6. This fails the flag's stricter matching predicate but passes the documented teacher-quality tolerance. The original metadata are preserved.

An independent read-only audit verified exact correspondence between the frozen design, JSONL records and NPZ labels; group separation; all source/export hashes; finite curves; and acceptance diagnostics. All 40 tests present at data generation passed; subsequent model/comparison stages expand the passing suite to 79 tests.

## Files and schema

The ready data are in [data/shared_ry_n3_v1](../../data/shared_ry_n3_v1). The development pilot is in [data/teacher_pilot_v1](../../data/teacher_pilot_v1).

Each split has a compressed NPZ and readable CSV. The NPZ fields are:

| Field | Shape and type | Meaning |
|---|---|---|
| `features` | (N,3), float64 | h_x/J, h_z/J, beta J, in this order |
| `theta` | (N,), float64 | Best-found shared angle in radians |
| `teacher_time` | (N,), float64 | Achieved t_epsilon at that angle |
| `id` | (N,), Unicode | Unique example ID |
| `group_id` | (N,), Unicode | Shared Hamiltonian field-pair ID |

The CSV uses corresponding columns `id, group_id, hx_over_J, hz_over_J, beta_J, theta_radians, teacher_time`. Full per-instance metadata, alternative minima, baseline times, numerical diagnostics and generation timings are in `instances.jsonl`. The sampled curves are in `teacher_curves.npz`; resumable source records are in `records/`.

The manifest embeds the frozen configuration, environment, source fingerprints and exported artifact hashes. The configuration SHA-256 is `2b0b1582ed9169f062e7f0e1c8971bda2afc05737cc1cba0e3bf22fd0e955af1`. `design.json` fixes the inputs and split assignment, `audit.json` records the packaging audit, and `rejected.jsonl` is empty. The manifest's `nn_trained: false` records the historical data-generation stage; current model status belongs to the separate run manifest. Reproduction and loading examples are in [README.md](README.md).

## Intended use and limits

The completed protocol trained only on the training split and used validation for checkpoint/model choices. RBF interpolation and simple-rule selections were also frozen using validation before the final test was evaluated. No test performance comparison was used for these selections. This test set is now observed; further model or protocol changes informed by its results require new held-out data for a fresh final assessment.

The first use is assisted supervised learning: numerical optimization supplies angle labels, and a small MLP predicts them from the three parameters. The completed run used a periodic loss and selected checkpoints by actual validation relaxation-time ratios. On the reserved 64 examples, the NN's mean time ratio to the teacher is 1.00788 versus 1.00100 for the validation-selected RBF. Thus the data support accurate prediction of this control, but the current NN provides no accuracy advantage over interpolation. The full comparison, preparation-resource distinctions and uncertainty limits are recorded in the final-test report.

The initial 256 training examples are a starting budget, not a guarantee of sufficient data. Nested learning curves over 16, 32 and 64 training field pairs can guide later additions. The observed generalization concerns 16 new field pairs at four previously sampled temperatures and n=3. It establishes neither novelty, large-system performance nor net quantum resource savings. Label generation and global-state validation remain exponentially costly in the dense reference approach.
