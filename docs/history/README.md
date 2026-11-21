# Learned initial states for Lindbladian relaxation

**Latest experiment: mixed-size NN through twenty spins, 14 November 2026.** The 74,817-parameter shared-chain model completed assisted and differentiable 3/4-reward training on n=6,8,12,16,20 at beta=0.75, using 224 training and 40 validation Hamiltonians. On 64 fresh tests, its n20 loss is only 0.323% above the finite-budget patch optimizer on average, and it beats RBF loss on all 16 n20 cases. Actual convergence tells a more limited story: RBF is faster on seven of eight n8 cases, with a 1.92% mean paired NN slowdown. The NN beats field alignment on 15/16 small-system cases, with 49.36% mean paired time reduction. All 144 production trajectories and 23 focused tests pass. The provenance/metric audit and all six independent complex physical replays passed. Full results, measured costs, code map and limitations are in [MIXED_SIZE_NN.md](MIXED_SIZE_NN.md).

**New n20 diagnostic, 14 November:** frozen local-relaxation curves compare the NN with 256 random product preparations, maximally mixed and all-zero states across four reserved cases. The NN reaches local RMS error 0.01 by t=3--5.25; none of those baselines reaches it by t=8. This is approximate local relaxation, not a global convergence certificate. [Plots, checks and caveats](MIXED_SIZE_NN.md#frozen-n20-local-relaxation-curves-14-november-2026).

Use the latest trained model from this folder:

```sh
python3 main.py
python3 main.py interactive
python3 main.py predict --input examples/mixed_nn_site_fields.json --json
```

Edit `DEFAULT_INPUT` in [main.py](../../main.py) for the no-argument example. The network body is [model.py](../../warmstart/mixed_nn/model.py); its weights are [selected.pt](../../runs/mixed_nn_v1/selected.pt). Prediction needs the checkpoint, not the large physical caches.

**Previous experiment: frozen six-to-eight-qubit transfer, completed 13 November 2026.** No weights, normalization or NN predictions were retrained or refined. On 32 fresh eight-spin Hamiltonians at beta=0.75, the NN is 35.57% faster than field alignment on average across cases and beats it on 30/32. However, it is 27.88% slower than eight-spin patch optimization and 22.92% slower than a patch-optimized shared angle, losing both comparisons on all 32. This is useful partial transfer, not retention of the six-spin model's accuracy against optimized controls. All 288 production trajectories pass; the complete tables, costs, verification and recommended mixed-size training step are in [EIGHT_QUBIT_TRANSFER.md](EIGHT_QUBIT_TRANSFER.md).

**Previous experiment: six-qubit NN, completed and independently audited 13 November 2026.** A 10,561-parameter shared-chain model predicts six independent Ry angles at beta=0.75. Three seeds used 512 training examples, assisted warmup and differentiable 3/4-reward refinement; 64 validation examples selected the checkpoint. On 64 untouched test Hamiltonians the NN beats validation-selected RBF interpolation on 51 cases, loses on 12 and ties on one, with a small mean per-case time reduction of 0.436%. Mean reduction versus field alignment is 44.86%, but three cases are worse, by up to 8.55%; the gain over a patch-optimized shared angle is only 0.947%. Training and checkpoint validation took 23.17 minutes. All 22 focused tests, 576 final trajectories and both audits pass. That experiment did not test size transfer; see the follow-up above. See [SIX_QUBIT_NN.md](SIX_QUBIT_NN.md) for its results, costs, figures, model use and file map.

**Previous experiment: continuous-angle stress test, completed and independently audited 13 November 2026.** Optimizing independent Ry angles with the 3/4 reward on six fresh six-spin and four fresh eight-spin Hamiltonians improves actual convergence over field alignment and mean field on all ten cases. Mean time excess versus an independent full-system observable-loss optimizer is 1.15% at n=6 and 5.31% at n=8; the worst is 7.86%. All 80 patch endpoints improve over their own starts, but all 80 search paths contain small late steps where patch loss decreases while full loss increases. The patch reward is useful and measurably biased. All 160 optimizers converge; 170 direct trajectories and eleven focused tests pass. Eight-spin patch setup plus eight-start search costs median 3.75 seconds, with full-system validation separately costing about 71 seconds per Hamiltonian. That study motivated the now-completed NN experiment above; large-n accuracy remains open. See [ANGLE_STRESS_STUDY.md](ANGLE_STRESS_STUDY.md) for its complete results, figure, protocol and `warmstart/angle_study/` file map.

**Previous experiment: larger thermal regions and Krylov dynamics, completed and independently audited 13 November 2026.** Matrix-free Lanczos reproduces the spectral patch features within 1.4e-10 and reduces six-spin buffer-two dynamic setup from about 10.9 seconds to 0.17 seconds. The three-neighbor dynamics/four-neighbor thermal method has 2.01% mean time excess versus the exact-reward choice on eight fresh six-spin cases, with a remaining 16.06% worst case. Two full-system eight-spin checks give time excesses 0% and 2.65%. A paired 20-spin run takes about 33.1 seconds to set up and 0.100 seconds per 128 candidate states, storing about 134 MiB of evolved operators. Large-chain ranking accuracy is not established. No NN was trained. See [KRYLOV_PATCH_STUDY.md](KRYLOV_PATCH_STUDY.md) for the full comparison, numerical qualifications, figures and new `warmstart/krylov_patch/` file map.

**Previous experiment: buffered patches at beta=0.75, completed and independently audited 13 November 2026.** On 24 fresh four-to-six-spin Hamiltonians, the exactly evaluated observable reward remains useful, but the tested finite patches do not reliably preserve the best state choices. One-neighbor patches run cheaply through 40 spins; their accuracy fails already on the small exact comparisons. Two-neighbor patches improve accuracy but still fail the preset criteria and have substantially more expensive dense setup. No NN was trained. See [PATCH_STUDY.md](PATCH_STUDY.md) for results, costs, error diagnosis, verification and the new `warmstart/patch_study/` file map. The current direction retains the finite-time observable reward and drops early-velocity rewards/progressive screening.

**Previous experiment: short-time reward validation, completed 13 November 2026.** Twelve local rewards were compared on 96 new four-qubit instances before training another NN. Reusable evolved observables reduce repeated feature-evaluation cost by about 3.1 times. The selected reward works well on the warmer sampled regime but has substantial colder-regime errors; progressive screening preserves the near-best candidates in this sample. See [REWARD_STUDY.md](REWARD_STUDY.md) for the full comparison, independent audit, figure and new `warmstart/reward_study/` file map. No new NN was trained in this study.

The **four-qubit, two-angle NN has completed its frozen final test**. On 64 reserved examples its mean convergence-time ratio to the numerical teacher is 1.01687; validation-selected cubic RBF interpolation achieves 1.00425 and is faster on 59 cases, with four NN wins and one tie. The NN beats the selected field-aligned baseline on all 64 cases, but its average time saving over the optimized shared-angle reference is only 0.204% (34 wins, 30 losses). See [FOUR_QUBIT_TEST.md](FOUR_QUBIT_TEST.md) for the full table, numerical teacher qualifications and interpretation.

The implementation is in `warmstart/edge_bulk/`, final specification in `configs/edge_bulk_n4_v2.json`, and selected weights in `runs/edge_bulk_n4_v2/best.pt`. The ready dataset contains 256 training, 64 validation and 64 test examples. See [FOUR_QUBIT_NN.md](FOUR_QUBIT_NN.md) for the physical task, complete file map, inference example, results and numerical qualifications. The material below records the completed three-qubit experiment.

The first 353-parameter NN has completed its frozen test evaluation. It predicts one shared Ry preparation angle for a three-qubit Ising chain from its fields and temperature. On 64 held-out examples, its mean relaxation-time ratio to the teacher is 1.00788; the validation-selected cubic RBF interpolator is better at 1.00100 and wins on 59 examples, with four NN wins and one numerical tie. The NN transfers well to these new field pairs, but this experiment establishes no NN advantage over interpolation. See [FINAL_TEST.md](FINAL_TEST.md) for the comparison and [FIRST_NN.md](FIRST_NN.md) for training.

The underlying dataset remains fixed: 256 training, 64 validation and 64 test examples, plus a separate 16-case development pilot.

Use [DATASET_CARD.md](DATASET_CARD.md) for the exact dataset and its limits, [SAMPLER_CHOICE.md](SAMPLER_CHOICE.md) for the chosen jump/filter prescription, and [TRAINING_PLAN.md](TRAINING_PLAN.md) for the learning protocol and remaining evaluation. [PROJECT_BRIEF.md](PROJECT_BRIEF.md) records the evolving research intent; [FIRST_BENCHMARK.md](FIRST_BENCHMARK.md) records the earlier six-instance feasibility experiment.

## File organization

```text
configs/pilot_v1.json          frozen data-generation settings
configs/train_v1.json          first training and selection settings
configs/test_v1.json           frozen final-test comparison protocol
warmstart/
    physics.py                Ising model, Gibbs sampler, reference evolution
    teacher.py                periodic angle search and independent label checks
    generate_data.py          deterministic designs, resumable generation, export
    data.py                   validated loading, normalization, dataset audit
    model.py                  353-parameter MLP, circular loss, inference
    train.py                  seeded training and physical checkpoint selection
    evaluate.py               cached reference evaluation of predicted angles
    interpolation.py          circular RBF, linear and nearest predictors
    comparison_states.py      fixed physical preparation baselines
    benchmark_test.py         validation selection and frozen test comparison
data/
    teacher_pilot_v1/         separate 16-case development pilot
    shared_ry_n3_v1/          final train / validation / test dataset
tests/                       physics, data, model and evaluation checks
results/                     original benchmark results and figures
runs/shared_ry_mlp_n3_v1/     checkpoints, histories, validation predictions/audits
runs/shared_ry_test_v1/       frozen selections, test predictions and comparisons
requirements-tested.txt      versions observed in the working environment
```

Physics, teacher generation, data access, model and training are separate modules. Model inference uses the input triple and saved weights; the dense reference evaluator is used offline for validation, not inside the prediction pipeline.

The existing root-level benchmark scripts remain available for reproducibility. `warm_start.py` is a compatibility import for the maintained implementation in `warmstart/physics.py`. `torch_objective.py` retains the earlier differentiable spectral diagnostic; it is not the current teacher objective, because the first benchmark found that it can poorly predict actual relaxation time.

## Local workflow

Python is the common language. NumPy and SciPy perform dense reference physics and teacher optimization; PyTorch implements the NN and training; Matplotlib plots benchmark results. The first three-seed CPU training run, including physical validation and final numerical checks, took approximately 22.3 seconds in this environment. This observed cost is not a scaling estimate.

You can direct the project from the current Codex chat. VS Code is optional: open this same folder to inspect or edit the same files. There is no need to copy the project or move the conversation into an editor. Commands below run from this directory.

No package was installed or upgraded during data generation. `requirements-tested.txt` records the observed local package versions; this is an environment record, not a newly tested installation recipe.

## Checks and reproducible generation

```sh
python3 -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -m warmstart.generate_data --stage pilot --workers 2
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -m warmstart.generate_data --stage dataset --workers 2
```

The complete suite now has 153 passing tests, including the original 79 checks and the new four-qubit training, numerical-refinement and final-evaluation tests. The generator resumes matching cached records; it refuses to reuse a directory whose configuration, design or source fingerprints differ. The ready manifests record the exact configuration and environment, source fingerprints, and exported artifact hashes. Re-running with cached records updates the generation timing for that invocation; it does not benchmark fresh generation.

A changed physical task requires a new versioned dataset and validation. Do not silently overwrite the v1 settings or reinterpret its labels.

## Load the training data

```python
from pathlib import Path
import json
from warmstart.data import audit_dataset, load_split, normalize_features

folder = Path("data/shared_ry_n3_v1")
audit = audit_dataset(folder)
training = load_split(folder, "train")
config = json.loads((folder / "manifest.json").read_text())["config"]

x = normalize_features(training["features"], config["input_bounds"])
y = training["theta"]
# x.shape == (256, 3); y.shape == (256,)
```

Input columns have the fixed order `hx_over_J, hz_over_J, beta_J`. Normalization uses the prescribed physical bounds, mapping them to [-1, 1]; it does not fit statistics on validation/test data.

## Use the trained model

```python
import numpy as np
from warmstart.model import load_model, predict_angles

model, metadata = load_model("runs/shared_ry_mlp_n3_v1/best.pt")
theta = predict_angles(model, np.array([[0.6, 0.2, 1.0]]))
```

Pass physical input values to `predict_angles`: the model performs normalization internally. The output is one angle in radians, applied as the same Ry rotation on all three qubits. Inputs outside the declared domain are rejected.

The training entry point is `python3 -m warmstart.train --config configs/train_v1.json`. It preserves existing runs by refusing an existing output directory. To reproduce the experiment, copy the training configuration and choose a new output-directory version. The frozen data-generation configuration and dataset need no changes. The selected weights are seed 11, epoch 1300; all three 2000-epoch runs and their checkpoint histories are retained. Those same weights were used unchanged in the completed final test.

The comparison entry point is `python3 -m warmstart.benchmark_test --config configs/test_v1.json`; reproduction also requires a copied configuration with a new output-directory version. Its interpolators fit only the training split, and RBF/simple-rule selections are saved from validation before test prediction. Details and the completed outputs are in [FINAL_TEST.md](FINAL_TEST.md).

## Dataset artifacts

| File | Purpose |
|---|---|
| `train.npz`, `validation.npz`, `test.npz` | Numeric arrays ready for a training loader |
| Corresponding `.csv` files | Human-readable rows with parameters, angle, achieved time and IDs |
| `instances.jsonl` | Complete per-instance diagnostics, baselines, alternative minima and provenance |
| `teacher_curves.npz` | Sampled angle/time curves |
| `records/<id>.json` | Resumable per-instance source records |
| `manifest.json`, `design.json`, `audit.json` | Configuration, grouped split design, fingerprints and packaging audit |
| `rejected.jsonl` | Rejection log; empty for this dataset |

Each NPZ contains `features` (N by 3 float64), `theta` (N float64, radians in [-pi, pi)), `teacher_time` (N float64), and Unicode arrays `id` and `group_id`. Loading uses `allow_pickle=False`.

All four temperatures for a Hamiltonian field pair stay in the same split. The final test has now been evaluated with frozen models and comparisons; its results were not used to select them. It contains 16 new field pairs at the same four temperature nodes, not new temperatures or system sizes. Further model changes informed by these results require a fresh final test.

## Numerical and scientific scope

Energy units have J=1. The chosen proposal normalization is Pauli / sqrt(3n), which does not fix the filtered total rate. Reference calculations use float64/complex128 and C-order vectorization in the energy basis. Each teacher minimizes the actual trace-distance hitting time at epsilon=0.01 within the shared-Ry ansatz, using a full-circle scan and refinement. The labels are numerically checked best-found controls, not certified global optima.

The NN closely imitates the numerical teacher on validation and the reserved test set. The validation-selected RBF achieves lower test relaxation times; the NN does not outperform this simpler predictor. Against the validation-selected field-aligned rule, the NN is faster on all 64 test examples, with a geometric-mean speedup of 2.47 in Lindbladian evolution time. An independent audit reproduced metrics and grouped-bootstrap intervals, checked provenance, and confirmed all 832 direct-generator checks. These results support this fixed-size control task; they establish neither scalability, novelty nor net quantum resource savings.

## Reproduce the earlier control benchmark

```sh
python3 validate_reference.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 run_benchmark.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 check_benchmark_robustness.py
python3 plot_benchmark.py
```

These scripts write the reference diagnostics, original six-case optimization results, adaptive robustness checks, and PNG/PDF figures under `results/`. They are separate from the new grouped teacher dataset.
