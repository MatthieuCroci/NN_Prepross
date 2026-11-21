# First local NN: implementation, training and validation

Training completed 13 November 2026. **A 353-parameter neural network was trained locally and selected using validation. Its subsequent frozen test is also complete: the NN generalizes well to the reserved field pairs, but cubic RBF interpolation is more accurate.** This document preserves the training/validation record; the comparison is reported in [FINAL_TEST.md](FINAL_TEST.md).

## What the network does

The inputs, in order, are (h_x/J, h_z/J, beta J). The output is one unrestricted angle in radians, preparing [Ry(theta)|0>] on each of three qubits. The open Ising chain, Gaussian KMS sampler, local XYZ proposals and trace-distance tolerance epsilon=0.01 are fixed to the teacher-data specification.

The model body is the `self.network` sequence inside `SharedAngleMLP` in [warmstart/model.py](../../warmstart/model.py):

```python
nn.Linear(3, 16)
nn.Tanh()
nn.Linear(16, 16)
nn.Tanh()
nn.Linear(16, 1)
```

The implementation uses float64 on CPU. Fixed domain bounds are stored with the weights, and the forward method first maps physical inputs into [-1,1]. The 353 trainable numbers are the layer weights and biases; normalization bounds are fixed buffers. No spectrum, density matrix or eigensolver is needed for prediction. Inputs outside the recorded parameter domain are rejected rather than silently extrapolated.

The selected trained weights and metadata are in [runs/shared_ry_mlp_n3_v1/best.pt](../../runs/shared_ry_mlp_n3_v1/best.pt). The Python class defines the architecture; this checkpoint supplies its learned numerical values.

## Training process

1. Validate dataset hashes, conventions and split integrity. Load 256 training examples and 64 validation examples; the latter belong to 16 distinct field-pair groups.
2. Initialize the model randomly, separately for seeds 11, 23 and 47.
3. Shuffle training examples each epoch. For each batch of 32, predict angles and compute the circular teacher-imitation loss.
4. Backpropagate that loss and apply an Adam update, with learning rate 0.001 and zero weight decay.
5. At epoch zero and every 50 epochs, evaluate all validation predictions using the fixed physical simulator.
6. Retain the checkpoint with the smallest mean convergence-time ratio t_NN/t_teacher. Exact ties retain the earlier checkpoint. Run each initialization for 2000 epochs, then choose the seed winner by the same validation criterion.
7. Reload the selected weights and verify all validation predictions independently with a matrix exponential of the original Lindbladian.

The training loss is

\[
\ell(w)=\frac1N\sum_i [1-\cos(f_w(p_i)-\theta_i^\star)].
\]

It is implemented as 2 sin²((prediction-target)/2) for numerical stability. This is equivalent to the displayed periodic loss. Gradients are taken through the network and loss, not through the simulator. The convergence time remains the success criterion and the checkpoint-selection criterion. The teacher's angle targets already encode its optimization of that physical objective.

Model evaluation calls follow the standard [PyTorch training workflow](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html). Checkpoints store state dictionaries with metadata and are loaded using `weights_only=True`, following [PyTorch's checkpoint guidance](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html).

## Validation results

The full three-seed run took **22.31 seconds** on the current CPU environment, including repeated physical validation and the selected-model direct-generator check. Training updates themselves took about 4.3–4.7 seconds per seed. These are measured timings for this small experiment, not a scaling estimate.

Each row below reports the best validation-selected checkpoint for that seed:

| Seed | Selected epoch | Mean t_NN/t_teacher | Median | 90th percentile | Maximum |
|---|---:|---:|---:|---:|---:|
| 11 | 1300 | 1.004385 | 1.001292 | 1.010228 | 1.038394 |
| 23 | 1950 | 1.005010 | 1.001443 | 1.013646 | 1.047004 |
| 47 | 1850 | 1.004602 | 1.001661 | 1.012707 | 1.034177 |

The selected model is **seed 11, epoch 1300**. Its mean per-instance time overhead relative to the teacher is **0.438%**, the median overhead is **0.129%**, the 90th percentile is **1.023%**, and the worst is **3.839%**. Mean absolute circular angle error is **0.003220 radians**. This passes the provisional validation targets of median ratio <=1.05 and 90th-percentile ratio <=1.15.

The final epoch was not the best checkpoint. For seed 11, epoch 2000 had mean ratio 1.007659, while the selected epoch 1300 had 1.004385. Keeping the best physical-validation checkpoint avoids assuming that longer training or a smaller training angle loss always improves convergence time.

All 64 selected predictions passed the direct-generator check. The maximum absolute trace-distance threshold residual was 8.49e-13, and the maximum Frobenius discrepancy between spectral and direct evolution was 2.30e-15. No prediction substantially beat its teacher time, so no teacher re-search was triggered.

All **58 automated software/numerical tests present at the training stage passed**. Its independent audit verified source/config/artifact hashes, the checkpoint-selection arithmetic, exact reproducibility of saved validation predictions on reload, and absence of final-test prediction artifacts at that stage. The later comparison expands the passing suite to 79 tests and writes its outputs in a separate run directory.

![Training and validation curves](../../results/shared_ry_mlp_n3_v1/training_curves.png)

The left panel shows teacher-angle losses, the middle panel shows physical validation during training, and the right panel compares the selected predictions with validation teacher angles. All three seeds used the same fixed architecture and training budget.

These training results show close teacher imitation on the validation groups. Validation was used repeatedly for checkpoint and seed selection, so it is not an unbiased final test. The subsequent frozen test confirms accurate prediction on new field pairs, while favoring RBF interpolation over this NN. Neither stage establishes a net quantum resource advantage or transfer to larger n.

## Created files and their roles

| File | Role |
|---|---|
| [warmstart/model.py](../../warmstart/model.py) | Model body, fixed normalization, periodic loss, checkpoint loading, and prediction |
| [warmstart/train.py](../../warmstart/train.py) | Training loop, minibatch updates, validation scheduling, checkpoint selection, and provenance |
| [warmstart/evaluate.py](../../warmstart/evaluate.py) | Cached reference dynamics, actual convergence times, and independent original-generator checks |
| [warmstart/plot_training.py](../../warmstart/plot_training.py) | Draws the training/validation figure from saved run artifacts |
| [configs/train_v1.json](../../configs/train_v1.json) | Frozen settings for this first training run, separate from the frozen teacher-generation config |
| [tests/test_model.py](../../tests/test_model.py) | Model, periodic loss/gradient, normalization and checkpoint round-trip checks |
| [tests/test_evaluate.py](../../tests/test_evaluate.py) | Physical evaluation, periodicity, changed-sampler rejection and independent-check failure detection |
| [tests/test_train.py](../../tests/test_train.py) | Short integration run checking reproducibility and physical checkpoint selection |
| [FIRST_NN.md](FIRST_NN.md) | This walkthrough and result record |

The run directory [runs/shared_ry_mlp_n3_v1](../../runs/shared_ry_mlp_n3_v1) contains:

- `best.pt`: selected trained model, ready for prediction.
- `config.json` and `manifest.json`: settings, environment, source/data fingerprints and run-artifact hashes.
- `summary.json`: all seed results and the winner.
- `selected_validation_physics_check.json`: independent checks for every validation prediction.
- `seed_11/`, `seed_23/`, `seed_47/`: each seed's best and final checkpoints, scored-epoch history, summary and per-instance validation predictions.

The separate [results/shared_ry_mlp_n3_v1](../../results/shared_ry_mlp_n3_v1) folder holds PNG/PDF figures. The existing living brief, README, training plan and dataset card were updated. The four fingerprinted teacher/data modules and the original data-generation configuration remain unchanged. The training manifest's `test_evaluated: false` and pending-test status preserve the historical training stage; current test status is recorded separately in [runs/shared_ry_test_v1](../../runs/shared_ry_test_v1).

## Use the trained model

Run this from the project folder:

```python
import numpy as np
from warmstart.model import load_model, predict_angles

model, metadata = load_model("runs/shared_ry_mlp_n3_v1/best.pt")
parameters = np.array([[0.6, 0.2, 1.0]])  # hx/J, hz/J, beta*J
theta = predict_angles(model, parameters)[0]
print(theta)  # approximately 1.1154017305 radians
```

The example was run successfully without importing the physics module. It demonstrates prediction, not an independent convergence-time test at that point.

To reproduce the workflow:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -m warmstart.train --config configs/train_v1.json
python3 -m warmstart.plot_training --run runs/shared_ry_mlp_n3_v1
```

The training command intentionally refuses to overwrite an existing run. For a new reproduction, copy the training configuration to a new file and give it a new `output_directory` under `runs/`; preserve the original configuration and outputs. No extra package installation was needed.

## Completed testing stage

The unchanged seed-11/epoch-1300 checkpoint was evaluated on the 64 reserved examples: 16 new field-pair groups at the same four temperatures. Interpolators fitted only the 256 training examples. Validation selected cubic RBF with smoothing 1e-4 and selected field alignment as the best shared, pure and overall simple preparation rule. Those choices and their hash were saved before test prediction.

| Frozen predictor | Mean t/t_teacher | Median | 90th percentile | Maximum |
|---|---:|---:|---:|---:|
| NN | 1.007877 | 1.002204 | 1.016347 | 1.110810 |
| Selected cubic RBF | 1.001005 | 1.000045 | 1.003917 | 1.008263 |

RBF is faster on 59 examples, the NN on four, with one numerical tie. The NN beats the validation-selected field-aligned rule on all 64 examples, with geometric-mean Lindbladian evolution-time speedup 2.47 and an exploratory whole-field-group bootstrap interval [2.18, 2.82]. This supports useful parameter-dependent preparation, but it does not establish that an NN is preferable to interpolation. Mixed-state competitors have distinct preparation resources; none of these time comparisons alone establishes net quantum resource savings.

All 832 original-generator state checks passed. An independent read-only audit reproduced the metrics, paired statistics and grouped-bootstrap intervals from saved arrays, verified frozen selections and hashes, and checked all 512 simple-baseline times against the original dataset records. No NN retraining or test-dependent retuning occurred. Full method results, inference timings, uncertainty limits and files are in [FINAL_TEST.md](FINAL_TEST.md).

New temperatures between the sampled nodes and larger spin counts remain separate generalization experiments. The final test is now observed: model or protocol changes informed by these results require fresh held-out data for a new final assessment.
