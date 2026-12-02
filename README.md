# Neural warm starts for Gibbs relaxation

This project trains a neural network to propose an initial quantum state that reaches a chosen accuracy sooner under a Gibbs sampler. The current mixed-size model predicts one $R_y$ rotation per spin of an open Ising chain. It was trained at $\beta=0.75$ on sizes through $n=20$.

- [Research TODO](TODO.md) tracks the goals, evidence, and next calculations.
- [Training through 20 qubits](docs/TRAINING_20_QUBITS.md) covers data generation, both training stages, checkpoint selection, and proposed late-time objectives.
- The open 2D Ising experiments test [warm-to-cold transfer](results/square_ising_transfer_v1/README.md) and [cold four- to six-spin transfer](results/cold_square_size_transfer_v1/README.md) using exact finite-lattice CKG evolution.
- [Historical reports](docs/history/) archive the original experiment notes. [Mixed-size NN results](docs/history/MIXED_SIZE_NN.md) records the original evaluation.

## Repository map

| Path | Contents |
|---|---|
| [main.py](main.py) | Frozen checkpoint inference and training entry points |
| [warmstart/](warmstart/) | Quantum samplers, training, patch methods, exact dynamics, and tensor-network experiments |
| [classical_ising/](classical_ising/) | Classical heat-bath simulator and warm-start experiments |
| [configs/](configs/), [examples/](examples/), [tests/](tests/) | Experiment inputs and numerical and software checks |
| [data/](data/), [datasets/](datasets/), [runs/](runs/) | Training records, splits, metrics, and model checkpoints |
| [results/](results/) | Saved figures, time series, and experiment outputs |
| [experiments/](experiments/) | Standalone research experiments |

## Run locally

The core code uses Python, NumPy, SciPy, PyTorch, and Matplotlib. [requirements-tested.txt](requirements-tested.txt) records the original experiment environment. Use Quimb with the simulation dependency for tensor-network runs.

```sh
git clone git@github.com:MatthieuCroci/NN_Prepross.git
cd NN_Prepross
python3 -m pip install numpy scipy torch matplotlib
python3 main.py predict --n 20 --hx 0.6 --hz 0.2 --json
```

The repository pins two simulation dependencies. The `gibbs_state_prep` checkout uses the Hazerank repository over SSH and requires access to that repository. Use its exact solver or full-chain tensor-network implementation when verifying the quantum benchmarks. The classical simulator uses the pinned CRNToolkit checkout.

```sh
git submodule update --init gibbs_state_prep third_party/CRNToolkit
python3 -m pip install quimb
```

## Experiment records

- [Full-chain validation pilot](results/full_chain_validation_pilot_v1/) covers exact small-chain points for the size and temperature comparisons.
- [Convergence at 20 spins](results/mixed_nn_n20_tn_v1/) and [transfer to 40 spins](results/mixed_nn_n40_tn_v1/) use a full-chain density tensor network with five-spin generator support.
- [Patch sweeps through 20 spins and $\beta=2.5$](results/mixed_nn_patch_sweeps_v2/) use bounded patches. Their size curves measure error relative to each patch’s own Gibbs expectations.
- [Exact late-angle tests](results/late_angle_exact_v1/) and [five- versus seven-spin probes](results/shared_shift_n8_width_v1/) record the slow-mode and shared-shift tests.

Reproduce the exact pilot in a new results directory.

```sh
python3 -m warmstart.mixed_nn.full_chain_validation_pilot --out results/full_chain_validation_pilot_v2
```

The import preserves split, checkpoint, and result records as generated. Some historical manifests record absolute paths and source hashes from the original run. The training guide describes fresh reproduction. Regenerable operator caches under `datasets/*/cache/` and `results/*/cache/` remain in the original workspace. The legacy four-spin export `data/edge_bulk_n4_v2/instances.jsonl.gz` is compressed for Git. Restore its original byte stream for the old loader with:

```sh
gzip -dc data/edge_bulk_n4_v2/instances.jsonl.gz > data/edge_bulk_n4_v2/instances.jsonl
```
