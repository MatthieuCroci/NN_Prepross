# Classical Ising driver

This driver uses the Gillespie direct method from the separate CRNToolkit clone
in `third_party/CRNToolkit`. The pilot used upstream commit
`42312a4cd838456111c11f764ed6166183d6811f`.
Run the commands below from the project root with NumPy and SciPy available.

```sh
python3 -m classical_ising.driver --n 100 --J 1 --h 0.2 --beta 0.75 \
    --initial random --time 32 --trajectories 256 --output results/ising_run.npz
```

The default chain has open ends. For nonuniform couplings or fields, pass
`--input parameters.json` in place of the four Hamiltonian flags. For example:

```json
{"couplings": [1.0, 0.9], "fields": [0.15, 0.16, 0.23], "beta": 0.75}
```

`--initial` accepts `up`, `down`, `random` (independent fair spins), or
`gibbs` (an independent equilibrium draw per trajectory via the exact chain
recursion). The optional NPZ contains `spins[trajectory,time,site]` in
\(\{-1,+1\}\), the sample times, event counts and input parameters. The command
prints the final ensemble energy and magnetization per spin and their thermal
reference values.

To supply your own initial configurations:

```python
from classical_ising.driver import IsingChain

chain = IsingChain(couplings=[1.0, 0.9], fields=[0.15, 0.16, 0.23], beta=0.75)
paths = chain.simulate([[1, 1, -1], [-1, 1, 1]], [0, 1, 4, 8], seed=123)
print(paths.spins.shape)  # (2, 4, 3)
```

The update at site \(i\) has rate
\((2/3)\exp[-(\beta\Delta E_i)^2/4-\beta\Delta E_i/2]\), where
\(\Delta E_i\) is the energy cost of the flip. CRNToolkit performs timing and
event selection. Two mutually exclusive events encode the two flip directions
at each site.

```sh
python3 -m classical_ising.benchmark
```

The benchmark first enumerates the full generator and Gibbs probabilities at
four and six spins. It checks the CRNToolkit rates and the transfer recursion
against that reference. Then it checks the empirical distribution at each
sampled time against the exact master-equation solution. The thresholds account
for finite sampling with a bounded differences inequality and a joint 1%
probability bound over the checks under correct simulation.

At 50 and 100 spins, the benchmark reports sample means and standard errors
for energy per spin, mean magnetization and mean nearest-neighbor correlation.
It compares these with exact Gibbs expectations from the linear-time chain
recursion. The Gibbs initialization serves as a stationary control. The large
chain report measures relaxation of the listed observables.

Outputs go to `results/classical_ising_v1/exact.json` and
`results/classical_ising_v1/scaling.json`. Pass `--outdir` to keep a separate
run, or use `--stage exact` / `--stage large` to rerun one part.

## Learned product starts using patches

`model.py` defines the shared 6,369-parameter network. Its input tensors are
`fields[B,n]` and `couplings[B,n-1]`. Its output is `p_up[B,n]`, one initial
Bernoulli probability per site. `patches.py` uses the same Gaussian rates as
the driver and propagates observables on open subchains. It caches the
propagated observable for each possible patch configuration, so the score and
its derivative can be computed without drawing spins. `learning.py` contains
the product baselines, four-start probability optimizer and differentiable loss.

Run from the project root:

```sh
# Evaluate the saved checkpoint across n=20, 50 and 100.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 -m classical_ising.nn_experiment --stage evaluate

# Regenerate the table and plots from the stored evaluation.
python3 -m classical_ising.nn_experiment --stage report

# Repeat the full experiment in a new folder.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 -m classical_ising.nn_experiment --run results/classical_ising_nn_repeat \
  --teacher-budget 80
```

The default artifact directory is `results/classical_ising_nn_v1`.
`protocol.json` records the design and source hashes, `selected.pt` is the
checkpoint selected on validation, and `evaluation.json` contains held-out
inputs, probabilities and patch losses. `scoreboard.csv` and
`size_comparison.pdf` compare sizes via RMS error relative to the
Gibbs-marginal product on the same Hamiltonian. `summary.json` also gives
paired wins, changes in ranking between buffers, wall times, and the drift
from propagating exact Gibbs patch marginals under cut boundaries.

Each size has 64 training, 16 validation, and 16 unseen test chains. The first
eight test cases per size also use wider patches. Training first matches the
optimized reference probabilities and then minimizes the patch score at
`t=4` directly. The training dynamics use a three-site buffer on each side
(up to eight spins); the wider check uses five (up to twelve spins) at
`t=4` and `t=8`. All thermal targets come from the exact open-chain transfer
recursion. The evaluation measures patch observable error.
