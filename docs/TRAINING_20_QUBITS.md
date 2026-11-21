**Training the mixed-size quantum warm-start network through twenty qubits**

This guide describes the completed `mixed_nn_v1` experiment. A single network predicts one local preparation angle per qubit from an Ising Hamiltonian. It was trained on five chain lengths through twenty qubits. Its training signal measures the error of local observables after a fixed evolution time, using bounded patches. The selected model and its training history are preserved under `runs/mixed_nn_v1/`.

The settings below were checked against the implementation, configuration, dataset metadata, and selected-checkpoint record. Paths are relative to this workstream's root, the directory containing `main.py`, `configs/`, and `warmstart/`. The authoritative settings are in [mixed_nn_v1.json](../configs/mixed_nn_v1.json).

1. **Specify the physical input and the preparation.**

   The Hamiltonian is an open, noncommuting Ising chain,

   \[
   H=-J\sum_{i=0}^{n-2}Z_iZ_{i+1}
     -h_x\sum_{i=0}^{n-1}X_i
     -\sum_{i=0}^{n-1}h_{z,i}Z_i.
   \]

   The experiment fixes \(J=1\) and inverse temperature \(\beta=0.75\). The transverse field \(h_x\) is uniform along each chain and lies in \([0.2,1.0]\). Each longitudinal field \(h_{z,i}\) lies in \([0.1,0.3]\). Thus the input for twenty qubits contains **21 numbers**, ordered as `[hx, hz0, ..., hz19]`. The chain length follows from the input length. Couplings, temperature, and the sampler prescription are fixed metadata.

   Starting from \(|0\rangle^{\otimes n}\), the output angles prepare

   \[
   |\psi_{\theta}\rangle
   =\bigotimes_{i=0}^{n-1}R_y(\theta_i)|0\rangle,
   \qquad
   R_y(\theta)=e^{-i\theta Y/2}.
   \]

   The local ket is \(\cos(\theta_i/2)|0\rangle+\sin(\theta_i/2)|1\rangle\), with Bloch vector \((\sin\theta_i,0,\cos\theta_i)\). Each angle is in radians and is physically periodic modulo \(2\pi\). The network emits an unrestricted angle, and the user interface wraps it to \([-\pi,\pi)\). This ansatz has one real angle per site and no entangling preparation gates.

2. **Fix the Gibbs sampler and its clock.**

   The dynamics have the GKLS form

   \[
   \mathcal L(\rho)=-i[B,\rho]
   +\sum_{i,a}\left(L_{i,a}\rho L_{i,a}^{\dagger}
       -\tfrac12\{L_{i,a}^{\dagger}L_{i,a},\rho\}\right).
   \]

   Here \(a\in\{X,Y,Z\}\), the proposals are \(A_{i,a}=a_i/\sqrt3\), and each proposal is filtered in the energy basis. For \(\nu=E_r-E_s\),

   \[
   (L_{i,a})_{rs}=f_\beta(\nu)(A_{i,a})_{rs},
   \qquad
   f_\beta(\nu)=\exp[-\beta^2\nu^2/8-\beta\nu/4].
   \]

   This corresponds to the Gaussian filter with width \(\sigma=2/\beta\) and the KMS factor. The coherent correction is

   \[
   B_{rs}=\frac{i}{2}\tanh\!\left[\frac{\beta(E_r-E_s)}4\right]
           \left(\sum_{i,a}L_{i,a}^{\dagger}L_{i,a}\right)_{rs}.
   \]

   The proposal normalization fixes a **per-site clock**. There is no additional factor \(1/n\) multiplying the generator. Time four therefore uses the same per-site units at every chain length. Physical evolution time and measured CPU runtime are different quantities. The construction and its numerical checks are in [the matrix-free backend](../warmstart/krylov_patch/backend.py).

3. **Define the training objective with dynamic and thermal patches.**

   Include all three single-site Pauli operators and all nine Pauli products on every neighboring pair. There are \(M=3n+9(n-1)=12n-9\) observables, giving \(M=231\) at twenty qubits. Their order is singles in site order, followed by adjacent pairs in site order.

   For an observable \(O_a\), extend its support by three sites on either side, clipping at the physical boundaries. Build the Ising Hamiltonian and its complete Gaussian KMS sampler on that open patch. Evolve the observable to \(\tau=4\) in the Heisenberg picture. A single-site dynamic patch has at most seven qubits and a pair patch at most eight.

   Independently extend the same observable's support by four sites on either side. Its target \(g_a^{(4)}\) is the expectation in the Gibbs state of that larger open thermal patch. Thermal patches contain at most nine sites for a single and ten for a pair. The phrase **3/4 objective** refers to these two buffers.

   Contract the evolved dynamic-patch observable with the initial product state restricted to that patch, obtaining \(m_a^{(3)}(\theta;4)\). The positive loss is

   \[
   Q_H(\theta)=\frac1M\sum_{a=1}^M
       [m_a^{(3)}(\theta;4)-g_a^{(4)}]^2.
   \]

   Lower \(Q_H\) is better. A reward convention would use \(-Q_H\). The RMS observable error is \(\sqrt{Q_H}\). The actual optimizer minimizes the positive loss.

   Setup diagonalizes only the local Hamiltonians and applies the local parent generator as a matrix operation. A reorthogonalized Lanczos projection computes each evolved observable without forming a dense Liouvillian or its complete eigenspectrum. The configured numerical tolerances are absolute and relative \(10^{-9}\), with at most 80 basis vectors. The residual estimate includes the KMS weighting and recurrence defects. It controls the numerical calculation within a patch, while spatial truncation remains a separate approximation.

   Store the real symmetric part of each evolved observable as a readonly `float64` array. Its expectation and derivatives are exact for real \(R_y\) product states. Odd-\(Y\) observables have zero expectation in this symmetry sector and remain included in the count \(M\). Data generation uses [DynamicsEvaluator](../warmstart/krylov_patch/backend.py) and [ProductAngleObjective](../warmstart/angle_study/objective.py).

4. **Generate independent Hamiltonians and assign the splits.**

   At each chain length, a seeded Latin-hypercube design samples the declared box of one transverse field and \(n\) independent longitudinal fields. A separate seeded permutation assigns samples to the three splits. The design seed is `2026111317`, with deterministic size-dependent offsets in [data.py](../warmstart/mixed_nn/data.py).

   | Qubits | Training | Validation | Final test |
   |---|---:|---:|---:|
   | 6 | 64 | 8 | 8 |
   | 8 | 64 | 8 | 8 |
   | 12 | 32 | 8 | 16 |
   | 16 | 32 | 8 | 16 |
   | 20 | 32 | 8 | 16 |
   | Total | 224 | 40 | 64 |

   Each size has independent samples. The design checks exact duplicates under reversal of the site fields and excludes recorded earlier designs, including the cost pilot. It does not create larger chains by extending the smaller training Hamiltonians.

   All 328 parameter sets are recorded in `design.json`. Training and validation physics are generated first. The held-out test caches are generated after model selection and baseline choices are frozen. Consequently, twenty-qubit evaluation tests fresh Hamiltonians at a size included in training.

5. **Find the teaching angles using the same patch loss.**

   For each Hamiltonian, optimize its \(n\) angles directly using the cached \(Q_H\) and analytic first derivatives. There are eight deterministic starts, consisting of field alignment \(\operatorname{atan2}(h_x,h_{z,i})\), a product-state mean-field energy minimum, all zero, all plus, and four seeded scrambled Sobol angle vectors spanning the full circle.

   Each start uses L-BFGS-B with at most 250 actual value-and-gradient calls, including its initial point and repeated evaluations. Angles are optimized as unrestricted periodic coordinates. The solver's conditioning scale is \(10^6\), while recorded costs retain the physical scale. Its remaining limits are 250 iterations, `ftol=1e-12`, `gtol=1e-8`, and at most 20 line-search steps.

   Retain the best visited angle vector from every run and then the best across the eight starts. Keeping the initial points ensures that this teacher cannot lose the included field-aligned preparation through an unsuccessful optimization. The teacher supplies a finite-budget reference angle vector for the patch objective. Neither its global optimality nor its optimality for full-system convergence time is certified.

   An additional shared-angle baseline evaluates a 64-point full-circle grid, refines every grid-local minimum, and retains its best queried point. It is recorded separately. The per-site teacher uses its own eight-start procedure. The start construction and optimizer are in [benchmark.py](../warmstart/angle_study/benchmark.py), with the shared-angle search in [baselines.py](../warmstart/patch_nn/baselines.py).

   Each case folder contains `record.json` with parameters, starts, histories, targets, and numerical diagnostics, `values.npz` with features and labels, `operators.npy` with the packed evolved operators, and `case_manifest.json` with hashes. Training reads operator views through a bounded 512 MiB cache of memory mappings. The complete 328-case operator payload is approximately 8.54 GiB. Prediction itself needs the selected checkpoint alone.

6. **Build the network.**

   The body is [MixedChainNN](../warmstart/mixed_nn/model.py), a chain message-passing network with hidden width 64, eight rounds, and **74,817 trainable parameters**. The same local maps operate at every site, so its output length follows its input length.

   Each site receives five numbers. They are the transverse and local longitudinal fields mapped to \([-1,1]\), its neighbor count divided by two, \(d/(1+d)\) for distance \(d\) to the nearer end, and chain length mapped from \([6,20]\) to \([-1,1]\). Normalization uses declared bounds and requires no fitted dataset statistics.

   A linear layer followed by `tanh` maps these inputs to 64 hidden numbers per site. Each round combines the site's current representation with the average of its two neighbors, using zeros beyond the ends. It also receives a chain-wide context obtained by averaging the current hidden representations and applying a shared two-layer map. A `tanh` update is added to the old representation and multiplied by \(1/\sqrt2\). Round weights differ between rounds, while the context map is shared across rounds.

   A final linear map produces one angle correction per site,

   \[
   \theta_i=\operatorname{atan2}(h_x,h_{z,i})+\Delta\theta_i.
   \]

   The output map starts at zero, so the initial network exactly returns field alignment. Reversing the input site order reverses the predicted angles, up to floating-point error. This reflection symmetry follows from shared site maps, symmetric neighbor aggregation, and reflection-invariant geometry features.

7. **Train by imitation, then by the physical objective.**

   Two complete training runs use seeds 11 and 29. Both run on CPU in `float64`, with one PyTorch thread and deterministic PyTorch operations. An epoch visits every training Hamiltonian once in batches of eight equal-length chains. The records within each size and the order of batches are shuffled deterministically.

   During the first 200 epochs, train on the teacher angles with circular loss

   \[
   \ell_{\mathrm{angle}}
   =\frac1n\sum_i2\sin^2\!\left[\frac{\theta_i-\theta_i^{\mathrm{teacher}}}{2}\right].
   \]

   This compares physically periodic angles continuously across the \(2\pi\) boundary. Adam, an optimizer that adapts the step scale using recent gradients, updates the network weights with learning rate \(10^{-3}\) and zero weight decay.

   During the next 600 epochs, replace the imitation loss with

   \[
   \ell_{\mathrm{physics}}(H)
   =\frac{Q_H(\theta_{\mathrm{NN}}(H))}
          {\max\{Q_H(\theta_{\mathrm{field}}),10^{-12}\}}.
   \]

   The field denominator is a fixed per-Hamiltonian value computed before training. It scales the objective relative to a useful baseline. The network now receives credit directly for lowering its predicted state's patch error and can depart from the teacher angles. This phase uses the same fixed Hamiltonian set and cached observables.

   For each predicted angle vector, the evaluator contracts local product kets with the cached operators, calculates \(Q_H\) and \(\partial Q_H/\partial\theta_i\) analytically, and sends those derivatives back through the network. PyTorch then calculates derivatives with respect to its weights. Each optimizer step updates those weights. Setup and time evolution are reused across all epochs. The analytic derivative is exact for the cached objective, and the bridge supports first-order differentiation. This training procedure uses continuous gradients throughout.

   Physics training starts with a fresh Adam optimizer, resetting its accumulated moments. Its learning rate follows a cosine schedule from \(3\times10^{-4}\) to \(3\times10^{-5}\). Both phases clip the total gradient norm at ten. For a size with \(N_n\) training cases, multiply each batch loss by \(224/(5N_n)\). This makes the aggregate objective an equal average over the five sizes despite their different case counts.

   The training loop, recovery checkpoints, and histories are in [training.py](../warmstart/mixed_nn/training.py). The cached angle derivatives and their PyTorch interface are in [objective.py](../warmstart/mixed_nn/objective.py).

8. **Select one checkpoint using validation.**

   Evaluate the initial field-aligned network, the end of the 200-epoch warmup, and every 50 physics epochs. This gives fourteen validation checks per seed. The selection score is

   \[
   S=\frac15\sum_{n\in\{6,8,12,16,20\}}
   \frac1{N_n^{\mathrm{val}}}\sum_{H\in\mathrm{val}_n}
   \frac{Q_H(\theta_{\mathrm{NN}})}{\max\{Q_H(\theta_{\mathrm{field}}),10^{-12}\}}.
   \]

   Select the smallest score over all checked checkpoints and both seeds. Exact ties keep the earlier checkpoint, then the first configured seed. Angle errors and actual convergence-time diagnostics do not enter this selection rule.

   The selected run was seed **11**, physics epoch **600**, global epoch **800**, with score **0.10907368294052858**. Its weights are `runs/mixed_nn_v1/selected.pt`, and `selection.json` records the choice. The checkpoint's SHA-256 is

   ```text
   b0a43efbd705d06a3a7c545057c6746504bb082283da11e8689b25c5f16657e5
   ```

   Both declared schedules completed. Training and validation together took 5,256.18 seconds, approximately 87.6 minutes, on the original machine. Earlier training/validation data generation took approximately 56.7 minutes with two workers. These are recorded local timings.

9. **Test the frozen network and interpret each metric.**

   The final comparison fixes the NN, legacy six-site NN, same-size RBF interpolation, patch teacher, shared-angle optimizer, field alignment, mean-field state, all zero, and all plus. RBF uses the training labels at its own size, with a fixed linear kernel, smoothing 0.01, circular sine/cosine outputs, and reflection augmentation and symmetrization. The mixed-size NN pools labels and physical training signals from all five sizes.

   For every test Hamiltonian, report raw \(Q_H\), \(Q_H/Q_{\mathrm{field}}\), ratios to the patch teacher, paired comparisons, and costs. Average per-case ratios explicitly, since a mean ratio can differ from a ratio of means. The relative numerical tie margin is \(10^{-4}\).

   At six and eight qubits, independent full-chain GKLS integration also measures the first time the trace distance to Gibbs reaches 0.01,

   \[
   t_{0.01}=\inf\{t\ge0:\tfrac12\|\rho(t)-\rho_\beta\|_1\le0.01\}.
   \]

   These direct density-matrix trajectories use DOP853, initially `rtol=2e-12` and `atol=2e-14`, with predefined tighter retries and endpoint checks. The full-state calculation is reserved for these small-size validation tests. The twenty-qubit test evaluates the patch objective. A separate declared check evaluates the first four twenty-qubit test cases at time six with fixed predictions.

   | Completed result | Recorded value |
   |---|---:|
   | Twenty-qubit test cases | 16 |
   | Mean twenty-qubit \(Q_{\mathrm{NN}}/Q_{\mathrm{field}}\) | 0.123315 |
   | Mean paired twenty-qubit loss excess over patch teacher | 0.323% |
   | Twenty-qubit loss wins against RBF | 16 of 16 |
   | Mean paired eight-qubit \(t_{\mathrm{NN}}/t_{\mathrm{RBF}}\) | 1.019206 |
   | Eight-qubit time wins against RBF | 1 of 8 |

   The model learned the declared patch objective accurately. The eight-qubit comparison demonstrates that a lower patch objective can coexist with a longer global relaxation time. It therefore remains necessary to assess actual convergence independently when making that claim. The complete original comparison is recorded in `results/mixed_nn_v1/summary.json` and [MIXED_SIZE_NN.md](history/MIXED_SIZE_NN.md).

10. **Use the trained model or reproduce the pipeline.**

    For inference, run from the workstream root in an environment providing NumPy and PyTorch. The recorded original environment used Python 3.12.3 and CPU PyTorch 2.3.0. Scientific setup and reference optimization also require SciPy, and plots require Matplotlib. [requirements-tested.txt](../requirements-tested.txt) records versions observed in the original environment.

    ```sh
    python3 main.py predict --n 20 --hx 0.6 --hz 0.2
    python3 main.py predict --input examples/mixed_nn_site_fields.json --json
    python3 main.py interactive
    ```

    To call the model directly,

    ```python
    import numpy as np
    from warmstart.mixed_nn.model import load_model, predict_angles

    model, metadata = load_model("runs/mixed_nn_v1/selected.pt")
    features = np.array([[0.6, *([0.2] * 20)]], dtype=np.float64)
    theta = predict_angles(model, features)[0]
    assert theta.shape == (20,)
    ```

    The prediction wrapper accepts chain lengths from six through twenty and the declared field box. The five listed sizes were actually trained. Intermediate sizes use the same architecture with unvalidated size interpolation. Requests outside the bounds require the explicit extrapolation flag. The interface keeps \(J\) and \(\beta\) fixed to the checkpoint's experiment.

    A fresh pipeline uses the following sequence with a new versioned configuration and empty destination directories. Run it in an isolated workstream copy containing the source and configuration. The data generator scans recorded earlier `design.json` files for collisions, so an existing copy of this same deterministic production design would be rejected as a fresh dataset. Copy the configuration and change its `dataset_directory`, `run_directory`, and `test_directory` together. Those paths resolve from the workstream root.

    ```sh
    export OPENBLAS_NUM_THREADS=1
    export OMP_NUM_THREADS=1
    export VECLIB_MAXIMUM_THREADS=1
    export MKL_NUM_THREADS=1

    python3 -m warmstart.mixed_nn.data --config configs/mixed_nn_reproduction.json --workers 2
    python3 -m warmstart.mixed_nn.training --config configs/mixed_nn_reproduction.json
    python3 -m warmstart.mixed_nn.evaluate --config configs/mixed_nn_reproduction.json --workers 2
    python3 -m warmstart.mixed_nn.audit_results --config configs/mixed_nn_reproduction.json --physical
    ```

    The final evaluator also loads the configured `legacy_checkpoint`, so reproducing its nine-method comparison requires that preserved six-site checkpoint and its configured hash. The data and training stages do not need it. `main.py data`, `main.py train`, and `main.py test` expose the corresponding workflows.

    Existing matching generation or training jobs can resume with `--resume` after their earlier process stops. Recovery preserves the completed epoch, weights, optimizer state, schedule, and random-generator state. Completed artifacts and incompatible provenance are rejected through explicit checks. A source or configuration change requires an intentional new experiment and matching new caches.

    Historical dataset and run manifests contain original absolute paths and source hashes. Moving their files into another repository can require path reconciliation for the historical audit and resume commands. The original dataset fingerprints also predate subsequent changes to `warmstart/krylov_patch/backend.py`. Inference loads the checkpoint independently of those manifests. A fresh run from the current sources generates matching new provenance. Reconstructing a byte-identical historical audit requires the frozen original source bytes and artifact relationships.

The result establishes cheap prediction of good local preparations for fresh Hamiltonians in this specific family. The offline targets and teachers remain bounded-patch approximations. The two patch sizes have different equilibria, which can create a persistent reference mismatch at long times. The network was trained at one temperature and one horizon, within a narrow field range and a product-state ansatz. Its architecture can process larger arrays, but performance beyond twenty qubits requires new evidence. Global relaxation at twenty qubits, suppression of particular slow modes, and total resource savings after amortizing data generation and training remain research questions.

## Proposed training improvements for late relaxation

These are follow-up experiments for the frozen checkpoint described above. The implemented training uses the single-time $Q_H$ at $t=4$. A start can score well at that time because fast and slow contributions temporarily cancel in a measured observable. After the fast contribution decays, a slow residual can dominate. Reducing its initial amplitude can shorten the time to a fixed accuracy under the same sampler. [Carollo, Lasanta and Lesanovsky](https://arxiv.org/abs/2103.05020)

### Add a few late snapshots with consistent thermal centering

For an observable $O_a$ and dynamics patch $P$, define its signed remaining transient as

$$
r_{a,P}(\theta;t)=m_{a,P}(\theta;t)-g_{a,P},
\qquad
g_{a,P}=\operatorname{Tr}(\rho_{\beta,P}O_a).
$$

Here $m_{a,P}$ is the evolved expectation on $P$ and $\rho_{\beta,P}$ is the Gibbs state of that same open patch. This centering applies to the complete KMS sampler built on $P$, for which $\rho_{\beta,P}$ is stationary. The current 3/4 objective uses a wider patch for its target. At late times its residual therefore contains both a decaying transient and a fixed difference between thermal expectations. A candidate can improve the single-time score by generating a transient that cancels that difference. Centering the late score at $g_{a,P}$ removes this offset. The resulting transient still depends on the patch boundaries and can miss slow modes visible only on larger supports.

Retain the current $t=4$ term and add a weighted mean of squared centered residuals at a few late times. Start the pilot with $t=6,8$. Square each residual before combining times and observables. Choose times and weights on calibration chains, and freeze them before scoring held-out chains. Scale the late terms relative to fixed reference preparations, with a positive floor set using numerical and patch-width sensitivity. Use a limited set of overlapping local observables for the late terms if storage or setup costs grow.

For each observable, reuse a single Krylov projection across the requested times when the error checks pass. Construct and check the basis for the full time window, and cache the resulting evolved operators for repeated angle evaluations. The added costs include reconstructing and storing the additional operators, evaluating their product-state expectations, and validating the larger time window. [Saad on Krylov approximations to the matrix exponential](https://epubs.siam.org/doi/10.1137/0729014)

### Select a small set of probes if needed

Energy, magnetization, and short-range correlations can be tested as inexpensive observables. Use several distinct directions, including spatially resolved ones, since a chain average can hide opposite residuals on different sites. A further option is to build a small set of observable combinations that retain equilibrium correlation at a time lag. An adaptation of the variational method for reversible Markov processes could use the KMS inner product and cached evolution on a common patch. Freeze the probe combinations before evaluating candidate angles. The selected directions can detect slow components with overlap on that observable family. [Noé and Nüske](https://arxiv.org/abs/1211.7103)

Keep differences between two late times as a diagnostic. For a mode of decay rate $\gamma$, taking a time difference multiplies its residual by $1-e^{-\gamma \Delta t}$. That factor becomes small for the slowest modes, even when their amplitudes remain appreciable.

### Validate the objective before spending on training

1. Freeze the current model and a common set of candidate preparations. Include its output, simple baselines, and small perturbations of its angles. Score the same candidates with $Q_H$ at $t=4$ and with the centered multi-time loss.
2. On a calibration subset, widen the dynamics buffer and compare late residuals and candidate rankings. Also track the raw error against the wider thermal reference. Use the saved full-chain small-system trajectories where the Hamiltonian, sampler, observables, and candidate preparations match. Evaluate full-chain time to a fixed observable accuracy independently of the training score. Agreement across two widths is a sensitivity check. Extended slow modes may evade both widths. Try a low-cost angle or shared-shift optimization on a few cases to check that candidates found by the new loss also improve the independent metric.
3. If the new score better predicts held-out threshold times, fine-tune a copy of the frozen network using the cached patch gradients. This reuses the existing angle predictor and avoids generating a fresh set of multi-start teacher labels for the first comparison. Compare it with the frozen network and an equal-budget $t=4$ fine-tuning control. Report time to threshold, failures to reach it by the observation horizon, and setup and training costs.

The previous run makes a short refinement budget worth testing. For the selected seed, normalized validation loss changed from $1.0000$ before training to $0.10970$ after imitation, then to $0.10907$ after physics refinement. That last change is about $0.57\%$ in the patch metric. Independent convergence tests are the criterion for adopting a new objective. [Original training record](history/MIXED_SIZE_NN.md)
