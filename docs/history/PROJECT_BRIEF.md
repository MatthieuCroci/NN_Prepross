# Learning cheap initial states for Lindbladian relaxation

Living research brief — started 12 November 2026.

**Mixed-size training and held-out test completed, 14 November 2026:** the 74,817-parameter NN was trained across n=6,8,12,16,20 at beta=0.75 using the fixed 3/4 objective. The n20 mean reward-loss excess above the finite-budget patch optimizer is 0.323%, and NN reward beats RBF on all 16 n20 tests. The global-time comparison remains limited: RBF is faster on seven of eight n8 tests despite its worse reward. The NN improves over field alignment on 15/16 n6/n8 tests. All 144 production trajectories, the provenance/metric audit and all six independent complex physical replays passed. See [MIXED_SIZE_NN.md](MIXED_SIZE_NN.md) and Section 17.

**Completed transfer experiment, 13 November 2026:** the frozen six-spin model was tested on 32 fresh eight-spin Hamiltonians at beta=0.75, with the same 3/4 reward and no retraining or prediction refinement. It beats field alignment on 30/32 cases, with 35.57% mean per-case time reduction. It loses to eight-spin patch optimization and even a patch-optimized shared angle on all 32 cases, with mean slowdowns of 27.88% and 22.92% respectively. All 288 production trajectories pass. This supports useful partial transfer but motivates training the existing shared architecture across sizes before assuming accurate large-n behavior. Complete results and verification are in [EIGHT_QUBIT_TRANSFER.md](EIGHT_QUBIT_TRANSFER.md) and Section 16 below.

**Completed NN experiment, 13 November 2026:** the six-qubit model at beta=0.75 predicts one real Ry angle per site using 10,561 shared-chain parameters. Assisted warmup and differentiable 3/4-reward training used 512 examples, with 64 validation examples selecting among three seeds. On 64 untouched test Hamiltonians it beats validation-selected RBF interpolation on 51 cases, loses on 12 and ties on one; the mean per-case time improvement is 0.436%. Mean improvement over field alignment is 44.86%, but three cases are worse, by up to 8.55%. Improvement over an optimized shared angle is only 0.947%. All 22 focused tests, 576 final trajectories and both independent audits pass. The subsequent eight-spin transfer test is recorded below; accuracy at substantially larger n remains open. Full results, costs and file map are in [SIX_QUBIT_NN.md](SIX_QUBIT_NN.md) and Section 15 below.

**Previous continuous-angle stress test, 13 November 2026:** completed six fresh n=6 and four fresh n=8 cases at beta=0.75 with independent Ry controls, eight starts per objective and matched 250-call budgets. The 3/4-selected states improve over field alignment and mean field on all ten cases. Mean actual-time excess versus an independent full-system observable-loss optimizer is 1.15% at n=6 and 5.31% at n=8, worst 7.86%. All 80 patch endpoints improve over their starts, while all 80 saved paths contain meaningful late patch/full-loss reversals of modest magnitude. Eleven tests, 170 direct trajectories and an independent audit pass. The new analytic angle gradients enabled the now-completed NN prototype and its held-out full-system convergence validation. Large-n accuracy is not established. See [ANGLE_STRESS_STUDY.md](ANGLE_STRESS_STUDY.md) and Section 14.

**Latest Krylov/thermal study, 13 November 2026:** completed the user-authorized test of larger thermal-reference regions and matrix-free Krylov evolution at beta=0.75. On fresh n=4,5,6 instances, larger targets materially improve selection and Krylov removes the full-Liouvillian spectral preprocessing cost. Three-neighbor dynamics with four-neighbor thermal targets has mean/worst six-spin time excess 2.01%/16.06% relative to the exact-reward choice. Two new eight-spin full-system checks give 0% and 2.65% excess. A paired 20-spin cost case takes 33.1 seconds of setup and 0.100 seconds per 128 controls, storing 134 MiB of operators. Fourteen tests and both independent audits pass. No NN was trained; large-n accuracy remains unestablished. See [KRYLOV_PATCH_STUDY.md](KRYLOV_PATCH_STUDY.md) and Section 13.

**Previous patch study, 13 November 2026:** the user chose to drop early checks and retain the finite-time observable reward, prioritizing cheap and robust evaluation at larger n. A new beta=0.75 experiment compared buffers 0,1,2 to exact calculations on 12 four-spin, eight five-spin and four six-spin Hamiltonians, with 128 fixed candidate states each. All size/buffer combinations failed at least one preset accuracy criterion. One-neighbor evaluation runs cheaply on 10,20,40 spins, but those measurements establish cost only. The exact observable reward remains useful on the small-system pool, so the present bottleneck is its finite-patch approximation. Sixteen tests and an independent numerical/provenance audit passed. No NN was trained. See [PATCH_STUDY.md](PATCH_STUDY.md) and Section 12 below.

**Latest reward study, 13 November 2026:** completed the predeclared comparison of twelve rewards on 32 fresh Hamiltonians at three temperatures, with 16 Hamiltonians reserved for audit. Reusing exact evolved observables reduced repeated feature-query time by about 3.1 times. The selected time-16 local-moment reward has 13.29% mean excess convergence time relative to the best of 128 candidates on the audit set; its mean excess is 0.56%, 4.14% and 35.17% at beta=0.75, 1.125 and 1.5, respectively. Progressive screening retained all candidates within 5% of the pool best in these cases. An optimization stress test exposed one start whose reward improved while actual time worsened. All numerical and independent provenance checks passed. No new NN was trained. See [REWARD_STUDY.md](REWARD_STUDY.md) for the full protocol, results, limits and file map.

**Latest feasibility check, 13 November 2026:** a separate diagnostic constructed the proposed four-qubit site-dependent-field sampler and searched four independent rotations on four instances. All direct-evolution checks passed; the complete check took 10.79 seconds. These are bounded development searches, not a full dataset or a trained model. Section 9 records the scaling assessment and research direction.

**Four-qubit training and final test completed, 13 November 2026:** a separate model now predicts two spatial Ry angles: `[theta_edge, theta_bulk, theta_bulk, theta_edge]`. The fixed sampler, parameter box and trace-distance objective are retained. All 384 new labels passed numerical audits, including four cases requiring extended searches. The 1,250-parameter model was trained with three seeds and selected at seed 11/epoch 1,850. Its mean validation time is 1.63% above the two-angle numerical teacher; it beats optimized shared-angle preparation on 46/64 validation cases, with a 1.55% average relative time reduction. The worst case remains 22.52% above the teacher. The subsequent frozen 64-example test gives mean ratios 1.01687 for the NN and 1.00425 for cubic RBF, with RBF faster on 59 cases. Against optimized shared-angle preparation, NN mean relative time saving is only 0.204%, with 34 wins and 30 losses. These results establish no NN advantage over interpolation. See [FOUR_QUBIT_TEST.md](FOUR_QUBIT_TEST.md) for the final comparison. [FOUR_QUBIT_NN.md](FOUR_QUBIT_NN.md) records the complete protocol, selected weights and qualifications. The one-angle specification and results below document the completed first stage; they do not define the new two-angle model.

**Status, 13 November 2026:** the first NN and its frozen test comparison are complete. The unchanged 353-parameter checkpoint, seed 11/epoch 1300, predicts one shared Ry angle for the fixed `gaussian_kms_v1` sampler. On 64 held-out examples its mean hitting-time ratio to the teacher is 1.00788, versus 1.00100 for validation-selected cubic RBF interpolation. RBF is faster on 59 examples, the NN on four, with one numerical tie. The NN generalizes to these new field pairs, but it has no accuracy advantage over this simpler predictor. No scalability result, novelty claim or net quantum resource saving has been established. See [FINAL_TEST.md](FINAL_TEST.md) and the training record [FIRST_NN.md](FIRST_NN.md).

The unchanged dataset contains 256 training, 64 validation and 64 test examples grouped by Hamiltonian field pair, with a separate 16-case development pilot. All records were accepted after numerical checks; details remain in [DATASET_CARD.md](DATASET_CARD.md).

The earlier six-case benchmark motivated this dataset: two moderate-temperature cases gave about 2–2.5 times shorter relaxation than the strongest tested baseline preparations, while mean-field preparation explained most of the initially large low-temperature gains. A shared Ry angle captured much of the remaining opportunity. The proposed spectral loss failed as an operational proxy in one case, motivating teachers optimized for actual hitting time. Those exploratory results are documented in [FIRST_BENCHMARK.md](FIRST_BENCHMARK.md); they are separate from held-out learning evaluation. All project work belongs in `LLM_NN_gpt/`.

## 1. Intent and decisions so far

The project asks whether a small classical neural network, trained locally, can recommend an inexpensive initial-state preparation that makes a subsequent quantum relaxation task easier. The first application is preparation of a Gibbs state using a fixed Lindbladian.

Earlier directions included predicting Lindbladian spectral gaps and learning simulation circuits. We are now focusing on initial-state preparation: this gives the network a concrete control task whose effect can be checked directly on small systems. The generator stays fixed when comparing different initial states.

**Agreed with Matthieu:**

- Pursue learned state preprocessing for Lindbladian relaxation.
- Use an Ising chain with n spins, nearest-neighbor interactions only, and the same interaction strength on every bond.
- Start from the fixed pure product state \(\rho_0=|0\rangle\langle0|^{\otimes n}\).
- Use the same single-qubit Ry rotation on every site for the first dataset and NN: one shared output angle, confirmed 13 November 2026.
- Use a small classical NN and local training; assisted learning is an option.
- Fix one sampler prescription for the first NN (confirmed 13 November 2026); its filtered jump matrices still vary with the Hamiltonian and temperature.
- Develop the project gradually, beginning with a precise specification and a small feasibility test.

The uniform nearest-neighbor Ising family and one-angle control are agreed. Open boundaries, mixed fields, the parameter domain and the selected sampler are fixed in the current version's dataset metadata. The completed first training protocol and remaining evaluation are described in [TRAINING_PLAN.md](TRAINING_PLAN.md). The sampler choice and its limits are recorded in [SAMPLER_CHOICE.md](SAMPLER_CHOICE.md).

## 2. The precise task

Let \(p\) describe an instance of a chosen Hamiltonian and sampler family. Its Gibbs target and evolution are

\[
\sigma_p=\frac{e^{-\beta H_p}}{\operatorname{Tr}e^{-\beta H_p}},
\qquad \rho(t)=e^{t\mathcal L_p}(\rho(0)).
\]

Throughout this document, \(\mathcal L_p\) acts on density matrices. We require a valid completely positive, trace-preserving semigroup with unique stationary state \(\sigma_p\) and convergence to it. These properties must be justified for the chosen construction.

The trained NN returns one preparation angle:

\[
\theta=f_w(p),\qquad U_\theta=R_y(\theta)^{\otimes n},
\]

\[
R_a(\alpha)=e^{-i\alpha\sigma_a/2},\qquad
\rho_\theta=U_\theta\rho_0U_\theta^{\dagger}.
\]

This produces the same real pure single-qubit state at each site. The preparation uses one rotation per qubit, with ideal parallel depth one. It spans a restricted family of pure product states; uniform interactions do not prove this family is optimal. The output is an executable preparation recipe. The rotations create neither mixedness nor entanglement; the subsequent dissipative evolution supplies the necessary mixing.

The earlier exploratory benchmark also allowed the larger family \(\bigotimes_i R_z(\phi_i)R_y(\theta_i)\), with \(2n\) independent angles spanning all pure product states. That family and the original six-output network proposal are historical alternatives, not the target of the current dataset.

For the pilot, the initial state is fixed, so it is **not an additional variable NN input**. More precisely, the pilot learns which product state to prepare for each problem instance. It does not learn to process an arbitrary unknown quantum state.

## 3. Physical family and pilot regime

Use an open chain with a mixed-field Ising Hamiltonian:

\[
H_p=-J\sum_{i=1}^{n-1}Z_iZ_{i+1}
      -h_x\sum_{i=1}^{n}X_i
      -h_z\sum_{i=1}^{n}Z_i.
\]

The current dataset fixes **\(n=3\)** and the energy unit \(J=1\). Small systems allow full density-matrix reference calculations with controlled numerical accuracy; success there will not establish usefulness at large \(n\). A different size requires a separate data and validation experiment.

The current dataset domain is

\[
h_x/J\in[0.2,1.0],\qquad h_z/J\in[0.1,0.3],\qquad
\beta J\in[0.75,1.5].
\]

The 384-example dataset uses the four temperature nodes \(\beta J\in\{0.75,1,1.25,1.5\}\); the separate development pilot includes box corners and interior triples. This domain is a neighborhood to investigate around moderate-temperature benchmark successes, not a proven region of advantage. It excludes the exact symmetry line \(h_z=0\). The broader original proposal, \(h_x/J\in[0.2,1.2]\), \(h_z/J\in[0,0.4]\), \(\beta J\in[0.5,3]\), describes the exploratory scope from which six benchmark cases were selected, not the current training-data contract.

**Pilot NN input:** the three dimensionless numbers \((h_x/J,h_z/J,\beta J)\). System size, boundary conditions, seed proposals, filter formula and normalization are fixed metadata. The numerical filtered jumps and coherent correction are rebuilt from H and beta for each instance. If the sampler prescription later varies, it must be encoded in the inputs or handled with a separately trained model. The current pilot output is one shared Ry angle; two shared Bloch angles or 2n independent angles would be different preparation families, as clarified in the training plan.

### Fixed sampler prescription

The selected `gaussian_kms_v1` prescription uses the Ding–Li–Lin KMS-detailed-balance construction with Gaussian-filtered local Pauli proposals and its coherent correction. It is a checked reference choice for this experiment; it has not been shown to be the fastest or cheapest Gibbs sampler. In an energy eigenbasis, the implemented convention is

\[
A_{i,a}=\frac{\sigma_a^{(i)}}{\sqrt{3n}},\quad a\in\{x,y,z\},\qquad
(L_b)_{jk}=\widehat f_\beta(E_j-E_k)(A_b)_{jk},
\]

\[
\widehat f_\beta(\omega)=
\exp[-\beta\omega/4-(\beta\omega)^2/8],\qquad
R=\frac12\sum_bL_b^\dagger L_b,
\]

\[
G_{jk}=i\tanh\!\left[\frac{\beta(E_j-E_k)}4\right]R_{jk},\qquad
\mathcal L(\rho)=-i[G,\rho]
+\sum_b\left(L_b\rho L_b^\dagger-
\frac12\{L_b^\dagger L_b,\rho\}\right).
\]

Here \(b\) indexes the \(3n\) proposals. The Hamiltonian \(H_p\) defines the Gibbs target; the sampler's coherent correction is \(G\). The normalization fixes \(\sum_b\|A_b\|_{\mathrm{op}}^2=1\), **not** the total rate of the filtered generator. Record this convention and keep it identical across all initialization comparisons. Quantum implementation cost requires a separate analysis of filter access and simulation.

The reference builder checks Gibbs stationarity, trace preservation, the Hermitian detailed-balance formulation and a single numerically resolved stationary mode. Every accepted teacher state also passes evolution and threshold checks using the original Lindbladian. These numerical checks support the generated instances; they are not a uniform theorem of primitivity or a certified mixing bound over the full continuous domain. Gibbs stationarity alone does not establish uniqueness. The owning implementation is [warmstart/physics.py](../../warmstart/physics.py), with the choice explained in [SAMPLER_CHOICE.md](SAMPLER_CHOICE.md). The underlying construction is described in [Ding, Li and Lin, CMP 406, 67 (2025)](https://link.springer.com/article/10.1007/s00220-025-05235-3).

## 4. What counts as a better initial state?

Use trace distance to the target and the associated state-dependent relaxation time:

\[
D_p(t;\theta)=\frac12\left\|
e^{t\mathcal L_p}(\rho_\theta)-\sigma_p\right\|_1,
\]

\[
t_\epsilon(p;\theta)=
\inf\{t\ge0:D_p(t;\theta)\le\epsilon\}.
\]

The current dataset fixes \(\epsilon=10^{-2}\). Trace distance to a stationary state is nonincreasing under this semigroup. This makes a threshold-crossing time meaningful; it is not the worst-case mixing time over all initial states. Preferred preparations and measured gains can change with this tolerance.

Changing the start can reduce its excitation of slowly decaying modes. It cannot change the spectral gap of a fixed generator. Unitary suppression of slow modes is already an established mechanism; see [Carollo, Lasanta and Lesanovsky, PRL 127, 060401 (2021)](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.127.060401). Our allowed local rotations may or may not be sufficient to exploit it. Ordinary improvement from starting closer to equilibrium also counts for the task; a quantum Mpemba effect is not required.

For the first test, report \(t_\epsilon\), the saved evolution time, and the preparation gate count/depth separately. A net quantum resource improvement requires a common cost model:

\[
C_{\mathrm{total}}=
C_{\mathrm{prep}}+C_{\mathrm{sim}}(p,t_\epsilon,\epsilon_{\mathrm{sim}}).
\]

Do not add an uncalibrated gate count to Lindbladian time. Simulation error must also be included in the final state-error budget. Record offline training cost and online classical inference cost separately, and state how many uses would amortize training.

Low energy, a small stationarity residual \(\|\mathcal L(\rho)\|\), or accurate local observables are not substitutes for full-state trace-distance validation in this pilot.

## 5. Completed control, data and first learning stages

**Stage A — completed mechanism test.** Six representative instances were tested with independent product-state angles, shared-angle controls and several simple, mean-field and mixed-state baselines. Actual trace-distance hitting times and adaptive transfer/robustness checks motivated the one-angle learning task. These were exploratory examples, not held-out learning evidence.

**Stage B — completed teacher dataset.** A 16-instance development audit passed, followed by 384 accepted records from 96 field pairs at four temperatures. All temperatures for a field pair remain in one split: 64 training groups, 16 validation groups and 16 test groups. The teacher scans a full angular period and refines minima using actual hitting time, with a finer-grid audit and original-Lindbladian evolution checks. The labels are best-found controls, not certified global optima. See [DATASET_CARD.md](DATASET_CARD.md).

**Stage C — completed first network.** The \(3\to16\to16\to1\) tanh MLP has 353 parameters. Three CPU runs with seeds 11, 23 and 47 each completed 2000 epochs using Adam and circular angle loss. Checkpoints were scored every 50 epochs, including epoch zero; selection minimized the mean actual validation hitting-time ratio to the teacher. Seed 11 at epoch 1300 was selected. Reloaded predictions and physical scores were independently reproduced, and original-Lindbladian checks passed on all 64 validation instances. Its purpose is to replace repeated angle optimization with one forward pass. No LLM is used in this pipeline.

**Stage D — completed frozen test.** Interpolators were fitted on training only; RBF hyperparameters and simple-rule choices were frozen using validation before test predictions. The test contains 16 new field pairs at the same four temperatures. NN mean/90th-percentile/worst ratios to the teacher are 1.00788/1.01635/1.11081; RBF achieves 1.00100/1.00392/1.00826. The NN beats the validation-selected field-aligned rule on all 64 examples, with a geometric-mean evolution-time speedup of 2.47, but RBF provides more accurate control prediction. All 832 original-generator checks passed. The full comparison and exploratory grouped uncertainty estimates are in the final-test report.

**Spectral strategy tested below:** the smooth multimode loss is mathematically valid, but it is not a reliable standalone objective in all tested regimes. In case 4 it lowers its own value while increasing the operational relaxation time from 88.73 to 513.67; direct time optimization reaches 65.23. Its derivation is retained for diagnostics and possible auxiliary use, not as an unchanged training recommendation.

For the exact KMS-detailed-balance sampler, define the linear map and Hermitian parent

\[
S_p(X)=\sigma_p^{1/4}X\sigma_p^{1/4},\qquad
K_p=-S_p^{-1}\mathcal L_p S_p.
\]

Let \(K_pV_k=\lambda_kV_k\), with the \(V_k\) orthonormal in the Hilbert–Schmidt inner product. The unique stationary mode is \(V_0=\sqrt{\sigma_p}\), with \(\lambda_0=0\). All other decay rates are positive. For a normalized prepared state, define

\[
y_0=S_p^{-1}(\rho_\theta-\sigma_p),\qquad
c_k=\operatorname{Tr}(V_k^\dagger y_0).
\]

The coefficient of the stationary mode vanishes because \(\operatorname{Tr}(\rho_\theta-\sigma_p)=0\). The exact transformed evolution gives

\[
F_t(p,\theta)
=\left\|S_p^{-1}\!\left(e^{t\mathcal L_p}\rho_\theta-\sigma_p\right)\right\|_2^2
=\sum_{k>0}e^{-2\lambda_k t}|c_k|^2.
\]

Here \(\|\cdot\|_2\) is the Hilbert–Schmidt norm. A large decay rate suppresses that mode's weight at time \(t\); slow modes retain weight. This explains the diagnostic weighting of the modes. The coefficients must be computed in this transformed space (equivalently using correctly normalized left/right Liouvillian modes), not by naively projecting the density matrix onto ordinary right eigenvectors.

Schatten Hölder gives a useful exact bound:

\[
\left\|S_p(y)\right\|_1
\le\left\|\sigma_p^{1/4}\right\|_4^2\|y\|_2=\|y\|_2,
\qquad
D(e^{t\mathcal L_p}\rho_\theta,\sigma_p)\le\tfrac12\sqrt{F_t(p,\theta)}.
\]

Thus \(F_t\le4\epsilon^2\) is sufficient for trace-distance accuracy \(\epsilon\). It is not necessary: the bound can be loose, particularly at low temperature. Minimizing this loss need not minimize the actual hitting time.

The tested spectral proposal averages several horizons:

\[
\ell(w)=\mathbb E_{p\sim\mathcal P_{\mathrm{train}}}
\sum_j a_j F_{t_j(p)}(p,f_w(p)),\qquad
a_j\ge0,\quad\sum_j a_j=1.
\]

**Why not suppress only the slowest mode?** Several slow modes may matter at the desired accuracy; cancelling one can increase the others. Eigenvectors are also nonunique inside degenerate eigenspaces. The complete weighted sum is invariant under that freedom and weights near-degenerate modes continuously. Even perfect cancellation of one coefficient does not establish the best finite-time initial state.

For a future differentiable spectral objective, the Gibbs state and spectral data could be precomputed offline, with gradients flowing only through the preparation and MLP. This avoids eigenvector differentiation at crossings. The completed supervised run trained against stored teacher angles; it did not differentiate through spectral calculations. Inference needs only the instance parameters and trained network, not a new diagonalization. Teacher generation and physical evaluation still require expensive reference calculations at larger sizes.

The exploratory benchmark used \(t_j(p)\in\{0.5,0.75,1\}\,t_{\rm ref}(p)\), where \(t_{\rm ref}\) was the best tested simple baseline's trace-distance hitting time. Very short horizons emphasize initial closeness; extremely long horizons give tiny gradients. This horizon rule is recorded as part of the tested spectral proposal, not the current supervised loss. Any later revision should be selected using development/training/validation data and assessed on fresh held-out data if it was informed by the now-observed final test.

At low temperature, the conditioning of \(\sigma_p^{-1/4}\) and large spectral losses require care. Any normalization changes optimization scaling or dataset weighting and must be recorded. These concerns do not disappear merely because the spectral construction is mathematically valid. Validate operational performance using actual \(t_\epsilon\).

The implemented supervised loss is \(1-\cos(\theta_{\rm pred}-\theta_{\rm teacher})\). Raw angle mean-squared error would penalize equivalent representatives of a periodic angle. Physically distinct near-optimal teacher minima are retained in the data; they must not be averaged without checking the resulting control.

**Assisted learning, if later needed:** identify difficult instances in a separate training candidate pool, solve those cases more carefully, and add them to training. Preserve the held-out splits. Human assistance defines the task, constraints and diagnostics; numerical optimization adjusts the weights. Reinforcement learning is unnecessary for this first one-shot control task, though it could become relevant for sequential interventions.

Learning circuit parameters across Hamiltonian instances already has precedents, for example [Miao, Hsieh and Zhang, Physical Review Applied 21, 014053 (2024)](https://arxiv.org/abs/2308.01068). That work does not establish the proposed Lindbladian application. Novelty needs a focused review after the concrete task survives the feasibility test.

## 6. Baselines and evidence needed

Compare the learned or optimized start with:

- The original \(|0\rangle^{\otimes n}\) and simple fixed products such as \(|+\rangle^{\otimes n}\).
- Physically motivated product states, including alignment with the on-site field and interacting mean-field energy minimization, plus the direct shared-angle teacher.
- A modest random-product search and per-instance multistart optimization, with their classical budgets reported.
- Cheap mixed-state alternatives, especially \(I/2^n\) at high temperature. These lie outside the accepted pure-state ansatz, but are important practical competitors when their preparation is available; charge their actual preparation costs.
- For the learning claim, interpolation or nearest-neighbor reuse of previously optimized solutions.

The completed design keeps entire field-pair temperature curves in one split. The final test evaluated unseen Hamiltonian fields at the same four temperature nodes, not unseen temperatures. Validation selected the checkpoint, seed, RBF settings and simple rules before the test was scored. This test is now observed: model changes informed by its results require a fresh final assessment. Treat changes in system size as a separate experiment; a fixed-size MLP does not establish size transfer.

There are three distinct possible achievements: **useful product-state preparation**, **efficient prediction of that preparation**, and **net resource savings**. Each needs its own evidence. At larger sizes, compact inputs and outputs remain possible, but generating teacher data and verifying global relaxation become harder. This is an unresolved scaling obstacle, not something a small NN automatically removes.

## 7. Current artifacts and next step

1. **Physics reference:** the dense sampler, preparation states, spectral evolution and trace-distance hitting times are implemented in [warmstart/physics.py](../../warmstart/physics.py). Small-system numerical tests check generator action, target, channel properties and agreement with matrix-exponential evolution. They do not establish a theorem over the continuous parameter domain.
2. **Exploratory benchmark:** the six-case control comparison and adaptive follow-up checks are complete, including mean-field competitors and angle sensitivity. Their scope and conclusions remain in the benchmark report.
3. **Teacher data:** all 16 development and 384 final-design records were accepted. The manifests record configuration/source fingerprints, split membership and numerical audit results. Ready-to-load arrays, CSV exports, detailed records and sampled teacher curves are available; see [DATASET_CARD.md](DATASET_CARD.md).
4. **First NN:** the 353-parameter predictor is trained, with three complete seed runs and a validation-selected checkpoint in [runs/shared_ry_mlp_n3_v1](../../runs/shared_ry_mlp_n3_v1). The run report and inference workflow are in [FIRST_NN.md](FIRST_NN.md).
5. **Final test:** frozen comparisons are complete in [runs/shared_ry_test_v1](../../runs/shared_ry_test_v1), with the results and interpretation in [FINAL_TEST.md](FINAL_TEST.md). Provenance, selections, metrics, grouped intervals and baseline consistency passed an independent audit.
6. **Further work:** first establish what an NN should add beyond the stronger RBF comparator. Learning curves, other temperatures or system sizes are separate experiments, not conclusions of this result. Preserve the current run and use fresh final-test data for changes informed by it.

The implementation and reproducible commands are described in [README.md](README.md). The initial six-instance physics diagnostic is in [reference_validation.json](../../results/reference_validation.json). Its maximum Frobenius-norm discrepancy between spectral and direct evolution was approximately \(3.53\times10^{-11}\). The subsequent control benchmark is documented separately in [FIRST_BENCHMARK.md](FIRST_BENCHMARK.md).

Earlier related code in [lindblad_gap.py](/Users/mattycroci/Desktop/Phd_research/LLM_NN/LLM_NN_claud/candidate1_lindbladian_gap/lindblad_gap.py) is a historical reference, not the current implementation. Its local Pauli proposals are unnormalized, so its old time/gap results must not be compared directly with this dataset's normalized convention.

### Decision log

- **12 November 2026:** selected learned state preprocessing as the project direction. Confirmed fixed \(|0\rangle^{\otimes n}\) input and local single-qubit rotations for the first experiment. Recorded the remaining design as provisional. No experiments or training have been run for this new task.
- **12 November 2026, implementation update:** confirmed `LLM_NN_gpt/` as the working folder. Implemented the proposed small-system sampler and a smooth finite-time multimode training objective, derived its trace-distance bound, and passed the initial physics/gradient checks. The Hamiltonian family remains an exploratory choice; performance and scalability remain open.
- **12 November 2026, first benchmark:** completed six three-qubit control examples. Two moderate-temperature cases beat the best tested baselines by roughly 2–2.5 times; a shared Ry angle captures most of that gain. Mean-field preparation removes most of the apparent large low-temperature advantage. Spectral-loss minimization can worsen actual hitting time, so it is no longer the default standalone training recommendation. Study a smaller control target and actual tolerance-dependent performance before NN training.
- **12 November 2026, first training specification:** user confirmed uniform nearest-neighbor Ising interactions for n spins. Recorded a supervised-teacher approach, fixed n=3 pilot, one-angle 3->16->16->1 MLP, grouped data splits and an initial 16-instance teacher audit. These training/data choices are working specifications; no training run was launched.
- **13 November 2026, input/output clarification:** user explicitly selected a fixed sampler prescription for the first NN. Documented seed proposals versus filtered jumps, the dependence on temperature and tolerance, the difference between one shared angle, two shared Bloch angles and independent local angles, and the separation of teacher optimization, NN training and deployment. No dataset or model training was launched.
- **13 November 2026, completed data stage:** user confirmed one shared Ry angle on every qubit. Selected the existing `gaussian_kms_v1` construction with local XYZ/sqrt(3n) proposals for the fixed prescription. Generated and accepted all 16 development-pilot records and all 384 grouped dataset records (256 training, 64 validation, 64 test). Audited numerical validity, provenance and packaging without held-out performance analysis. No NN was implemented or trained; the next step is the small supervised PyTorch model using these data.
- **13 November 2026, first NN:** implemented the 353-parameter PyTorch predictor and completed three 2000-epoch CPU runs. Selected seed 11, epoch 1300 by mean validation hitting-time ratio; independently reproduced saved predictions, physical metrics and selection, with all 64 direct-generator checks passing. The full run took about 22.3 seconds locally. Frozen data/configuration artifacts remained unchanged. Final-test and comparator evaluation were pending at this stage.
- **13 November 2026, final test:** evaluated the unchanged checkpoint and validation-frozen comparisons on all 64 reserved examples. The NN closely matches the teacher and beats the selected simple rule, but cubic RBF interpolation is more accurate. Verified all 832 state checks and independently reproduced provenance, selection, metrics and grouped-bootstrap intervals. This establishes empirical fixed-n3 generalization to new field pairs, not an NN advantage, size transfer, novelty or net quantum resource saving. The test is now observed; future changes informed by it need fresh held-out assessment.

Future updates should revise the current specification and append consequential decisions or results here, keeping hypotheses separate from verified evidence.

- **13 November 2026, four-qubit frozen test:** evaluated the unchanged seed-11/epoch-1850 two-angle NN and validation-selected comparisons on all 64 reserved examples. Mean teacher ratios are NN 1.01687 and RBF 1.00425; NN wins 4, loses 59 and ties 1 against RBF. NN versus optimized shared angle is 34 wins/30 losses, with only 0.204% mean relative time saved. All 896 original-generator checks passed. Two best-found teacher labels were improved in a separate diagnostic without changing frozen metrics. No model or dataset was retuned.

## 8. Proposed next experiment after the four-qubit test

**Status, 13 November 2026: research proposal, not an implemented or trained experiment.** The user is willing to allocate a few hours locally. The following distinguishes observed limitations from the proposed expansion; the completed experiment above remains the current verified result.

The current problem is favorable to interpolation: it has three scalar inputs in a narrow box. There is also direct evidence of a training-objective mismatch. For seed 11, from selected epoch 1850 to final epoch 3000, validation circular loss fell from 0.00029806 to 0.00023105 while the mean physical time ratio worsened from 1.01631 to 1.03117. Training angle loss also fell. Seed 23 exhibits the same pattern. Better angle imitation therefore need not mean faster relaxation. There has been no width/optimizer ablation, so insufficient model capacity is not established. The teacher remains a best-found numerical control; alternative near-optimal controls and occasional missed minima make it unsuitable as a unique exact answer.

### Physical specification to pilot

Keep four qubits, open boundaries, uniform nearest-neighbor J=1, the existing normalized Gaussian KMS sampler, and trace-distance threshold epsilon=0.01. Introduce four site-dependent longitudinal fields:

\[
H=-J\sum_{i=1}^{3}Z_iZ_{i+1}-h_x\sum_{i=1}^{4}X_i-\sum_{i=1}^{4}h_{z,i}Z_i.
\]

Inputs are `(hx/J, hz1/J, hz2/J, hz3/J, hz4/J, beta*J)`; outputs are four independent Ry angles, preparing the product of `Ry(theta_i)|0>` states. A conservative first parameter box retains hx/J in [0.2,1], each independently sampled hz_i/J in [0.1,0.3], and beta*J in [0.75,1.5]. These are proposed bounds: the pilot must determine whether this field variation produces useful extra control freedom. If not, revise the development regime before creating a final test split. A uniform-field Hamiltonian is reflection symmetric, but symmetry alone does not prove that a restricted product-state optimizer must be symmetric.

A 6->64->64->4 tanh MLP has 4,868 parameters and is sufficient as the first architecture to test. Reflection augmentation must reverse both local fields and controls; reflected copies and all temperatures of a Hamiltonian belong to one split. A size-transfer architecture is a later question.

### Staged work and decision criteria

1. On the existing training/validation data, compare the current training procedure with a width-64 model and with direct physical-time fine-tuning. Keep capacity and loss changes separate. The old test is observed and cannot serve as a fresh final assessment.
2. Run a separate 16-32-instance development pilot for the new field family. Compare optimized shared, edge/bulk, and independent four-angle controls, retaining tied-control candidates among the four-angle seeds. Use physically motivated and random multistart local optimization, not a four-dimensional Cartesian grid. Repeat a subset with a stronger budget to check teacher-search stability. Measure generator construction, objective/gradient throughput, memory and teacher cost. A proposed continuation gate is at least 5% median time reduction relative to the best tied-control reference, with numerical/search uncertainty appreciably smaller than that gain; this is a project decision threshold, not a physical guarantee. Retain tail statistics even if the median gate fails.
3. If the pilot passes, aim initially for about 1,024 training examples, 256 validation and 256 fresh test examples, with disjoint complete Hamiltonian groups. Reduce this count if measured teacher/gradient cost requires it. A few-hour allocation is a budget, not a measured runtime prediction. Reserve time for numerical verification and baseline evaluation, not just NN updates.
4. Pretrain using periodic angle imitation, then fine-tune normalized actual hitting time `t_epsilon / t_reference`, with positive per-instance reference times held fixed. Differentiate the threshold equation implicitly where trace distance is differentiable and its time derivative is strictly negative. Check gradients against finite differences and detect singular residuals or nearly flat crossings; define a fallback before enabling such updates. Cache each instance's generator/spectrum and differentiate only through state preparation. The earlier weighted spectral loss is not an equivalent replacement for this objective.
5. Compare with validation-tuned circular RBF/kernel predictors, simple physical controls, and the numerical teacher. Report training-data size and total physics evaluations. A secondary test compares NN-seeded and RBF-seeded local refinement under the same online objective-evaluation budget. Direct NN inference and refinement-assisted inference must have separate results. Use fresh grouped test data and paired uncertainty estimates; compare multiple NN seeds. Greater input dimension does not guarantee a learned advantage.

The learning setup is an instance of [amortized optimization](https://arxiv.org/abs/2202.00665): spend offline effort to reuse structure across related control problems. Practical interpolation competitors remain available as data grow, including [local RBF interpolation via a neighbor limit](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.RBFInterpolator.html). A useful control advantage, an NN-specific computational advantage, and a net quantum resource advantage are separate claims.

### Measured local cost and reason to postpone increasing n

The completed n4 baseline generated 384 teacher records in 1,758.6 seconds with four workers, before exceptional-label refinements. The complete three-seed NN training took only 32.5 seconds. Teacher generation, rather than fitting this small MLP, dominated that experiment.

A fresh single-instance timing on 13 November used uniform hx=0.6, hz=0.2, beta=1.125, one BLAS thread and a shared Ry angle of 1 radian. Median hitting-time evaluations used 20 repeats after one warm-up:

| Qubits | Problem construction | One hitting-time evaluation | Four retained dense arrays |
|---|---:|---:|---:|
| 4 | 0.0245 s | 0.513 ms | 4 MiB |
| 5 | 0.860 s | 5.470 ms | 64 MiB |

The four arrays are the Liouvillian, Hermitian parent, eigenmode matrix and scaled eigenmode matrix. Their memory excludes other arrays, temporaries and process overhead. These are representative timings for the existing uniform-field implementation, not a benchmark of the proposed teacher or a complete training forecast. Increasing n alone leaves a uniform model's three input parameters unchanged while sharply raising dense reference cost. First test richer instance/control structure at n4; consider n5 only after a useful advantage and its cost have been measured.

## 9. Scaling assessment and bounded dataset-feasibility check

**Research direction, proposed 13 November 2026:** use the small-system experiments as a controlled proof of principle for learning inexpensive preparation across a specified noncommuting Hamiltonian/sampler family. A stronger eventual target is transfer across chain lengths with independently verified savings. Neither the existing fixed-size NN nor a larger n4 dataset establishes this. Generalization to new parameters, to unseen sizes, and to a different Hamiltonian family are separate claims.

### What scales and what does not

A shared per-site predictor can take O(n) local Hamiltonian parameters and output n angles. Its weights can be independent of n, and the product rotations have depth one with n parallel gates. The dominant obstacle is generating physical training signals and checking the result. The current implementation diagonalizes H, constructs the full Lindbladian and parent, and diagonalizes the complete parent; it explicitly supports n<=5.

For complex128, one density matrix uses 16*4^n bytes and one dense superoperator uses 16*16^n bytes:

| n | One density matrix | One dense superoperator |
|---|---:|---:|
| 4 | 4 KiB | 1 MiB |
| 6 | 64 KiB | 256 MiB |
| 8 | 1 MiB | 64 GiB |
| 10 | 16 MiB | 16 TiB |
| 20 | 16 TiB | 16 YiB |

These are single arrays, not complete working-memory requirements. Matrix-free evolution could remove the superoperator-storage obstacle at n10, but dense filtered jumps, repeated propagation, target-state construction and global trace-distance evaluation remain costly. At n20 even a general density matrix is too large locally. Direct physical-loss learning or reinforcement learning still requires those evaluations; eliminating teacher labels alone does not eliminate the simulator.

Local Pauli proposals do not make the filtered jumps strictly local: filtering involves Heisenberg evolution under the full H. Quasi-local truncations need an error analysis. [Ding, Li and Lin](https://arxiv.org/abs/2404.05998) provide the sampler framework; [Hahn et al.](https://arxiv.org/abs/2506.04321) prove controlled spatial truncation and rapid mixing at sufficiently high temperature under their local-Hamiltonian assumptions. Those guarantees have not been checked for our current parameter box. [Locally purified tensor-network evolution](https://arxiv.org/abs/1412.5746) provides a possible 1D reference method with positivity and trace-norm error control, conditional on manageable representation/compression costs. Adapting it to this quasi-local sampler and checking the Gibbs target are substantial separate tasks.

The second obstacle is physical transfer. A local control predictor can only exploit the information in its receptive field; collective slow modes can depend on the whole chain. Initialization changes mode coefficients, not the generator or its spectral gap. Approximate cancellation can reduce a fixed-accuracy hitting time without changing the asymptotic decay rate. There is no general guarantee that n product rotations suppress every relevant slow sector. The n4 interior sites are only one bond from an edge, so they provide weak evidence about a large chain's bulk.

### Proposed progression

1. Establish learning value at n4, with accurate physical evaluation and strong kernel/control baselines. Record fields as site arrays and controls as one angle per site so the schema supports later lengths.
2. Train a small shared local model on several manageable sizes and test on genuinely unseen sizes. Preserve an ordinary fixed-size MLP comparator. Develop and cross-check a matrix-free or controlled tensor-network reference on overlapping small sizes before relying on it at larger n.
3. Attempt n10-20 only in a regime with a defensible reference method. Include boundary/bulk and correlation-range checks. If the measurable goal becomes relaxation of local observables, report that as a different, weaker goal than global trace distance 0.01.

Use a consistent rate convention across sizes: local proposals P/sqrt(3n) rescale the generator relative to an unnormalized sum. Count preparation and sampler-implementation costs when making a net quantum-resource claim. A tractable quadratic/Gaussian model could provide a separate scaling sandbox, but requires compatible jumps and state controls; a free Hamiltonian alone does not make the current sampler Gaussian. Merely changing to a more complicated H does not resolve the reference-cost obstacle.

### Measured four-case diagnostic

The new [diagnostic script](../../experiments/local_fields_feasibility.py) is deliberately separate from the frozen implementation. It reuses the Gaussian KMS equations with four local hz fields and checks the uniform limit against the original builder. Its SpectralProblem.hz array is diagnostic-only; uniform-field-specific helpers are not used. [Results and source fingerprints](../../results/local_fields_feasibility_v1/summary.json) record the fixed search budgets and each optimizer's status.

The uniform-limit H, generator and Gibbs state match exactly. All four new instances pass KMS, stationarity, trace preservation and unique-zero-mode checks, with direct matrix-exponential checks before, at and after the reported final crossing.

| Field pattern and beta | Best achieved tied-angle time | Best achieved four-angle time | Reduction | Per-case wall time |
|---|---:|---:|---:|---:|
| Gradient, 0.75 | 16.32879 | 15.93086 | 2.44% | 1.26 s |
| Gradient, 1.50 | 34.96141 | 30.16460 | 13.72% | 5.37 s |
| Alternating, 0.75 | 13.29141 | 13.16485 | 0.95% | 1.50 s |
| Alternating, 1.50 | 23.41518 | 22.83200 | 2.49% | 2.61 s |

Gradient fields are [0.10,0.15,0.25,0.30] with hx=0.4; alternating fields are [0.10,0.30,0.10,0.30] with hx=0.8. J=1 and epsilon=0.01 throughout. Construction took 23.2-25.1 ms per case; one hitting-time evaluation took about 0.49-0.57 ms. All four cases together took 10.79 seconds. Maximum direct crossing residual is 8.41e-13 and direct/spectral state discrepancy 2.67e-15.

Some individual optimizer starts exhausted their evaluation budget, although every retained final control had a converged returned candidate within the recorded tolerance. No independent doubled-budget search was performed. These four hand-chosen cases demonstrate computational feasibility, not globally optimal labels, a representative gain estimate, or a passed full-pilot continuation gate. The next data decision needs the 16-32-instance representative pilot and stability audit described in Section 8. A full n4 dataset within a few hours is plausible but not yet measured. No full new dataset or NN was generated in this assessment.

## 10. Affordable rewards: ideas before implementation

**Status, 13 November 2026: discussion only.** The user proposed rewarding short-time convergence behavior and terminating poor trials early. No reward implementation, new training or dataset generation accompanies this assessment. The motivating diagram remains:

\[
(H,\beta)\xrightarrow{\mathrm{NN}}\theta
\xrightarrow{\mathrm{prepare}}\rho_\theta
\xrightarrow{e^{t\mathcal L}}\rho(t)
\xrightarrow{\mathrm{evaluate}}\mathrm{reward}.
\]

Teacher-free training removes optimal-angle labels, but still needs a usable evaluator. A fixed deadline is legitimate: if a candidate fails the chosen convergence criterion at T, there is no need to follow it to its eventual hitting time. Predicting deadline failure from a much earlier velocity is a separate, generally heuristic step. Neither a large instantaneous state velocity nor a large initial decrease of true distance ensures a shorter eventual hitting time.

### Exact illustrative counterexample

This is a mathematical example, not project benchmark data; its mixed initial states lie outside the current pure-product ansatz. Consider three independent depolarizers L=sum_i gamma_i(R_i-id), where R_i replaces site i by I_i/2 and gamma=(10,1,0.1). The unique stationary state is I/8, the Gibbs state of H=0 at any beta. The valid initial states

\[
\rho_A=(I+0.4Z_1+0.2Z_3)/8,\qquad
\rho_B=(I+0.4Z_2)/8
\]

have exact trace distances

\[
D_A(t)=\max\{0.2e^{-10t},0.1e^{-0.1t}\},\qquad
D_B(t)=0.2e^{-t}.
\]

Both start at D=0.2. Their initial distance-decrease rates are 2 and 0.2, respectively, but their times to epsilon=0.01 are 23.02585 and 2.99573. Relative initial decay rates and the norm of the initial derivative also prefer A. Fast early components conceal A's slow tail. This refutes a universal velocity-ranking principle, while leaving open whether a calibrated proxy works within our restricted family.

### Candidate approaches

1. **A few local observables or small-block marginals at several short times.** Use site magnetizations, nearest-neighbor correlations and selected longer-range/collective features, with thermal reference values when available. Include endpoint errors and persistence across windows rather than a slope alone. Local thermal values still require estimation and error accounting. Their estimation may be easier than constructing the full Gibbs state, but isolated-patch Gibbs states are not automatically the correct global Gibbs marginals.
2. **Precompute observable evolution and reuse it across preparations.** For a fixed complete generator, set B_jk=exp(t_k L^dagger)O_j. Then m_jk(theta)=Tr[B_jk rho_theta]. Evolve each observable once, and contract it with many candidate product states. With an MPO of bond dimension chi, a product-state contraction costs O(n chi^2) for fixed qubit dimension. Differentiating those contractions is straightforward. Observable evolution and its compression can still become expensive; changing H, beta, jumps or filter generally requires a new cache. This is the reuse advantage of [Heisenberg-picture DMRG](https://arxiv.org/abs/0808.0666).
3. **Buffered local patches or controlled tensor networks.** For short-range bounded generators, local-observable evolution can be approximated by dynamics on a surrounding patch, with error controlled by the buffer and time; see [Barthel and Kliesch](https://arxiv.org/abs/1111.4210). Our filtered sampler is quasi-local rather than strictly finite-range. Its spatial truncation must include jumps and the coherent correction, using bounds such as [Ding, Li and Lin, Proposition 20](https://arxiv.org/html/2404.05998v5#S3.SS4). Short physical time and bounded beta can help; small patches at long times or low temperatures are not guaranteed. This reduces the cost of evaluating chosen local features, not the cost of certifying arbitrary global states.
4. **Progressively increase evaluation effort.** Give every candidate a cheap first assessment, then extend the horizon, patch size or measurement count for promising or uncertain candidates. Retain random audits of rejected candidates to detect preparations that start slowly but later overtake others. Under statistical/model uncertainty this is a budget-allocation heuristic; exact early rejection needs a certified bound such as the one below.
5. **Learn remaining-time predictions from short histories.** A separate critic could learn from small-system full trajectories and predict a long-time score from short-time local measurements. It needs held-out-Hamiltonian and held-out-size validation, uncertainty handling, and deliberate optimization against it to expose exploitable errors. It is a later option, not a way to declare large-n global convergence without independent evidence.

The proposed observable-based reward pipeline is

\[
(H,\beta)\to\theta\to\rho_\theta
\xrightarrow{\text{short evolution}}\{\langle O_j\rangle_{t_k}\}
\xrightarrow{\text{calibrated score}}r.
\]

An example candidate reward is the negative weighted sum of squared errors m_jk(theta)-m_j^Gibbs over selected times and observables. It is a proxy for the original hitting-time objective, not an equivalent definition. Matching local data alone does not certify global trace-distance accuracy.

### What can be certified cheaply in favorable cases

For a Hermitian observable O, trace-norm duality gives

\[
D(\rho,\sigma)\geq
\frac{|\operatorname{Tr}[O(\rho-\sigma)]|}{2\|O\|_\infty}.
\]

A measured discrepancy can therefore certify failure of global convergence at a given time. Agreement cannot generally certify success. Reduced-state trace distances are also lower bounds on global distance.

Writing m(t)=Tr(O rho_t), the derivative obeys |m'(t)|<=||L^dagger O||_infinity. Hence, at t<T, the inequality

\[
|m(t)-m_\sigma|-(T-t)\|\mathcal L^\dagger O\|_\infty
>2\epsilon\|O\|_\infty
\]

certifies that the candidate cannot reach global tolerance by T. This is a conservative future-speed bound, not an extrapolation from the observed instantaneous slope. Numerical, sampling, target-estimation and truncation uncertainty must be included before treating it as a certificate.

A small residual can certify proximity only with conditioning information. If a known uniform bound ||exp(tL)X||_1<=C exp(-kappa t)||X||_1 holds for all Hermitian traceless X, then the resolvent identity yields D(rho,sigma)<=C||Lrho||_1/(2kappa). Estimating C and kappa heuristically is not a certificate; evaluating the global residual may itself be expensive.

### Proposed next decision experiment

Before training another NN, compare candidate cheap scores against actual hitting times on small systems. Use new Hamiltonians grouped across temperatures, with development and held-out groups; candidate preparations should include broad samples, physical starts, near-optimal states and perturbations. Choose horizons from development data alone, not an unavailable true hitting time or large-system gap.

Measure selected-state regret t_selected/min_candidate(t)-1, the rate at which screening discards every near-best candidate, worst-case errors, and actual evaluation cost. Rank correlation alone is insufficient. After choosing a score, optimize directly against it and check whether its apparent improvement survives the true physical objective. This adversarial check is motivated by the earlier spectral-proxy failure. Small-n success remains evidence about those instances, not a certificate of large-n transfer.

The preferred initial combination to investigate is local measurements at several times, Heisenberg-picture reuse or buffered patches, and progressively allocated evaluation effort. Retain the original global hitting-time goal as the calibration benchmark; any eventual switch to local-observable relaxation must be declared as a change of task.

## 11. Completed reward comparison

The user authorized the reward test before further NN construction. A separate package, `warmstart/reward_study/`, implements exact reusable Heisenberg observables, the frozen reward comparison, independent result auditing and plots. It leaves the prior trained models and datasets intact. The new configuration is `configs/reward_study_v1.json`; all raw records, feature arrays and frozen selections are under `results/reward_study_v1/`.

The 96 instances contain 48 development cases and 48 audit cases, grouped into complete three-temperature curves for 32 Hamiltonians. Each instance has 128 controls drawn without using convergence-time labels. Development selected the mean squared thermal expectation error of all 39 single-site and adjacent-pair Pauli observables at time 16. The selection was written and hashed before audit evaluation. All times use the existing normalized generator clock; no instance-specific gap or true hitting time determines the observation horizons.

The selected reward finds the pool winner on 25/48 audit cases and a candidate within 5% on 31/48. Mean excess time is 13.29%, the 90th percentile is 50.02%, and the worst is 121.92%. At beta=0.75, 1.125 and 1.5, the mean excesses are 0.56%, 4.14% and 35.17%. These temperature results are exploratory subdivisions of the same audit, not fresh evidence for a post-hoc domain choice. Initial local-error velocity and initial stationarity residual perform poorly, with no selections within 5% of the pool best.

The fixed 128->64->32 progressive screening stages retain every candidate within 5% of the pool best on all 48 audit cases. Their final pair-distance ranking matches evaluating the time-16 pair distance for all candidates. The remaining errors therefore arise from final local ranking in this sample. Screening reduces modeled continued-evolution work, but needs more cached-observable contractions than endpoint-only scoring; the reported cost models are not measured wall-time speedups.

On eight predetermined audit instances, the reward-selected result of four budgeted local searches is on average 9.95% slower than a matched-cap search using actual convergence time. One of the 32 starts improves the proxy while worsening actual time by 24.76%; that start is not the final reward-selected output. The proxy optimizer takes 0.340 seconds and the direct-time optimizer 3.553 seconds, excluding shared setup and validation. Finite-budget direct optimization is not a certified optimum.

All 112 labelled direct-generator checks pass. Thirteen focused tests cover the numerical kernel and protocol. The independent audit checks 204 artifact hashes, five source hashes, 147,456 reward values, grouped statistical summaries, freezing/selection policies and objective budgets, and replays the 112 states at 336 original-generator evolution times. It reports success without changing frozen results.

This is evidence for cheaper reward evaluation and a useful warmer-regime surrogate, not yet for a globally reliable objective across the full box or for large-n computation. Time 16 is a median 70.24% of the best candidate's actual convergence time and is at or beyond that convergence in 12/48 audit cases. The favorable reward is therefore not uniformly a very-short-time predictor. A future revision should test longer or more informative checks, or a specified fixed-beta regime, on fresh held-out data. Scaling still requires replacing dense spectral preprocessing by compact operators or controlled patches and independently validating what local agreement implies for the intended goal.

## 12. Buffered-patch validation and current decision

The completed `warmstart/patch_study/` experiment uses beta=0.75, independent site rotations and the same Gaussian KMS sampler. Its per-site proposal normalization P/sqrt(3) gives L_site=n L_old; fixed tau=4 is exactly the prior time16 at n=4. Patches retain those per-site rates and do not renormalize by their own size. Each observable is evaluated on its support plus b neighbors on each side, using the restricted open-chain Hamiltonian and the patch's own Gibbs target. Only local product kets and cached evolved patch operators are needed on the deployment path.

On the fresh exact comparisons, the exact-reward winner is on average 1.16%, 0.95% and 0.54% slower than the best of 128 candidates at n=4,5,6. One-neighbor patch choices incur additional mean penalties relative to that exact-reward winner of 48.82%, 96.93% and 108.56%. Two-neighbor penalties are 2.02%, 28.38% and 18.46%, with worst cases 17.07%, 73.19% and 68.93%. Every n/buffer fails at least one predeclared empirical criterion. The four-spin b=2 case already evaluates 84.62% of its observables on the full chain, so it is weak evidence for a genuinely local approximation.

The isolated target-error diagnostics identify an actionable issue: with b=2, supplying the exact thermal target reduces the five-spin mean penalty to 1.10% and the six-spin mean penalty to 7.41%. Dynamics errors remain, and at b=1 target/dynamics biases sometimes compensate. The next candidate refinement is to decouple static thermal-reference patch size from dynamic patch size and avoid full spectral preprocessing of each dynamic patch. This is a proposed next experiment, not an implemented fix or a guarantee.

The b=1 evaluator executed n=10,20,40 with measured setup 0.112, 0.247, 0.535 seconds and cached 128-state query times 3.40, 7.67, 16.05 milliseconds. It never constructs the full-chain state, Hamiltonian or Gibbs matrix. These timings apply to the approximation that failed the accuracy comparison; they are not evidence of an accurate high-n reward. At fixed patch width its construction has linear chain-size dependence, but dense setup is exponential in patch width. On n=6, standalone setup estimates increase from 0.048 seconds at b=1 to 10.967 seconds at b=2.

All 16 focused tests pass. Independent auditing verifies 57 artifact hashes, four source hashes, 216 ranking comparisons, error decompositions, size/clock conventions and all reported acceptance gates, plus original-generator/matrix-form replay on four-, five- and six-spin states. These checks confirm the failure is in approximation quality, not a detected numerical implementation error. No existing NN or dataset was changed, and no new NN was trained. Keep the observable objective, improve and validate its evaluator, then revisit NN construction.

## 13. Larger thermal references and matrix-free Krylov dynamics

The user authorized this refinement while keeping large n as the goal and explicitly deferring NN construction. The separate `warmstart/krylov_patch/` package implements the same Gaussian KMS dynamics using direct Hilbert-matrix actions and fully reorthogonalized Lanczos evolution of observables. It never forms a full Liouvillian on the deployment path. Thermal targets are computed independently on a separately chosen region; the KMS weighting for evolution still belongs to the dynamic patch. The per-site normalization and endpoint tau=4 remain fixed.

The main study uses eight fresh Hamiltonians at each of n=4,5,6 and 128 fixed candidate product states. Eight buffer combinations are declared before production. Larger thermal targets alone do not rescue one-neighbor dynamics. With two-neighbor dynamics, changing the thermal buffer from two to four reduces mean time excess from 23.14% to 1.78% at n=5 and from 30.51% to 4.09% at n=6. Three-neighbor dynamics and four-neighbor targets give mean six-spin excess 2.01%, rank correlation 0.999071 and best-13 overlap 94.23%. The worst excess of 16.06% narrowly misses the preset 15% criterion, so the result is improved average behavior with a remaining tail, not uniform reliability.

The two separately configured eight-spin checks use a full-system matrix-free Krylov reference for endpoint rankings, then direct GKLS trajectories only for frozen method winners, full-reward winner and field baseline, including two explicitly nondeployable exact-thermal-target diagnostics. No best-of-128 convergence-time reference is claimed at n=8. The (3,4) choices converge at 6.23478204 and 9.37185343 per-site time units, versus 6.23478204 and 9.12959100 for the full-reward choices. Their rank correlations are 0.998180 and 0.996635. These are two promising examples; only 10.34% of dynamic and 37.93% of thermal observables use the full chain at this size.

Krylov reproduces matching spectral patch features within 1.351e-10. Median six-spin buffer-two dynamic setup falls from 10.937 seconds to 0.171 seconds; tiny patches can still favor dense diagonalization. For n=20, the paired (2,4) method needs 2.680 seconds of combined setup, 74.2 milliseconds per 128 candidate queries and 9.57 MiB of evolved operators. The wider (3,4) method on exactly the same Hamiltonian and candidates needs 33.060 seconds, 99.9 milliseconds and 133.90 MiB. The main (2,4) cost path also runs at n=10 and n=40. These large-chain measurements establish computation cost only, not ranking or global-convergence accuracy.

Fourteen tests pass. The main independent audit verifies 57 artifact hashes, six source hashes and 576 ranking comparisons; the supplement verifies 11 artifact hashes, six source hashes and 12 comparisons, frozen selected-state timing, oracle labels and paired cost provenance. Independent complex eight-spin GKLS replay agrees at approximately 1e-11. Both production runs and prior frozen artifacts are preserved. The Lanczos error estimate includes inverse Gibbs weighting and recurrence defects, but is a floating-point analytic estimate rather than a formal certificate; it does not bound spatial patch error.

Decision at the end of that study: retain the improved evaluator and test continuous optimization on fresh manageable cases before NN construction. That requested stress test is now completed in Section 14. Larger-system accuracy, appropriate buffer growth, cache memory across many Hamiltonians and end-to-end preparation cost remain open.

## 14. Continuous-angle stress test and transition to the NN

The user authorized continuous optimization of the 3/4 reward on fresh six- and eight-spin Hamiltonians at beta=0.75, with no NN yet. The new isolated package `warmstart/angle_study/` adds exact gradients for the independent real-Ry product ansatz, a frozen search protocol and independent result auditing. The old physics modules, datasets, models and studies remain unchanged.

Six n=6 and four n=8 Hamiltonians were drawn from the existing hx in [0.2,1], hz_i in [0.1,0.3] regime with a new seed. Each patch and full-system observable objective received the same eight physical/Sobol starts and a hard cap of 250 joint value/gradient calls per start. Each winner was frozen using only its own loss before cross-reward analysis and actual trajectory validation. All 160 optimizers converged, with at most 189 calls; the full-system comparator optimizes observable loss, not actual convergence time or a certified global optimum.

The 170 direct trajectories cover all eight starts and all eight patch endpoints per case, plus the selected full-reward endpoint. Patch-selected convergence times are on average 1.152%/5.307% above the full-reward choices at n=6/8, with worst excesses 1.988%/7.863%. Mean per-case time reductions over field alignment are 46.06%/49.91%, and over mean field 71.84%/69.31%. Selected controls beat both baselines on all ten cases, although the weakest gain over field alignment is only 0.417%.

No seed-to-endpoint reward or time reversal occurs. Nevertheless, all 80 patch paths contain late best-so-far-patch steps that lower patch loss while raising full-system loss by more than the declared numerical margins. Among selected paths, the final full loss exceeds the best earlier patch-incumbent full loss by median 0.451%/0.459% and at most 4.562%/1.598% at n=6/8. These are small but genuine spatial discrepancies; earlier intermediate states were not timed, so they do not establish corresponding time reversals. They were analyzed only after the frozen selections, with no feedback into optimization.

The completed run took 390.90 seconds. Median cold patch setup plus eight-start optimization takes 0.405 seconds at n=6 and 3.750 seconds at n=8; corresponding full-reward costs are 0.488 and 19.557 seconds. Actual-time validation is separate, about 2.05 and 71.27 seconds per case. Eleven tests and independent numerical/provenance checks pass; the largest ODE/Krylov endpoint disagreement is 8.512e-11. A stopped first attempt is preserved: a Hermiticity check triggered globally tighter ODE tolerances, with no relaxed threshold or change to the design, objective, optimizer or winners.

This stress test motivated a small NN predicting one angle per site, trained through the differentiable local reward and judged on independently held-out full-system convergence times. That NN experiment is now complete and recorded in Section 15. Large-n accuracy remains open: the eight-spin stress-test sample is small, patch errors remain visible, and local-moment loss does not certify global trace-distance convergence. The complete stress-test report, case table, cost accounting and file map are in [ANGLE_STRESS_STUDY.md](ANGLE_STRESS_STUDY.md).

## 15. Completed six-qubit NN training and held-out test

The open Ising chain has J=1, beta=0.75, hx in [0.2,1] and independent hz_i in [0.1,0.3]. The fixed Gaussian KMS sampler and per-site clock are unchanged. Seven Hamiltonian parameters enter a reflection-equivariant chain network with shared site weights, width 32 and five message-passing rounds; its 10,561 parameters produce six independent Ry angles as residuals on field alignment. The training loss is the mean squared mismatch of all 63 single-site and neighboring-pair Pauli expectations at time four, using dynamics buffer three and thermal-reference buffer four. The corresponding reward is the negative loss.

Fresh splits contain 512 training, 64 validation and 64 final-test Hamiltonians. Eight-start patch optimization supplies assisted labels. Each of three seeds receives 200 supervised warmup epochs and 1,000 differentiable-physics epochs. Actual validation trace-distance hitting times select seed 11 at physics epoch 500, total epoch 700, across 36 predeclared checkpoints. Interpolation is selected independently from six symmetry-aware circular RBF configurations using the same validation Hamiltonians. No test physics is generated until both choices are frozen; all nine test preparations are frozen before evaluating their times.

All 64 test cases reach global trace distance 0.01. Mean sampler times are 5.423823 for the NN, 5.449509 for RBF, 5.448957 for the patch-reward optimizer, 5.386777 for the full-system-reward optimizer, 5.478968 for a patch-optimized shared angle and 10.304592 for field alignment. Both multistart references optimize observable loss under a finite budget, not actual hitting time or a certified global optimum.

The NN wins against RBF on 51 cases, loses on 12 and ties on one at relative tolerance 1e-4. Its mean per-case time reduction is 0.436%; the exploratory paired-bootstrap 95% interval for the geometric time ratio is [0.994120,0.997126]. Mean per-case reductions are 44.86% against field alignment and 0.947% against the shared-angle reference. Three NN preparations are slower than field alignment, by at most 8.55%; both reward-optimized references also lose to field alignment on these three Hamiltonians. The NN's patch loss never beats the patch reference, despite beating its actual time on 58 cases. This is evidence of the imperfect relationship between local observable loss and global convergence time. The comparison assesses assisted plus physics-refined learning against label interpolation; it does not isolate architecture from access to additional physics gradients.

Training/validation cache and label generation took 190.31 seconds; three-seed training with physical checkpoint validation took 23.17 minutes. Final interpolation selection and held-out comparison took 245.12 seconds. Warmed single-query CPU times are 0.281 ms for NN and 0.0613 ms for RBF, versus a median 0.560 s for cold patch setup plus eight-start control optimization. The NN has a small physical-accuracy advantage over interpolation here, while interpolation remains faster for an individual query. CPU costs and physical sampler-time reductions are reported separately.

Twenty-two focused tests, all 576 final trajectories, a 1,381-entry provenance audit and an independent complex physical-basis replay pass. There are no numerical retries in NN validation or final testing. Frozen best-found teacher labels retain their line-search status flags and numerical gradients in the report. Prior studies and checkpoints are unchanged. The model body is `warmstart/patch_nn/model.py`, selected weights are `runs/patch_nn_n6_v1/selected.pt`, and final results are in `results/patch_nn_n6_v1/`.

The proposed six-to-eight-spin transfer test is now complete and recorded in Section 16. The shared-weight core accepts other chain lengths structurally, but five message rounds cover the entire six-spin training chain and many six-spin reward patches cover the full system. Larger-n usefulness still needs direct testing, cache-memory control and independent assessment of the local reward. The original six-spin experiment did not train or test at larger sizes. Its complete tables, plots, inference example, audit details and implementation map are in [SIX_QUBIT_NN.md](SIX_QUBIT_NN.md).

## 16. Completed frozen transfer to eight spins

The selected six-spin checkpoint was applied through its existing shared-weight chain interface to a new fixed 32-case eight-spin Latin-hypercube design. Beta=0.75, J=1, hx in [0.2,1], site fields in [0.1,0.3], the Gaussian KMS sampler, time normalization, 3/4 reward at time four and epsilon=0.01 are unchanged. The 10,561 parameters and normalization were not retrained or refined. All learned predictions preceded test physics, and all nine controls were frozen before convergence-time evaluation. Prior eight-spin Hamiltonians and their reflections were excluded.

Mean actual times are NN 8.804740; window-transferred six-spin RBF 12.059710; eight-start patch optimization 7.094002; eight-start full-system-reward optimization 6.723774; optimized shared angle 7.406650; field alignment 14.036698; mean field 22.674197; zero 22.679575; plus 21.207815. The RBF uses all three overlapping six-site windows with circular averaging and its frozen six-spin settings; it is a specified transfer heuristic with artificial window boundaries, not a trained eight-spin interpolator. The optimized references minimize observable loss under finite budgets, not certified minimum hitting time.

The NN beats field alignment on 30/32 cases, window RBF on 29/32, and mean field, zero and plus on all 32. Its mean per-case time reductions are 35.57% versus field alignment and 22.92% versus window RBF. It loses to patch optimization, full-reward optimization and the optimized shared angle on all 32 cases, with mean slowdowns of 27.88%, 34.25% and 22.92% respectively. Its worst slowdowns are 80.76% versus patch optimization and 21.04% versus field alignment. This is evidence of useful partial transfer, but a substantial loss of accuracy against optimized controls.

The NN's mean patch loss / patch-reference loss is 3.522906 (worst 16.471119), compared with near-reference loss in the six-spin test. The deficit therefore concerns the training objective itself and cannot be assigned solely to local reward versus global time mismatch. Boundary/context changes are plausible explanations, not established causes or evidence that a bigger model is necessary. A separate reward limitation persists: NN patch and full-observable losses beat field alignment on every case, yet two NN states converge more slowly. Patch optimization averages 5.15% slower than full-reward optimization.

Production took 31.74 minutes with two workers: 12.35 minutes for reference preparation and 19.37 minutes for physical validation. Single warmed predictions cost 0.299 ms for NN and 0.218 ms for window RBF. Median patch setup plus eight-start optimization costs 6.735 seconds in the two-worker workload. The real patch-operator cache is about 8.45 MiB per Hamiltonian; 512 raw caches alone would require about 4.22 GiB. Full-system trace-distance validation remains a small-system diagnostic, not the proposed large-n training objective.

Six focused transfer tests, all 288 production trajectories and the independent audit pass. One zero-state trajectory used a predeclared tighter numerical tolerance and then passed; no state or acceptance threshold changed. All selected optimizer runs converge. Prior experiments and the six-spin checkpoint remain unchanged. The independent audit reconstructs predictions, rewards, statistics and provenance, then replays six complex physical-basis trajectories for the worst NN/patch and NN/field cases. Its largest endpoint discrepancy is 6.1908e-12 and threshold residual 9.2523e-13; all nearby-time brackets and physical-state checks pass. This is numerical validation, not a rigorous convergence certificate.

The next proposed step is mixed-size training or fine-tuning of the existing architecture, initially at six and eight sites, followed by fresh eight-spin testing and a new larger-size transfer test. The present evidence does not justify assuming that increasing network size alone solves the transfer problem. No retraining was performed in this experiment. The complete tables, costs, cases, plots and file map are in [EIGHT_QUBIT_TRANSFER.md](EIGHT_QUBIT_TRANSFER.md).

## 17. Mixed-size training through twenty spins

The user authorized a local n20 model with mixed-size training, one Ry angle per site, beta=0.75 and the 3/4 observable reward. A pre-training cost pilot led to packed real operator caches and exact analytic angle derivatives passed into PyTorch. The model is a reflection-equivariant shared-chain network with width 64, eight message rounds, boundary/length features and pooled context; it has 74,817 trainable parameters.

The frozen design contains 224 training, 40 validation and 64 test Hamiltonians at n=6,8,12,16,20. Two seeds each ran 200 circular-imitation warmup and 600 physical-loss epochs, with equal size weighting. Validation selected seed 11 at physics epoch 600, before test physics was generated. Data generation took 56.66 minutes, training and validation 87.60 minutes, and final evaluation 34.31 minutes of active run time including recovery and test-cache generation. Warmup updates across both seeds took only 40.11 seconds; physics updates took 82.63 minutes and improved the selected seed's normalized validation loss by a further 0.569%.

At n20, NN mean per-instance Q/Qteacher is 1.003234 and the worst is 1.011077. It beats same-size RBF, shared-angle control and the frozen six-spin NN on reward in all 16 cases. RBF has mean Q/Qteacher 1.459711. NN mean paired reward reduction against RBF is 22.55%; NN prediction takes about 0.618 ms, versus 0.0375 ms for RBF. These establish accurate, cheap prediction of the chosen patch optimum, not universal NN superiority.

The actual global trace-distance tests provide the central qualification. Mean NN hitting times are 5.379371 at n6 and 6.970602 at n8, versus 5.379198/6.966255 for patch optimization and 5.386327/6.873737 for RBF. Across 16 small-system cases the NN beats field alignment 15 times, shared-angle control 13 times, the patch teacher eight times and RBF four times. Mean paired NN/RBF ratio is 1.019206 at n8, where RBF is faster on seven of eight cases. Better local reward therefore does not imply a faster global Gibbs preparation. The worst NN/field ratio is 1.018816.

Four predeclared n20 controls retain their reward advantage over RBF/shared/legacy/field at time six, using unchanged buffers. This checks horizon persistence only; neither spatial truncation accuracy nor full-system n20 convergence was established. Since n20 is in training, these tests concern fresh Hamiltonians at a trained size. The next scientific bottleneck is the fidelity of the reward to global convergence, rather than demonstrated insufficient NN capacity.

The code entry point is [main.py](../../main.py), with editable defaults, JSON inputs, an interactive prompt and a Python API. The modular implementation is under `warmstart/mixed_nn/`, and the selected checkpoint is `runs/mixed_nn_v1/selected.pt`. Full protocol, caveats, files, plots and audit status are in [MIXED_SIZE_NN.md](MIXED_SIZE_NN.md).
