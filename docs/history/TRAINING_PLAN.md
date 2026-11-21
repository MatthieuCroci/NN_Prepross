# First NN: training and data specification

**Current extension completed:** the new four-qubit, two-angle network is trained and its frozen final test is complete; see [FOUR_QUBIT_TEST.md](FOUR_QUBIT_TEST.md). Its full specification and execution record are in [FOUR_QUBIT_NN.md](FOUR_QUBIT_NN.md). The two outputs are an edge-site Ry angle and an interior-site Ry angle. The document below preserves the completed first experiment's one-angle protocol.

Started 12 November 2026; first NN and frozen test completed 13 November 2026. The user confirmed one shared Ry angle and one fixed sampler prescription. The 353-parameter model was selected using validation and evaluated unchanged on the 64 reserved examples. It generalizes well to those field pairs, but validation-selected cubic RBF interpolation is more accurate. The unchanged dataset has 256 training, 64 validation and 64 test examples plus a separate 16-case development pilot. See [FINAL_TEST.md](FINAL_TEST.md), [FIRST_NN.md](FIRST_NN.md) and [DATASET_CARD.md](DATASET_CARD.md).

## 1. Physical family and scope

The user has confirmed an Ising chain with n spins, nearest-neighbor interactions only, and the same coupling on every bond. We retain the existing open, ferromagnetic mixed-field convention for the first implementation:

\[
H_n=-J\sum_{i=1}^{n-1}Z_iZ_{i+1}-h_x\sum_{i=1}^n X_i-h_z\sum_{i=1}^n Z_i,
\qquad J>0.
\]

Uniform nearest-neighbor coupling and the one-angle control are agreed. Open boundaries, uniform transverse and longitudinal fields, and the following parameter box are fixed for this dataset version. The first network and optimization settings were fixed before its training run. Retaining nonzero h_z follows the useful nonsymmetric benchmark examples; pure transverse-field Ising would be a different restricted experiment.

The dataset sets J=1 as the energy unit, uses the selected `gaussian_kms_v1` sampler with local XYZ/sqrt(3n) seed proposals, and fixes the target trace distance to epsilon=0.01. This is a validated reference prescription, not a proven fastest or cheapest sampler. Its selection is documented in [SAMPLER_CHOICE.md](SAMPLER_CHOICE.md), and the implementation is [warmstart/physics.py](../../warmstart/physics.py). Hamiltonian parameters alone specify an input only because the sampler construction, normalization and tolerance are fixed metadata.

The Hamiltonian family is defined for general n. **The completed dataset and first trained model fix n=3**, where we have numerical reference checks and exploratory evidence of useful control. The model makes no claim about larger n. Changing size later requires new teacher/evaluation data; merely adding n to the input does not establish size generalization.

### Complete input contract: Hamiltonian, target and dynamics

The preparation is optimized for the complete dynamics, not for the Hamiltonian alone. Write

\[
\mathcal L_{p,\kappa}=\operatorname{BuildSampler}(H_p,\beta;\kappa),
\qquad
a^\star\in\arg\min_{a\in\mathcal A}
t_\epsilon(\mathcal L_{p,\kappa},\rho_a;\sigma_p).
\]

Here p contains the varying physical parameters, kappa is the sampler prescription, and the fixed preparation family A defines the allowed controls. The optimum may be nonunique. The choice of size, initial state, tolerance and cost objective also belongs to the specification.

| Ingredient | Current dataset and trained NN | Where it is specified |
|---|---|---|
| Hamiltonian fields and inverse temperature | Vary between instances | Three NN inputs: h_x/J, h_z/J, beta J |
| Number of spins and boundary | n=3, open | Fixed experiment metadata |
| Bond coupling | Uniform, J=1 energy unit | Fixed experiment metadata |
| Initial state | All-zero pure product | Fixed experiment metadata |
| Allowed preparation | Same Ry(theta) on each site | One output angle |
| Target | Gibbs state of H at beta | Determined by the inputs |
| Seed proposals | A_(i,alpha)=sigma_alpha^(i)/sqrt(3n), alpha=x,y,z | Fixed sampler recipe |
| Filter | fhat_beta(omega)=exp[-beta*omega/4-(beta*omega)^2/8] | Fixed formula, evaluated using beta |
| Coherent correction | Recomputed from the filtered jumps by the existing KMS construction | Determined by inputs and fixed recipe |
| Accuracy and objective | epsilon=0.01; minimize relaxation time | Fixed experiment metadata |
| NN weights | Learned from random initialization by supervised optimization | Saved checkpoints; selected using validation |

**Fixing the prescription does not freeze the numerical jump matrices.** In the energy basis of each Hamiltonian,

\[
(L_b)_{jk}=\widehat f_\beta(E_j-E_k)(A_b)_{jk}.
\]

Both the energy differences and the representation of A_b depend on H, and the filter values depend on beta. Therefore L_b and the coherent correction change across examples even though kappa stays fixed. The three NN inputs determine the required generator through this fixed rule. Seed proposals A_b and filtered Lindblad jumps L_b are different objects.

Different valid recipes can share the same Gibbs state while having different decay modes and preferred initial preparations. If a recipe is changed after training, the existing network has no validated performance guarantee for it. A later experiment could train separate models or add a small set of sampler parameters to the input. It would need fresh teacher data and validity checks. Optimizing the sampler itself jointly with preparation is another task and requires a common resource convention. A pure global rescaling c*L rescales all relaxation times by 1/c and leaves the minimizing preparation unchanged for the present time-only objective; general changes to relative rates or filtering need not do so.

The fixed-point and detailed-balance requirements are part of the sampler construction, not consequences of merely supplying H and beta. See [Ding, Li and Lin (2025)](https://link.springer.com/article/10.1007/s00220-025-05235-3). Our first model uses the existing validated recipe rather than arbitrary jump/filter combinations.

## 2. Smallest useful network

Input: p=(h_x/J, h_z/J, beta J). Output: one real angle theta, preparing

\[
|\psi_\theta\rangle=[R_y(\theta)|0\rangle]^{\otimes n}.
\]

The implemented model is a classical PyTorch multilayer perceptron with dimensions 3 -> 16 -> 16 -> 1, tanh hidden activations and an unrestricted real output: 353 trainable parameters. It uses float64 on CPU and internally normalizes physical inputs to [-1,1] using the prescribed bounds, without fitting normalization to validation or test samples. Angles are periodic; the network output is not wrapped. The user confirmed this one-angle preparation family, which captured most of the useful moderate-temperature benchmark gains.

The completed dataset's domain is

\[
h_x/J\in[0.2,1.0],\qquad h_z/J\in[0.1,0.3],\qquad
\beta J\in[0.75,1.5].
\]

This is a neighborhood to investigate around the two moderate-temperature successes, not a proven region of advantage. The final dataset samples beta J at {0.75, 1.0, 1.25, 1.5}; the development pilot also contains interior temperatures. Excluding h_z=0 avoids the exact symmetry line in the first learning experiment. The model must still be checked against simple preparations throughout this box.

### What would two output angles mean?

The confirmed control has **one** output, theta. A richer shared preparation could use two outputs:

\[
|\psi_{\theta,\phi}\rangle=
[R_z(\phi)R_y(\theta)|0\rangle]^{\otimes n}.
\]

Those are the two Bloch-sphere angles of the same pure single-qubit state on every site. They do not parameterize an arbitrary n-qubit product state; independent local pure states require two angles per site, hence 2n outputs. A different two-output ansatz would assign one Ry angle to the two ends and another to the middle of a three-site chain. These two meanings must not be mixed.

Uniform interactions do not prove that an optimal product preparation is uniform or reflection symmetric. Our one-angle restriction is justified as a small empirical starting point, not as a theorem about optimal states. In all cases, 'optimal' means best-found within the allowed preparation family for the chosen dynamics and tolerance.

If the two shared Bloch angles are later adopted, a suitable teacher-matching loss is one-qubit infidelity, (1-r_pred dot r_teacher)/2, where r is the unit Bloch vector. This avoids penalizing arbitrary azimuths at a pole or equivalent angle representations. The current one-angle model and configuration are unchanged by this clarification.

## 3. Training method: learn from optimized examples

The completed model used supervised learning from the numerical-teacher dataset. For each p, the teacher searched the shared-angle family to minimize the actual relaxation time

\[
t_\epsilon(p,\theta)=\inf\{t\ge0:
\tfrac12\|e^{t\mathcal L_p}|\psi_\theta\rangle\langle\psi_\theta|-\sigma_p\|_1\le\epsilon\}.
\]

Each record stores its best-found angle theta_star and achieved time. This avoids making the previously unreliable weighted spectral loss the main teacher objective. The spectral data are still useful for fast, checked reference evolution. The labels remain best-found controls within the shared-angle family, not certified global optima.

The implemented supervised loss is the circular error

\[
\ell(w)=\frac1N\sum_i[1-\cos(f_w(p_i)-\theta_i^\star)].
\]

It respects equivalence modulo 2pi. It does not guarantee small relaxation-time error: narrow useful angle intervals can make a small prediction error costly. The completed run used Adam, learning rate 0.001, batch size 32, and 2000 epochs for each seed {11,23,47}. Physical validation was evaluated every 50 epochs, including epoch zero. Each run's checkpoint, and then the seed winner, minimized the mean t_NN/t_teacher over the 64 validation examples. Exact ties retain the earliest checkpoint and then the first seed.

The selected model is seed 11, epoch 1300. Its validation ratios are mean 1.00438, median 1.00129, 90th percentile 1.01023 and maximum 1.03839. Both provisional validation targets passed. These are model-selection results on 16 field-pair groups, not final-test estimates. Reloading reproduced the predictions and physical scores; original-Lindbladian checks passed on all 64 validation cases. The three-seed run took about 22.3 seconds locally. Full histories and seed results are in [FIRST_NN.md](FIRST_NN.md).

If two physically different angles are nearly equally good, do not average them. Preserve the competing minima. If this ambiguity is common, use a loss taking the minimum circular distance to the accepted near-optimal teacher angles, or revisit the output representation before training. Direct trace-distance refinement of a predicted angle is a possible later method and must be evaluated separately from plain NN inference.

This is assisted supervised learning: classical optimization generates examples; the NN learns to reuse them. Reinforcement learning is unnecessary for this one-shot prediction task. Learning circuit parameters across instances has precedents such as [Miao, Hsieh and Zhang (2024)](https://arxiv.org/abs/2308.01068); this experiment is motivated by our measured control task, not a novelty claim. The implementation follows the loss/backpropagation/optimizer workflow described in the [PyTorch optimization tutorial](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html).

## 4. Completed teacher generation and quality checks

The implemented generator applied the following procedure to every development and dataset instance:

1. Construct and numerically validate the Gibbs state and sampler once.
2. Evaluate t_epsilon on a uniform angular grid over a complete 2pi period, initially 360 intervals.
3. Refine every detected local minimum, handling the periodic boundary correctly. Evaluate and refine explicit candidates, including zero, pi/2, pi and field alignment; retain a better previously achieved candidate if refinement does not improve it.
4. Repeat with 720 intervals, carrying forward the earlier candidates; use 1440 intervals if the previous two scans fail the time-agreement criterion. Compare achieved times rather than requiring identical angles when minima are nearly tied.
5. Store the best achieved time, its angle, competing minima, the sampled time curve, and the search settings. Check the selected state at and on either side of its reported hitting time using matrix-exponential evolution with the original Lindbladian.

The recorded agreement criterion is 1e-4 times max(1, t_epsilon) between successive searches. Unresolved numerical failures are rejected and retained with reasons; they are not silently converted into labels. Minima within 1% of the best achieved time are preserved for ambiguity diagnostics. A finite scan and local refinement do not certify global optimality, even when successive grids agree. These thresholds are numerical criteria, not physical theorems.

All 16 pilot and 384 final-design records passed the acceptance checks. Across the final dataset, the largest coarse/fine time difference was approximately 1.13e-6, the largest direct-versus-spectral Frobenius error was 2.18e-15, and the largest trace-distance residual at the reported threshold time was 2.00e-12. These are numerical consistency diagnostics, not learning-performance results.

Four training/validation records retain a better earlier candidate and therefore have the stricter `winner_is_refined_minimum` matching flag set to false. Their nearest successfully refined angles differ by about 1e-9–1e-8 radians, with hitting-time differences about 1e-7–1e-6, well inside the acceptance tolerance. This optional metadata flag is preserved; it does not indicate a failed grid or evolution check.

Records include instance/group IDs, split, physical parameters, n, tolerance, teacher angle/time, competing minima, baseline times, search diagnostics and generation time. Manifests retain the complete sampler/configuration prescription and source fingerprints. Separate pickle-free NPZ split arrays, CSV exports, detailed JSON records and sampled teacher curves are ready; their packaging and split assignments were audited. Test targets were used only for the completed frozen comparison, after model/comparator selection. See [DATASET_CARD.md](DATASET_CARD.md) for artifact paths and provenance.

## 5. Ready dataset and future learning curves

**Completed development pilot:** the eight corners of the parameter box plus eight reproducible interior instances. All 16 records were accepted. These are development data, separate from the final dataset; their field pairs do not overlap any final training, validation or test group.

**Completed final design:** all 384 records were accepted with the following fixed split:

| Split | Distinct (h_x/J,h_z/J) pairs | Temperatures per pair | Instances |
|---|---:|---:|---:|
| Training | 64 | 4 | 256 |
| Validation | 16 | 4 | 64 |
| Test | 16 | 4 | 64 |

The field pairs come from a seeded Latin-hypercube design, with split assignments frozen before teacher optimization. Each field pair belongs to exactly one split, and all four beta J values {0.75, 1.0, 1.25, 1.5} stay together. This tests unseen Hamiltonian field pairs at the sampled temperatures. The 384 examples therefore represent 96 field-pair groups, rather than 384 independently sampled Hamiltonians. A later, separately identified midpoint-temperature evaluation can test interpolation between those temperature nodes.

No fixed number of examples guarantees sufficient data. Build learning curves with nested training subsets of 16, 32 and 64 field pairs, while validation/test sets remain unchanged. Increase data only if validation performance is still improving materially or shows unresolved failures. Add actively selected difficult points from a separate training candidate pool; do not absorb validation or test examples into training while continuing to report them as held out.

The original six benchmark examples and the 16-instance development pilot are not evidence of held-out learning performance. The later reserved test was evaluated only after model and comparator selections were frozen. Its results are now known; architecture, loss or stopping changes informed by them require a fresh test for a new final claim.

## 6. Completed evaluation and limits

The two completed optimization stages are distinct. **Offline teacher optimization** changed the preparation angle independently for each instance while holding its Lindbladian fixed. **NN training** changed the common network weights across labeled instances: predict angles, compute the supervised loss, backpropagate, update weights, and repeat in batches. The teacher was not rerun for every supervised gradient step. Validation selected the checkpoint, and the final test then assessed it unchanged. **Deployment** uses only the parameter triple and trained weights to produce an angle, applies the local rotations, and runs the same sampler prescription. Gibbs matrices, spectra and teacher labels are reference tools, not additional inference inputs.

The primary metric is t_epsilon(NN)/t_epsilon(teacher), reporting its median, upper tail and worst cases. Also compare NN preparations with fixed angles selected using training data, field alignment, interacting mean field, nearest-neighbor reuse and interpolation of teacher solutions. Interpolation must treat angles periodically. Report evaluation costs separately from inference: deployment should not secretly use a simulator to select the best state on each new instance.

A useful first accuracy target is median time ratio <=1.05 and 90th percentile <=1.15 on validation. These are provisional engineering criteria. Passing them only demonstrates imitation of the teacher; an NN benefit also requires comparison with interpolation and inexpensive physical rules. If the NN beats a teacher solution, recheck the teacher search rather than assuming the reference was globally optimal.

**The frozen comparison is complete.** RBF interpolators fitted training angles through their cosine/sine representation; validation selected cubic kernel with smoothing 1e-4 from eight prescribed candidates. Untuned linear interpolation with nearest fallback and nearest-neighbor reuse were also tested. Validation selected field alignment as the best shared, pure and overall simple rule before any test prediction.

On the 64 reserved examples, NN mean/90th-percentile/worst time ratios to the teacher are 1.00788/1.01635/1.11081. RBF achieves 1.00100/1.00392/1.00826 and is faster in 59 cases, versus four NN wins and one numerical tie. The NN beats field alignment in all 64 cases, with geometric-mean evolution-time speedup 2.47 and an exploratory field-group bootstrap interval [2.18, 2.82]. The interval is conditional on the fixed models and only 16 groups; it does not account for training/selection uncertainty.

All 832 direct-generator checks passed, and an independent audit reproduced selections, metrics and bootstrap intervals. This supports teacher imitation on unseen field pairs at the same four temperatures and n=3, while the current NN has no advantage over the selected RBF. It does not establish size transfer or net quantum resource savings. Further experiments should justify the NN's intended benefit and use fresh final-test data if informed by these results. Details and inference timings are in [FINAL_TEST.md](FINAL_TEST.md).

The frozen data-generation choices remain in [pilot_v1.json](../../configs/pilot_v1.json), with their exact snapshot and hash in the dataset manifests. The actual training protocol is separately recorded in [train_v1.json](../../configs/train_v1.json) and the run artifacts linked from [FIRST_NN.md](FIRST_NN.md). Data-generation metadata, including its historical `nn_trained: false` flag, are unchanged.

### Decision log

- **13 November 2026:** confirmed one shared Ry angle and selected the fixed Gaussian KMS/local-XYZ prescription described in the sampler-choice note. Completed and accepted the 16-instance pilot and the grouped 384-example dataset, with zero unresolved rejected records. Verified numerical consistency and packaging without held-out performance analysis. Deferred NN implementation and training to the next stage using these existing data.
- **13 November 2026, first training run:** implemented the 353-parameter model and completed the three fixed-seed, 2000-epoch runs. Selected seed 11, epoch 1300 using mean validation hitting-time ratio. Saved and independently checked checkpoints, predictions, physical validation and provenance. Final-test and comparator performance remained pending at this stage; no frozen data or teacher configuration was changed.
- **13 November 2026, final test:** completed the predeclared comparison on the 64 reserved examples after freezing all selections. The NN generalizes well within this fixed-n3 task; cubic RBF is more accurate, so no NN advantage is established. Preserved the original training/data manifests and weights. Future changes informed by this now-observed test require fresh held-out evaluation.
