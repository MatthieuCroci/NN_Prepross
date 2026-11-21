# Research TODO

Update the status here when an experiment is completed. Add its configuration, result path, and numerical checks to the record.

## Research goal

Train a neural network that proposes quantum warm starts and reduces time to a verified accuracy under a specified Gibbs sampler. Start with the open Ising chain, then increase the freedom in the Hamiltonian, temperature, system size, and preparation circuit one at a time. The ambitious goal is a larger family with a reproducibly faster convergence regime. Treat computational hardness in unrestricted regimes as a reason to define and test the scope of a claim. Measure state-preparation cost alongside the evolution time saved.

## Current evidence

- [x] Train the variable-size rotation model at $\beta=0.75$ on $n=6,8,12,16,20$. Record the workflow in the [end-to-end training guide](docs/TRAINING_20_QUBITS.md).
- [x] Run bounded-patch size and temperature sweeps and record the spatial mismatch. The patches reproduce the NN crossing closely at the two tested large reference sizes and predict the baseline crossings too early. The fitted slopes describe the [patch data](results/mixed_nn_patch_sweeps_v2/).
- [x] Compare the frozen NN on 20 and 40 spins with full-chain density evolution using finite generator support. These runs also have bond, time-step, and truncation errors. See the [20-spin run](results/mixed_nn_n20_tn_v1/) and [40-spin run](results/mixed_nn_n40_tn_v1/).
- [x] Use exact dynamics on small chains to test whether the late loss and shared shifts suppress slow modes. Some seven-spin probes work well and the finite-time probe remains biased on some chains. See the [exact late-angle tests](results/late_angle_exact_v1/) and [probe study](results/shared_shift_n8_width_v1/).
- [x] Establish the [exact small-chain pilot](results/full_chain_validation_pilot_v1/) for the requested plots.

## Next experiments

1. **Review the training process.** Walk through one Hamiltonian from its input fields to cached observables, teacher rotations, model gradients, and the validation decision. Reproduce a small training run with a new output directory, then trace one unseen Hamiltonian through inference and evaluation.
2. **Verify convergence versus size.** Plot the time to remain within $5\times10^{-3}$ local-observable RMS of the full-chain Gibbs target. Begin with exact sizes $n=2,4,6,8$, then calibrate the native full-chain tensor-network solver at $n=10,12$ before $n=16,20$. Compare the frozen NN, all-zero, and maximally mixed starts. Test whether the NN trend rises more slowly across the verified size range. Matching a hypothesized slope is never a selection criterion.
3. **Verify error versus inverse temperature.** At a fixed size and elapsed time, start with $n=20$ and $t=4$. Use the frozen $\beta=0.75$ NN preparation at every temperature, rebuild the generator and Gibbs target for each $\beta$, and apply the same accuracy checks. Use the exact small-chain temperature slice to check the evaluation pipeline before the $n=20$ study. Treat a genuinely temperature-conditioned NN as a later experiment with fresh holdouts.
4. **Train for the late tail.** Freeze the current network and compare the original loss with the [centered multi-time objective](docs/TRAINING_20_QUBITS.md#proposed-training-improvements-for-late-relaxation). Check ranking stability against wider patches and small whole-chain references before fine-tuning. Compare the resulting convergence times with the frozen checkpoint and an equal-budget original-loss control.

## Verification protocol for the production plots

Use the pinned `gibbs_state_prep` exact and native tensor-network tools as appropriate. The benchmark evolution must cover the whole chain, with filtered jumps built from the full-chain Hamiltonian. For the tensor-network solver, record the integration grid and filter window, time step, bond limits, and compression settings, and refine them independently. Use an independent full-chain Gibbs reference and check its accuracy and drift under the implemented dynamics. Preserve older approximate curves as diagnostics.

For an open chain, use all $12n-9$ single-spin and adjacent two-spin Pauli expectations. Compute their RMS difference from the same Gibbs target for all starts. Record the crossing bracket, require the error to stay below the threshold through the observation horizon, and report a lower bound when the crossing is unobserved. Near the threshold, report changes under solver refinement and interpret differences in terms of those changes. Record the Hamiltonian, sampler normalization, checkpoint and source revisions, raw curves, and runtime with each figure.
