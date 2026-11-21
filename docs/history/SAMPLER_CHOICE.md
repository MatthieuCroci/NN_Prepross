# Fixed sampler for the first dataset

Chosen 13 November 2026. The user confirmed one shared Ry angle on all qubits and authorized choosing one jump/filter prescription for this initial experiment.

We retain the **Gaussian KMS-detailed-balance construction with equally weighted local X, Y and Z seed proposals** used in the existing benchmark. This is the chosen reference prescription for a controlled first learning experiment; we have not established that it is the fastest or cheapest Gibbs sampler.

The seed proposals and frequency filter are

\[
A_{i,\alpha}=\frac{\sigma_\alpha^{(i)}}{\sqrt{3n}},\quad
\alpha\in\{x,y,z\},\qquad
\widehat f_\beta(\omega)=
e^{-\beta\omega/4-(\beta\omega)^2/8}.
\]

In the energy basis of H, set (L_b)_{jk}=fhat_beta(E_j-E_k)(A_b)_{jk}, form R=(1/2)sum_b L_b†L_b and use the coherent correction G_jk=i tanh[beta(E_j-E_k)/4]R_jk. The state generator is -i[G,rho] plus the usual dissipators. The Hamiltonian determines the target Gibbs state; G is the coherent term of this sampler.

Reasons for this choice:

- The complete construction has a specified Gibbs fixed point and KMS detailed-balance structure, allowing a Hermitian reference formulation. It follows the framework of [Ding, Li and Lin (2025)](https://link.springer.com/article/10.1007/s00220-025-05235-3).
- The local Pauli set is simple and treats the three axes equally at the proposal level. It gives us a transparent convention across instances.
- The Gaussian frequency dependence is smooth. Its even factor satisfies the required filter symmetry, together with the exponential thermal factor and coherent correction.
- This exact prescription already has small-system numerical checks and benchmark results in this project. Keeping it fixed makes the new learning experiment comparable with those results.

The normalization fixes sum_b ||A_b||_op^2=1. It does not normalize the total filtered Lindbladian rate. No filter-amplitude renormalization is introduced in this version. Finite-temperature Gibbs stationarity alone does not establish uniqueness; the reference builder checks a single resolved stationary mode and rejects numerically unreliable instances.

The numerical filtered jumps change with H and beta. What remains fixed is the construction rule, including the coherent correction and normalization. The implementation is [warmstart/physics.py](../../warmstart/physics.py), and the frozen settings are in [configs/pilot_v1.json](../../configs/pilot_v1.json). Each dataset records the configuration and source fingerprints. A different filter or proposal family requires a new dataset version and validation.
