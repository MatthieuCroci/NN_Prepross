# Cold four-spin training and six-spin transfer

A 158-parameter network trained at inverse temperature 1 on open four-spin plaquettes reached full-state trace distance 0.01 sooner than phase-balanced thermal mean field on 23 of 24 fresh four-spin Hamiltonians and all 24 fresh six-spin Hamiltonians. The median paired reductions in evolution time were 75.2% and 74.4%, respectively. The four-spin exception took 0.28% longer.

## Preparation and protocol

The Hamiltonian is a ferromagnetic transverse-field Ising model on an open 2 × 2 or 2 × 3 lattice. Each nearest-neighbor bond is independently uniform on [0.7, 1.3]. Each transverse field is independently uniform on [0.05, 0.45]. The longitudinal field is zero. All new examples use the same inverse temperature of 1.

1. Generate 48 four-spin Hamiltonians for training and 16 for validation. For each, determine when phase-balanced thermal mean field first reaches trace distance 0.01. At that time, minimize the evolved trace distance over the local Bloch directions and lengths, using four optimization starts. These directions and lengths label the example. Neither finding the labels nor evaluating the network requires supplying a spectral gap as an input.
2. Train the same 158-parameter architecture as in the earlier warm study. At each site, the network uses fields, neighboring bonds, and mean-field spin components to predict a correction to the local state. Minimize the squared errors of the two predicted Bloch components. Select epoch 230 of 350 by validation error. One training seed was used. Separately fit a constant two-component correction to the same 48 labels. The frozen warm checkpoint from the earlier experiment supplies a further control.
3. Freeze both learned preparations. Test on 24 new four-spin and 24 new six-spin Hamiltonians. For each Hamiltonian, run all initial states under identical Gaussian Chen–Kastoryano–Gilyén (CKG) dynamics. Direct optimization on each test Hamiltonian provides an additional reference. Its labels never enter either fit. All 112 new Hamiltonians were checked for overlap with one another and the 54 distinct Hamiltonians from the earlier study.

The NN, the constant correction, mean field, and direct optimization use the same preparation family. One fair coin selects a product of local mixed spins or its global spin flip. Each local mixed spin takes at most one independent classical draw and one parallelizable rotation. Model inference also requires the classical mean-field calculation.

## Results

Entries are median crossing times in continuous sampler time, with local X, Y, Z proposals normalized by 1/√3 per site. The distance is half the trace norm of the difference from the full-system Gibbs state. The semigroup is contractive, so each state remains within tolerance after crossing.

| Initial state | 4 spins | 6 spins |
|---|---:|---:|
| Cold-trained NN | 2.52 | 8.33 |
| Warm-trained NN | 16.64 | 40.58 |
| Phase-balanced mean field | 12.10 | 37.67 |
| Two-parameter correction to mean field | 2.50 | 23.08 |
| Per-Hamiltonian direct optimization | 1.88 | 1.87 |
| Fair all-up/all-down mixture | 34.85 | 60.06 |
| Fully mixed | 83.10 | 117.15 |
| All up | 819.21 | 1397.39 |

The cold NN beat the warm NN on all 48 instances. Against the constant correction, it won 12 of 24 four-spin comparisons and 23 of 24 six-spin comparisons. The median paired time saving against that correction at six spins was 56.4%. Percentages compare both starts on the same Hamiltonian before taking the median.

The direct optimizer minimizes the distance at one time chosen by mean field. Its state can cross 0.01 later than another candidate, since its objective differs from minimizing the crossing time itself. It also incurs a separate numerical optimization for each new Hamiltonian. For the six-spin cases, median classical time to compute the NN parameters including mean field was 0.22 ms. The median direct optimization took 0.86 seconds with the generator already built. These costs are separate from physical evolution time.

This benchmark tests transfer from a plaquette with four two-neighbor sites to a rectangle with four two-neighbor and two three-neighbor sites. The results establish a gain on these finite instances. Larger squares introduce four-neighbor sites and require a further size test.

## Exploratory geometry check

After evaluating the frozen test, we ran the NN once per lattice on uniform bonds of 1 and fields of 0.25, the midpoints of the sampling ranges. We took just the corrections from that evaluation and applied them to each disordered test Hamiltonian's own mean-field state. This gave one correction shared by all four sites of the plaquette, and two distinct corrections on the six-spin rectangle, one for each type of site. The corrections came from the same frozen checkpoint. The reference construction reproduces its prediction on the uniform model to within 2.3 × 10⁻¹⁶.

| Comparison | 4 spins | 6 spins |
|---|---:|---:|
| Median time with the geometry correction | 2.61 | 4.97 |
| Geometry correction wins against mean field | 20/24 | 24/24 |
| Geometry correction wins against the fully adaptive NN | 12/24 | 17/24 |

The six-spin median paired saving against mean field was 83.9% with the geometry correction. This control still incorporates the individual Hamiltonian through its mean-field state. What it removes is the dependence of the NN's additional correction on the local disorder. A fresh comparison is needed to confirm its apparent advantage, since the decision to run the check followed the primary result. [Geometry-control record](geometry_check.json)

## Solver checks and files

The full finite-lattice evolution uses the [same CKG solver](../../warmstart/square_ising/ckg.py) and the simulator submodule's Gibbs reference as the previous experiment. On a fresh four-spin case, the propagated state agreed with an independent full-matrix calculation to 2.8 × 10⁻¹⁴ in trace norm. On a fresh six-spin case, the generator action agreed with independent frequency quadrature to 7.9 × 10⁻¹⁴ in Frobenius norm. Across all preparation crossings the largest absolute discrepancy from 0.01 at the reported positive time was 3.2 × 10⁻¹¹.

[Figure](cold_size_transfer.png) · [Paired results](aggregate.json) · [Frozen cold NN](cold_model.pt) · [Design and split](design.json) · [Four-spin training labels](train_labels.json) · [Validation history](fit.json) · [Individual test records](cases/)

From the repository root, reproduce the fit and frozen tests in a fresh directory.

```sh
python3 experiments/cold_square_size_transfer.py all --output /tmp/cold-square-reproduction
python3 experiments/check_cold_square_geometry.py --output /tmp/cold-square-reproduction
```
