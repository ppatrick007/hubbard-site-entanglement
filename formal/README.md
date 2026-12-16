# Conditional proof checks

`InterfaceLaws.lean` contains 40 named lemmas. Use the pinned Lean and Mathlib versions in `lean-toolchain` and `lake-manifest.json`. From this directory, with Lean's toolchain manager available, run

~~~sh
lake exe cache get
lake build
lake env lean Check.lean
~~~

The first command downloads Mathlib's compiled files and may use several gigabytes. `Check.lean` prints the axioms of each declaration. The recorded run used only the standard axioms for proposition extensionality, classical choice and quotients, or subsets of these.

| Mathematical step | Examples in the development |
| --- | --- |
| Charge, parity and mixtures | `charge_selection`, `parity_selection`, `mixture` |
| Centered operator, positivity and contact | `centered_column`, `cone_inverse`, `inverse_pair`, `overlap_average`, `resolvent_contact` |
| Site weights, energy gain and the leakage bound | `row_norm`, `symmetric_kernel`, `rotation_step`, `site_leakage` |
| Weak and strong limits | `cube_loss`, `spin_mismatch`, `dimer_dressing` |
| Matrix test and cluster decompositions | `cone_certificate`, `overlap_positive`, `gram_plus_remainder`, `cover_floor`, `cluster_floor` |
| Graph profile, thermal implications and measurements | `geometry`, `thermal`, `plaquette_thermal`, `star_sum`, `star_thermal`, `measurement_power` |
| Flux comparison | `interval_margin`, `one_switch` |
| Auxiliary spectral-moment approach | `pair_car`, `depletion`, `spectral_moment`, `transfer_bound`, `extensive_gain` |

Each declaration lists its assumptions. For example, `cone_inverse` uses a strictly minimized functional and a comparison under an absolute-value operation. `inverse_pair` takes the positive inverse image and decomposition as premises. `cube_loss` checks the denominator identity after the perturbative weights are supplied. `measurement_power` uses a stated tail event. The positive-matrix results are expressed for real matrices.

These checks cover conditional mathematical steps. They leave the many-body reduction, local operator estimates, perturbation argument, enumeration of lattice graphs, derivation of the concentration inequality, and interpretation of the Python and FLINT calculations to the accompanying analytical and numerical work. The full theorem has no end-to-end Lean proof here.
