# Data dictionary and verification scope

The [v2.1.0 release](https://github.com/ppatrick007/hubbard-site-entanglement/releases/tag/v2.1.0) contains the input archives used with the matching source tag. SHA-256 digests, sizes and member counts are in [archives.json](data/archives.json). Tar members have paths relative to this directory. File names encode a graph or a trial, never an execution host.

| Archive | Members | Bytes | Installed directory | Role |
| --- | ---: | ---: | --- | --- |
| `hubbard-clusters_U4.tar` | 879 | 107233280 | `data/clusters_U4` | Direct integer matrices through 10 sites |
| `hubbard-extended.tar` | 1041 | 398028800 | `data/extended` | Assignment of 5,192 large graphs to 147 direct and 5,045 overlapping proofs, plus 1,040 distinct matrices |
| `hubbard-flux.tar` | 203 | 99368960 | `data/flux` | Rational complex samples for all competitors through 9 sites |
| `hubbard-thermal.tar` | 6 | 50114560 | `data/thermal` | Integer matrix product states with explicit site permutations |

## Conventions

A graph triple `(i, j, a)` represents an undirected bond with one-body matrix element $-a$. In the continuous-flux calculation the third entry is instead the integer exponent $m$ in $-\exp(i m\phi)$. Graphs are simple and bipartite. Hopping is identical for the two spins in the repulsive problem. A site includes two fermion modes. Unless explicitly normalized by $J=4t^2/U$, energies use hopping magnitude $t$ as the unit. Temperature is $k_{\rm B}T/t$. Flux labels 0 and 1 denote 0 and $\pi$ per elementary square.

A field of the form `p/q` is an exact fraction. Read with `fractions.Fraction` or equivalent. Some exact numerators and denominators have over a thousand digits. Avoid spreadsheets that convert them to floating point. A displayed lower bound is rounded down and an upper bound is rounded up. See [the table exporter](interface_energy/tables.py). A one-site floor is exactly zero analytically. Its stored matrix test deliberately uses a strict negative lower endpoint.

## Inputs and tabulated results

All paths in this table are relative to `data/`.

| Files | Meaning |
| --- | --- |
| `spin.json`, `ring8.json.gz`, `ring8.csv` | Integer trials and certified differences from the unrestricted ground energy, in exchange units. The cut label is the shorter arc length. `spin` means the projected model and `electronic` its electronic strong-coupling counterpart. Numeric labels give $U/t$. |
| `faces.json.gz`, `faces.csv` | Certificates of the energy lost by separating a cube into two specified opposite faces, in units of $t$ for the whole cube. The four side faces have zero flux. This is a prescribed cut. The two minima for each row are enclosed independently. |
| `defect.json.gz`, `defect.csv` | Eight values of the hopping magnitude on the two links touching site 0, in units of the ordinary bond. `ground` and `threshold` are absolute whole-ring energies. `gap` and `iso_d` subtract the unrestricted ground energy. The latter isolates the site at graph distance $d$ from the known defect. |
| `projection.csv` | Three explicit eight-site trials before and after projection onto one electron per site. `success` is the probability, `projected_depth` the depth of the retained spin vector and `margin` the electronic biseparable floor minus the trial energy. The multistep filter uses the full repulsive Hamiltonian $K+uD$, including the diagonal doublon term. The code in `projection.py` and `tests/test_filter_reference.py` uses two different mode orders. |
| `spectra.csv` | Cluster energies in total units for each signed class and flux, with shape multiplicities. An excluded graph proved by overlapping supports has a zero variational upper bound from a singly occupied product. |
| `thresholds.csv` | Per-site floors, trial upper endpoints, winning shapes, modular tiling coefficients and the lower margin to all other eligible graph classes. Repeated graph winners yield exact plateaus. |
| `flux_curve.csv`, `flux_cover.csv`, `flux_secants.csv`, `flux_summary.json` | Plot samples, interval proof counts and minima, the four outward-rounded secant inputs, and the rational switching certificate. The coordinate $x$ is `p` in the curve table. Use $\phi=2\arctan x$ up to 1 and $\phi=\pi-2\arctan(2-x)$ thereafter. The derivative separation uses $x$. |
| `tile_3x4_flux*.npz`, `tiles.csv` | Repulsive half-filled twelve-site trial vectors and exact Rayleigh quotients per site. `separation` uses the depth-eleven floor. `temperature` and `thermal_surplus` use the dimension bound on entropy. |
| `thermal.csv` | Six per-site Rayleigh quotients checked by exact integer tensor transfer. `theta` uses the four-site entropy estimate. `star_theta` uses the sequential trace estimate with `star_alpha`, `star_cap` and `star_slope`. `single_box_theta` also credits the missing boundary edges of one whole open sample of exactly the indicated size. Margins use the exact quotients and conservative lower endpoints `depth12_floor`. |
| `measurement.csv` | The predetermined five-setting design for each flux, a rational upper bound on either one-sided risk and the remaining energy margin after twice the statistical radius. No experimental records enter these rows. |
| `resolvent_checks.csv`, `cube_checks.csv`, `complex_checks.csv` | Floating-point diagnostics on small graphs. They compare the inverse-map and rotation identities, the weak-coupling cube coefficient and a separate spectral-moment argument. They do not determine a certificate. |

The endpoint records store the lower triangle of a symmetric integer matrix in row order. The verifier [reconstructs](interface_energy/spectrum.py) the one-species hopping on configurations with $\lfloor m/2\rfloor$ particles. Real and imaginary parts of continuous-flux certificates are checked by [realification](interface_energy/magnetic.py). Every accepted lower bound requires a positive trial matrix and a positive residual. The [overlap verifier](interface_energy/covers.py) reconstructs each edge assignment and on-site interaction before adding partial lower bounds. The [flux replay](interface_energy/flux_scan.py) checks all interval inequalities and the crossing bracket.

Each large trial contains an integer permutation `order` and arrays `A0`, `A1`, and so on. The dimensions are left bond, local state, right bond. Local states are empty, up, down and double, in that order. The site index in the physical graph is $xL_y+y$. [The checker](interface_energy/variational.py) reconstructs population labels from nonzero tensor entries, inserts the fermionic parity strings and evaluates the quotient with integer charge blocks. The optimization search is dispensable for verification.

## Measurements on independent copies

Run `python -m interface_energy.verify --part square` before using a table. A measurement file for `interface_energy.shots` is a CSV with the exact header `setting,shots,centered_total`. Include one row for each nonempty setting. The last field is the **sum** of the centered readings over all shots in that setting, with no normalization.

- `charge` measures $Y_0=2\sum_i(n_i-1)^2-N$. A hole or a doublon contributes $+1$, and a single occupation contributes $-1$.
- `x0` and `x1` use every disjoint bond parallel to the first coordinate whose lower coordinate is even or odd. `y0` and `y1` use the second coordinate. Index from zero.
- Resolve each bond into its eigenmodes of energy $+t$ and $-t$ for each spin, including its assigned phase. Use the occupation of the positive mode minus that of the negative mode. Sum over spins and over that setting's bonds.

Let $W_0=N$ and $W_s=2$ times the number of bonds in matching $s$. For $m_s$ independent copies per setting, estimate $e=E/(Nt)$ by $1+\sum_s\overline Y_s/N$. With a fixed positive radius $r$, the one-sided probability of underestimating by at least $r$ is at most $\exp[-N^2r^2/(2\sum_s W_s^2/m_s)]$ by [Hoeffding's inequality](https://doi.org/10.1080/01621459.1963.10500830). The reported bound uses an upper rational approximation. The opposite tail has the same bound.

For the example `18 × 6` plan the five counts are 21600, 21600, 19200, 21600 and 14400. At $r=0.045$ either directional probability is below 0.00823. With ideal measurements, either explicit trial passes the depth-thirteen decision with probability above 0.99. This power calculation depends on its own energy margin. It does not extend automatically to every thermal state certified by the energy inequalities. Use the same state in each copy, preselect all measurement choices, include any separately justified calibration allowance and avoid optional stopping.

With a two-sided estimator bias bounded by $\varepsilon$ per site and unchanged sampling ranges, use the upper endpoint $\widehat e+r+\varepsilon$. A sufficient condition for the same power is $q+2r+2\varepsilon<\ell$. At radius 0.045 this holds for bias bounds of 0.0008437 at zero flux and 0.0196036 at $\pi$ flux. `bias_safe` rounds the largest permitted bias down strictly on a grid of $10^{-7}$. The sharp half-filling command also checks divisibility of the accumulated charge offset by four and the particle-number parity of fully covering bond matchings. Those checks do not verify the experimental preparation.

## Repackaging

After a complete replay, `python -m interface_energy.archive --pack build/archives` packages the four extracted folders using a reproducible ordering, fixed timestamps, ordinary files only and no host names. Choose an empty destination. The package and its manifests contain research data only. Original research data and figures are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
