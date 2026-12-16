# Energy thresholds for site entanglement in Hubbard lattices

Zheng Pan and Rundong Zhao

This repository reproduces the numerical results for the half-filled repulsive Hubbard model on bipartite graphs. It includes the Hamiltonians, integer certificates for the small clusters, finite variational states, checks of the continuous-flux crossing, and scripts for the four figures and four tables. A party is a lattice site with both spin modes. Energies use the hopping magnitude as the unit unless the label specifies the exchange energy.

[Data and conventions](DATA.md) · [Certificate archives](https://github.com/ppatrick007/hubbard-site-entanglement/releases/tag/v2.1.0) · [Conditional Lean proofs](formal/README.md)

## Reproduce the results

Use Python 3.12. The pinned calculation environment used Python 3.12.16. Clone the matching tag and install the dependencies in a virtual environment.

~~~sh
gh repo clone ppatrick007/hubbard-site-entanglement -- --branch v2.1.0 --depth 1
cd hubbard-site-entanglement
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests
python -m interface_energy.verify --part rings
~~~

The ring, cube, projection, and defect calculations need only the checkout. The full calculation uses four release archives totaling 654,745,600 bytes. With access to the repository, use the authenticated GitHub CLI to retrieve them. For offline use, place the four tar files in the downloads directory and start at the archive installation step.

~~~sh
gh release download v2.1.0 --repo ppatrick007/hubbard-site-entanglement --pattern '*.tar' --dir downloads
python -m interface_energy.archive --from-dir downloads
python -m interface_energy.verify --workers 6
python -m interface_energy.independent
python check_spectra.py
~~~

The archive installer verifies every file size and SHA-256 digest before extraction. It leaves existing data folders intact. A full replay reconstructs the operators, validates lower bounds by matrix inequalities, evaluates variational quotients with integer arithmetic and compares the resulting tables with the archived records. The independent diagonalizations use floating point and check agreement with those intervals. For serial execution set the worker count to one.

## Figures and tables

From the checkout, run

~~~sh
python plot_figures.py --out build/figures
python -m interface_energy.tables --out build/tables
~~~

The plotting program checks the supplied rational records against [their digests](inputs.sha256) and generates four vector PDFs. The table exporter rounds lower endpoints down and upper endpoints up. Both work without the large archives. Use the full replay above to verify the underlying spectral and thermal bounds.

| Calculation | Principal inputs | Numerical test |
| --- | --- | --- |
| Fixed cube cut and eight-site ring | faces.csv, ring8.csv, spin.json | 32 cube costs, all four ring arc lengths, the spin limit and the electronic limit |
| Selection and hopping defect | projection.csv, defect.csv | Three trial states and all 28 connected splits at eight ratios |
| Square lattice | spectra.csv, thresholds.csv, tiles.csv | 87,146 shapes through twelve sites, translation tilings and twelve-site trials |
| Flux dependence | flux_curve.csv, flux_cover.csv, flux_secants.csv, flux_summary.json | Two-sided enclosures and interval comparisons across 203 graph classes |
| Temperature and measurement | thermal.csv, measurement.csv | Six integer tensor contractions, entropy inequalities and a proposed five-setting test |

The cut and threshold markers use interval midpoints. The temperature bounds are sufficient values for canonical entanglement depth. The shot counts are a measurement design, with no experimental observations. For conventions, units and the input format for future measurements see [DATA.md](DATA.md).

## New variational searches

To run a new search, choose an output directory that does not yet exist. The optional TeNPy dependency enables the matrix product state optimization. Different floating-point libraries can change the proposed tensors. The archived integer states determine the reported energies.

~~~sh
python -m pip install -r requirements-search.txt
python -m interface_energy.generate build/search --workers 4 --include-thermal
python -m interface_energy.verify --data build/search --workers 6
~~~

## Citation and reuse

Citation metadata are in [CITATION.cff](CITATION.cff). Original software and proof sources are distributed under the [MIT license](LICENSE). Original data, certificates and figures are covered by [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please credit the authors, link to the release and license, and identify any modifications. Dependencies and cited publications retain their respective terms.
