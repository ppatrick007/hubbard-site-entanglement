import argparse
import csv
from fractions import Fraction as F

from .inventory import BASE


def table(flux):
    if type(flux) is not int or flux not in (0, 1):
        raise ValueError("flux must be zero or one in units of pi")
    with (BASE / "thresholds.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if int(r["flux"]) == flux]
    data = {int(r["k"]): F(r["lower"]) for r in rows}
    if len(rows) != 12 or set(data) != set(range(1, 13)):
        raise ValueError("incomplete calibration table")
    data[1] = F(0)
    return data


def model_error(n, sum_delta_t, sum_delta_u):
    if type(n) is not int or n < 1 or any(type(v) is not F or v < 0 for v in (sum_delta_t, sum_delta_u)):
        raise ValueError("use exact nonnegative error budgets")
    return (2 * sum_delta_t + sum_delta_u / 2) / n


def certify(data, rows, cols, periodic, energy, error):
    if type(energy) is not F or type(error) is not F or error < 0:
        raise ValueError("expected an exact energy and nonnegative error allowance")
    if type(periodic) is not bool or any(type(i) is not int or i < 1 for i in (rows, cols)):
        raise ValueError("invalid geometry")
    if periodic and (rows % 2 or cols % 2 or min(rows, cols) < 4):
        raise ValueError("both periodic lengths must be even and at least four")
    n = rows * cols
    edges = 2 * n if periodic else 2 * n - rows - cols
    upper = energy + error
    eligible = min(12, n - 1, min(rows, cols) - 1 if periodic else 12)
    if upper < 0 and upper**2 > F(2 * edges, n):
        return dict(
            consistent=False,
            largest_k_checked=0,
            reason="Even the upper energy endpoint is below the kinetic spectral bound.",
        )
    excluded = [k for k in range(1, eligible + 1) if upper < data[k]]
    return dict(
        consistent=True,
        largest_k_checked=eligible,
        at_least=1 + max(excluded, default=0),
        upper=upper,
        margin=data[max(excluded)] - upper if excluded else None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Apply the replayed square-lattice thresholds. Example, with energies per site in units of t:\n"
            "\n"
            "  python -m interface_energy.experiment --flux 0 --rows 6 --cols 6 --energy -0.671 --error 0.005\n"
            "\n"
            "This command does not recheck spectra. Run interface_energy.verify --part square\n"
            "first. It assumes a sharp half-filled state on the specified spinful square\n"
            "lattice at U/t=4. The error is an externally justified absolute bound or\n"
            "one-sided confidence allowance, not a standard deviation.\n"
        )
    )
    parser.add_argument("--flux", type=int, choices=[0, 1], required=True, help="units of pi")
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--cols", type=int, required=True)
    parser.add_argument("--periodic", action="store_true", help="torus, default open")
    parser.add_argument("--energy", type=F, required=True, help="measured energy per site in units of t")
    parser.add_argument(
        "--error", type=F, required=True, help="nonnegative upper error per site in units of t"
    )
    parser.add_argument(
        "--sum-delta-t", type=F, default=F(0), help="sum of absolute bond errors, once per bond"
    )
    parser.add_argument(
        "--sum-delta-u",
        type=F,
        default=F(0),
        help="sum of absolute site errors for shifted interactions",
    )
    args = parser.parse_args()
    if args.error < 0:
        parser.error("the measurement error must be nonnegative")
    allowance = model_error(args.rows * args.cols, args.sum_delta_t, args.sum_delta_u)
    result = certify(
        table(args.flux), args.rows, args.cols, args.periodic, args.energy, args.error + allowance
    )
    if not result["consistent"]:
        parser.error(result["reason"])
    print("Assuming the specified half-filled Hubbard sample at U/t = 4.")
    print(f"Upper endpoint {result['upper']} t/site. Tested through k={result['largest_k_checked']}.")
    print(f"Certified site entanglement depth at least {result['at_least']}.")
    if result["margin"] is not None:
        print(f"Remaining separation {float(result['margin']):.9g} t/site.")
    if args.periodic and min(args.rows, args.cols) <= 12:
        print("Short circumference restricts the test to planar groups.")
