"""One-sided finite-sample test on open rectangles at reference coupling U/t=4.

Use fresh independent copies of the same state in every setting. Preselect the
geometry, hopping phases, number of measurements per setting and allowance.
Measurement errors or drift need separate controls. All sites in the same
image may be arbitrarily correlated.
"""

import argparse
import csv
from math import ceil
from fractions import Fraction as F
from pathlib import Path

from .experiment import certify, table
from .inventory import BASE


def settings(rows, cols):
    """Half ranges of centered readings, with x ranging over rows."""
    if any(type(n) is not int or n < 1 for n in (rows, cols)):
        raise ValueError("positive integral dimensions required")
    counts = dict(charge=rows * cols)
    for axis, m, n in [("x", rows, cols), ("y", cols, rows)]:
        for p in (0, 1):
            w = 2 * ((m - p) // 2) * n
            if w:
                counts[f"{axis}{p}"] = w
    return counts


def trial_plan(rows, cols, scale):
    if type(scale) is not int or scale < 1:
        raise ValueError("positive integral allocation factor required")
    return {s: w * scale for s, w in settings(rows, cols).items()}


def checked(rows, cols, counts):
    w = settings(rows, cols)
    if set(counts) != set(w) or any(type(m) is not int or m <= 0 for m in counts.values()):
        raise ValueError("all and only nonempty settings need positive counts")
    return w


def bound(rows, cols, counts, r):
    """Upper bound exp(-x) by the reciprocal of the positive Taylor sum for exp(x)."""
    if type(r) is not F or r <= 0:
        raise ValueError("expected a positive rational statistical allowance per site")
    w = checked(rows, cols, counts)
    proxy = sum(F(w[s] ** 2, counts[s]) for s in w) / (rows * cols) ** 2
    x = r * r / (2 * proxy)
    term = total = F(1)
    for j in range(1, 25):
        term *= x / j
        total += term
    return 1 / total


def estimate(rows, cols, counts, totals):
    w = checked(rows, cols, counts)
    if set(totals) != set(w) or any(
        type(totals[s]) is not int or abs(totals[s]) > w[s] * counts[s] for s in w
    ):
        raise ValueError("incomplete or out-of-range measurement total")
    n = rows * cols
    # At sharp half filling there are equally many holes and doublons.
    charge = totals["charge"] + n * counts["charge"]
    if charge % 4 or charge > 4 * (n // 2) * counts["charge"]:
        raise ValueError("charge total incompatible with sharp half filling")
    for key, width in w.items():
        if key != "charge" and width == n and (totals[key] - n * counts[key]) % 2:
            raise ValueError("full matching total incompatible with particle number")
    return 1 + sum(F(totals[s], counts[s]) for s in w) / (rows * cols)


def read(file):
    counts, totals = {}, {}
    with file.open(newline="") as src:
        rows = csv.DictReader(src)
        if rows.fieldnames != ["setting", "shots", "centered_total"]:
            raise ValueError("required header: setting,shots,centered_total")
        for r in rows:
            s = r["setting"]
            if s in counts or None in r:
                raise ValueError("duplicate setting or extra field")
            counts[s] = int(r["shots"])
            totals[s] = int(r["centered_total"])
    return counts, totals


def plans(folder=BASE):
    """Check size and power using the two exact trial quotients, with no mock data."""
    from .thermal import FLOORS

    with (folder / "thermal.csv").open() as f:
        rows = [
            r for r in csv.DictReader(f) if (r["width"], r["height"], r["chi"]) == ("18", "6", "512")
        ]
    if [r["flux"] for r in rows] != ["0", "1"]:
        raise ValueError("require both 18 by 6 trial quotients")
    counts = trial_plan(18, 6, 200)
    radius = F("0.045")
    risk = bound(18, 6, counts, radius)
    if sum(counts.values()) != 98400 or risk >= F(1, 100):
        raise ValueError("measurement risk exceeds the declared target")
    out = []
    for p, r in enumerate(rows):
        q = F(r["quotient"])
        headroom = FLOORS[p] - q - 2 * radius
        if headroom <= 0:
            raise ValueError("insufficient separation for the power statement")
        bias_safe = F(ceil(10**7 * headroom / 2) - 1, 10**7)
        if 2 * bias_safe >= headroom or bias_safe < 0:
            raise ValueError("invalid two-sided bias allowance")
        out.append(
            dict(
                flux=p,
                **counts,
                shots=sum(counts.values()),
                radius=radius,
                risk_upper=risk,
                headroom=headroom,
                bias_safe=bias_safe,
            )
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--cols", type=int, required=True)
    parser.add_argument("--flux", type=int, choices=[0, 1], required=True, help="in units of pi")
    parser.add_argument(
        "--radius", type=F, required=True, help="statistical allowance per site in units of t"
    )
    parser.add_argument("--risk", type=F, default=F("0.01"), help="one-sided probability budget")
    parser.add_argument(
        "--systematic", type=F, default=F(0), help="separate nonnegative energy allowance per site"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--records", type=Path, help="CSV of actual centered setting totals")
    group.add_argument("--plan", type=int, help="shots per unit of setting half range")
    args = parser.parse_args()
    a, b = args.rows, args.cols
    if args.systematic < 0 or not 0 < args.risk < 1:
        parser.error("invalid risk or systematic allowance")
    if args.records is None:
        counts = trial_plan(a, b, args.plan)
    else:
        counts, totals = read(args.records)
    p = bound(a, b, counts, args.radius)
    print("Copies by setting", counts, "total", sum(counts.values()))
    print(f"One-sided risk bound {float(p):.8g} (display rounded).")
    if p > args.risk:
        parser.error("the chosen radius does not meet the risk budget")
    if args.records is None:
        print("Plan only. A depth test needs independently measured setting totals.")
        return
    value = estimate(a, b, counts, totals)
    result = certify(table(args.flux), a, b, False, value, args.radius + args.systematic)
    if not result["consistent"]:
        parser.error(result["reason"])
    print("Assuming independent copies, the reference measurements and sharp half filling.")
    print(f"Energy estimate {value}, upper endpoint {result['upper']} t per site.")
    print(f"Certified site entanglement depth at least {result['at_least']}.")


if __name__ == "__main__":
    main()
