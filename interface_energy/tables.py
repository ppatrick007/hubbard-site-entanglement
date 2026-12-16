import argparse
import ast
import csv
from fractions import Fraction as F
import math
from pathlib import Path
from .inventory import BASE, decimal


def outward(x, upper, digits=7):
    return decimal(x, math.ceil if upper else math.floor, digits)


def interval(lo, hi, digits=7):
    if lo > hi:
        raise ValueError("inverted interval")
    return "$[" + outward(lo, False, digits) + r",\," + outward(hi, True, digits) + "]$"


def row(*values):
    return " & ".join(map(str, values)) + r" \\" + "\n"


def cell(record):
    shape = ast.literal_eval(record["shape"])
    a, b = ast.literal_eval(record["coeff"])
    n = len(shape)
    if len({(a * x + b * y) % n for x, y in shape}) != n:
        raise ValueError("not a fundamental tile")
    width = max(x for x, y in shape) + 1
    height = max(y for x, y in shape) + 1
    if n == 1:
        return "$1$", "$[0,0]$", "---"
    if width * height == n:
        name = f"${width}\\times {height}$"
    elif n in (10, 11) and (width, height) == (3, 4):
        expected = {(x, y) for x in range(3) for y in range(4) if x != 2 or y < n - 8}
        if expected != set(shape):
            raise ValueError("unexpected missing corner sites")
        name = "$C_{" + str(n) + "}$"
    else:
        raise ValueError("unidentified optimal shape")
    return name, interval(F(record["lower"]), F(record["upper"])), f"$({a},{b})$"


def read(source, name):
    with (source / name).open() as f:
        return list(csv.DictReader(f))


def render(source, output):
    output.mkdir(exist_ok=True, parents=True)
    lookup = {(int(r["k"]), int(r["flux"])): r for r in read(source, "thresholds.csv")}
    lines = [row(k, *cell(lookup[k, 0]), *cell(lookup[k, 1])) for k in range(1, 13)]
    (output / "square_table.tex").write_text("".join(lines))
    energies = {(r["system"], int(r["cut"])): r for r in read(source, "ring8.csv")}
    lines = []
    for m in range(1, 5):
        items = []
        for g in ("spin", "4", "16", "electronic"):
            e = energies[g, m]
            items.append(interval(F(e["lower"]), F(e["upper"])))
        lines.append(row(f"${m}+{8 - m}$", *items))
    (output / "ring_table.tex").write_text("".join(lines))
    lines = []
    for r in read(source, "tiles.csv"):
        lines.append(
            row(
                "$0$" if int(r["flux"]) == 0 else r"$\pi$",
                "$" + r["upper"] + "$",
                "$" + r["margin"] + "$",
                outward(F(r["temperature"]), False, 3),
                outward(F(r["thermal_surplus"]), False, 7),
            )
        )
    (output / "tile_table.tex").write_text("".join(lines))

    rows = []
    for d in read(source, "thermal.csv"):
        rows.append(
            row(
                f"${d['width']}\\times{d['height']}$",
                "$0$" if d["flux"] == "0" else r"$\pi$",
                d["chi"],
                "$" + d["upper"] + "$",
                outward(F(d["theta"]), False, 3),
                outward(F(d["star_theta"]), False, 3),
                outward(F(d["single_box_theta"]), False, 3),
                d["single_box_margin_out"],
            )
        )
    (output / "thermal_table.tex").write_text("".join(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Build the four publication tables from rational data using directed rounding."
        )
    )
    parser.add_argument("--out", type=Path, default=Path("figures"))
    render(BASE, parser.parse_args().out)
