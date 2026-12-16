"""Regenerate the four manuscript figures from replayed Hubbard certificates.

Read the bundled inputs by default. Use --data to point to the project data
directory. A file that differs from the replayed snapshot stops the build.
"""

from argparse import ArgumentParser
from ast import literal_eval
import csv
from fractions import Fraction as F
from hashlib import sha256
import json
from math import atan, pi
from pathlib import Path
import string

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent


def parse_args():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--out", type=Path, default=Path("build/figures"))
    parser.add_argument("--audit", type=Path, help="use audit_panel_alignment from PYTHONPATH")
    parser.add_argument(
        "--preview", type=Path, help="directory for 600 dpi PNG, TIFF proofs and vector SVGs"
    )
    args = parser.parse_args()
    for dest in (args.out, args.audit, args.preview):
        if dest:
            dest.mkdir(exist_ok=True, parents=True)
    for line in (HERE / "inputs.sha256").read_text().splitlines():
        digest, src = line.split()
        path = args.data / Path(src).name
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input differs from verified snapshot: {path.name}")
    return args


INK, BLUE, RED, GRAY = "#172E3F", "#006D85", "#B54719", "#526675"
GOLD, LINE = "#B57A1E", "#9DAEB7"
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8.0,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.63,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "xtick.major.pad": 2.4,
        "ytick.major.pad": 2.4,
        "legend.frameon": False,
        "legend.fontsize": 7.6,
        "axes.labelpad": 3,
        "axes.labelsize": 8.2,
        "lines.linewidth": 1.15,
        "lines.markersize": 3.6,
        "lines.markeredgewidth": 0.45,
        "lines.markeredgecolor": "white",
        "savefig.facecolor": "white",
        "figure.dpi": 144,
    }
)


def read(name, expected):
    with (args.data / (name + ".csv")).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != expected:
        raise ValueError(f"Incomplete input: {name}")
    return rows


def mid(row, lo="lower", hi="upper"):
    a, b = F(row[lo]), F(row[hi])
    if b < a:
        raise ValueError("inverted enclosure")
    return float((a + b) / 2)


def panels(titles, height, left, width_gap, bottom=31):
    fig, axes = plt.subplots(1, len(titles), figsize=(7.0, height / 72))
    w = (504 - left - 9 - width_gap * (len(titles) - 1)) / len(titles)
    fig.subplots_adjust(
        left=left / 504,
        right=495 / 504,
        bottom=bottom / height,
        top=1 - 19 / height,
        wspace=width_gap / w,
    )
    for ax, label, title in zip(axes, string.ascii_lowercase, titles):
        ax.text(-26 / w, 1.065, label, weight="bold", size=9.4, transform=ax.transAxes)
        ax.text(0.5, 1.065, title, size=8.3, weight="normal", ha="center", transform=ax.transAxes)
    return fig, axes


def save(fig, name):
    fig.canvas.draw()
    boxes = np.array([ax.get_window_extent().bounds for ax in fig.axes]) * 72 / fig.dpi
    if len(boxes) > 1:
        if np.ptp(boxes[:, 1:], axis=0).max() > 1.5 or np.ptp(np.diff(boxes[:, 0])) > 1.5:
            raise ValueError("misaligned panel geometry")
    if args.audit:
        from audit_panel_alignment import require_matplotlib_panel_alignment

        require_matplotlib_panel_alignment(
            fig,
            json_out=args.audit / (name + ".alignment.json"),
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            strict=True,
            require_panel_labels=len(fig.axes) > 1,
        )
    fig.savefig(args.out / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    if args.preview:
        fig.savefig(args.preview / (name + ".png"), dpi=600)
        fig.savefig(
            args.preview / (name + ".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"}
        )
        fig.savefig(args.preview / (name + ".svg"), metadata={"Date": None})
    plt.close(fig)


def text_at(ax, x, y, s, color=INK, **kw):
    ax.text(
        x, y, s, color=color, ha="center", va="center", transform=ax.transAxes, fontsize=7.7, **kw
    )


def cube_and_ring():
    fig, (a, b, c) = panels(
        ["Cube faces", "Eight-site ring", "Strong-coupling limits"], 152, 39, 39
    )
    faces = read("faces", 32)
    for flux, color, mark in [(0, BLUE, "o"), (1, RED, "s")]:
        rr = sorted((r for r in faces if int(r["flux"]) == flux), key=lambda r: F(r["u"]))
        a.loglog(
            [float(F(r["u"])) for r in rr],
            [mid(r) for r in rr],
            marker=mark,
            color=color,
            ms=3.3,
            lw=1.0,
        )
    a.set(
        xlim=(0.095, 169),
        ylim=(0.00030, 9),
        xlabel=r"Interaction $U/t$",
        ylabel=r"Cut cost $(E_{\mathcal{P}}-E_0)/t$",
    )
    a.set_xticks([0.125, 0.5, 2, 8, 32, 128], ["1/8", "1/2", "2", "8", "32", "128"])
    a.set_yticks([0.001, 0.01, 0.1, 1])
    a.minorticks_off()
    text_at(a, 0.16, 0.775, r"$\phi=0$", BLUE)
    text_at(a, 0.58, 0.47, r"$\phi=\pi$", RED)
    text_at(a, 0.315, 0.142, r"$\propto U^2$", RED, rotation=39, rotation_mode="anchor")

    # The four vertical bonds are the deleted bonds, drawn in the same
    # coordinate system as the faces. This is the geometry, not a data trace.
    def cube_point(i, j):
        return 0.646 + 0.222 * i + 0.081 * j, 0.060 + 0.074 * j

    for i in (0, 1):
        for j in (0, 1):
            x, y = cube_point(i, j)
            a.plot(
                [x, x],
                [y, y + 0.19],
                transform=a.transAxes,
                color=RED,
                lw=0.77,
                ls=(0, (2, 1.8)),
                zorder=1,
            )
    for dy in (0, 0.19):
        points = [cube_point(*site) for site in [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]]
        a.plot(
            [p[0] for p in points],
            [p[1] + dy for p in points],
            "-o",
            lw=0.77,
            ms=2.65,
            mew=0,
            color=INK,
            transform=a.transAxes,
        )

    ring = read("ring8", 64)
    gap = {(r["system"], int(r["cut"])): r for r in ring}
    finite = sorted({int(s) for s, m in gap if s.isnumeric()})

    def minimum(system):
        entries = [gap[str(system), m] for m in range(1, 5)]
        if not F(entries[1]["upper"]) < min(F(r["lower"]) for r in entries if r is not entries[1]):
            raise ValueError("unresolved 2+6 split")
        return mid(entries[1])

    high, low = minimum("electronic"), minimum("spin")
    b.axhline(high, color=BLUE, ls=":", lw=1.05)
    b.axhline(low, color=RED, ls="--", lw=0.9)
    b.semilogx(finite, [minimum(u) for u in finite], "-o", color=BLUE, base=2)
    b.set(
        xlim=(0.83, 160),
        ylim=(0.115, 1.06),
        xlabel=r"Interaction $U/t$",
        ylabel=r"Biseparable gap $/J$",
    )
    b.set_xticks([1, 2, 4, 8, 16, 32, 64, 128], ["1", "2", "4", "8", "16", "32", "64", "128"])
    b.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    text_at(b, 0.36, 0.922, "Electronic limit", BLUE)
    text_at(b, 0.61, 0.193, "Spin model", RED)
    b.annotate(
        "",
        xy=(42, high - 0.019),
        xytext=(42, low + 0.012),
        arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8, mutation_scale=7),
    )
    b.text(32, (high + low) / 2, r"$1/2$", ha="right", va="center")
    up = [mid(gap["electronic", m]) for m in range(1, 5)]
    for j, model in enumerate(("electronic", "spin")):
        yy = [mid(gap[model, m]) for m in range(1, 5)]
        if j:
            c.vlines(np.arange(4), yy, up, color=LINE, lw=1.4, zorder=1)
        c.plot(range(4), yy, "os"[j], color=(BLUE, RED)[j], ms=5.6, zorder=3)
    c.set(xlim=(-0.45, 3.45), ylim=(0.25, 1.47), xlabel="Arc lengths", ylabel=r"Cut cost $/J$")
    c.set_xticks(range(4), ["1+7", "2+6", "3+5", "4+4"])
    c.set_yticks([0.4, 0.6, 0.8, 1, 1.2, 1.4])
    text_at(c, 0.395, 0.693, "Electrons", BLUE)
    text_at(c, 0.494, 0.063, "Spins", RED)
    save(fig, "fig1_mechanism_ring")


def tile(ax, record, center, color, pitch=7.6):
    # Transform lattice coordinates into typographic points in the final axes.
    sites = literal_eval(record["shape"])
    p = np.array([(y, x) for x, y in sites], dtype=float)
    p -= (p.max(axis=0) + p.min(axis=0)) / 2
    dx, dy = ax.get_window_extent().size * 72 / ax.figure.dpi
    loc = p * pitch / (dx, dy) + center
    edges = [(j, k) for j in range(len(sites)) for k in range(j) if np.abs(p[j] - p[k]).sum() == 1]
    if len(edges) != int(record["edges"]):
        raise ValueError("wrong tile connectivity")
    for j, k in edges:
        ax.plot(*loc[[j, k]].T, transform=ax.transAxes, color=GRAY, lw=0.85, zorder=1)
    ax.plot(*loc.T, "o", transform=ax.transAxes, color=color, ms=3.9, mew=0.25, zorder=3)


def square_lattice():
    fig, (a, b) = panels(["Square-lattice thresholds", "Competing tiles at $k=9$"], 157, 38, 47)
    rec = {(int(r["flux"]), int(r["k"])): r for r in read("thresholds", 24)}
    ks = range(2, 13)  # w_1 = 0 analytically, given separately in the legend text.
    for flux, color, mark, ms in [(1, RED, "s", 5.1), (0, BLUE, "o", 3.55)]:
        series = [mid(rec[flux, k]) for k in ks]
        a.plot(ks, series, marker=mark, ms=ms, color=color, mew=0.5)
    a.set(
        xlim=(1.68, 12.35),
        ylim=(-0.867, -0.376),
        xlabel=r"Maximum group size $k$",
        ylabel=r"Threshold $w_k/t$",
    )
    a.set_xticks(list(ks))
    a.set_yticks([-0.8, -0.7, -0.6, -0.5, -0.4])
    text_at(a, 0.307, 0.509, r"$\phi=0$", BLUE)
    text_at(a, 0.187, 0.195, r"$\phi=\pi$", RED)
    text_at(a, 0.701, 0.936, r"$k=10$ minima")
    tile(a, rec[0, 10], (0.563, 0.803), BLUE)
    tile(a, rec[1, 10], (0.838, 0.803), RED)
    text_at(a, 0.563, 0.655, r"$C_{10}$", BLUE)
    text_at(a, 0.838, 0.655, r"$2\times5$", RED)
    a.axvspan(7.87, 9.13, ymin=0, ymax=0.54, color="#EDF3F5", ec="none", zorder=-1)

    points = read("flux_curve", 67)
    meta = json.loads((args.data / "flux_summary.json").read_text())
    xlo, xhi = map(F, meta["bracket"])
    left, right = map(F, meta["phi_over_pi"])
    if F(meta["derivative_lower"]) <= 0:
        raise ValueError("no signed secant separation")
    switch = float((left + right) / 2)
    xx, yy = [], []
    for row in points:
        x = F(row["p"])
        phi = 2 * atan(float(x)) if x <= 1 else pi - 2 * atan(float(2 - x))
        lo = F(row["square_low"]) - F(row["ladder_high"])
        hi = F(row["square_high"]) - F(row["ladder_low"])
        if lo > hi or (x <= xlo and hi >= 0) or (x >= xhi and lo <= 0):
            raise ValueError("inconsistent signed difference")
        xx.append(phi / pi)
        yy.append(float(500 * (lo + hi)))
    b.axhline(0, color=GRAY, lw=0.65)
    b.axvline(switch, color=GRAY, lw=0.75, ls=(0, (3, 2)))
    b.plot(xx, yy, "-o", color=INK, ms=2.42, mew=0, lw=1.03)
    b.set(
        xlim=(-0.012, 1.012),
        ylim=(-24, 7),
        xlabel=r"Flux per plaquette $\phi/\pi$",
        ylabel=r"$(e_{3\times3}-e_{2\times4})/(10^{-3}t)$",
    )
    b.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    b.set_yticks([-20, -15, -10, -5, 0, 5])
    text_at(b, 0.338, 0.889, rf"$\phi_c/\pi\simeq{switch:.5f}$")
    tile(b, rec[0, 9], (0.179, 0.578), INK)
    text_at(b, 0.179, 0.419, r"$3\times3$")
    tile(b, rec[1, 9], (0.774, 0.393), INK)
    text_at(b, 0.774, 0.254, r"$2\times4$")
    text_at(b, 0.774, 0.10, r"$w_9=w_8$")
    save(fig, "fig2_square_flux")


def thermal_and_readout():
    fig, (a, b) = panels(
        ["Sufficient temperatures", r"Energy margin on $18\times6$"], 147, 37, 46, bottom=35
    )
    runs = read("thermal", 6)
    plan = read("measurement", 2)
    for j, row in enumerate(runs):
        flux = int(row["flux"])
        color = (BLUE, RED)[flux]
        x = (j // 2) + (flux - 0.5) * 0.32
        heights = [float(F(row[k])) for k in ("theta", "star_theta", "single_box_theta")]
        if not 0 < heights[0] < heights[1] < heights[2]:
            raise ValueError("unexpected ordering of sufficient temperatures")
        a.bar(x, heights[2], color=color, width=0.264, lw=0)
        a.bar(x, heights[1], color="white", width=0.264, alpha=0.35, lw=0)
        a.bar(x, heights[0], color="white", width=0.264, alpha=0.56, lw=0)
        a.hlines(heights[:2], x - 0.132, x + 0.132, color="white", lw=0.44)
        if int(row["width"]) == 18:
            a.text(x, heights[2] + 0.009, f"{heights[2]:.3f}", ha="center", color=color, size=7.5)
    trials = runs[::2]
    labels = [
        r"$%s\times%s$" % (r["width"], r["height"]) + "\n" + r"$\chi=%s$" % r["chi"]
        for r in trials
    ]
    a.set_xticks(range(3), labels)
    a.set(xlim=(-0.54, 2.53), ylim=(0, 0.219), ylabel=r"$k_{\mathrm{B}}T/t$")
    a.set_yticks([0, 0.05, 0.10, 0.15, 0.20], ["0", "0.05", "0.10", "0.15", "0.20"])
    a.legend(
        handles=[
            Line2D([], [], marker="s", color=c, ls="none", ms=7, label=s)
            for c, s in [(BLUE, r"$\phi=0$"), (RED, r"$\phi=\pi$")]
        ],
        loc="upper left",
        bbox_to_anchor=(0.005, 1.035),
        handletextpad=0.16,
        borderaxespad=0.1,
    )
    (r0,) = set(F(r["radius"]) for r in plan)
    for r in plan:
        flux = int(r["flux"])
        (t,) = [entry for entry in runs if entry["flux"] == r["flux"] and entry["width"] == "18"]
        gap = F(t["depth12_floor"]) - F(t["quotient"])
        slack = gap - 2 * r0
        if slack != F(r["headroom"]) or not 0 < 2 * F(r["bias_safe"]) < slack:
            raise ValueError("measurement margin mismatch")
        y = 1 - flux
        b.barh(y, float(r0), left=0, height=0.47, color="#426379", edgecolor="none")
        b.barh(y, float(r0), left=float(r0), height=0.47, color="#819EAF", edgecolor="none")
        b.barh(y, float(slack), left=float(2 * r0), height=0.47, color="#D4A143", edgecolor="none")
        b.text(float(gap), y + 0.335, f"{float(gap):.5f}", ha="center", fontsize=7.65)
        for pos in (0.5, 1.5):
            b.text(float(r0) * pos, y, r"$r$", ha="center", va="center", color="white", size=8.8)
    b.axvline(float(2 * r0), ymax=0.762, color=INK, lw=0.7, ls=(0, (2, 2)), zorder=2)
    b.text(float(2 * r0) * 1.185, 0.005, "Slack", ha="center", va="center", size=7.1)
    b.set_yticks([1, 0], [r"$\phi=0$", r"$\phi=\pi$"])
    b.set_xticks(
        [float(r0) * j for j in range(4)], ["0"] + [f"{float(j * r0):.3f}" for j in (1, 2, 3)]
    )
    b.set(xlim=(0, 0.142), ylim=(-0.52, 1.77), xlabel=r"Dimensionless margin $\ell_{12}-q$")
    save(fig, "fig3_thermal_certification")


def defect():
    rows = read("defect", 8)
    fig, a = plt.subplots(figsize=(5.90, 2.25))
    fig.subplots_adjust(left=0.092, right=0.737, top=0.94, bottom=0.196)
    x = [float(F(r["ratio"])) for r in rows]
    for d, (col, m) in enumerate(zip([BLUE, RED, "#357552", GOLD, GRAY], "osD^v")):
        y = [mid(r, f"iso_{d}_lo", f"iso_{d}_hi") for r in rows]
        a.plot(
            x,
            y,
            ls="-",
            marker=m,
            color=col,
            lw=1.0,
            ms=4.6,
            label="Defect site" if not d else f"Distance {d}",
        )
    a.plot(
        x,
        [mid(r, "gap_lo", "gap_hi") for r in rows],
        color=INK,
        mfc="white",
        mec=INK,
        mew=0.92,
        ls="--",
        marker="o",
        ms=4.35,
        label="All cuts, minimum",
    )
    a.set(
        xlim=(0.185, 2.062),
        ylim=(0, 3.51),
        xlabel=r"Relative hopping $r$",
        ylabel=r"Separation energy $/t$",
    )
    a.set_xticks(x, [f"{v:.2f}" for v in x])
    a.set_yticks(np.arange(0, 3.51, 0.5))
    a.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), labelspacing=0.86, fontsize=8.1)
    save(fig, "defect")


if __name__ == "__main__":
    args = parse_args()
    cube_and_ring()
    square_lattice()
    thermal_and_readout()
    defect()
