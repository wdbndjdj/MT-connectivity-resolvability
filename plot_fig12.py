"""Figure 12: observations, blind finite-strike transfer and distinct error rates.

    python -B plot_fig12.py --check       # render in memory
    python -B plot_fig12.py               # figures/fig_field_and_3d_blind.pdf

Use --data DIR for archived tables, --output FILE for an explicit destination,
or --check-core to verify the denominators only. No forward or inverse solves.

Inputs under data/: umatilla_profile_{models.npz,demo.csv,summary.json},
wave4_3d_{blind.csv,summary.json}, tipper_summary.json, all_pairs.csv and
robust_offgrid_models.csv. Field panels compare fits, not known Earth labels.
Boxes mark the frozen local path window, triangles mark observed stations,
and the two floors refer to ln apparent resistivity and phase, respectively.
For the blind curves the horizontal axis is logarithmic; lines join tested
lengths only. Panel (c) shows three unconditional probabilities with equal truth weights.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["SOURCE_DATE_EPOCH"] = "0"

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, colors, ticker
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE
OUTPUT = ROOT / "figures" / "fig_field_and_3d_blind.pdf"

INK, SLATE, TEAL = "#162f46", "#465f71", "#006f80"
VIOLET, RUST, PALE = "#61419b", "#b2490b", "#d8e2e6"
STYLE = {
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42, "font.size": 8.5, "text.color": INK,
    "axes.edgecolor": "#7690a1", "axes.labelcolor": INK, "axes.linewidth": .65,
    "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.axisbelow": True, "axes.labelsize": 8.5,
    "xtick.color": SLATE, "ytick.color": SLATE, "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6, "xtick.major.size": 2.6, "ytick.major.size": 2.6,
    "grid.color": PALE, "grid.linewidth": .55, "legend.frameon": False,
}
# Pre-specified order; the reference five-period M000/M013 sweep is not S3.
SCENARIOS = {
    "S1_roof_1ohm": ("S1  Roof, 1 Ω m", "M000", "M001", 0.),
    "S2_basal_3ohm": ("S2  Basal, 3 Ω m", "M049", "M062", 0.),
    "S3_offset_line": ("S3  Offset line", "M000", "M013", .5),
    "S4_weak_seam_3d": ("S4  Weak seam", "M047", "M013", 0.),
}
ASPECTS = (.6, 1., 2., 4.)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def unique(items, what):
    require(len(items) == 1, f"Expected one {what}; found {len(items)}")
    return items[0]


@dataclass(frozen=True)
class Risks:
    core: float
    pair: float
    total: int
    issued: int
    wrong: int
    distance: float

    def screened(self):
        n, i, w = self.total, self.issued, self.wrong
        return [("Withheld / all", n - i, n, SLATE),
                ("Wrong / all", w, n, TEAL), ("Wrong / issued", w, i, RUST)]


def read_risks(data):
    obj = json.loads((data / "tipper_summary.json").read_bytes())
    joint = obj["headline_core_any_sigma_T_002"]["TE + TM (Joint)"]
    lo, hi = joint["minimax_lower"], joint["minimax_upper"]
    require(0 <= lo <= hi and f"{lo:.2%}" == f"{hi:.2%}" == "4.57%",
            "The 48-model bounds no longer round to the published value")
    pair = unique([r for r in rows(data / "all_pairs.csv")
                   if (r["mode"], r["open_id"], r["connected_id"]) ==
                   ("Joint", "M143", "M111")], "refined joint pair")
    p = float(pair["error"])
    require(math.isclose(p, .5 * math.erfc(float(pair["D"]) / math.sqrt(8)))
            and f"{p:.2%}" == "46.90%", "Check the M143/M111 pair risk")
    seams = [r for r in rows(data / "robust_offgrid_models.csv")
             if (r["background"], r["rule"], r["role"]) == ("0", "screened", "weak_gap")]
    require(sorted(int(r["triplet"]) for r in seams) == list(range(32)),
            "Missing or duplicated reference-background weak seam")
    for r in seams:
        require(r["label"] == "0" and 0 <= int(r["wrong"]) <= int(r["issued"])
                <= int(r["n"]) == 2048 and .10 < float(r["nearest_d"]) < math.inf,
                "Invalid or in-ball weak seam: " + r["triplet"])
    n, i, w = [sum(int(r[k]) for r in seams) for k in ("n", "issued", "wrong")]
    require((n, i, w) == (65536, 14691, 5185), "Screened denominators changed")
    return Risks(hi, p, n, i, w, min(float(r["nearest_d"]) for r in seams))


def read_blind(data, risks):
    path = data / "wave4_3d_blind.csv"
    meta = json.loads((data / "wave4_3d_summary.json").read_bytes())
    replay = meta["out_of_library"]
    require((replay["draws"], replay["issued"], replay["wrong"]) ==
            (risks.total, risks.issued, risks.wrong)
            and math.isclose(replay["minimum_whitened_distance"], risks.distance),
            "Independent weak-seam replay disagrees with the plotted counts or distance")
    require(sha256(path.read_bytes()).hexdigest() ==
            meta["provenance"]["table_sha256"][path.name], "3-D table hash mismatch")
    require(replay["minimum_whitened_distance"] > .10,
            "Weak seam inside the calibration neighbourhood")
    # Exclude TE-only, TM-only and infinite-strike self-controls.
    selected = [r for r in rows(path) if r["mode"] == "Joint" and r["truth_source"] == "3D"]
    require(len(selected) == 16, "Expected four finite lengths in each of four scenarios")
    result = {}
    for key, (_, opened, bridge, offset) in SCENARIOS.items():
        series = []
        for aspect in ASPECTS:
            r = unique([r for r in selected if r["scenario"] == key and
                        float(r["aspect"]) == aspect], f"{key} at H/zt={aspect}")
            require((r["open_id"], r["bridge_id"], float(r["y_over_H"])) ==
                    (opened, bridge, offset) and r["templates"] == "2D" and
                    r["grid"] == "base" and int(r["n"]) == 240, f"Unexpected {key} design")
            forced, withheld, wrong = (float(r[k]) for k in
                                         ("forced_error", "abstain95", "wrong_and_issued"))
            require(0 <= wrong <= forced + 1e-9 and 0 <= forced <= 1
                    and 0 <= withheld <= 1 and wrong + withheld <= 1 + 2e-8
                    and abs(2 * forced - float(r["miss"]) - float(r["false_bridge"])) < 1e-8
                    and abs(withheld + float(r["issued"]) - 1) < 2e-8,
                    f"Invalid joint risks for {key}, H/zt={aspect}")
            series.append((forced, withheld, wrong))
        result[key] = np.array(series).T
    return result


@dataclass(frozen=True)
class Field:
    x: np.ndarray
    z: np.ndarray
    stations: np.ndarray
    rho: np.ndarray
    wrms: np.ndarray
    limit: float
    count: int
    setting: str
    box: tuple[float, float, float, float]


def read_field(data, error, penalty):
    """Use the same masked observations and uncertainties for both local refits."""
    from scipy.stats import ncx2
    path = data / "umatilla_profile_models.npz"
    table = data / "umatilla_profile_demo.csv"
    meta = json.loads((data / "umatilla_profile_summary.json").read_bytes())
    for product in (path, table):
        require(sha256(product.read_bytes()).hexdigest() ==
                meta["provenance"]["output_sha256"][product.name],
                f"Field product hash mismatch: {product.name}")
    row = unique([r for r in rows(table) if r["error_model"] == error
                  and r["regularizer"] == penalty], "field fit comparison")
    with np.load(path, allow_pickle=False) as a:
        def index(key, value):
            return unique(np.flatnonzero(a[key] == value), value)

        e = index("error_models", error)
        p = index("regularizers", penalty)
        h = [index("hypotheses", s) for s in ("connected", "disconnected")]
        x, z, sites = (a[k] for k in ("x_edges_km", "z_edges_km", "stations_km"))
        rho = a["rho_ohm_m"][e, p, h]
        pred = a["predicted"][e, p, h]
        obs, sigma, mask = a["observation"], a["sigma"][e], a["mask"]
        roi, link, barrier = a["roi"], a["link"], a["barrier"]
        floors = a["floors"][e]

    shape = (len(z) - 1, len(x) - 1)
    require(all(np.all(np.diff(v) > 0) for v in (x, z, sites))
            and x[0] <= sites[0] < sites[-1] <= x[-1] and z[0] == 0,
            "Invalid profile coordinates")
    require(rho.shape == (2,) + shape and np.isfinite(rho).all() and rho.min() > 0
            and roi.shape == link.shape == barrier.shape == shape
            and link.any() and barrier.any() and np.all(roi[link | barrier]),
            "Invalid inversion or local test window")
    require(rho[0][link].max() <= 10 + 1e-6 and rho[1][barrier].min() >= 100 - 1e-6,
            "Refits violate their stated local path constraints")
    iz, ix = np.nonzero(roi)
    box = x[ix.min()], x[ix.max()+1], z[iz.min()], z[iz.max()+1]
    require(mask.dtype == bool and mask.ndim == 2 and mask.any()
            and len(sites) == mask.shape[1] and obs.shape == sigma.shape == (2, *mask.shape, 2)
            and pred.shape == (2, *obs.shape) and np.isfinite(sigma[:, mask, :]).all()
            and np.all(sigma[:, mask, :] > 0),
            "Inconsistent observed profile mask, predictions or errors")
    residual = np.array([((fit[:, mask, :] - obs[:, mask, :]) /
                          sigma[:, mask, :]).ravel() for fit in pred])
    wrms = np.sqrt(np.mean(residual ** 2, axis=1))
    count = residual.shape[1]
    gate = meta["decision_rule"]
    limit = math.sqrt(ncx2.ppf(gate["reference_quantile"], count, gate["epsilon"]**2) / count)
    # This is an absolute-fit diagnostic, not a nominal field coverage claim.
    saved = [float(row[k]) for k in ("wrms_conn", "wrms_disconn")]
    require(int(row["n_data"]) == count and np.isfinite(wrms).all()
            and np.allclose(wrms, saved, atol=1e-6, rtol=0)
            and math.isclose(limit, float(row["wrms_limit"]), abs_tol=1e-8),
            "Field WRMS or absolute-fit screen does not reproduce the archived table")
    require(row["gate1"] == "fail" and row["gate2"] == "not_reached"
            and row["verdict"] == "abstain_absolute_misfit" and np.all(wrms > limit),
            "Recheck the absolute-fit decision before labelling the field panels")
    reg = "L2" if penalty == "L2" else "L1/IRLS"
    setting = ("reported errors" if error == "reported"
               else f"floors {floors[0]:.2f} / {floors[1]:.2f}°")
    return Field(x, z, sites, rho, wrms, limit, count, f"{reg}, {setting}", box)


def field_panels(fig, field):
    from matplotlib.patches import Rectangle
    # Matched grid, station positions and log-colour scale. Depth increases down.
    low = math.floor(math.log10(min(1., field.rho.min())))
    high = math.ceil(math.log10(max(100., field.rho.max())))
    norm = colors.LogNorm(10. ** low, 10. ** high)
    pivot = float(norm(10.))  # keep the same pale transition at the local path cut
    cmap = colors.LinearSegmentedColormap.from_list("earth", [
        (0., "#063551"), (.55*pivot, "#07758e"), (.91*pivot, "#69bdc3"),
        (pivot, "#e5eedb"), (pivot + .08*(1-pivot), "#f4e6bc"),
        (pivot + .55*(1-pivot), "#dc9553"), (1., "#92512f")], N=256)
    fig.text(.021, .968, "Umatilla profile  ·  ABSTAIN", weight="bold", size=9.4)
    fig.text(.976, .968, f"{len(field.stations)} sites   ·   {field.count:,} data   ·   "
             f"{field.setting}   ·   WRMS limit {field.limit:.6f}", ha="right", size=8.3)
    # Remove off-panel padding polygons, retaining the partial boundary cells.
    xmin, xmax = field.stations[0] - .35, field.stations[-1] + .35
    x0, x1, z0, z1 = field.box
    first = max(0, np.searchsorted(field.x, xmin, side="right") - 1)
    stop = min(len(field.x) - 1, np.searchsorted(field.x, xmax))
    depth = min(np.searchsorted(field.z, max(6., z1 + .5)), len(field.z) - 1)
    edges = np.clip(field.x[first:stop+1], xmin, xmax)
    for j, label in enumerate(("(a)  Connected fit", "(b)  Disconnected fit")):
        ax = fig.add_axes([.078 + .407 * j, .689, .362, .217])
        ax.set_title(label, loc="left", pad=7)
        ax.set_title(f"WRMS {field.wrms[j]:.3f}", loc="right", pad=7, fontsize=8.3,
                     fontweight="normal")
        mesh = ax.pcolormesh(edges, field.z[:depth+1], field.rho[j, :depth, first:stop],
                             cmap=cmap, norm=norm,
                             shading="flat", edgecolors="face", linewidth=.13, rasterized=False,
                             antialiased=False)
        ax.scatter(field.stations, np.zeros_like(field.stations), marker="v", s=14.5,
                   c=INK, edgecolors="white", linewidths=.5, clip_on=False, zorder=4)
        # Display the surveyed interval, not the padded outer inversion cells.
        ax.set_xlim(xmin, xmax)
        for color, width in (("white", 1.55), (INK, .85)):
            ax.add_patch(Rectangle((x0, z0), x1 - x0, z1 - z0, fill=False,
                                   edgecolor=color, lw=width, zorder=3))
        # Keep the local three-row test window in context; WRMS uses all data.
        ax.set_ylim(field.z[depth], field.z[0])
        ax.xaxis.set_major_locator(ticker.MaxNLocator(6))
        ax.yaxis.set_major_locator(ticker.MaxNLocator(5))
        ax.set_xlabel("Distance along profile (km)", labelpad=2)
        if j:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Depth (km)")
    bar = fig.colorbar(mesh, cax=fig.add_axes([.870, .689, .018, .217]))
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    bar.solids.set_linewidth(.22)
    ticks = [10. ** k for k in range(low, high + 1)]
    bar.set_ticks(ticks, labels=[f"{x:g}" for x in ticks])
    bar.ax.yaxis.set_minor_locator(ticker.NullLocator())
    bar.ax.axhline(10., color=INK, lw=1.)
    bar.set_label("Resistivity (Ω m)", labelpad=2)


def blind_panels(fig, blind):
    # Equal weights for open and bridge; none of these curves conditions on issue.
    specs = [("Forced error", TEAL, "o", "-"), ("Withheld", SLATE, "s", "--"),
             ("Wrong and issued", RUST, "^", ":")]
    fig.text(.021, .572, "(c)  Blind 3-D test with fixed 2-D templates",
             size=9.3, weight="bold")
    fig.text(.021, .544, "Joint data; equal weights for open and connected truths", size=7.7, color=SLATE)
    handles = [Line2D([], [], color=c, marker=m, ls=ls, ms=4, lw=1.2,
                      mfc="white" if m in ("s", "o") else c, label=t)
               for t, c, m, ls in specs]
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(.988, .579),
               ncol=3, fontsize=7.5, handlelength=1.7, handletextpad=.45,
               columnspacing=1.1, borderaxespad=0)
    for j, (key, (title, *_)) in enumerate(SCENARIOS.items()):
        ax = fig.add_axes([.089 + j * .229, .336, .199, .168])
        ax.set_title(title, fontsize=8.4, pad=4)
        ax.set_xscale("log")
        ax.set_xlim(.53, 4.55)
        ax.set_xticks(ASPECTS, labels=["0.6", "1", "2", "4"])
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.set_ylim(-6, 106)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y")
        if j:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Probability (%)")
        for series, (_, color, marker, ls) in zip(blind[key], specs):
            ax.plot(ASPECTS, 100 * series, color=color, ls=ls, lw=1.3,
                    marker=marker, ms=5 if marker == "o" else 3.6, mec=color, mew=.9,
                    mfc="white" if marker in ("s", "o") else color)
    fig.text(.532, .275, "Strike half-length / depth to top, H/zₜ",
             ha="center", size=8.4)


def risk_panels(fig, risks):
    fig.text(.021, .224, "(d)  Forced joint decisions", weight="bold", size=9.3)
    fig.text(.453, .224, "(e)  Out-of-library weak seams after screening", weight="bold", size=9.3)
    # Separate scales: the minimax risk of a binary choice is at most 1/2,
    # whereas frequencies under screening can range from zero to one.
    left = fig.add_axes([.171, .084, .227, .115])
    right = fig.add_axes([.691, .084, .283, .115])
    for ax, xmax in ((left, 50), (right, 100)):
        ax.set_xlim(0, xmax)
        ax.set_xticks([0, xmax / 2, xmax])
        ax.set_xlabel("Error (%)" if ax is left else "Frequency (%)", labelpad=2)
        ax.set_yticks([])
        ax.grid(axis="x")
        ax.spines[["top", "left", "right"]].set_visible(False)
    left.set_ylim(-.5, 1.5)
    for y, (name, val) in enumerate([("M143 vs M111", risks.pair),
                                     ("48-model minimax", risks.core)]):
        left.text(-2, y, name, va="center", ha="right", size=7.7)
        left.hlines(y, 0, 100 * val, color=VIOLET, lw=2.2)
        left.plot(100 * val, y, "o", color=VIOLET, ms=5)
        side = -1 if val > .30 else 1
        left.text(100 * val + 3 * side, y + .15, f"{val:.2%}", size=8.1,
                  color=VIOLET, weight="bold", va="bottom",
                  ha="left" if side == 1 else "right")
    right.set_ylim(-.55, 2.55)
    for y, (name, numerator, denominator, color) in zip((2, 1, 0), risks.screened()):
        fraction = numerator / denominator
        right.text(-84, y, name, va="center", size=7.6)
        right.text(-3, y, f"{numerator:,}/{denominator:,}", va="center",
                   ha="right", color=SLATE, size=7.5)
        right.barh(y, 100 * fraction, color=color, height=.46)
        right.text(100 * fraction + 2, y, f"{fraction:.2%}", va="center",
                   color=color, weight="bold", size=7.9)


def render(field, blind, risks):
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(7.18, 7.15))
        buffer = BytesIO()
        try:
            field_panels(fig, field)
            blind_panels(fig, blind)
            risk_panels(fig, risks)
            for y in (.615, .253):
                fig.add_artist(Line2D([.02, .977], [y, y], color=PALE, lw=.8,
                                      transform=fig.transFigure))
            fig.savefig(buffer, format="pdf", facecolor="white",
                        metadata={"Title": "Umatilla fits and synthetic connectivity tests",
                                  "Creator": "Matplotlib", "CreationDate": None, "ModDate": None})
        finally:
            plt.close(fig)
    pdf = buffer.getvalue()
    require(pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
            and b"/Subtype /Image" not in pdf and b"/Subtype /Type3" not in pdf,
            "Expected a complete vector PDF with embedded TrueType text")
    return pdf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--error", choices=("reported", "5pct", "10pct"), default="5pct",
                        help="Umatilla uncertainty model (default: 5pct)")
    parser.add_argument("--penalty", choices=("L2", "L1_IRLS"), default="L2",
                        help="regularizer shared by both displayed refits (default: L2)")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--check", action="store_true", help="render in memory; no output file")
    actions.add_argument("--check-core", action="store_true", help="verify denominators only")
    actions.add_argument("--output", type=Path, help="explicit PDF destination")
    args = parser.parse_args()
    try:
        risks = read_risks(args.data)
        print(f"Core {risks.core:.2%}; pair {risks.pair:.2%}; nearest seam {risks.distance:.4f}")
        print("; ".join(f"{k} {n:,}/{d:,} = {n/d:.2%}" for k, n, d, _ in risks.screened()))
        if args.check_core:
            return
        blind = read_blind(args.data, risks)
        field = read_field(args.data, args.error, args.penalty)
        pdf = render(field, blind, risks)
        print(f"Joint 3-D: 4 scenarios × 4 lengths; {field.setting}, "
              f"WRMS connected {field.wrms[0]:.5f}, disconnected {field.wrms[1]:.5f}")
        if args.check:
            dest = "Memory only"
        else:
            dest = args.output or OUTPUT
            require(dest.suffix.lower() == ".pdf", "Output must be a PDF")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(pdf)
            require(dest.read_bytes() == pdf, "PDF read-back failed")
        print(f"{dest}: {len(pdf)} bytes, SHA-256 {sha256(pdf).hexdigest()}")
    except (OSError, KeyError, ValueError) as exc:
        parser.error(f"Cannot build Figure 12: {exc}")


if __name__ == "__main__":
    main()
