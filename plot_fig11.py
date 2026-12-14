"""Draw Fig. 11 from the archived data; --check renders only in memory.

Only tabulated data and archived models are plotted; no solver is run here.
"""
import os
import sys

sys.dont_write_bytecode = True
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMBA_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["SOURCE_DATE_EPOCH"] = "0"

import argparse
import csv
from io import BytesIO
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, ticker

ROOT = Path(__file__).resolve().parent
from upgrade_figures import STYLE, SLATE, TEAL, VIOLET, RUST

DATA = ROOT/"data"
OUTPUT = ROOT/"figures"/"fig_tipper_constrained.pdf"
CASES = ("M143", "M111")


def records(path):
    with path.open(newline="", encoding="utf-8-sig") as fp:
        rows = list(csv.DictReader(fp))
    if not rows:
        raise ValueError(f"No observations in {path.name}")
    return rows


def load_inputs(folder):
    tip = records(folder/"tipper_bounds.csv")
    ensemble = records(folder/"inversion_ensemble_20seeds.csv")
    with np.load(folder/"inversion_l1_constrained_demo.npz", allow_pickle=False) as f:
        fields = ("seed", "seeds", "case", "methods", "x_edges", "z_edges", "rho_l2", "rho_l1",
                  "rho_locked", "gap_mask", "gap_floor")
        demo = {k: f[k] for k in fields}
        pred = f[f"predictions_{int(demo['seed'])}"]
        r = (pred-f["observation"][:, None])/f["scales"]
        demo["wrms"] = np.sqrt(np.mean(r**2, axis=tuple(range(2, r.ndim))))
    asym = records(folder/"asymmetric_bounds.csv")
    return tip, ensemble, demo, asym


def paired(rows, demo):
    """Require the exact paired experiment, not a partial table during a run."""
    seeds = sorted(map(int, demo["seeds"]))
    table = {(r["case"], int(r["noise_seed"])): r for r in rows}
    expected = {(case, seed) for case in CASES for seed in seeds}
    if seeds!=list(range(18, 38)) or len(table)!=len(rows) or set(table)!=expected:
        raise ValueError(f"Need 20 unique paired seeds for M143 and M111; got {len(rows)} rows")
    if not all(float(r["locked_gap_min"])>=float(demo["gap_floor"])-1.e-7 for r in rows):
        raise ValueError("A locked inversion violates its gap floor")
    for i, case in enumerate(demo["case"].astype(str)):
        row = table[case, int(demo["seed"])]
        for j, method in enumerate(demo["methods"].astype(str)):
            if not np.isclose(demo["wrms"][i, j], float(row[method+"_wrms"]), atol=1.e-8, rtol=0):
                raise ValueError(f"Demo and seed table disagree for {case}, {method}")
    return np.array(seeds), table


def tipper_panel(ax, rows):
    """Compare tight core minimax bounds and the M143/M111 binary error."""
    use = [r for r in rows if r["grid"]=="fine" and r["noise"]=="iid"
           and int(r["cut"])==17 and r["target"]=="any" and float(r["sigma_s"])==0.
           and r["cover_ohm_m"]!="unknown" and float(r["cover_ohm_m"])==100.
           and r["mode"] in ("Joint", "Joint+Tipper")]
    lookup = {(r["library"], r["mode"], float(r["sigma_T"])): r
              for r in use}
    sigmas = sorted({k[-1] for k in lookup})
    if len(lookup)!=len(use) or len(use)!=4*len(sigmas) or len(sigmas)<2:
        raise ValueError("Missing or duplicated joint/tipper comparisons")
    for key, name, color, marker in (("core", "Core minimax", TEAL, "o"),
                                     ("complete", "M143 / M111", RUST, "s")):
        def risk(mode, sigma):
            row = lookup[key, mode, sigma]
            if key == "core":
                lo, hi = float(row["minimax_lower"]), float(row["minimax_upper"])
                if not 0 <= hi - lo < 1.e-8:
                    raise ValueError("Core risk is not tightly bracketed")
                return (lo + hi) / 2
            if (row["open_id"], row["connected_id"]) != CASES:
                raise ValueError("The closest seam pair changed")
            return float(row["pair_lower"])
        joint = np.array([risk("Joint", s) for s in sigmas])
        plus = np.array([risk("Joint+Tipper", s) for s in sigmas])
        if not np.allclose(joint, joint[0]) or np.any(plus>joint+1.e-10):
            raise ValueError("Inconsistent risks across tipper noise levels")
        ax.plot(sigmas, 100*(joint-plus), marker=marker, color=color, ms=4.3, mew=1.,
                mfc="white" if marker=="s" else color, label=name)
    ax.margins(x=.08, y=.11)
    ax.set_xticks(sigmas, labels=[f"{v:.2f}" for v in sigmas])
    ax.set(ylim=(0., None), xlabel=r"Tipper noise $\sigma_T$ per component",
           ylabel="Error reduction (pp)")
    ax.yaxis.set_major_locator(ticker.MultipleLocator(.005))
    ax.legend(loc="upper right", fontsize=7.8, handlelength=1.65, borderpad=.45)
    ax.set_title("a   Gain from adding the tipper", loc="left")


def fit_panel(ax, seeds, table):
    """Compare each gap constraint with the free L2 fit at the same weight."""
    vals = []
    for case in CASES:
        rows = [table[case, seed] for seed in seeds]
        def values(key):
            return np.array([float(r[key]) for r in rows])
        delta = values("delta_wrms")
        if not (np.allclose(values("locked_alpha"), values("l2_alpha"))
                and np.isfinite(delta).all()
                and np.allclose(delta, values("locked_wrms")-values("l2_wrms"), atol=1.e-9)):
            raise ValueError("Inconsistent matched-regularization comparison")
        vals.append(1000*delta)
    ax.axhline(0., color=SLATE, ls=":", lw=1.)
    # The paired values nearly coincide. Offset the markers by the same
    # fraction of a seed on each side and link only within a pair.
    pair_x = np.array([seeds-.22, seeds+.22])
    ax.plot(pair_x, np.array(vals), color="#97aeba", lw=.9, zorder=2)
    for xs, y, name, color, marker in zip(pair_x, vals, ("M143 seam", "M111 bridge"),
                                          (RUST, TEAL), ("s", "o")):
        ax.plot(xs, y, linestyle="none", marker=marker, ms=3.5, mew=.85,
                mec=color, mfc="white" if marker=="s" else color, label=name)
    low, high = min(0., np.min(vals)), max(0., np.max(vals))
    span = max(high-low, .1)
    ax.set(xlim=(seeds[0]-.9, seeds[-1]+.9), ylim=(low-.09*span, high+.31*span),
           xlabel="Paired noise seed", ylabel=r"$10^3$ (locked WRMS $-$ $L_2$ WRMS)")
    ax.set_xticks(seeds[[0, 4, 8, 12, 16, 19]])
    ax.set_yticks([0, 40, 80, 120])
    ax.legend(loc="upper center", ncol=2, columnspacing=1.1, handletextpad=.3,
              handlelength=1., borderpad=.05, fontsize=7.6)
    ax.set_title("b   Misfit change on locking the gap", loc="left")


def section_panel(ax, demo, table):
    """Cell-centred profiles, not a smoothed or thresholded rendering."""
    key, seed = CASES[0], int(demo["seed"])
    idx = list(demo["case"].astype(str)).index(key)
    row = table[key, seed]
    x, z = demo["x_edges"], demo["z_edges"]
    col = np.searchsorted(x, 0., side="right")-1
    locked = demo["rho_locked"][idx]
    mask = demo["gap_mask"].astype(bool)
    if not np.all(locked[mask] >= float(demo["gap_floor"])-1.e-7):
        raise ValueError("Gap floor not satisfied in the plotted image")
    ax.axvline(10., ls=":", lw=1.1, color=SLATE)
    for method, name, color, ls in (("l2", r"$L_2$", TEAL, "-"),
                                    ("l1", r"$L_1$", VIOLET, "--"),
                                    ("locked", "Locked", RUST, "-")):
        rho = demo["rho_"+method][idx]
        if rho.shape!=(len(z)-1, len(x)-1) or not np.all(np.isfinite(rho) & (rho>0.)):
            raise ValueError(f"Bad resistivity grid for {method}")
        if not np.isclose(rho[z[1:]<=15., col].min(), float(row[method+"_min_centre"])):
            raise ValueError(f"Wrong central profile for {method}, seed {seed}")
        ax.stairs(rho[z[1:] <= 15., col], z[z <= 15.], baseline=None, orientation="horizontal",
                  color=color, lw=1.6, ls=ls,
                  label=f"{name}   {float(row[method+'_wrms']):.4f}")
    ax.set(xscale="log", xlim=(2.6, 185.), ylim=(15., 10.), yticks=np.arange(10, 16),
           xlabel=r"Central resistivity ($\Omega$ m)", ylabel="Depth (km)")
    ax.set_xticks([3., 10., 30., 100.], labels=["3", "10", "30", "100"])
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.legend(loc="upper center", bbox_to_anchor=(.595, .99), title="WRMS",
              fontsize=7.2, title_fontsize=7.3, labelspacing=.35, handlelength=1.4,
              handletextpad=.5, borderpad=.05)
    ax.set_title(f"c   {key} centre  ·  seed {seed}", loc="left")


def asymmetry_panel(ax, rows):
    grid = "coarse"  # Published base grid, even if other grids are later added.
    pooled = [r for r in rows if r["grid"]==grid and r["family"]=="pooled"]
    lookup = {(r["library"], r["mode"]): r for r in pooled}
    modes = ("TE", "TM", "Joint", "Joint+Tipper")
    if (len(lookup)!=8 or len(pooled)!=8 or any(
            int(r["cut"]) != 17 or r["noise"] != "iid"
            or (r["mode"] == "Joint+Tipper" and float(r["tipper_sigma"]) != .02)
            for r in pooled)):
        raise ValueError("Expected two pooled libraries and four data combinations")
    x = np.arange(4)
    for key, name, color, marker, shift in (
            ("core", "Host gaps", TEAL, "o", -.08),
            ("complete", "With seams", RUST, "s", .08)):
        sub = [lookup[key, m] for m in modes]
        lo = 100*np.array([float(v["lower"]) for v in sub])
        hi = 100*np.array([float(v["upper"]) for v in sub])
        if not np.all((0 <= lo) & (lo <= hi) & (hi <= 50)):
            raise ValueError("Invalid asymmetric risk interval")
        ax.vlines(x+shift, lo, hi, lw=1.4, color=color)
        ax.plot(x+shift, hi, ls="none", marker="_", ms=6., color=color)
        ax.plot(x+shift, lo, lw=1.2, marker=marker, color=color, label=name,
                mfc="white" if marker=="s" else color, ms=4.4, mew=1.)
    ax.set_xticks(x, labels=["TE", "TM", "Joint", r"Joint + $T_{zy}$"])
    ax.set(xlim=(-.4, 3.48), ylim=(-2.5, 61.), yticks=range(0, 51, 10),
           xlabel="Data combination", ylabel="Minimax bounds (%)")
    ax.legend(ncol=2, loc="upper center", columnspacing=1., handlelength=1.4,
              handletextpad=.4, borderpad=.05, fontsize=7.5)
    ax.set_title("d   Asymmetric sections  ·  A1–A3", loc="left")


@plt.rc_context(STYLE)
def draw(tip, ensemble, demo, asym):
    seeds, table = paired(ensemble, demo)
    fig, axes = plt.subplots(2, 2, figsize=(7.18, 5.32), layout="constrained")
    for ax in axes.flat:
        ax.grid(axis="y")
        ax.tick_params(top=True, right=True, direction="in")
    a, b, c, d = axes.flat
    tipper_panel(a, tip)
    fit_panel(b, seeds, table)
    section_panel(c, demo, table)
    asymmetry_panel(d, asym)
    for ax in axes.flat:
        frame = ax.get_legend().get_frame()
        frame.set(visible=True, facecolor="white", edgecolor="none", alpha=1.)
    return fig


def render(inputs):
    with plt.rc_context(STYLE):
        fig = draw(*inputs)
        buf = BytesIO()
        try:
            fig.savefig(buf, format="pdf", bbox_inches="tight", pad_inches=.055,
                        metadata={"CreationDate": None, "ModDate": None, "Creator": "Matplotlib"})
        finally:
            plt.close(fig)
    pdf = buf.getvalue()
    if not (pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")):
        raise ValueError("Incomplete PDF")
    return pdf


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--check", action="store_true", help="render in memory only")
    args = ap.parse_args()
    pdf = render(load_inputs(args.data))
    if not args.check:
        OUTPUT.parent.mkdir(exist_ok=True)
        OUTPUT.write_bytes(pdf)
    print("Checked in memory" if args.check else OUTPUT, len(pdf), "bytes")
