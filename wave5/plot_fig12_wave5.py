"""Render Figure 12 from selected Wave 5 fits and finite-strike tests.

    python -B wave5_work/shards/plot_fig12_wave5.py --check
    python -B wave5_work/shards/plot_fig12_wave5.py

The Wave 4 figure module supplies the layout, colours, base curves and risk
denominators. Only joint, 3-D S1--S4 rows are marked on the fine mesh; the
central control is not S3. No field decision is inferred from relative WRMS.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if (HERE / "plot_fig12.py").is_file():
    ROOT = HERE
    PREVIEW = HERE / "fig12_preview.png"
elif (HERE.parent / "plot_fig12.py").is_file():
    ROOT = HERE.parent
    PREVIEW = HERE / "fig12_preview.png"
else:
    ROOT = HERE.parents[1] / "MT-connectivity-GJI"
    PREVIEW = ROOT.parent / "wave5_work" / "fig12_preview.png"
DATA = ROOT / "data"
PDF = ROOT / "figures" / "fig12.pdf"

# Reuse the original publication graphics rather than maintaining a second
# implementation of their scales, risk checks and screened denominators.
sys.path.insert(0, str(ROOT))
try:
    import plot_fig12 as original
finally:
    sys.path.pop(0)

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import offset_copy
from scipy.special import ndtri
from scipy.stats import ncx2

require, rows, unique = original.require, original.rows, original.unique
METRICS = ("forced_error", "abstain95", "wrong_and_issued")


def read_field(data, baseline, error, penalty):
    """Replay all three displayed-group scores and both gates on the locked data."""
    row = unique([r for r in rows(data / "wave5_umatilla_profile_demo.csv")
                  if (r["error_model"], r["regularizer"]) == (error, penalty)],
                 f"{error}/{penalty} field group")
    with (data / "wave5_umatilla_profile_models.npz").open("rb") as f, \
            np.load(f, allow_pickle=False) as a, \
            np.load(baseline / "umatilla_profile_models.npz", allow_pickle=False) as frozen:
        for key in ("x_edges_km", "z_edges_km", "stations_km", "mask", "observation",
                    "sigma", "floors", "roi", "anchors", "link", "barrier"):
            require(np.array_equal(a[key], frozen[key], equal_nan=True),
                    f"Field input or target changed: {key}")

        def index(key, name):
            return unique(np.flatnonzero(a[key] == name), name)

        e, p = index("error_models", error), index("regularizers", penalty)
        h = [index("hypotheses", s) for s in ("free", "connected", "disconnected")]
        x, z, sites = (a[k] for k in ("x_edges_km", "z_edges_km", "stations_km"))
        rho = np.exp(a["log_rho"][e, p, h[1:]])
        require(np.allclose(rho, a["rho_ohm_m"][e, p, h[1:]], atol=0, rtol=1e-12),
                "Selected log-resistivity and resistivity arrays disagree")
        pred = a["predicted"][e, p, h]
        obs, sigma, mask = a["observation"], a["sigma"][e], a["mask"]
        roi, link, barrier = a["roi"], a["link"], a["barrier"]
        floors = a["floors"][e]

    require(rho.shape == (2, len(z) - 1, len(x) - 1)
            and np.isfinite(rho).all() and rho.min() > 0
            and rho[0, link].max() <= 10 + 1e-6 and rho[1, barrier].min() >= 100 - 1e-6,
            "Invalid resistivity array or local path constraints")
    iz, ix = np.nonzero(roi)
    box = x[ix.min()], x[ix.max()+1], z[iz.min()], z[iz.max()+1]
    require(pred.shape == (3, *obs.shape), "Unexpected field prediction dimensions")
    res = ((pred[:, :, mask, :] - obs[:, mask, :]) / sigma[:, mask, :]).reshape(3, -1)
    chi2 = np.sum(res**2, axis=1)
    count = res.shape[1]
    wrms = np.sqrt(chi2 / count)
    rule = json.loads((baseline / "umatilla_profile_summary.json").read_bytes())["decision_rule"]
    eps = rule["epsilon"]
    cap = ncx2.ppf(rule["reference_quantile"], count, eps**2)
    limit = math.sqrt(cap / count)
    saved = [float(row["wrms_" + key]) for key in ("free", "conn", "disconn")]
    require(int(row["n_data"]) == count == 600 and np.isfinite(wrms).all()
            and np.allclose(wrms, saved, rtol=0, atol=1e-9)
            and math.isclose(limit, float(row["wrms_limit"]), abs_tol=1e-9),
            "Wave 5 field scores do not match the selected model archive")

    ok = chi2 <= cap
    d = np.linalg.norm(res[2] - res[1])
    llr_min = max(0., d * (ndtri(1 - rule["alpha"]) + eps - d / 2))
    if not (ok[0] and (ok[1] or ok[2])):
        decision = ("fail", "not_reached", "abstain_absolute_misfit")
    elif ok[1] and ok[2]:
        decision = ("pass", "mixed", "abstain_both_paths_adequate")
    elif abs(chi2[2] - chi2[1]) / 2 <= llr_min:
        decision = ("pass", "insufficient_contrast", "abstain_weak_contrast")
    else:
        side = "connected_only" if ok[1] else "disconnected_only"
        decision = ("pass", side, "conditional_" + side)
    require(tuple(row[k] for k in ("gate1", "gate2", "verdict")) == decision,
            "Field gate replay disagrees with the selected fit table")
    setting = ("reported errors" if error == "reported"
               else f"floors {floors[0]:.2f} / {floors[1]:.2f}°")
    reg = "L2" if penalty == "L2" else "L1/IRLS"
    field = original.Field(x, z, sites, rho, wrms[1:], limit, count, f"{reg}, {setting}", box)
    return field, decision[2]


def read_fine(data, base):
    """Validate the complete H/zt = 1 join before selecting the four joint markers."""
    table = rows(data / "wave5_3d_fine_h1.csv")
    control = "central_M000_M013"
    expected = {(k, m) for k in original.SCENARIOS for m in ("TE", "TM", "Joint")}
    expected.add((control, "Joint"))
    require(len(table) == len(expected) and {(r["scenario"], r["mode"]) for r in table} == expected,
            "Expected 12 distinct S1–S4/mode pairs and one joint central control")
    fine = {}
    for r in table:
        key, mode = r["scenario"], r["mode"]
        opened, bridge, offset = (("M000", "M013", 0.) if key == control
                                  else original.SCENARIOS[key][1:])
        require(r["grid"] == "fine" and r["truth_source"] == "3D" and float(r["aspect"]) == 1
                and (r["open_id"], r["bridge_id"], float(r["y_over_H"])) == (opened, bridge, offset)
                and r["templates"] == "2D" and int(r["n"]) == (240 if mode == "Joint" else 120),
                f"Unexpected fine-grid design for {key}/{mode}")
        vals = np.array([float(r["fine_" + k]) for k in METRICS])
        require(np.array_equal(vals, [float(r[k]) for k in METRICS]),
                f"Fine-grid probabilities disagree with source metrics for {key}/{mode}")
        forced, withheld, wrong = vals
        miss, false, issued = (float(r["fine_" + k]) for k in ("miss", "false_bridge", "issued"))
        require(all(0 <= v <= 1 for v in (*vals, miss, false, issued))
                and abs(2 * forced - miss - false) < 1e-8
                and abs(issued + withheld - 1) < 2e-8 and wrong <= min(forced, issued) + 1e-9,
                f"Invalid fine-grid probabilities for {key}/{mode}")
        if key == control or mode != "Joint":
            continue
        old = np.array([float(r["base_" + k]) for k in METRICS])
        require(np.allclose(old, base[key][:, original.ASPECTS.index(1.)], atol=1e-10, rtol=0),
                f"Wrong base-grid comparison for {key}")
        fine[key] = vals
    return fine


def gap_auc(baseline):
    """The gap-locking AUC is a separate score, not a forced- or screened-risk bar."""
    scores = rows(baseline / "wave4_auc_unpaired.csv")
    result = {}
    for comparison in ("full", "cross_seed"):
        row = unique([r for r in scores if (r["score"], r["comparison"]) ==
                      ("delta_wrms", comparison)], f"forced-gap AUC: {comparison}")
        n = int(row["n_seeds"])
        pairs = n * n if comparison == "full" else n * (n - 1)
        auc = (int(row["wins"]) + .5 * int(row["ties"])) / pairs
        require(int(row["pairs"]) == pairs and math.isclose(auc, float(row["auc"])),
                f"Invalid forced-gap AUC: {comparison}")
        result[comparison] = auc
    return result


def draw(field, verdict, base, fine, risks):
    pdf, png = BytesIO(), BytesIO()
    with plt.rc_context(original.STYLE):
        fig = plt.figure(figsize=(7.18, 7.15))
        try:
            original.field_panels(fig, field)
            if verdict.startswith("conditional_"):
                fig.texts[0].set_text("Umatilla  ·  CONDITIONAL")
            start = len(fig.axes)
            original.blind_panels(fig, base)
            axes = fig.axes[start:]
            require(len(axes) == len(fine), "Unexpected number of blind-test panels")
            # Near 0 and 100% the two grids coincide. Use a short horizontal
            # leader from the exact coordinate, displacing only the glyph in points.
            fig.add_artist(Line2D([.586], [.550], marker="D", ms=4.4, color=original.INK,
                                  transform=fig.transFigure))
            fig.text(.602, .544, "Fine grid at H/zₜ = 1 (offset right)  ·  Lines: base grid",
                     size=7.7, color=original.INK)
            for ax, key in zip(axes, original.SCENARIOS):
                curves = tuple(ax.lines)
                require(len(curves) == len(METRICS), "Unexpected base probability series")
                shift = 8
                glyph = offset_copy(ax.transData, fig=fig, x=shift, units="points")
                for curve, value in zip(curves, fine[key]):
                    color = curve.get_color()
                    ax.annotate("", xy=(1., 100 * value), xytext=(shift, 0),
                                textcoords="offset points", zorder=3,
                                arrowprops=dict(arrowstyle="-", color=color, lw=.7,
                                                shrinkA=0, shrinkB=0))
                    ax.plot(1., 100 * value, marker="D", ms=4.8, mfc=color, mec="white",
                            mew=.55, ls="none", transform=glyph, zorder=4)
            original.risk_panels(fig, risks)
            for y in (.615, .253):
                fig.add_artist(Line2D([.02, .977], [y, y], color=original.PALE, lw=.8,
                                      transform=fig.transFigure))
            fig.savefig(pdf, format="pdf", facecolor="white",
                        metadata={"Title": "Umatilla fits and synthetic connectivity tests",
                                  "Creator": "Matplotlib", "CreationDate": None, "ModDate": None})
            fig.savefig(png, format="png", facecolor="white", dpi=200)
        finally:
            plt.close(fig)
    vector, preview = pdf.getvalue(), png.getvalue()
    require(vector.startswith(b"%PDF-") and vector.rstrip().endswith(b"%%EOF")
            and b"/Subtype /Image" not in vector and b"/Subtype /Type3" not in vector,
            "Expected a complete vector PDF with embedded TrueType text")
    require(preview.startswith(b"\x89PNG\r\n\x1a\n") and preview[-8:-4] == b"IEND",
            "Incomplete PNG preview")
    return vector, preview


def save(destination, payload, suffix):
    if hasattr(destination, "write"):
        require(destination.write(payload) == len(payload), f"Short {suffix} write")
    else:
        path = Path(destination)
        require(path.suffix.lower() == suffix, f"Expected {suffix} destination")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        require(path.read_bytes() == payload, f"Read-back failed: {path}")


def render(data_dir=DATA, baseline_dir=DATA, pdf=PDF, preview=PREVIEW, *,
           error="5pct", penalty="L2"):
    """Render to paths or binary streams; return numerical and hash diagnostics."""
    data = Path(data_dir) if isinstance(data_dir, str) else data_dir
    baseline = Path(baseline_dir) if isinstance(baseline_dir, str) else baseline_dir
    field, verdict = read_field(data, baseline, error, penalty)
    risks = original.read_risks(baseline)
    base = original.read_blind(baseline, risks)
    fine = read_fine(data, base)
    auc = gap_auc(baseline)
    vector, png = draw(field, verdict, base, fine, risks)
    save(pdf, vector, ".pdf")
    save(preview, png, ".png")
    return {"pdf_sha256": sha256(vector).hexdigest(), "preview_sha256": sha256(png).hexdigest(),
            "setting": field.setting, "wrms_conn": float(field.wrms[0]),
            "wrms_disconn": float(field.wrms[1]), "verdict": verdict,
            "fine_points": sum(len(v) for v in fine.values()), "forced_gap_auc": auc,
            "screened_counts": [risks.total, risks.issued, risks.wrong]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--baseline-dir", type=Path, default=DATA)
    parser.add_argument("--pdf", type=Path, default=PDF)
    parser.add_argument("--preview", type=Path, default=PREVIEW)
    parser.add_argument("--error", choices=("reported", "5pct", "10pct"), default="5pct")
    parser.add_argument("--penalty", choices=("L2", "L1_IRLS"), default="L2")
    parser.add_argument("--check", action="store_true", help="render both products in memory")
    args = parser.parse_args()
    pdf, png = (BytesIO(), BytesIO()) if args.check else (args.pdf, args.preview)
    try:
        print(json.dumps(render(args.data_dir, args.baseline_dir, pdf, png,
                                error=args.error, penalty=args.penalty), sort_keys=True))
    except (KeyError, OSError, ValueError) as exc:
        parser.error(f"Cannot build Figure 12: {exc}")


if __name__ == "__main__":
    main()
