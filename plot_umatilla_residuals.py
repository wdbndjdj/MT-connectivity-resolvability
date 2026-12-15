"""Plot station-by-period standardized residuals for the Umatilla field profile.

Reads only the archived Wave 5 Umatilla model/prediction array
(data/wave5_umatilla_profile_models.npz) and saves figures/fig_umatilla_residuals.pdf
plus a PNG preview for quick inspection.
"""
from pathlib import Path
import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["SOURCE_DATE_EPOCH"] = "0"

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT_PDF = ROOT / "figures" / "fig_umatilla_residuals.pdf"


def main():
    z = np.load(DATA / "wave5_umatilla_profile_models.npz", allow_pickle=False)
    obs = z["observation"]          # (2, 20, 8, 2): [mode, period, station, comp]
    sigma = z["sigma"]              # (3, 2, 20, 8, 2)
    mask = z["mask"]                # (20, 8), 150 True, 10 False
    pred = z["predicted"]           # (3, 2, 3, 2, 20, 8, 2)
    stations_km = z["stations_km"]  # (8,)
    station_ids = [str(s) for s in z["station_ids"]]
    periods_s = z["periods_s"]      # (20,)

    # Best-fitting selected model across all 18 fits: 10% floor (i=2), L1_IRLS (j=1), free (h=0)
    err_idx, reg_idx, hyp_idx = 2, 1, 0
    raw_res = (pred[err_idx, reg_idx, hyp_idx] - obs) / sigma[err_idx]  # (2, 20, 8, 2)

    # Verify exact WRMS against Table 4 (3.3378)
    valid_vals = raw_res[:, mask, :]
    wrms_total = float(np.sqrt(np.mean(valid_vals ** 2)))
    assert abs(wrms_total - 3.33781) < 1e-4, f"Unexpected WRMS: {wrms_total}"
    assert int(mask.sum()) == 150 and valid_vals.size == 600

    # Also verify 5% floor L2 free for subtitle context
    res_5pct = (pred[1, 0, 0] - obs) / sigma[1]
    wrms_5pct = float(np.sqrt(np.mean(res_5pct[:, mask, :] ** 2)))
    assert abs(wrms_5pct - 6.2548) < 1e-3

    # Build 2x2 grid of standardized residuals (period x station)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.labelsize": 8.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(2, 2, figsize=(7.9, 6.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.10, right=0.87, top=0.82, bottom=0.14, wspace=0.08, hspace=0.28)

    panels = [
        (0, 0, "(a) TE apparent resistivity  ln($\\rho_a$ [Ω·m])"),
        (0, 1, "(b) TE impedance phase  (deg)"),
        (1, 0, "(c) TM apparent resistivity  ln($\\rho_a$ [Ω·m])"),
        (1, 1, "(d) TM impedance phase  (deg)"),
    ]
    vmax = 8.0
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(color="#E2E8F0")

    n_per, n_sta = mask.shape
    x_edges = np.arange(n_sta + 1) - 0.5
    y_edges = np.arange(n_per + 1) - 0.5

    im = None
    for ax, (m_idx, c_idx, title) in zip(axes.ravel(), panels):
        grid = raw_res[m_idx, :, :, c_idx].copy()
        ch_wrms = float(np.sqrt(np.mean(grid[mask] ** 2)))
        ch_med = float(np.median(grid[mask]))
        ch_max = float(np.max(np.abs(grid[mask])))
        masked = np.ma.array(grid, mask=~mask)
        im = ax.pcolormesh(x_edges, y_edges, masked, cmap=cmap, vmin=-vmax, vmax=vmax,
                           edgecolors="white", linewidth=0.35, shading="flat")

        # Mark missing / masked station-period entries explicitly
        for pi in range(n_per):
            for si in range(n_sta):
                if not mask[pi, si]:
                    ax.plot([si - 0.42, si + 0.42], [pi - 0.42, pi + 0.42], color="#64748B", lw=0.7)
                    ax.plot([si - 0.42, si + 0.42], [pi + 0.42, pi - 0.42], color="#64748B", lw=0.7)

        ax.set_title(f"{title}\nWRMS = {ch_wrms:.2f}, median = {ch_med:+.2f}, max |r| = {ch_max:.1f}",
                     fontsize=7.9, fontweight="bold", pad=5, color="#1A202C")
        ax.set_xticks(np.arange(n_sta))
        ax.set_xticklabels([f"{sid}\n({xk:.2f})" for sid, xk in zip(station_ids, stations_km)],
                           fontsize=6.7, rotation=0)
        ytick_idx = [0, 3, 6, 9, 12, 15, 17, 19]
        ax.set_yticks(ytick_idx)
        ax.set_yticklabels([f"{periods_s[i]:.3g}" for i in ytick_idx], fontsize=7.2)

    # Invert shared y-axis ONCE so short periods (shallow) are at top and long periods (deep) at bottom
    axes[0, 0].invert_yaxis()

    axes[0, 0].set_ylabel("Period (s)", fontweight="bold")
    axes[1, 0].set_ylabel("Period (s)", fontweight="bold")
    axes[1, 0].set_xlabel("Station ID (profile distance, km)", fontweight="bold", labelpad=5)
    axes[1, 1].set_xlabel("Station ID (profile distance, km)", fontweight="bold", labelpad=5)

    cbar_ax = fig.add_axes([0.895, 0.16, 0.022, 0.65])
    cbar = fig.colorbar(im, cax=cbar_ax, extend="both")
    cbar.set_label("Standardized residual  (pred − obs) / $\\sigma$", fontsize=8.0, fontweight="bold")
    cbar.set_ticks([-8, -6, -4, -2, 0, 2, 4, 6, 8])

    fig.suptitle(
        f"Umatilla standardized residuals: lowest-misfit selected model (10% floor, $L_1$/IRLS free, WRMS = {wrms_total:.4f})",
        fontsize=8.6, fontweight="bold", y=0.962, color="#1B2A4A"
    )
    fig.text(
        0.49, 0.916,
        "Error floors: 0.10 on ln($\\rho_a$), 2.86° on phase  •  150 retained station–period pairs (600 scalars; 10 pairs masked, $e_Z > 0.20$)  •  Gate 1 limit = 1.09",
        ha="center", va="center", fontsize=7.0, color="#334155"
    )
    legend_handle = Patch(facecolor="#E2E8F0", edgecolor="#64748B", hatch="xx",
                          label="Masked / missing entry (10/160 pairs at 4.22–8.40 s, $e_Z > 0.20$)")
    fig.legend(handles=[legend_handle], loc="lower center", bbox_to_anchor=(0.49, 0.012),
               frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.2)

    fig.savefig(OUT_PDF, format="pdf", metadata={"CreationDate": None})
    fig.savefig(ROOT / "wave5" / "umatilla_residuals_preview.png", dpi=180, facecolor="white")
    plt.close(fig)
    print(f"OK: Saved {OUT_PDF} (WRMS={wrms_total:.4f}, 5pct_L2_free={wrms_5pct:.4f})")


if __name__ == "__main__":
    main()
