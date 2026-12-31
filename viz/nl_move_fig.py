"""Figures for analysis/nl_move.py: how far the input moves over the fit, and where on the cortex.

  python viz/nl_move_fig.py --name 15x --ref grclip100_nolag --band "0.01-0.08 Hz" --band-label "..."
"""
import _path  # noqa: F401  - puts the sibling code folders on sys.path
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.tri import Triangulation

from mesh_cache import load_cortex
from paths import RESULTS, ROOT
from render_regimes import _proj

INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
NL, LIN, BTW = "#f47230", "#257de0", "#00b894"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--band", default="0.01-0.08 Hz")
    ap.add_argument("--band-label", default="0.01-0.08 Hz, the scored band", dest="band_label")
    a = ap.parse_args()
    figs = os.path.join(ROOT, "docs/figures/sessions/2")
    z = np.load(os.path.join(ROOT, f"docs/framing/sessions/logs/2/move_{a.name}.npz"))
    bands = [str(b) for b in z["bands"]]
    st = np.r_[0, z["steps"]]
    fig, ax = plt.subplots(1, 3, figsize=(12, 4), gridspec_kw=dict(width_ratios=[1, 1, 0.95]))
    lo = 1
    for p, b, ttl in ((ax[0], "all", "all frequencies"), (ax[1], a.band, a.band_label)):
        q = z["curves"][bands.index(b)][:, :, 0]                    # step, pair, S correlation
        for k, col, ls, lab, w in ((0, NL, "-", "nonlinear fit against the start", 4),
                                   (1, LIN, (0, (4, 2)), "linear fit against the start", 2),
                                   (2, BTW, "-", "the two fits against each other", 2)):
            p.plot(st, np.r_[1, q[:, k]], color=col, ls=ls, lw=w, label=lab, solid_capstyle="round")
            lo = min(lo, q[:, k].min())
        p.set_title(ttl, loc="left", color=INK, fontsize=10)
        p.set_xlabel("descent step"); p.grid(axis="y", color=GRID, lw=0.6)
    for p in ax[:2]:
        p.set_ylim(min(0.9, lo - 0.02), 1.003); p.set_xlim(0, st[-1])
    ax[0].set_ylabel("correlation of the inputs' cross-spectra S")
    ax[0].legend(frameon=False, loc="lower left", labelcolor=INK)
    m = 1.05 * max(z["row_nl"].max(), z["row_lin"].max())
    ax[2].plot([0, m], [0, m], color=INK2, lw=0.8)
    ax[2].scatter(z["row_lin"], z["row_nl"], s=34, color=LIN, edgecolor="white", linewidth=0.8, zorder=3)
    ax[2].set_xlim(0, m); ax[2].set_ylim(0, m); ax[2].set_aspect("equal")
    ax[2].set_title("each of the 100 inputs", loc="left", color=INK, fontsize=10)
    ax[2].set_xlabel("change over the linear fit"); ax[2].set_ylabel("change over the nonlinear fit")
    ax[2].text(0.97, 0.05, "change of the input's row of S,\nas a fraction of that row at the start",
               transform=ax[2].transAxes, ha="right", color=INK2, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(figs, f"input_move_{a.name}.png"), dpi=200, facecolor="white"); plt.close(fig)

    c = load_cortex("fsaverage5", verbose=False)
    P = np.load(os.path.join(RESULTS, f"xspec_{a.ref}.npz"), allow_pickle=True)["profiles"]
    own, driven = P.argmax(0), P.max(0) > 0
    cmap = LinearSegmentedColormap.from_list("b", ["#cce3fd", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"])
    cmap.set_bad("#efefef")
    proj = _proj(c.V, c.F)
    rows = (("row_nl", "nonlinear fit,\nagainst the start"), ("row_lin", "linear fit,\nagainst the start"),
            ("row_between", "nonlinear against\nlinear fit"))
    vmax = float(np.percentile(np.r_[z["row_nl"], z["row_lin"]], 97))
    fig, ax = plt.subplots(3, len(proj), figsize=(3.1 * len(proj), 6.6))
    for r, (k, lab) in enumerate(rows):
        for j, (xy, vis, nm) in enumerate(proj):
            F = c.F[vis[c.F].all(1)]
            on = driven[F].sum(1) >= 2
            pick = np.where(driven[F], own[F], -1).max(1)
            v = np.ma.array(z[k][np.maximum(pick, 0)], mask=~on)
            h = ax[r, j].tripcolor(Triangulation(xy[:, 0], xy[:, 1], F), facecolors=v, cmap=cmap, vmin=0,
                                   vmax=vmax, edgecolors="none", rasterized=True)
            ax[r, j].set_aspect("equal"); ax[r, j].axis("off")
            if r == 0:
                ax[r, j].set_title(nm, color=INK2, fontsize=9)
        ax[r, 0].text(-0.06, 0.5, lab, transform=ax[r, 0].transAxes, rotation=90, ha="center", va="center", color=INK)
    cb = fig.colorbar(h, ax=ax, shrink=0.5, pad=0.02, extend="max")
    cb.set_label("change of the input's row of S / that row at the start", color=INK2); cb.outline.set_visible(False)
    fig.savefig(os.path.join(figs, f"input_move_map_{a.name}.png"), dpi=170, facecolor="white", bbox_inches="tight")


if __name__ == "__main__":
    main()
