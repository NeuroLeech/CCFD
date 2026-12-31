"""Figures for analysis/input_zones.py, and its check across solutions. Run through it."""
import _path  # noqa: F401
import os, sys
import numpy as np
from input_zones import (Zones, DRIVES, CTL, NICE, NEAR, FAR, ROOT, bands, ctl_range,
                         distance_numbers, zone_numbers)

INK, INK2, GRID, BAND = "#191919", "#666666", "#e5e5e5", "#d9d9d9"
FIT, C2, C3 = "#257de0", "#f47230", "#00b894"
DB = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 120), (120, 400)]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlesize": 9.5,
                         "axes.titlecolor": INK, "figure.facecolor": "white"})
    return plt


def _save(fig, a, stem, tag):
    os.makedirs(a.figs, exist_ok=True)
    p = os.path.join(a.figs, f"{stem}_{tag}.png")
    fig.savefig(p, dpi=170, facecolor="white", bbox_inches="tight")
    print(f"  wrote {os.path.relpath(p, ROOT)}")


def _line(ax, x, v, label=True):
    """v (drive, x): the fitted line over the range of the six controls"""
    lo, hi = ctl_range(v)
    ax.fill_between(x, lo, hi, color=BAND, lw=0, label="six controls (range)" if label else None)
    ax.plot(x, v[0], color=FIT, lw=2, marker="o", ms=5, mec="white", mew=0.8,
            label="fitted input" if label else None)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)


def fig_distance(a, z):
    plt = _plt()
    d = distance_numbers(z)
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
    _line(ax[0], z.hz, d["mean"])
    ax[0].plot(z.hz, d["mean"][1], color=INK2, lw=1, ls=":", label="independent inputs")
    ax[0].set_title("Mean distance of contributing pieces", loc="left"); ax[0].set_ylabel("mm (median patch)")
    ax[0].axhline(np.median(z.D.mean(0)), color=INK2, lw=0.8, ls="--")
    ax[0].text(z.hz[-1], np.median(z.D.mean(0)) + 1, "all pieces, equal weight", ha="right", fontsize=7.5, color=INK2)
    ax[0].legend(frameon=False, fontsize=7.5)
    for k, t, x in ((1, f"Share from pieces within {NEAR:.0f} mm", "near"), (2, f"Share from pieces beyond {FAR:.0f} mm", "far")):
        _line(ax[k], z.hz, 100 * d[x]); ax[k].set_title(t, loc="left"); ax[k].set_ylabel("% of contributions"); ax[k].set_ylim(0, 100)
    _line(ax[3], z.hz, 100 * d["opposing"]); ax[3].set_ylim(0, 50)
    ax[3].set_title("Share pushing against the net flow", loc="left"); ax[3].set_ylabel("% of contributions (median patch)")
    for x in ax:
        x.set_xscale("log"); x.set_xlabel("frequency (Hz)")
        x.axvline(0.53 / float(z.tau), color=INK2, lw=0.8, ls="--")
    ax[3].text(0.53 / float(z.tau) * 1.05, 2, "switch\n(0.063 Hz)", fontsize=7.5, color=INK2)
    fig.tight_layout(); _save(fig, a, "distance", z.tag); plt.close(fig)


def fig_maps(a, z):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.tri import Triangulation
    from mesh_cache import load_cortex
    from render_regimes import _proj
    plt = _plt()
    c = load_cortex("fsaverage5", verbose=False)
    lab = np.asarray(np.load(os.path.join(ROOT, "results", f"xspec_{z.tag}.npz"), allow_pickle=True)["labels"])
    nm, G, _ = z.groups("path")
    _, signed = z.share("path")
    cm = LinearSegmentedColormap.from_list("d", ("#c2362f", "#f0a59c", "#ececea", "#93bdf0", "#1b62b5"))
    views = _proj(c.V, c.F, views=((8, 180, "lateral"), (8, 0, "medial")))
    vmax = 0.4
    fig, axs = plt.subplots(len(nm), 4, figsize=(13, 2.35 * len(nm)), gridspec_kw=dict(hspace=0.02, wspace=0.02))
    for g, n in enumerate(nm):
        here = np.isin(lab, np.flatnonzero(G[g])).astype(float)
        for bi, (b, fm) in enumerate(bands(z)):
            v = signed[0, fm].mean(0)[:, g]
            for vi, (xy, vis, vn) in enumerate(views):
                ax = axs[g, 2 * bi + vi]
                tri = Triangulation(xy[:, 0], xy[:, 1], c.F[vis[c.F].all(1)])
                ax.tripcolor(tri, np.zeros(len(xy)), cmap=LinearSegmentedColormap.from_list("w", ("#f7f7f5",) * 2), shading="gouraud", rasterized=True)
                ax.tricontour(tri, (lab >= 0).astype(float), levels=[0.5], colors="#bdbdb8", linewidths=0.5)
                if here[vis].any():
                    ax.tricontourf(tri, here, levels=[0.5, 1.5], colors=["#cfcfca"])
                    ax.tricontour(tri, here, levels=[0.5], colors=INK, linewidths=1.0)
                m = vis[z.vertex]
                s = ax.scatter(xy[z.vertex[m], 0], xy[z.vertex[m], 1], c=v[m], cmap=cm, vmin=-vmax, vmax=vmax,
                               s=62, edgecolors="#8a8a86", linewidths=0.4)
                ax.set_aspect("equal"); ax.axis("off")
                if g == 0:
                    ax.set_title(f"{b}, {vn}", fontsize=10)
        axs[g, 0].text(-0.02, 0.5, NICE[n].replace(" (", "\n("), transform=axs[g, 0].transAxes, ha="right", va="center", fontsize=10, color=INK)
    cb = fig.colorbar(s, ax=axs, orientation="horizontal", fraction=0.012, pad=0.015, extend="both", aspect=45)
    cb.set_label("group's signed share of the flow through the patch: + pushes with the patch's net flow, - against it", color=INK)
    _save(fig, a, "zones_maps", z.tag); plt.close(fig)


def _profile(z, v, dist, fm):
    """v (drive, freq, patch, group) -> (drive, group, distance bin) mean; nan where < 3 patches"""
    out = np.full((v.shape[0], v.shape[3], len(DB)), np.nan)
    m = v[:, fm].mean(1)
    for g in range(v.shape[3]):
        for i, (lo, hi) in enumerate(DB):
            k = (dist[g] >= lo) & (dist[g] < hi)
            if k.sum() >= 3:
                out[:, g, i] = m[:, k, g].mean(1)
    return out


def fig_profiles(a, z):
    plt = _plt()
    nm, _, dist = z.groups("path")
    size, signed = z.share("path"); ov = z.overlap("path")
    x = np.arange(len(DB)); lab = [f"{lo}-{hi}" if hi < 400 else f"{lo}+" for lo, hi in DB]
    for stem, v, yl, ylim, sc in (
            ("reach", size, "share of contributions, %", (0, 80), 100),
            ("push", signed, "signed share, %\n(+ with the net flow)", (-20, 60), 100),
            ("overlap", ov, "wave overlap with the\nother groups (-1 to +1)", (-1, 1), 1)):
        fig, ax = plt.subplots(2, len(nm), figsize=(17, 5), sharex=True, sharey=True)
        for bi, (b, fm) in enumerate(bands(z)):
            p = _profile(z, v, dist, fm) * sc
            for g, n in enumerate(nm):
                _line(ax[bi, g], x, p[:, g], label=(g == 0 and bi == 0))
                ax[bi, g].axhline(0, color=INK2, lw=0.8)
                if bi == 0: ax[bi, g].set_title(NICE[n], loc="left")
                else:
                    ax[bi, g].set_xticks(x); ax[bi, g].set_xticklabels(lab, rotation=60, fontsize=7.5)
            ax[bi, 0].set_ylabel(f"{b}\n{yl}")
        ax[0, 0].set_ylim(*ylim); ax[0, 0].legend(frameon=False, fontsize=7.5)
        fig.supxlabel("distance from the group's nearest piece to the patch, mm", fontsize=9, color=INK)
        fig.tight_layout(); _save(fig, a, stem, z.tag); plt.close(fig)


def fig_gradient(a, z):
    plt = _plt()
    nm = [str(n) for n in z.paths]; y = np.arange(len(nm))[::-1]
    U = z.upflow("path"); tot = U.sum(-1)
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), gridspec_kw=dict(width_ratios=(1.25, 1, 1)))
    _line(ax[0], z.hz, tot)
    ax[0].plot(z.hz, tot[1], color=INK2, lw=1, ls=":", label="independent inputs")
    ax[0].axhline(0, color=INK2, lw=0.8); ax[0].set_xscale("log"); ax[0].legend(frameon=False, fontsize=7.5)
    ax[0].set_xlabel("frequency (Hz)"); ax[0].set_title("All inputs: net flow along the gradient", loc="left")
    ax[0].set_ylabel("flow up the gradient / size of the flow")
    for bi, (b, fm) in enumerate(bands(z)):
        v = U[:, fm].mean(1); lo, hi = ctl_range(v); x = ax[1 + bi]
        x.hlines(y, lo, hi, color=BAND, lw=9); x.plot(v[0], y, "o", color=FIT, ms=8, mec="white")
        x.plot(v[1], y, "|", color=INK2, ms=10, mew=1.5)
        x.axvline(0, color=INK2, lw=0.8); x.set_yticks(y); x.set_yticklabels([NICE[n] for n in nm] if bi == 0 else [])
        x.set_title(f"Each group's part, {b}", loc="left"); x.set_xlabel("down  <-   flow along the gradient   ->  up")
        x.grid(axis="x", color=GRID, lw=0.6); x.set_axisbelow(True)
    r = max(abs(np.r_[ax[1].get_xlim(), ax[2].get_xlim()])); [x.set_xlim(-r, r) for x in ax[1:]]
    ax[2].text(0.98, 0.02, "dot: fitted   bar: six controls\ntick: independent", transform=ax[2].transAxes, ha="right", fontsize=7.5, color=INK2)
    fig.tight_layout(); _save(fig, a, "gradient", z.tag); plt.close(fig)
    # by position
    V = np.stack([z.upflow("path", z.fifth == q) for q in range(5)], -1)      # d, f, g, fifth
    V = np.concatenate([V, V.sum(2, keepdims=True)], 2)
    fig, ax = plt.subplots(2, 9, figsize=(18, 4.8), sharex=True, sharey=True)
    for bi, (b, fm) in enumerate(bands(z)):
        for g in range(9):
            _line(ax[bi, g], np.arange(5), V[:, fm].mean(1)[:, g], label=(g == 0 and bi == 0))
            ax[bi, g].axhline(0, color=INK2, lw=0.8)
            if bi == 0: ax[bi, g].set_title(NICE[nm[g]] if g < 8 else "all groups together", loc="left")
            ax[bi, g].set_xticks(range(5)); ax[bi, g].set_xticklabels(["sensory", "", "", "", "trans-\nmodal"], fontsize=7.5)
        ax[bi, 0].set_ylabel(f"{b}\nflow up the gradient /\nsize of the flow")
    ax[0, 0].legend(frameon=False, fontsize=7.5)
    fig.supxlabel("position of the patch on the principal gradient (fifths)", fontsize=9, color=INK)
    fig.tight_layout(); _save(fig, a, "gradient_position", z.tag); plt.close(fig)


def cmd_figs(a):
    z = Zones(a.tag)
    fig_distance(a, z); fig_maps(a, z); fig_profiles(a, z); fig_gradient(a, z)


def cmd_compare(a):
    raise SystemExit("compare: not written yet")
