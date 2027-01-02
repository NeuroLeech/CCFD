"""Figures of the individual-geometry strand, from the committed tables and logs alone.

  python viz/plot_geometry.py     # -> docs/figures/sessions/3/*.png
"""
import csv, glob, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L, FIG = (os.path.join(ROOT, d) for d in ("docs/framing/sessions/logs/3", "docs/figures/sessions/3"))
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SMALL, LARGE, SEED = "fsaverage5x1.0682", "fsaverage5x1.2341", "fsaverage5_seed1"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "text.color": INK})


def table(name):
    with open(os.path.join(L, name)) as f:
        return list(csv.DictReader(f))


def results():
    """-> {('solve'|'play', input, mesh): (mean, sd)} from the RESULT lines."""
    out = {}
    for p in glob.glob(os.path.join(L, "*.txt")):
        for ln in open(p):
            m = re.search(r"RESULT solve (\S+):.*realised FC ([+-][\d.]+) \+- ([\d.]+)", ln)
            if m:
                mesh = m[1].removesuffix("_seed1")
                out["solve", m[1], mesh] = float(m[2]), float(m[3])
            m = re.search(r"RESULT play input (\S+) on (\S+): realised FC ([+-][\d.]+) \+- ([\d.]+)", ln)
            if m:
                out["play", m[1], m[2]] = float(m[3]), float(m[4])
    return out


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main_figure(P):
    ref = {r["b"]: r for r in P if r["a"] == "fsaverage5"}
    who = sorted(t for t in ref if t[0] == "s")
    ks = [("S", "whole cross-spectrum (S)"), ("power", "input power"),
          ("coherence", "coherence magnitude"), ("phase", "phase agreement")]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for i, (k, _) in enumerate(ks):
        v = np.array([float(ref[t][k]) for t in who])
        ax.scatter(i + np.linspace(-0.22, 0.22, len(v)), v, s=38, color=BLUE, ec="white",
                   lw=0.8, zorder=3, label="ten people, one dot each (s01 to s10)" if i == 0 else None)
        ax.plot([i - 0.36, i + 0.36], [float(ref[SEED][k])] * 2, color=INK, lw=2, zorder=2,
                label="fsaverage again, another random start" if i == 0 else None)
        for t, mk, lb in ((SMALL, "^", "smallest"), (LARGE, "s", "largest")):
            ax.scatter([i + 0.32], [float(ref[t][k])], marker=mk, s=44, color=ORANGE, ec="white",
                       lw=0.8, zorder=4,
                       label=f"fsaverage scaled to the {lb} person's area" if i == 0 else None)
    ax.set_xticks(range(len(ks)), [n for _, n in ks])
    ax.set_ylim(min(0, ax.get_ylim()[0]), 1.02)
    ax.set_ylabel("similarity to the input fitted on fsaverage\n(1 = the same)")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8.5)
    save(fig, "inputs_vs_fsaverage.png")


def matrix(P):
    order = ["fsaverage5", SEED, SMALL, LARGE] + [f"s{i:02d}" for i in range(1, 11)]
    names = ["fsaverage", "fsaverage, start 2", "scaled, small", "scaled, large"] + order[4:]
    M = np.eye(len(order))
    for r in P:
        i, j = order.index(r["a"]), order.index(r["b"])
        M[i, j] = M[j, i] = float(r["S"])
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("b", ["#ffffff", "#9cc3f0", BLUE, "#0c3566"])
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(M, cmap=cm, vmin=0, vmax=1)
    for i in range(len(order)):
        for j in range(len(order)):
            if i != j:
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if M[i, j] > 0.6 else INK)
    ax.set_xticks(range(len(order)), names, rotation=60, ha="right")
    ax.set_yticks(range(len(order)), names)
    ax.spines[:].set_visible(False); ax.tick_params(length=0)
    fig.colorbar(im, ax=ax, shrink=0.7, label="S correlation between the two inputs")
    save(fig, "pairwise.png")


def swap(R):
    who = [f"s{i:02d}" for i in range(1, 11)]
    own = R["solve", "fsaverage5", "fsaverage5"][0]
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    ax.axhline(own, color=INK, lw=1.2, zorder=1)
    ax.annotate(f"fsaverage input on fsaverage, {own:.3f}", (9.45, own), xytext=(0, 5),
                textcoords="offset points", ha="right", fontsize=8.5)
    for key, lb, col, mk, dx in (
            (lambda s: ("solve", s, s), "own input on own sheet", BLUE, "o", -0.18),
            (lambda s: ("play", "fsaverage5", s), "fsaverage input on this person's sheet", ORANGE, "s", 0),
            (lambda s: ("play", s, "fsaverage5"), "this person's input on fsaverage", AQUA, "^", 0.18)):
        v = np.array([R[key(s)] for s in who])
        ax.errorbar(np.arange(10) + dx, v[:, 0], v[:, 1], fmt=mk, color=col, ms=6.5, mec="white",
                    mew=0.7, lw=1.2, label=lb, zorder=3)
    ax.set_xticks(range(10), who); ax.set_ylim(0, 0.85)
    ax.set_ylabel("realised FC against the target\n(Spearman; 4 draws, bar = 1 s.d.)")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8.5)
    save(fig, "swap.png")


def regions(T):
    ppl = [f"s{i:02d}" for i in range(1, 11)]
    T = sorted(T, key=lambda r: np.median([float(r["row_" + p]) for p in ppl]), reverse=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 6.4), sharey=True, gridspec_kw={"wspace": 0.06})
    for i, r in enumerate(T):
        lb = i == 0
        v = [float(r["row_" + p]) for p in ppl]
        a.scatter(v, [i] * 10, s=20, color=BLUE, alpha=0.45, lw=0, label="ten people" if lb else None)
        a.scatter(np.median(v), i, s=42, color=BLUE, ec="white", zorder=3, label="their median" if lb else None)
        a.plot([float(r["row_" + SEED])] * 2, [i - 0.35, i + 0.35], color=INK, lw=2,
               label="fsaverage, another start" if lb else None)
        s = [100 * float(r["share_" + p]) for p in ppl]
        b.scatter(s, [i] * 10, s=20, color=BLUE, alpha=0.45, lw=0)
        b.scatter(np.median(s), i, s=42, color=BLUE, ec="white", zorder=3)
        b.scatter(100 * float(r["share_fsaverage5"]), i, marker="D", s=30, color=ORANGE, ec="white",
                  zorder=4, label="fsaverage" if lb else None)
    a.set_yticks(range(len(T)), [f"{r['region']} ({r['pieces']})" for r in T])
    a.set_xlabel("similarity of the region's part of S\nto the fsaverage input's")
    b.set_xlabel("share of total input power (%)")
    for q in (a, b):
        q.grid(axis="x", color=GRID, lw=0.6); q.set_axisbelow(True)
        q.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8.5, ncol=3,
                 handletextpad=0.2, columnspacing=1)
    save(fig, "regions.png")


def size_shape(P, Q, R):
    """Own size, rescaled to fsaverage's area, and fsaverage enlarged, side by side."""
    who = [f"s{i:02d}" for i in range(1, 11)]
    sim = {r["b"]: float(r["S"]) for r in P + Q if r["a"] == "fsaverage5"}
    again = [float(r["S"]) for r in Q if r["kind"] == "person, second start"]
    sw = lambda m: R["play", "fsaverage5", m][0]
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 4.3), gridspec_kw={"wspace": 0.3})
    dx = np.linspace(-0.16, 0.16, 10)
    for k, (ax, f, top, lb) in enumerate((
            (axs[0], sim.get, sim[SEED], "fsaverage, another random start"),
            (axs[1], sw, R["solve", "fsaverage5", "fsaverage5"][0], "fsaverage input on fsaverage"))):
        own, res = (np.array([f(w + s) for w in who]) for s in ("", "r"))
        for i in range(10):
            ax.plot([dx[i], 1 + dx[i]], [own[i], res[i]], color="#c9d8ea", lw=1, zorder=1)
        ax.scatter(dx, own, s=38, color=BLUE, ec="white", lw=0.8, zorder=3,
                   label="ten people, lines join the same person")
        ax.scatter(1 + dx, res, s=38, color=BLUE, ec="white", lw=0.8, zorder=3)
        for t, mk, n in ((SMALL, "^", "smallest"), (LARGE, "s", "largest")):
            ax.scatter([2], [f(t)], marker=mk, s=50, color=ORANGE, ec="white", lw=0.8, zorder=4,
                       label=f"fsaverage enlarged to the {n} person's area")
        ax.axhline(top, color=INK, lw=1.6, zorder=2)
        ax.text(2.42, top + 0.012, f"{lb}, {top:.2f}", ha="right", va="bottom", fontsize=8.5)
        if k == 0:
            ax.scatter([1] * len(again), again, marker="_", s=420, color=AQUA, lw=2.2, zorder=5,
                       label="two rescaled sheets, each refitted from another start")
        ax.set_xticks(range(3), ["people,\nown size", "people, rescaled to\nfsaverage's area",
                                 "fsaverage,\nenlarged"])
        ax.set_xlim(-0.42, 2.45); ax.set_ylim(0, 1.05 if k == 0 else 0.85)
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    axs[0].set_ylabel("S correlation with the fsaverage input")
    axs[1].set_ylabel("realised FC of the fsaverage input\nplayed on this sheet")
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8.5)
    save(fig, "size_and_shape.png")


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    P = table("compare_pairs.csv")
    main_figure(P); matrix(P); regions(table("compare_regions.csv"))
    swap(results())
    size_shape(P, table("compare_rescaled_pairs.csv"), results())
