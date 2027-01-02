"""One figure: how alike the inputs fitted in three media are, and how each plays in the others.
Reads the tables of fit/graded_inputs.py alone. Styled after the geometry strand's swap figure.

  python viz/plot_graded_inputs.py     # -> docs/figures/sessions/1/inputs_similarity_and_swap.png
"""
import csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L = os.path.join(ROOT, "docs/framing/sessions/logs/1")
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SECOND_START = dict(S=.953, power=.974, coherence=.795, phase=.982)      # logs/a5/a5_compare.txt
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "text.color": INK})
table = lambda n: list(csv.DictReader(open(os.path.join(L, n))))
PAIRS = [("uniform", "gm_c1", "uniform and gm_c1", BLUE, "o"), ("uniform", "gm_c2", "uniform and gm_c2", ORANGE, "s"),
         ("gm_c1", "gm_c2", "gm_c1 and gm_c2", AQUA, "^")]
fig = plt.figure(figsize=(9.6, 9.4))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.62, wspace=0.26)


def finish(a, title, ncol, y=-0.17):
    a.set_title(title, loc="left", fontsize=10)
    a.grid(axis="y", color=GRID, lw=0.6); a.set_axisbelow(True)
    a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, fontsize=8.5,
             handletextpad=0.4, columnspacing=1.2)


a = fig.add_subplot(gs[0, 0])
T = {(r["a"], r["b"]): r for r in table("inputs_pairs.csv") if r["band_hz"] == "all"}
ks = ["S", "power", "coherence", "phase"]
for i, k in enumerate(ks):
    a.plot([i - .32, i + .32], [SECOND_START[k]] * 2, color=INK, lw=2, label="uniform again, another start" if i == 0 else None)
    for j, (p, q, lb, col, mk) in enumerate(PAIRS):
        a.scatter(i + .18 * (j - 1), float(T[p, q][k]), s=46, color=col, marker=mk, ec="white", lw=.8, zorder=3,
                  label=lb if i == 0 else None)
a.set_xticks(range(4), ["whole cross-\nspectrum (S)", "input\npower", "coherence\nmagnitude", "phase\nagreement"])
a.set_ylim(0, 1.03); a.set_ylabel("similarity of two inputs (1 = the same)")
finish(a, "Similarity of the fitted inputs", 2, -0.2)

a = fig.add_subplot(gs[0, 1])
S = {(r["input"], r["medium"]): (float(r["mean"]), float(r["sd"])) for r in table("inputs_swap.csv")}
own = S["uniform", "uniform"][0]
a.axhline(own, color=INK, lw=1.2, zorder=1)
a.annotate(f"uniform input in the uniform medium, {own:.3f}", (2.45, own), xytext=(0, 9), textcoords="offset points",
           ha="right", fontsize=8.5)
media = ["uniform", "gm_c1", "gm_c2"]
for j, (t, col, mk) in enumerate(zip(media, (BLUE, ORANGE, AQUA), "os^")):
    v = np.array([S[t, m] for m in media])
    a.errorbar(np.arange(3) + .2 * (j - 1), v[:, 0], v[:, 1], fmt=mk, color=col, ms=7, mec="white", mew=.7, lw=1.2,
               label=f"input fitted in {t}", zorder=3)
a.set_xticks(range(3), [f"{m}\nmedium" for m in media]); a.set_xlim(-.5, 2.5); a.set_ylim(0, .85)
a.set_ylabel("realised FC against the target\n(Spearman; 16 draws, bar = 1 s.d.)")
finish(a, "Each input played in each medium", 2, -0.2)

a = fig.add_subplot(gs[1, :])
R = table("inputs_parcels.csv")
x, pos, prev, spans = 0, [], None, []
for r in R:
    if prev is not None and r["group"] != prev:
        x += .9
    if r["group"] != prev:
        spans.append([r["group"], x, x])
    spans[-1][2] = x; pos.append(x); prev = r["group"]; x += 1
for p, q, lb, col, mk in PAIRS[:2]:
    a.scatter(pos, [float(r[f"S_{p}_{q}"]) for r in R], s=40, color=col, marker=mk, ec="white", lw=.8, zorder=3, label=lb)
    G = {g["group"]: float(g[f"S_{p}_{q}"]) for g in table("inputs_groups.csv")}
    for i, (g, lo, hi) in enumerate(spans):
        a.plot([lo - .4, hi + .4], [G[g]] * 2, color=col, lw=1.6, alpha=.55, zorder=2,
               label=("lines: the group as a whole" if p == "uniform" and q == "gm_c1" and i == 0 else None))
NICE = {"V1 (visual)": "V1", "A1 (auditory)": "A1", "S1 (touch)": "S1", "S2, insula": "S2, insula"}
for i, (g, lo, hi) in enumerate(spans):
    a.text((lo + hi) / 2, 1.02 + (.06 if lo == hi and i % 2 else 0), NICE.get(g, g), ha="center", fontsize=8.5, color=INK2)
a.set_xticks(pos, [f"{r['parcel']} ({r['pieces']})" for r in R], rotation=60, ha="right", rotation_mode="anchor")
a.set_ylim(0, 1.0); a.set_xlim(-.8, max(pos) + .8)
a.set_ylabel("similarity of the region's part of S\nto the uniform medium's input")
finish(a, "Similarity by input region (input pieces in brackets)", 3, -0.27)
a.title.set_position((0, 1)); a.set_title(a.get_title(loc="left"), loc="left", fontsize=10, pad=30)
fig.savefig(os.path.join(ROOT, "docs/figures/sessions/1/inputs_similarity_and_swap.png"), dpi=200, facecolor="white",
            bbox_inches="tight")
