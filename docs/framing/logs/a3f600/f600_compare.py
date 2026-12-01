"""A3 follow-up: the 664 mm medium's fitted drive at 150 and at 600 solver evaluations.

Per solve: the share of 150 patches reinforcing minus the share cancelling, per frequency
bin, against the range of the six controls (random coherent and timing-only, three seeds
each); the switch (the crossing above which cancelling leads in every bin); and, below and
above the switch, in how many bins the fit lies beyond every control. Draws the two panels
in the A3 figure's style."""
import os, sys
ROOT = "/home/user/CCFD"
sys.path[:0] = [os.path.join(ROOT, d) for d in ("core", "fit", "targets", "analysis", "viz")]
os.chdir(ROOT)
import numpy as np
from paths import RESULTS
from phase_reach import _cat_frac, _last_cross, crossing

TAU = 8.3333
A2 = "results/phase_reach_nobp_sm6_s1_nobp_sm6_s3_nobp_sm6_s5_nobp_sm6_mapsmm_s3_8.3333-1.5_8.3333-4.5_8.3333-13.5.npz"
out = np.load(A2, allow_pickle=True)["out"].item()["8.3333,13.5"]
xc = crossing(out["ftau"], out["R_med"])
rows = []
for tag, lab in (("nobp_sm6_reach3_box", "150 evaluations"), ("nobp_sm6_reach3_f600_box", "600 evaluations")):
    base = os.path.join(RESULTS, f"interplay_combine_all_{tag}")
    z = np.load(base + ".npz", allow_pickle=True)
    x = z["hz"] * TAU
    fit = _cat_frac(base + ".npz")
    d = fit["reinforcing"] - fit["cancelling"]
    dc = np.array([(lambda c: c["reinforcing"] - c["cancelling"])(_cat_frac(f"{base}_{k}{s}.npz"))
                   for k in ("random", "timing") for s in range(3)])
    xs = _last_cross(x, d)
    lo, hi = x < xs, x > xs
    above_all = d > dc.max(0)
    below_all = d < dc.min(0)
    print(f"{lab}: switch {xs:.2f} cycles per decay (A2 crossing {xc:.2f}); "
          f"below it the fit reinforces more than every control in {above_all[lo].sum()} of {lo.sum()} bins; "
          f"above it cancels more than every control in {below_all[hi].sum()} of {hi.sum()} bins")
    print(f"    reinforcing below the switch {fit['reinforcing'][lo].min():.0%}-{fit['reinforcing'][lo].max():.0%}, "
          f"cancelling above {fit['cancelling'][hi].min():.0%}-{fit['cancelling'][hi].max():.0%}; "
          f"controls' mean (reinforcing - cancelling) below {dc.mean(0)[lo].min():+.2f} to {dc.mean(0)[lo].max():+.2f}")
    rows.append((lab, x, d, dc, xs))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ink, ink2, grid, band, col = "#191919", "#666666", "#e5e5e5", "#d9d9d9", "#00b894"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": ink2, "axes.labelcolor": ink,
                     "xtick.color": ink2, "ytick.color": ink2, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.9), sharey=True)
for a, (lab, x, d, dc, xs) in zip(ax, rows):
    a.fill_between(x, dc.min(0), dc.max(0), color=band, lw=0, zorder=1)
    a.axhline(0, color=ink2, lw=0.8, zorder=2)
    a.plot(x, d, color=col, lw=2, marker="o", ms=4, markeredgecolor="white", markeredgewidth=0.8, zorder=4)
    a.axvline(xc, color=ink, lw=1, ls=":", zorder=3)
    a.text(xc * 1.08, 0.97, f"in-phase\ncrossing {xc:.2f}", color=ink, fontsize=8, va="top")
    a.plot([xs], [0], marker="o", ms=7, mfc="white", mec=ink, mew=1.2, zorder=5)
    a.annotate(f"fitted switch {xs:.2f}", (xs, 0), xytext=(-8, 10), textcoords="offset points",
               ha="right", color=ink, fontsize=8)
    a.set_title(f"reach 664 mm, {lab}", loc="left", fontsize=10, color=ink)
    a.set_xscale("log"); a.set_xlim(0.03, 5.5); a.set_ylim(-1, 1)
    a.grid(axis="y", color=grid, lw=0.6)
    a.set_xlabel("cycles per decay time (f tau), decay 8.33 s")
ax[0].set_ylabel("share reinforcing - share cancelling\n(150 patches, fitted drive)")
ax[1].text(0.035, -0.62, "grey: range over the six\nrandom and timing controls", color=ink2, fontsize=8)
fig.tight_layout()
p = os.path.join(ROOT, "docs/framing/figures/phaseA3_reach3_f600.png")
fig.savefig(p, dpi=200, facecolor="white")
print(f"wrote {os.path.relpath(p, ROOT)}")
