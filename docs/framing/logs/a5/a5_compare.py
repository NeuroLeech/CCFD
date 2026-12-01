"""A5: are the switch and the two regimes properties of the FC, or of the solver's path?

Three solutions of the same medium (uniform 3x, decay 8.33 s): the factored solve from
seed 0 (nobp_sm6_s3_box), the same from seed 1, and the projected-gradient solver.

1. How different are the solutions? Per pair, over all frequencies:
   - S: Re<S1,S2> / (|S1| |S2|);
   - input power per input and frequency (the diagonal);
   - coherence magnitude |S_ij| / sqrt(S_ii S_jj), off-diagonal;
   - phase agreement: mean cos of the phase difference of S_ij, weighted by |S1_ij||S2_ij|.
2. Categories under each fitted drive: the switch, the regimes, and the bins beyond every
   control (as in A3). And per bin, the share of the 150 patches given the same category by
   two solutions, against what independent assignment with the same shares would give.
Draws the three panels in the A3 figure's style."""
import os, sys, itertools
ROOT = "/home/user/CCFD"
sys.path[:0] = [os.path.join(ROOT, d) for d in ("core", "fit", "targets", "analysis", "viz")]
os.chdir(ROOT)
import numpy as np
import xspec
from paths import RESULTS
from phase_reach import _cat_frac, _last_cross

TAU = 8.3333
SOLS = [("nobp_sm6_s3_box", "factored, seed 0", "#f47230"),
        ("nobp_sm6_s3_seed1_box", "factored, seed 1", "#257de0"),
        ("nobp_sm6_s3_grad_box", "projected gradient, 400 steps", "#00b894")]
SOLS = [s for s in SOLS if os.path.exists(os.path.join(RESULTS, f"interplay_combine_all_{s[0]}.npz"))]

print("1. how different the solutions are (all 135 frequencies)")
Ss = {}
for tag, lab, _ in SOLS:
    z = np.load(os.path.join(RESULTS, f"xspec_{tag}.npz"), allow_pickle=True)
    Ss[tag] = np.asarray(xspec.load_S(z), np.complex128)
K = next(iter(Ss.values())).shape[1]
off = ~np.eye(K, dtype=bool)
for (t1, l1, _), (t2, l2, _) in itertools.combinations(SOLS, 2):
    A, B = Ss[t1], Ss[t2]
    cS = np.vdot(A.ravel(), B.ravel()).real / (np.linalg.norm(A) * np.linalg.norm(B))
    dA, dB = np.einsum("fkk->fk", A).real, np.einsum("fkk->fk", B).real
    cP = np.corrcoef(dA.ravel(), dB.ravel())[0, 1]
    nA = np.sqrt(np.maximum(dA[:, :, None] * dA[:, None, :], 1e-300))
    nB = np.sqrt(np.maximum(dB[:, :, None] * dB[:, None, :], 1e-300))
    mA, mB = (np.abs(A) / nA)[:, off], (np.abs(B) / nB)[:, off]
    cM = np.corrcoef(mA.ravel(), mB.ravel())[0, 1]
    w = (np.abs(A) * np.abs(B))[:, off]
    ph = np.cos(np.angle(A[:, off]) - np.angle(B[:, off]))
    cPh = float((w * ph).sum() / w.sum())
    print(f"  {l1} vs {l2}: S {cS:+.3f}; input power {cP:+.3f}; coherence magnitude {cM:+.3f}; "
          f"phase agreement {cPh:+.3f}")

print("\n2. categories under each fitted drive")
rows, cats = [], {}
for tag, lab, col in SOLS:
    base = os.path.join(RESULTS, f"interplay_combine_all_{tag}")
    z = np.load(base + ".npz", allow_pickle=True)
    x = z["hz"] * TAU
    cats[tag] = np.array([[r["cat"] for r in rr] for rr in z["rows"]])
    fit = _cat_frac(base + ".npz")
    d = fit["reinforcing"] - fit["cancelling"]
    dc = np.array([(lambda c: c["reinforcing"] - c["cancelling"])(_cat_frac(f"{base}_{k}{s}.npz"))
                   for k in ("random", "timing") for s in range(3)])
    xs = _last_cross(x, d)
    lo, hi = x < xs, x > xs
    print(f"  {lab}: switch {xs:.2f} cycles per decay; below it reinforcing "
          f"{fit['reinforcing'][lo].min():.0%}-{fit['reinforcing'][lo].max():.0%} and beyond every control in "
          f"{(d > dc.max(0))[lo].sum()} of {lo.sum()} bins; above it cancelling "
          f"{fit['cancelling'][hi].min():.0%}-{fit['cancelling'][hi].max():.0%} and beyond every control in "
          f"{(d < dc.min(0))[hi].sum()} of {hi.sum()} bins")
    rows.append((lab, col, x, d, dc, xs))

print("\n  per bin: reinforcing - cancelling for each solution; patches given the same category "
      "by each pair (chance in brackets)")
x = rows[0][2]
pairs = list(itertools.combinations([s[0] for s in SOLS], 2))
for i in range(len(x)):
    ds = "  ".join(f"{r[3][i]:+.2f}" for r in rows)
    ag = []
    for t1, t2 in pairs:
        a, b = cats[t1][i], cats[t2][i]
        same = float((a == b).mean())
        u = np.unique(np.concatenate([a, b]))
        chance = float(sum((a == k).mean() * (b == k).mean() for k in u))
        ag.append(f"{same:.0%} ({chance:.0%})")
    print(f"  {x[i]:5.2f} cyc/decay: {ds}   same category: " + ", ".join(ag))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ink, ink2, grid, band = "#191919", "#666666", "#e5e5e5", "#d9d9d9"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": ink2, "axes.labelcolor": ink,
                     "xtick.color": ink2, "ytick.color": ink2, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, ax = plt.subplots(1, len(rows), figsize=(4.1 * len(rows), 3.9), sharey=True)
for a, (lab, col, x, d, dc, xs) in zip(np.atleast_1d(ax), rows):
    a.fill_between(x, dc.min(0), dc.max(0), color=band, lw=0, zorder=1)
    a.axhline(0, color=ink2, lw=0.8, zorder=2)
    a.plot(x, d, color=col, lw=2, marker="o", ms=4, markeredgecolor="white", markeredgewidth=0.8, zorder=4)
    if np.isfinite(xs):
        a.plot([xs], [0], marker="o", ms=7, mfc="white", mec=ink, mew=1.2, zorder=5)
        a.annotate(f"fitted switch {xs:.2f}", (xs, 0), xytext=(-8, 10), textcoords="offset points",
                   ha="right", color=ink, fontsize=8)
    a.set_title(f"3x medium, {lab}", loc="left", fontsize=10, color=ink)
    a.set_xscale("log"); a.set_xlim(0.03, 5.5); a.set_ylim(-1, 1)
    a.grid(axis="y", color=grid, lw=0.6)
    a.set_xlabel("cycles per decay time (f tau), decay 8.33 s")
np.atleast_1d(ax)[0].set_ylabel("share reinforcing - share cancelling\n(150 patches, fitted drive)")
np.atleast_1d(ax)[-1].text(0.035, -0.62, "grey: range over the six\nrandom and timing controls", color=ink2, fontsize=8)
fig.tight_layout()
p = os.path.join(ROOT, "docs/framing/figures/phaseA5_three_solutions.png")
fig.savefig(p, dpi=200, facecolor="white")
print(f"\nwrote {os.path.relpath(p, ROOT)}")
