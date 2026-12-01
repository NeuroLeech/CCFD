"""A6: the uniform 3x medium graded by one map in one role, at fixed strengths.

Speed graded by myelin, or damping graded by thickness, at -0.3, -0.15, +0.15 and +0.3 ln
units per map sd (map tails clipped, median speed and decay matched to the uniform medium).
Per medium: the realised score, the spatial-autocorrelation mismatch, the rank, the switch
and regimes under the fitted drive (as in A3), and how far its drive is from the uniform
medium's (S correlation and phase agreement, as in A5). Draws two figures."""
import os, sys
ROOT = "/home/user/CCFD"
sys.path[:0] = [os.path.join(ROOT, d) for d in ("core", "fit", "targets", "analysis", "viz")]
os.chdir(ROOT)
import numpy as np
import xspec
from paths import RESULTS
from phase_reach import _cat_frac, _last_cross

TAU = 8.3333
U = "nobp_sm6_s3_box"
ROLES = [("speed by myelin", "spmy", "#257de0"), ("damping by thickness", "dath", "#f47230")]
STR = [(-0.3, "m30"), (-0.15, "m15"), (0.15, "p15"), (0.3, "p30")]


def have(tag):
    return all(os.path.exists(os.path.join(RESULTS, f)) for f in
               (f"xspec_{tag}.npz", f"interplay_combine_all_{tag}.npz"))


def summary(tag):
    z = np.load(os.path.join(RESULTS, f"xspec_{tag}.npz"), allow_pickle=True)
    base = os.path.join(RESULTS, f"interplay_combine_all_{tag}")
    x = np.load(base + ".npz", allow_pickle=True)["hz"] * TAU
    fit = _cat_frac(base + ".npz")
    d = fit["reinforcing"] - fit["cancelling"]
    dc = np.array([(lambda c: c["reinforcing"] - c["cancelling"])(_cat_frac(f"{base}_{k}{s}.npz"))
                   for k in ("random", "timing") for s in range(3)])
    xs = _last_cross(x, d)
    lo, hi = x < xs, x > xs
    return dict(S=np.asarray(xspec.load_S(z), np.complex128), sim=float(z["sim"]),
                sd=float(z["sim_sd"]), gap=float(z["gap"]), rank=float(z["field_rank"]),
                x=x, d=d, dc=dc, xs=xs,
                rlo=(fit["reinforcing"][lo].min(), fit["reinforcing"][lo].max()) if lo.any() else (np.nan,) * 2,
                chi=(fit["cancelling"][hi].min(), fit["cancelling"][hi].max()) if hi.any() else (np.nan,) * 2,
                blo=f"{(d > dc.max(0))[lo].sum()} of {lo.sum()}",
                bhi=f"{(d < dc.min(0))[hi].sum()} of {hi.sum()}")


def compare(A, B):
    K = A.shape[1]
    off = ~np.eye(K, dtype=bool)
    cS = np.vdot(A.ravel(), B.ravel()).real / (np.linalg.norm(A) * np.linalg.norm(B))
    w = (np.abs(A) * np.abs(B))[:, off]
    ph = float((w * np.cos(np.angle(A[:, off]) - np.angle(B[:, off]))).sum() / w.sum())
    return cS, ph


u = summary(U)
res = {}
print(f"{'medium':32s} {'realised':>17s} {'gap':>6s} {'rank':>5s} {'switch':>6s}  reinforcing below / beyond controls"
      f"   cancelling above / beyond controls   S vs uniform, phase agreement")
def line(name, r, cmp=None):
    c = "" if cmp is None else f"   {cmp[0]:+.2f}, {cmp[1]:+.2f}"
    print(f"{name:32s} {r['sim']:+.4f} +- {r['sd']:.4f} {r['gap']:6.3f} {r['rank']:5.1f} {r['xs']:6.2f}  "
          f"{r['rlo'][0]:.0%}-{r['rlo'][1]:.0%} / {r['blo']:8s}   {r['chi'][0]:.0%}-{r['chi'][1]:.0%} / {r['bhi']:8s}{c}")
line("uniform", u)
for role, key, _ in ROLES:
    for v, sk in STR:
        tag = f"nobp_sm6_s3_{key}_{sk}_box"
        if not have(tag):
            print(f"{role + f' {v:+.2f}':32s} (not yet run)")
            continue
        res[(key, v)] = r = summary(tag)
        line(f"{role} {v:+.2f}", r, compare(r["S"], u["S"]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ink, ink2, grid = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": ink2, "axes.labelcolor": ink,
                     "xtick.color": ink2, "ytick.color": ink2, "axes.spines.top": False,
                     "axes.spines.right": False})

# figure 1: what the grading does to the regimes, against grading strength. Score is in the
# table only. Reinforcing is read over the bins clear below every switch (f tau < 0.4),
# cancelling over the bins clear above (f tau > 0.7), so every medium is read in the same bins.
LO, HI = 0.4, 0.7
def regimes(tag):
    base = os.path.join(RESULTS, f"interplay_combine_all_{tag}")
    x = np.load(base + ".npz", allow_pickle=True)["hz"] * TAU
    fit = _cat_frac(base + ".npz")
    return float(np.median(fit["reinforcing"][x < LO])), float(np.median(fit["cancelling"][x > HI]))
reg = {(None, 0.0): regimes(U)}
for role, key, _ in ROLES:
    for v, sk in STR:
        if (key, v) in res:
            reg[(key, v)] = regimes(f"nobp_sm6_s3_{key}_{sk}_box")
print(f"\nmedian share of patches reinforcing below f tau {LO} / cancelling above {HI}:")
print(f"  {'uniform':32s} {reg[(None, 0.0)][0]:4.0%} / {reg[(None, 0.0)][1]:4.0%}")
for role, key, _ in ROLES:
    for v, sk in STR:
        if (key, v) in reg:
            print(f"  {role + f' {v:+.2f}':32s} {reg[(key, v)][0]:4.0%} / {reg[(key, v)][1]:4.0%}")
fig, ax = plt.subplots(1, 3, figsize=(11, 3.5))
getters = (lambda k, v, r: r["xs"], lambda k, v, r: reg[(k, v)][0], lambda k, v, r: reg[(k, v)][1])
for role, key, col in ROLES:
    vs = [0.0] + [v for v, _ in STR if (key, v) in res]
    keys = [(None, 0.0)] + [(key, v) for v, _ in STR if (key, v) in res]
    rr = [u] + [res[(key, v)] for v, _ in STR if (key, v) in res]
    o = np.argsort(vs)
    for a, g in zip(ax, getters):
        ys = [g(*keys[i], rr[i]) for i in o]
        a.plot(np.array(vs)[o], ys, color=col, lw=2, marker="o", ms=6, markeredgecolor="white",
               markeredgewidth=1, label=role, zorder=3)
ax[0].set_ylabel("fitted switch (cycles per decay)")
ax[1].set_ylabel(f"share of patches reinforcing\n(median over bins below f tau {LO})")
ax[2].set_ylabel(f"share of patches cancelling\n(median over bins above f tau {HI})")
ax[1].set_ylim(0, 1); ax[2].set_ylim(0, 1)
for a in ax:
    a.axvline(0, color=ink2, lw=0.8, ls=":")
    a.set_xlabel("grading strength (ln units per map sd)")
    a.set_xlim(-0.36, 0.36)
    a.grid(axis="y", color=grid, lw=0.6)
ax[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
p1 = os.path.join(ROOT, "docs/framing/figures/phaseA6_grading_summary.png")
fig.savefig(p1, dpi=200, facecolor="white")

# figure 2: the categories curves at -0.3, uniform and +0.3, one panel per role
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
neg, pos, mid = "#257de0", "#f47230", "#666666"
for a, (role, key, _) in zip(ax, ROLES):
    a.axhline(0, color=ink2, lw=0.8)
    for v, col, lab in ((-0.3, neg, "-0.3"), (0.0, mid, "uniform"), (0.3, pos, "+0.3")):
        r = u if v == 0 else res.get((key, v))
        if r is None:
            continue
        a.plot(r["x"], r["d"], color=col, lw=2, marker="o", ms=4, markeredgecolor="white",
               markeredgewidth=0.8, label=lab, zorder=3)
    a.set_title(role, loc="left", fontsize=10, color=ink)
    a.set_xscale("log"); a.set_xlim(0.03, 9); a.set_ylim(-1, 1)
    a.grid(axis="y", color=grid, lw=0.6)
    a.set_xlabel("cycles per decay time (f tau), decay 8.33 s")
ax[0].set_ylabel("share reinforcing - share cancelling\n(150 patches, fitted drive)")
ax[0].legend(frameon=False, fontsize=8, loc="lower left")
fig.tight_layout()
p2 = os.path.join(ROOT, "docs/framing/figures/phaseA6_grading_categories.png")
fig.savefig(p2, dpi=200, facecolor="white")
print(f"\nwrote {os.path.relpath(p1, ROOT)}, {os.path.relpath(p2, ROOT)}")
