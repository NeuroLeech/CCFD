"""Part 2 check: are the categories, the switch and the fit-versus-controls contrast set by
the round-number thresholds in interplay.classify_flow? Recomputed from the saved per-patch
splits (interplay_combine_all_*.npz rows: kappa, interference share, top region share),
over a grid of thresholds. No new solves, no new wave fields.

  cancelling     kappa >= K                (default K = 2)
  reinforcing    interference share >= R   (default R = 0.4)
  single source  top share in [lo, hi] and |interference| < R   (default 0.6-1.5)
"""
import os, sys
ROOT = "/home/user/CCFD"
sys.path[:0] = [os.path.join(ROOT, d) for d in ("core", "fit", "targets", "analysis", "viz")]
os.chdir(ROOT)
import numpy as np
from paths import RESULTS
from phase_reach import _last_cross

TAU = 8.3333
SOLVES = [("nobp_sm6_reach033_box", "74 mm reach"),
          ("nobp_sm6_s3_box", "221 mm reach (main)"),
          ("nobp_sm6_reach3_box", "664 mm reach"),
          ("nobp_sm6_s3_seed1_box", "221 mm, other start (A5)"),
          ("nobp_sm6_s3_grad_box", "221 mm, other solver (A5)")]
KS = [1.5, 2.0, 3.0, 4.0]
RS = [0.2, 0.4, 0.6]
SS = [(0.6, 1.5), (0.8, 1.25), (0.5, 2.0)]


def load(tag):
    z = np.load(os.path.join(RESULTS, f"interplay_combine_all_{tag}.npz"), allow_pickle=True)
    rows = z["rows"]
    g = lambda k: np.array([[r[k] for r in rr] for rr in rows], float)
    return dict(x=z["hz"] * TAU, kappa=g("kappa"), it=g("interf"), top=g("top"))


def cats(s, K, R, ss=(0.6, 1.5)):
    canc = s["kappa"] >= K
    rein = ~canc & (s["it"] >= R)
    sing = ~canc & ~rein & (s["top"] >= ss[0]) & (s["top"] <= ss[1]) & (np.abs(s["it"]) < R)
    return canc.mean(1), rein.mean(1), sing.mean(1)


def one(tag, K, R):
    f = load(tag)
    ctl = [load(f"{tag}_{k}{i}") for k in ("random", "timing") for i in range(3)]
    c, r, _ = cats(f, K, R)
    d = r - c
    dc = np.array([(lambda cc: cc[1] - cc[0])(cats(s, K, R)) for s in ctl])
    x = f["x"]
    xs = _last_cross(x, d)
    lo, hi = (x < xs, x > xs) if np.isfinite(xs) else (np.ones_like(x, bool), np.zeros_like(x, bool))
    cross_c = [_last_cross(x, dd) for dd in dc]
    return dict(xs=xs, blo=int((d > dc.max(0))[lo].sum()), nlo=int(lo.sum()),
                bhi=int((d < dc.min(0))[hi].sum()), nhi=int(hi.sum()),
                cmid=float(np.median(c[hi])) if hi.any() else np.nan,
                rlo=float(np.median(r[lo])) if lo.any() else np.nan,
                ctl_cross=sum(np.isfinite(cross_c)), d=d, dc=dc, x=x)


def main():
    out = {}
    for tag, name in SOLVES:
        print(f"\n{name}  ({tag})")
        print(f"  {'K':>4s} {'R':>4s}  {'switch':>6s}  reinforcing below: beyond controls, median"
              f"   cancelling above: beyond controls, median   controls with a switch")
        for K in KS:
            for R in RS:
                o = out[(tag, K, R)] = one(tag, K, R)
                mark = " <- default" if (K, R) == (2.0, 0.4) else ""
                print(f"  {K:4.1f} {R:4.1f}  {o['xs']:6.2f}  {o['blo']:2d} of {o['nlo']:2d}, {o['rlo']:4.0%}"
                      f"{'':26s}{o['bhi']:2d} of {o['nhi']:2d}, {o['cmid']:4.0%}{'':24s}{o['ctl_cross']} of 6{mark}")
    # single source: fitted against the timing controls, main solve, across frequencies
    print("\nsingle-source share, 221 mm main solve, all 14 bins pooled (fitted / timing controls / random controls)")
    f = load("nobp_sm6_s3_box")
    tc = [load(f"nobp_sm6_s3_box_timing{i}") for i in range(3)]
    rc = [load(f"nobp_sm6_s3_box_random{i}") for i in range(3)]
    for ss in SS:
        for K, R in ((2.0, 0.4), (3.0, 0.4), (2.0, 0.2)):
            sf = cats(f, K, R, ss)[2].mean()
            st = [cats(s, K, R, ss)[2].mean() for s in tc]
            sr = [cats(s, K, R, ss)[2].mean() for s in rc]
            print(f"  top share {ss[0]}-{ss[1]}, K {K}, R {R}: {sf:4.0%} / {min(st):.0%}-{max(st):.0%} / "
                  f"{min(sr):.0%}-{max(sr):.0%}")
    figure(os.path.join(ROOT, "docs/framing/figures/thresh_switch.png"))


def figure(path):
    """Where the fitted switch falls under each of the 12 threshold settings, per solve,
    with the medium-only prediction (A2) where there is one."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid, col = "#191919", "#666666", "#e5e5e5", "#257de0"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": ink2, "axes.labelcolor": ink,
                         "xtick.color": ink2, "ytick.color": ink2, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False})
    a2 = {"nobp_sm6_reach033_box": 0.36, "nobp_sm6_s3_box": 0.51, "nobp_sm6_reach3_box": 1.27,
          "nobp_sm6_s3_seed1_box": 0.51, "nobp_sm6_s3_grad_box": 0.51}
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for i, (tag, name) in enumerate(SOLVES):
        y = len(SOLVES) - 1 - i
        xs = [one(tag, K, R)["xs"] for K in KS for R in RS]
        ok = [v for v in xs if np.isfinite(v)]
        if ok:
            ax.plot([min(ok), max(ok)], [y, y], color=col, lw=1, alpha=0.5, zorder=1)
            ax.scatter(ok, [y] * len(ok), s=22, color=col, edgecolor="white", lw=0.8, zorder=3)
        d = one(tag, 2.0, 0.4)["xs"]
        if np.isfinite(d):
            ax.scatter([d], [y], s=60, facecolor="white", edgecolor=ink, lw=1.4, zorder=4)
        ax.plot([a2[tag]] * 2, [y - 0.3, y + 0.3], color=ink2, lw=1.5, zorder=2)
        miss = len(xs) - len(ok)
        lab = f"{name}" + (f"   (no switch at {miss} of 12)" if miss else "")
        ax.text(0.031, y + 0.28, lab, fontsize=8, color=ink, va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(0.03, 2.5)
    ax.set_ylim(-0.6, len(SOLVES) - 0.1)
    ax.set_yticks([])
    ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2])
    ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5", "1", "2"])
    ax.grid(axis="x", color=grid, lw=0.6)
    ax.set_xlabel("fitted switch (cycles per decay)")
    ax.set_title("dots: 12 threshold settings     open circle: default thresholds     grey bar: "
                 "medium-only prediction (A2)", loc="left", fontsize=8, color=ink2)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
