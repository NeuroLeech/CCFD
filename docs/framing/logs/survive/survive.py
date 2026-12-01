"""Part 2 check 3: which statements about the fitted input survive a change of solution?

Solutions: the main 3x solve; the two A5 solutions of the same medium (another random start,
another solver); the A6 gradings of the medium (speed by myelin, damping by thickness), each
re-solved. All read from saved outputs, nothing re-solved:
  interplay_combine_all_<tag>[_<control>].npz   per-patch splits, fitted drive and 6 controls
  capuse_<tag>.npz                               capability versus use (logs/capuse)
  phase_reach_*.npz                              medium-only in-phase crossing (A2)

Every solution is read in the same bins: slow = f tau < 0.4 (7 bins), fast = f tau > 0.7
(6 bins), so the numbers below differ slightly from ones read either side of each
solution's own switch."""
import glob, os, sys
ROOT = "/home/user/CCFD"
sys.path[:0] = [os.path.join(ROOT, d) for d in ("core", "fit", "targets", "analysis", "viz")]
os.chdir(ROOT)
import numpy as np
from paths import RESULTS
from phase_reach import _last_cross

TAU = 8.3333
LO, HI = 0.4, 0.7
SOLS = [("nobp_sm6_s3_box", "main"),
        ("nobp_sm6_s3_seed1_box", "other start (A5)"),
        ("nobp_sm6_s3_grad_box", "other solver (A5)")]
for key, role in (("spmy", "speed"), ("dath", "damping")):
    for v, sk in ((-0.3, "m30"), (-0.15, "m15"), (0.15, "p15"), (0.3, "p30")):
        SOLS.append((f"nobp_sm6_s3_{key}_{sk}_box", f"{role} {v:+.2f}"))
CTL = [f"{k}{s}" for k in ("random", "timing") for s in range(3)]
CAP = os.path.join(ROOT, "docs/framing/logs/capuse")


def cats(tag):
    z = np.load(os.path.join(RESULTS, f"interplay_combine_all_{tag}.npz"), allow_pickle=True)
    c = np.array([[r["cat"] for r in rr] for rr in z["rows"]])
    return z["hz"] * TAU, c


def share(c, k):
    return (c == k).mean(1)


def a2_crossings():
    out = {}
    for f in sorted(glob.glob(os.path.join(RESULTS, "phase_reach_*.npz"))):
        for tag, v in np.load(f, allow_pickle=True)["out"].item().items():
            out.setdefault(tag, _last_cross(np.asarray(v["ftau"]), np.asarray(v["R_med"]) - 0.5))
    return out


def one(tag, ucat, a2):
    x, c = cats(tag)
    cc = {k: cats(f"{tag}_{k}")[1] for k in CTL}
    lo, hi = x < LO, x > HI
    d = share(c, "reinforcing") - share(c, "cancelling")
    dc = np.array([share(cc[k], "reinforcing") - share(cc[k], "cancelling") for k in CTL])
    r = dict(switch=_last_cross(x, d), medium=a2.get(tag, np.nan))
    # slow input reinforces, fast input cancels; beyond every control
    r["rein_lo"] = float(np.median(share(c, "reinforcing")[lo]))
    r["rein_lo_ctl"] = float(max(np.median(share(cc[k], "reinforcing")[lo]) for k in CTL))
    r["rein_beyond"] = f"{int((d > dc.max(0))[lo].sum())} of {lo.sum()}"
    r["canc_hi"] = float(np.median(share(c, "cancelling")[hi]))
    r["canc_hi_ctl"] = float(max(np.median(share(cc[k], "cancelling")[hi]) for k in CTL))
    r["canc_beyond"] = f"{int((d < dc.min(0))[hi].sum())} of {hi.sum()}"
    # single-source patches are rare (all bins), against the controls
    r["single"] = float(np.median(share(c, "single source")))
    r["single_ctl"] = (float(min(np.median(share(cc[k], "single source")) for k in CTL)),
                       float(max(np.median(share(cc[k], "single source")) for k in CTL)))
    # it is the timing: under the timing controls (same loudness and coherence sizes, random
    # lags) reinforcing - cancelling, slow and fast, and the share cancelling fast
    tim = [f"timing{s}" for s in range(3)]
    dt = np.array([share(cc[k], "reinforcing") - share(cc[k], "cancelling") for k in tim])
    r["d_slow"], r["d_fast"] = float(np.median(d[lo])), float(np.median(d[hi]))
    r["dt_slow"] = (float(np.median(dt[:, lo], 1).min()), float(np.median(dt[:, lo], 1).max()))
    r["dt_fast"] = (float(np.median(dt[:, hi], 1).min()), float(np.median(dt[:, hi], 1).max()))
    r["timing_canc_hi"] = float(max(np.median(share(cc[k], "cancelling")[hi]) for k in tim))
    r["dc_slow"] = (float(np.median(dc[:, lo], 1).min()), float(np.median(dc[:, lo], 1).max()))
    r["dc_fast"] = (float(np.median(dc[:, hi], 1).min()), float(np.median(dc[:, hi], 1).max()))
    # which patch does what: agreement with the main solve, against chance
    if ucat is not None:
        for nm, m in (("slow", lo), ("fast", hi)):
            same = [float((ucat[i] == c[i]).mean()) for i in np.flatnonzero(m)]
            ch = [float(sum((ucat[i] == k).mean() * (c[i] == k).mean()
                            for k in np.unique(np.concatenate([ucat[i], c[i]]))))
                  for i in np.flatnonzero(m)]
            r[f"agree_{nm}"] = (float(np.median(same)), float(np.median(ch)))
    # capability versus use
    f = os.path.join(CAP, f"capuse_{tag}.npz")
    if os.path.exists(f):
        o = np.load(f, allow_pickle=True)["r"].item()["out"]
        for nm, m in (("slow", lo), ("fast", hi)):
            lf = np.median(o["fitted"]["load"][m], 1)
            lc = np.array([np.median(o[k]["load"][m], 1) for k in CTL])
            ef = o["fitted"]["load"][m]
            ec = np.array([o[k]["load"][m] for k in CTL])
            r[f"load_{nm}"] = (float(lf.min()), float(lf.max()))
            r[f"load_{nm}_ctl"] = (float(lc.min()), float(lc.max()))
            r[f"beats_{nm}"] = float((ef > ec.max(0)).mean())
            r[f"under_{nm}"] = float((ef < ec.min(0)).mean())
            r[f"load_{nm}_med"] = float(np.median(lf))
            r[f"load_{nm}_ctl_med"] = (float(np.median(lc, 1).min()), float(np.median(lc, 1).max()))
    return r


def main():
    a2 = a2_crossings()
    ucat = cats(SOLS[0][0])[1]
    rows = []
    for tag, name in SOLS:
        if not os.path.exists(os.path.join(RESULTS, f"interplay_combine_all_{tag}.npz")):
            print(f"{name}: not yet run")
            continue
        rows.append((name, one(tag, None if tag == SOLS[0][0] else ucat, a2)))
    pct = lambda v: f"{v:.0%}"
    print(f"\nslow = f tau < {LO}, fast = f tau > {HI}; controls: the most extreme of six "
          f"(random and timing, 3 seeds each)\n")
    print("1. Where the switch sits (cycles per decay): fitted, and medium-only (A2)")
    for n, r in rows:
        print(f"   {n:20s} fitted {r['switch']:.2f}   medium {r['medium']:.2f}")
    print("\n2. Slow input reinforces: median share of patches reinforcing in slow bins "
          "(highest control); bins where reinforcing - cancelling is beyond every control")
    for n, r in rows:
        print(f"   {n:20s} {pct(r['rein_lo']):>4s} ({pct(r['rein_lo_ctl']):>4s})   beyond {r['rein_beyond']}")
    print("\n3. Fast input cancels: median share cancelling in fast bins (highest control); "
          "bins beyond every control")
    for n, r in rows:
        print(f"   {n:20s} {pct(r['canc_hi']):>4s} ({pct(r['canc_hi_ctl']):>4s})   beyond {r['canc_beyond']}")
    print("\n4. Single-source patches are rare: median share over all bins (controls' range)")
    for n, r in rows:
        print(f"   {n:20s} {pct(r['single']):>4s} ({pct(r['single_ctl'][0])}-{pct(r['single_ctl'][1])})")
    print("\n5. It is the timing: reinforcing - cancelling, median over slow and over fast "
          "bins, fitted against the three timing controls' range; highest share cancelling "
          "fast under a timing control, against the fit's")
    for n, r in rows:
        print(f"   {n:20s} slow {r['d_slow']:+.2f} ({r['dt_slow'][0]:+.2f} to {r['dt_slow'][1]:+.2f})"
              f"   fast {r['d_fast']:+.2f} ({r['dt_fast'][0]:+.2f} to {r['dt_fast'][1]:+.2f})"
              f"   cancelling fast {pct(r['timing_canc_hi'])} against {pct(r['canc_hi'])}")
    print("\n6. Which patch does what: same category as the main solve, median over bins "
          "(chance)")
    for n, r in rows[1:]:
        s, f = r["agree_slow"], r["agree_fast"]
        print(f"   {n:20s} slow {pct(s[0])} ({pct(s[1])})   fast {pct(f[0])} ({pct(f[1])})")
    print("\n7. Capability versus use: loading on each patch's best steering pattern "
          "(1 = even spread), range of per-bin medians (controls' range); share of "
          "patch-bins where the fit loads more than all 6 controls (slow) or less than "
          "all 6 (fast), as in section 6 of the review")
    for n, r in rows:
        if "load_slow" not in r:
            print(f"   {n:20s} (not measured)")
            continue
        print(f"   {n:20s} slow {r['load_slow'][0]:.1f}-{r['load_slow'][1]:.1f} "
              f"({r['load_slow_ctl'][0]:.1f}-{r['load_slow_ctl'][1]:.1f}), more at "
              f"{pct(r['beats_slow'])}   fast {r['load_fast'][0]:.1f}-{r['load_fast'][1]:.1f} "
              f"({r['load_fast_ctl'][0]:.1f}-{r['load_fast_ctl'][1]:.1f}), less at "
              f"{pct(r['under_fast'])}")
    return rows


def figure(rows, path):
    """Per solution, slow and fast: reinforcing - cancelling (top) and loading on the best
    steering pattern (bottom), fitted (dot) against the range of the six controls (bar)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid, band = "#191919", "#666666", "#e5e5e5", "#cfcfcf"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": ink2, "axes.labelcolor": ink,
                         "xtick.color": ink2, "ytick.color": ink2, "axes.spines.top": False,
                         "axes.spines.right": False})
    col = lambda n: "#257de0" if n.startswith("speed") else "#f47230" if n.startswith("damping") else ink
    n = len(rows)
    y = -np.arange(n, dtype=float)
    fig, ax = plt.subplots(2, 2, figsize=(9, 0.32 * n * 2 + 2.2), sharey=True)
    panels = (("d_slow", "dc_slow", f"slow input (below {LO} cycles per decay)", False),
              ("d_fast", "dc_fast", f"fast input (above {HI} cycles per decay)", False),
              ("load_slow_med", "load_slow_ctl_med", "", True),
              ("load_fast_med", "load_fast_ctl_med", "", True))
    for a, (kf, kc, title, logx) in zip(ax.ravel(), panels):
        for yi, (nm, r) in zip(y, rows):
            if kf not in r:
                continue
            lo_, hi_ = r[kc]
            a.plot([lo_, hi_], [yi, yi], color=band, lw=6, solid_capstyle="round", zorder=1)
            a.plot(r[kf], yi, "o", color=col(nm), ms=7, markeredgecolor="white",
                   markeredgewidth=1, zorder=3)
        if logx:
            a.set_xscale("log"); a.set_xlim(0.08, 12)
            a.set_xticks([0.1, 0.3, 1, 3, 10]); a.set_xticklabels(["0.1", "0.3", "1", "3", "10"])
            a.axvline(1, color=ink2, lw=0.8, ls=":")
            a.set_xlabel("power on the patch's best steering pattern\n(x an even spread; median)")
        else:
            a.set_xlim(-1, 1)
            a.axvline(0, color=ink2, lw=0.8, ls=":")
            a.set_xlabel("share reinforcing - share cancelling\n(median over bins)")
            a.set_title(title, loc="left", fontsize=10, color=ink)
        a.grid(axis="x", color=grid, lw=0.6)
    ax[0, 0].set_yticks(y)
    ax[0, 0].set_yticklabels([nm for nm, _ in rows])
    ax[0, 1].plot([], [], color=band, lw=6, label="six controls (range)")
    ax[0, 1].plot([], [], "o", color=ink, label="fitted input")
    ax[0, 1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    print(f"\nwrote {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    out = main()
    if len(sys.argv) > 1:
        figure(out, sys.argv[1])
