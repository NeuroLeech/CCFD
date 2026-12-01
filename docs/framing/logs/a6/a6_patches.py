"""A6 follow-up: is each graded medium's patch-by-patch picture the uniform medium's?

Per graded solve, against the uniform 3x solve, from the saved per-patch splits
(interplay_combine_all_*.npz), no new wave fields:
  - share of patches given the same category (cancelling / reinforcing / single source /
    other) in each bin, with the chance level from the two solves' category shares (as A5);
    summarised as the median over the slow bins (f tau < 0.4) and the fast bins (> 0.7);
  - correlation over patches and bins of the interference share (clipped to +-5).
Also the medium-only in-phase crossing (A2: median arrival R falls through 0.5) for each
medium that has a phase_reach output, and the A5 solves for comparison."""
import glob, os, sys
ROOT = "/home/user/CCFD"
sys.path[:0] = [os.path.join(ROOT, d) for d in ("core", "fit", "targets", "analysis", "viz")]
os.chdir(ROOT)
import numpy as np
from paths import RESULTS
from phase_reach import _last_cross

TAU = 8.3333
U = "nobp_sm6_s3_box"
OTHERS = [("nobp_sm6_s3_seed1_box", "other start (A5)"), ("nobp_sm6_s3_grad_box", "other solver (A5)")]
for key, role in (("spmy", "speed by myelin"), ("dath", "damping by thickness")):
    for v, sk in ((-0.3, "m30"), (-0.15, "m15"), (0.15, "p15"), (0.3, "p30")):
        OTHERS.append((f"nobp_sm6_s3_{key}_{sk}_box", f"{role} {v:+.2f}"))
LO, HI = 0.4, 0.7


def load(tag):
    z = np.load(os.path.join(RESULTS, f"interplay_combine_all_{tag}.npz"), allow_pickle=True)
    rows = z["rows"]
    return dict(x=z["hz"] * TAU, cat=np.array([[r["cat"] for r in rr] for rr in rows]),
                it=np.array([[r["interf"] for r in rr] for rr in rows], float))


def a2_crossings():
    out = {}
    for f in sorted(glob.glob(os.path.join(RESULTS, "phase_reach_*.npz"))):
        o = np.load(f, allow_pickle=True)["out"].item()
        for tag, v in o.items():
            out.setdefault(tag, _last_cross(np.asarray(v["ftau"]), np.asarray(v["R_med"]) - 0.5))
    return out


u = load(U)
x = u["x"]
a2 = a2_crossings()
print(f"medium-only in-phase crossing (A2), uniform: {a2.get(U, np.nan):.2f} cycles per decay\n")
print(f"{'solve':28s} {'A2 crossing':>11s}   same category as uniform, median over bins (chance)"
      f"   interference share r")
print(f"{'':28s} {'':11s}   {'slow (<0.4)':>14s} {'fast (>0.7)':>14s}        {'slow':>5s} {'fast':>5s}")
for tag, name in OTHERS:
    if not os.path.exists(os.path.join(RESULTS, f"interplay_combine_all_{tag}.npz")):
        print(f"{name:28s} (not yet run)")
        continue
    b = load(tag)
    same, chance = [], []
    for i in range(len(x)):
        a_, b_ = u["cat"][i], b["cat"][i]
        same.append(float((a_ == b_).mean()))
        ks = np.unique(np.concatenate([a_, b_]))
        chance.append(float(sum((a_ == k).mean() * (b_ == k).mean() for k in ks)))
    same, chance = np.array(same), np.array(chance)
    r = []
    for m in (x < LO, x > HI):
        r.append(np.corrcoef(np.clip(u["it"][m], -5, 5).ravel(), np.clip(b["it"][m], -5, 5).ravel())[0, 1])
    sl, fa = x < LO, x > HI
    cr = a2.get(tag, np.nan)
    print(f"{name:28s} {cr:11.2f}   {np.median(same[sl]):5.0%} ({np.median(chance[sl]):3.0%})    "
          f"{np.median(same[fa]):5.0%} ({np.median(chance[fa]):3.0%})       {r[0]:+.2f} {r[1]:+.2f}")
