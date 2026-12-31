"""Stage 1, existing results only: for the reference solve and its controls, the share of the
150 patches in each category at all 14 frequencies, read from the per-patch splits in git."""
import os, sys
ROOT = "/home/user/CCFD"; sys.path[:0] = [os.path.join(ROOT, d) for d in ("core", "fit", "targets", "analysis", "viz")]
os.chdir(ROOT)
import numpy as np
from phase_reach import _last_cross
tag = sys.argv[1] if len(sys.argv) > 1 else "nobp_sm6_s3_box"
C = ("single source", "reinforcing", "cancelling", "other")
def load(s=""):
    z = np.load(f"results/interplay_combine_all_{tag}{s}.npz", allow_pickle=True)
    c = np.array([[r["cat"] for r in rr] for rr in z["rows"]])
    return z["hz"], np.array([(c == k).mean(1) for k in C]), np.array([[r["kappa"] for r in rr] for rr in z["rows"]])
hz, f, kap = load(); ind = load("_independent")[1]
ctl = np.array([load(f"_{k}{s}")[1] for k in ("random", "timing") for s in range(3)])
print(f"{tag}: share of patches, fitted (range of six controls) [independent]")
print("Hz      cyc/dec  " + "  ".join(f"{k:22s}" for k in C) + "  parts/net (median)")
for i, h in enumerate(hz):
    print(f"{h:.4f}  {h*8.3333:5.2f}    " + "  ".join(f"{f[k,i]:4.0%} ({ctl[:,k,i].min():.0%}-{ctl[:,k,i].max():.0%}) [{ind[k,i]:.0%}]".ljust(22) for k in range(4)) + f"  {np.median(kap[i]):.1f}")
print(f"switch (reinforcing = cancelling): {_last_cross(hz*8.3333, f[1]-f[2]):.2f} cycles per decay")
