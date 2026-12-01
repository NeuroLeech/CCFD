"""Does the scrambled-start fit undo the per-input delays it was given?

For each saved drive G_t and each input k, the row of G_t is compared with the same row of
the unscrambled linear drive across frequency. If row k is the linear row delayed by d_k,
their cross-spectrum has phase -2 pi f d_k, so d_k is read off as the delay that best
aligns them (power-weighted, searched on a 1 ms grid over +-1.5 s). Reported per checkpoint:
  - slope of the recovered delays on the delays applied (1 = scramble intact, 0 = undone)
  - how much of each row is still the linear row once its delay is taken out (coherence)
  - how far the drive has moved from where it started
"""
import os, sys
ROOT = "/home/user/CCFD"
sys.path[:0] = [os.path.join(ROOT, d) for d in ("core", "fit", "targets", "analysis", "viz")]
os.chdir(ROOT)
import numpy as np, torch
import torch_fit
from paths import RESULTS

TAG = "nl25_rot10_scr025_60s"
ref = torch_fit.load_reference("nobp_sm6_s3_rot10_box")
Gl = torch_fit.warm_start(ref["S"], torch.float64, "cpu").detach().numpy()     # (nf, K, K)
f = np.asarray(ref["idx"], float) / (ref["ref_frames"] * ref["frame_s"])
d1 = np.load(os.path.join(RESULTS, f"torchfit_{TAG}_it25.npz"))
tau = d1["scramble_tau"]
G0 = Gl * np.exp(-2j * np.pi * f[:, None] * tau[None, :])[:, :, None]
grid = np.arange(-1.5, 1.5005, 0.001)
E = np.exp(2j * np.pi * np.outer(f, grid))                                     # (nf, ng)


def delays(G):
    c = np.einsum("fkj,fkj->fk", G, Gl.conj())                                 # (nf, K)
    a = np.abs(c.T @ E)                                                        # (K, ng)
    d = grid[a.argmax(1)]
    coh = a.max(1) / np.maximum(np.sqrt((np.abs(G) ** 2).sum((0, 2)) * (np.abs(Gl) ** 2).sum((0, 2))), 1e-30)
    return d, coh


def slope(x, y):
    return float(np.polyfit(x, y, 1)[0])


print(f"applied delays: sd {tau.std():.3f} s, range {tau.min():+.2f} to {tau.max():+.2f} s")
rows = [("start", G0)] + [(f"step {it}", np.load(os.path.join(RESULTS, f"torchfit_{TAG}_it{it}.npz"))["G"].astype(np.complex128))
                          for it in (25, 50, 100)] + [("best (step 125)", np.load(os.path.join(RESULTS, f"torchfit_{TAG}.npz"))["G"].astype(np.complex128))]
print(f"{'':10} {'delay kept':>10} {'r(d,tau)':>9} {'resid sd':>9} {'coherence':>10} {'moved':>7}")
for nm, G in rows:
    d, coh = delays(G)
    moved = np.linalg.norm(G - G0) / np.linalg.norm(G0)
    print(f"{nm:10} {slope(tau, d):10.3f} {np.corrcoef(tau, d)[0, 1]:9.3f} {np.std(d - tau):8.3f}s "
          f"{np.median(coh):10.3f} {moved:6.1%}")
# per input at step 100: which inputs moved their delay back the most
d100, coh100 = delays(rows[-1][1])  # the last checkpoint
undo = 1 - d100 / np.where(np.abs(tau) > 0.05, tau, np.nan)
k = np.isfinite(undo)
print(f"last checkpoint, inputs delayed by more than 0.05 s ({k.sum()}): share of delay undone, "
      f"median {np.nanmedian(undo):+.2f}, quartiles {np.nanpercentile(undo, 25):+.2f} to "
      f"{np.nanpercentile(undo, 75):+.2f}")

# what the 7% change is, if not timing: a complex scale per input per frequency (gain and a
# phase that need not be linear in f) against everything else (how each input's row mixes)
print("what changed, as a share of |G_t - G_0|^2:")
for nm, G in rows[1:]:
    num = np.einsum("fkj,fkj->fk", G, G0.conj())
    den = np.maximum((np.abs(G0) ** 2).sum(2), 1e-30)
    a = num / den                                                  # (nf, K) best complex scale
    Gs = a[:, :, None] * G0
    dG = np.linalg.norm(G - G0) ** 2
    sc = np.linalg.norm(Gs - G0) ** 2
    gain = np.abs(a)
    p0 = (np.abs(G0) ** 2).sum(2); pt = (np.abs(G) ** 2).sum(2)
    lo, mid, hi = f < 0.1, (f >= 0.1) & (f < 0.3), f >= 0.3
    band = lambda m: pt[m].sum() / p0[m].sum()
    print(f"  {nm:9} scale per input & frequency {sc / dG:5.1%}, mixing {1 - sc / dG:5.1%}; "
          f"power ratio below 0.1 Hz {band(lo):.3f}, 0.1-0.3 {band(mid):.3f}, above 0.3 {band(hi):.3f}; "
          f"median |phase of scale| {np.degrees(np.median(np.abs(np.angle(a)))):.1f} deg")
pin = (np.abs(rows[-1][1]) ** 2).sum((0, 2)) / (np.abs(G0) ** 2).sum((0, 2))
print(f"  last checkpoint, power per input relative to start: median {np.median(pin):.3f}, "
      f"5-95% {np.percentile(pin, 5):.3f}-{np.percentile(pin, 95):.3f}")
G = rows[-1][1]
rel = (np.abs(G - G0) ** 2).sum((1, 2)) / (np.abs(G0) ** 2).sum((1, 2))
share = (np.abs(G - G0) ** 2).sum((1, 2)) / (np.abs(G - G0) ** 2).sum()
for lo_, hi_ in ((0, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 0.8)):
    m = (f >= lo_) & (f < hi_)
    if m.any():
        print(f"  {lo_:.2f}-{hi_:.2f} Hz ({m.sum():3d} bins): change {np.sqrt(np.average(rel[m], weights=(np.abs(G0[m]) ** 2).sum((1, 2)))):5.1%} of the drive there, "
              f"{share[m].sum():5.1%} of all change; {(np.abs(G0[m]) ** 2).sum() / (np.abs(G0) ** 2).sum():5.1%} of the starting power")
# the same S comparison torch_fit prints at the end, for the start and each checkpoint
Sr = ref["S"]
def scorr(G):
    Sg = np.einsum("fab,fcb->fac", G, G.conj())
    return np.vdot(Sg.ravel(), Sr.ravel()).real / (np.linalg.norm(Sg) * np.linalg.norm(Sr))
print("S vs the unscrambled convex S: " + ", ".join(f"{nm} {scorr(G):+.4f}" for nm, G in rows))
