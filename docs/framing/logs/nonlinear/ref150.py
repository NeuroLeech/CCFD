"""The matched reference the scrambled-start fit should be judged against: the unscrambled
linear drive and the scrambled start, each realised exactly as the fit's evaluation does
(Fit.realised at 150 s, 25x, flux + advection, eval seeds 0-3). torch_fit's own 'convex S
realised ... same length' line uses the TRAINING length (30 s here, 2 draws), so it is not
this number."""
import os, sys
ROOT = "/home/user/CCFD"
sys.path[:0] = [os.path.join(ROOT, d) for d in ("core", "fit", "targets", "analysis", "viz")]
os.chdir(ROOT)
import numpy as np, torch
torch.set_num_threads(2)
import torch_fit, fc_score
from mesh_cache import load_cortex
from paths import RESULTS

REF, TAG = "nobp_sm6_s3_rot10_box", "nl25_rot10_scr025"
c = load_cortex("fsaverage5", verbose=False)
ref = torch_fit.load_reference(REF)
t = fc_score.FCTarget(c, fc_path=ref["fc_path"], centre="double", verbose=False)
ef = torch_fit.Fit(ref, c, t, 150.0, device="cpu", amp=5e-3, nl_flux=1.0, nl_adv=1.0)
Gl = torch_fit.warm_start(ref["S"], ef.dtype, ef.cdev).detach()
tau = np.load(os.path.join(RESULTS, f"torchfit_{TAG}.npz"))["scramble_tau"]
f_hz = np.asarray(ref["idx"], float) / (ref["ref_frames"] * ref["frame_s"])
G0 = Gl * torch.as_tensor(np.exp(-2j * np.pi * f_hz[:, None] * tau[None, :])[:, :, None], dtype=Gl.dtype)
for nm, G in (("unscrambled linear drive", Gl), ("scrambled start", G0)):
    m, s = ef.realised(G, seeds=(0, 1, 2, 3))
    print(f"  {nm:26}: 150 s, 25x, 4 draws: sim {m:+.4f} +- {s:.4f}", flush=True)
ef1 = torch_fit.Fit(ref, c, t, 150.0, device="cpu", amp=2e-4, nl_flux=0.0, nl_adv=0.0)
m, s = ef1.realised(Gl, seeds=(0, 1, 2, 3))
print(f"  {'linear drive, linear medium':26}: 150 s, 1x, 4 draws: sim {m:+.4f} +- {s:.4f}", flush=True)
print("REF150 DONE", flush=True)
