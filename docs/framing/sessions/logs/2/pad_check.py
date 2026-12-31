"""Does the scoring change of 2026-10-04 (how the record is padded before the bandpass) explain
why the rebuilt grclip100_nolag scores 0.014 below the September record? Same two draws, 2308 s."""
import os, sys
ROOT = "/home/user/CCFD"
sys.path[:0] = [os.path.join(ROOT, d) for d in ("core", "fit", "targets", "analysis")]
import torch, torch_fit, fc_score, bandpass
from mesh_cache import load_cortex
torch.set_num_threads(1)
ref = torch_fit.load_reference("grclip100_nolag")
c = load_cortex("fsaverage5", verbose=False)
t = fc_score.FCTarget(c, fc_path=ref["fc_path"], centre="double", verbose=False)
fit = torch_fit.Fit(ref, c, t, 2308.0, device="cpu", engine="c")
fit.init_medium(0.0, coef_lim=0.45)
G = torch_fit.warm_start(ref["S"], fit.dtype, "cpu").detach()
orig = bandpass.apply
for pad in ("mirror", "odd"):
    bandpass.apply = lambda f, s, lo, hi, pad=pad: orig(f, s, lo, hi, pad=pad)
    print(pad, "%+.4f +- %.4f" % fit.realised(G, seeds=(0, 1)), flush=True)
