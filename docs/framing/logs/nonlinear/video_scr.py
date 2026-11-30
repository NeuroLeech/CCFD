"""Frames for videos of the scrambled-start fit, in the medium it is fitted in.

The 10 s rotation reference medium, nonlinear (flux + advection) at 25x (amp 5e-3), one
150 s draw (eval seed 0, the fit's own first evaluation draw). Two drives through the same
draw:
  start   the linear solve's drive with the 0.25 s per-input delays (where the fit began)
  itNNN   the fit's saved drive at iteration NNN
and their difference (itNNN - start): what the fit changed in the field. Kernel and surface
smoothing are linear, so the difference's observable is the difference of observables.
Writes frames_<vt>.npy (observable), frames_<vt>_raw.npy (the fluid), drive_<vt>.npy for
viz/render_bandpass.py.
"""
import os, sys
ROOT = "/home/user/CCFD"
sys.path[:0] = [os.path.join(ROOT, d) for d in ("core", "fit", "targets", "analysis", "viz")]
os.chdir(ROOT)
import numpy as np, torch
torch.set_num_threads(1)
import torch_fit, xspec, fc_score
from mesh_cache import load_cortex
from paths import RESULTS

TAG, REF, IT = "nl25_rot10_scr025", "nobp_sm6_s3_rot10_box", int(sys.argv[1]) if len(sys.argv) > 1 else 100
c = load_cortex("fsaverage5", verbose=False)
ref = torch_fit.load_reference(REF)
t = fc_score.FCTarget(c, fc_path=ref["fc_path"], centre="double", verbose=False)
fit = torch_fit.Fit(ref, c, t, 150.0, device="cpu", amp=5e-3, nl_flux=1.0, nl_adv=1.0)
z = np.load(os.path.join(RESULTS, f"torchfit_{TAG}_it{IT}.npz"))
tau = z["scramble_tau"]
f_hz = np.asarray(ref["idx"], float) / (ref["ref_frames"] * ref["frame_s"])
G0 = torch_fit.warm_start(ref["S"], fit.dtype, fit.cdev).detach()
G0 = G0 * torch.as_tensor(np.exp(-2j * np.pi * f_hz[:, None] * tau[None, :])[:, :, None], dtype=G0.dtype)
Gt = torch.tensor(z["G"], dtype=G0.dtype)
print(f"{REF} at 25x, 150 s, draw 0; save {fit.save} steps per frame, frame {ref['frame_s']} s", flush=True)
H = np.asarray(fit.Hf, float)
out = {}
for nm, G in (("start", G0), (f"it{IT}", Gt)):
    gen = torch.Generator(device=fit.cdev).manual_seed(10_000)
    with torch.no_grad():
        A = fit.drive(G, fit.eta(gen))
    Af = A.detach().cpu().numpy()[::fit.save] * fit.save
    base, cap = fit.run_fn(), {}

    def run_fn(d, nsteps, save, base=base, cap=cap):
        F, dt = base(d, nsteps, save)
        cap["F"] = F
        return F, dt
    r = xspec.score_realisation(c, t, fit.p, Af, save=fit.save, amp=fit.amp, profiles=ref["P"],
                                kernel=fit.kern, band=ref["band"], frame_s=ref["frame_s"],
                                segment=ref["segment"] or None, diagnostics=False,
                                run_fn=run_fn, smooth=fit.Kscore)
    F = np.asarray(cap["F"], np.float32)
    O = np.asarray(r["frames"], np.float32)
    D = np.asarray(r["drive"].Aser, np.float32)
    print(f"  {nm:6}: sim {r['sim']:+.4f} (this one draw), shallowest (H+h)/H "
          f"{float(np.min(1 + F[t.burn:] / H[None, :])):.3f}, field rms {F[t.burn:].std():.3e}", flush=True)
    out[nm] = (F, O, D)
    vt = f"{TAG}_{nm}"
    np.save(os.path.join(RESULTS, f"frames_{vt}.npy"), O)
    np.save(os.path.join(RESULTS, f"frames_{vt}_raw.npy"), F)
    np.save(os.path.join(RESULTS, f"drive_{vt}.npy"), D)
(F0, O0, D0), (F1, O1, D1) = out["start"], out[f"it{IT}"]
n = min(len(F0), len(F1))
vt = f"{TAG}_it{IT}diff"
dF, dO = F1[:n] - F0[:n], O1[:n] - O0[:n]
print(f"  change the fit made: fluid rms {dF[t.burn:].std() / F0[t.burn:n].std():.1%} of the field, "
      f"observable rms {dO[t.burn:].std() / O0[t.burn:n].std():.1%} of the observable", flush=True)
np.save(os.path.join(RESULTS, f"frames_{vt}.npy"), dO)
np.save(os.path.join(RESULTS, f"frames_{vt}_raw.npy"), dF)
np.save(os.path.join(RESULTS, f"drive_{vt}.npy"), D1[:len(D0)] - D0[:len(D1)])
print("FRAMES DONE", flush=True)
