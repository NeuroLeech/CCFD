"""The scrambled-start fit's starting drive and its best drive, replayed in the
LINEAR medium (same rotation and edges, no nonlinear terms) and in the nonlinear medium it
was fitted in (25x, flux + advection), on the fit's four 150 s evaluation draws.

Per medium and draw: the score of each drive, and how much the fit's change alters the
fluid and the scored observable (rms of the difference over rms of the starting drive's),
with the share of that difference's power below 0.1 Hz. The drives differ by the same
amount in both media, so a larger change in the nonlinear medium is the medium's own
doing; the same change in both says the size comes from where in frequency the drive
changed, which the observable's smoothing keeps."""
import os, sys
ROOT = "/home/user/CCFD"
sys.path[:0] = [os.path.join(ROOT, d) for d in ("core", "fit", "targets", "analysis", "viz")]
os.chdir(ROOT)
import numpy as np, torch
torch.set_num_threads(4)
import torch_fit, xspec, fc_score, torch_swe
from mesh_cache import load_cortex
from paths import RESULTS

REF, TAG = "nobp_sm6_s3_rot10_box", (sys.argv[1] if len(sys.argv) > 1 else "nl25_rot10_scr025")
c = load_cortex("fsaverage5", verbose=False)
ref = torch_fit.load_reference(REF)
t = fc_score.FCTarget(c, fc_path=ref["fc_path"], centre="double", verbose=False)
z = np.load(os.path.join(RESULTS, f"torchfit_{TAG}.npz"))
tau = z["scramble_tau"]
f_hz = np.asarray(ref["idx"], float) / (ref["ref_frames"] * ref["frame_s"])
media = {"linear": dict(amp=2e-4, nl_flux=0.0, nl_adv=0.0),
         "nonlinear 25x": dict(amp=5e-3, nl_flux=1.0, nl_adv=1.0)}


def lowshare(X, fs):
    X = np.asarray(X, np.float64); X = X - X.mean(0)
    P = (np.abs(np.fft.rfft(X, axis=0)) ** 2).mean(1)
    f = np.fft.rfftfreq(len(X), fs)
    return P[(f > 0) & (f < 0.1)].sum() / P[f > 0].sum()


for mname, kw in media.items():
    fit = torch_fit.Fit(ref, c, t, 150.0, device="cpu", **kw)
    G0 = torch_fit.warm_start(ref["S"], fit.dtype, fit.cdev).detach()
    G0 = G0 * torch.as_tensor(np.exp(-2j * np.pi * f_hz[:, None] * tau[None, :])[:, :, None], dtype=G0.dtype)
    G1 = torch.tensor(z["G"], dtype=G0.dtype)
    rows = []
    for sd in range(4):
        res = {}
        for nm, G in (("start", G0), ("fit", G1)):
            gen = torch.Generator(device=fit.cdev).manual_seed(10_000 + sd)
            with torch.no_grad():
                A = fit.drive(G, fit.eta(gen))
            Af = A.detach().cpu().numpy()[::fit.save] * fit.save
            base, cap = fit.run_fn(), {}
            if base is None:
                # linear medium: Fit.run_fn leaves it to numpy's integrator, which returns
                # no raw field; the torch path with the nonlinear terms off is the same
                # integrator (the two agree to 2e-7), and it hands the raw field back
                def base(d, nsteps, save, fit=fit):
                    with torch.no_grad():
                        F, _, _ = torch_swe.run(fit.sw, np.asarray(d.Aser[:nsteps]), np.asarray(d.P),
                                                fit.dt, fit.g, fit.Hf, save=save, chunk=0,
                                                decimate=fit.decimate)
                    return np.asarray(F.cpu().numpy(), np.float32), fit.dt

            def run_fn(d, nsteps, save, base=base, cap=cap):
                F, dt = base(d, nsteps, save)
                cap["F"] = F
                return F, dt
            r = xspec.score_realisation(c, t, fit.p, Af, save=fit.save, amp=fit.amp,
                                        profiles=ref["P"], kernel=fit.kern, band=ref["band"],
                                        frame_s=ref["frame_s"], segment=ref["segment"] or None,
                                        diagnostics=False, run_fn=run_fn, smooth=fit.Kscore)
            res[nm] = (r["sim"], np.asarray(cap["F"], np.float64)[t.burn:],
                       np.asarray(r["frames"], np.float64)[t.burn:])
        (s0, F0, O0), (s1, F1, O1) = res["start"], res["fit"]
        n = min(len(F0), len(F1))
        dF, dO = F1[:n] - F0[:n], O1[:n] - O0[:n]
        row = (s0, s1, dF.std() / F0[:n].std(), dO.std() / O0[:n].std(),
               lowshare(dO, ref["frame_s"]), lowshare(O0[:n], ref["frame_s"]))
        rows.append(row)
        print(f"  {mname:13} draw {sd}: start {s0:+.4f}, fit {s1:+.4f}; change: fluid {row[2]:.1%}, "
              f"observable {row[3]:.1%}; below 0.1 Hz: change {row[4]:.0%}, start observable {row[5]:.0%}",
              flush=True)
    R = np.array(rows)
    print(f"{mname:13} mean of 4: start {R[:,0].mean():+.4f} +- {R[:,0].std():.4f}, fit "
          f"{R[:,1].mean():+.4f} +- {R[:,1].std():.4f} (gain {np.mean(R[:,1]-R[:,0]):+.4f}); change: "
          f"fluid {R[:,2].mean():.1%}, observable {R[:,3].mean():.1%}; below 0.1 Hz: change "
          f"{R[:,4].mean():.0%}, start observable {R[:,5].mean():.0%}", flush=True)
print("LINEAR REPLAY DONE", flush=True)
