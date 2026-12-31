"""Do draws the C stepper stops as dry (H + h < 0 somewhere) also blow up in torch_swe?
The linear input at three strengths, 577 s, one draw."""
import os, sys
ROOT = "/home/user/CCFD"
sys.path[:0] = [os.path.join(ROOT, d) for d in ("core", "fit", "targets", "analysis")]
import numpy as np, torch, torch_fit, fc_score, cpu_swe, torch_swe
from mesh_cache import load_cortex
torch.set_num_threads(1)
ref = torch_fit.load_reference("grclip100_nolag"); c = load_cortex("fsaverage5", verbose=False)
t = fc_score.FCTarget(c, fc_path=ref["fc_path"], centre="double", verbose=False)
fit = torch_fit.Fit(ref, c, t, 577.0, device="cpu", nl_flux=1., nl_adv=1., Ld=100., engine="c")
G = torch_fit.warm_start(ref["S"], fit.dtype, "cpu").detach()
for amp in (3e-3, 4e-3, 5e-3):
    fit.amp = amp
    with torch.no_grad():
        A = fit.drive(G, fit.eta(torch.Generator().manual_seed(10_100)))
        a = (fit.sw, A, fit.Pt, fit.dt, fit.g, fit.Hf)
        cpu_swe.run(*a, save=4); lo = cpu_swe.LAST["shallowest"]
        F = torch_swe.run(*a, save=4)[0].numpy()
    ok = np.isfinite(F).all(1); H = fit.Hf
    low = np.nanmin(1 + F[ok] / H)
    print(f"strength {amp:g}: C {'stops, dry' if lo < 0 else f'shallowest (H+h)/H {lo:.2f}'}; torch "
          f"{'finite throughout' if ok.all() else f'not finite from frame {ok.argmin()} of {len(ok)}'}, "
          f"lowest (H+h)/H in finite frames {low:.2f}", flush=True)
