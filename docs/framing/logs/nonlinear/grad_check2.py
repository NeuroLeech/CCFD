"""Gradient check for the full drive G from a minimal (diag) or cold start, in the 10 s
rotation medium: on 2 fixed draws of L seconds, the objective, its gradient in G, and the
objective after a step of +-h along g/|g| (h relative to |G|). Usable if the measured slope
has the predicted sign and a similar size."""
import os, sys, time
ROOT = "/home/user/CCFD"
sys.path[:0] = [os.path.join(ROOT, d) for d in ("core", "fit", "targets", "analysis")]
os.chdir(ROOT)
import numpy as np, torch
import torch_fit, fc_score
from mesh_cache import load_cortex
ref = torch_fit.load_reference("nobp_sm6_s3_rot10_box")
c = load_cortex("fsaverage5", verbose=False)
t = fc_score.FCTarget(c, fc_path=ref["fc_path"], centre="double", verbose=False)
L = float(sys.argv[1])
for init in sys.argv[2].split(","):
    for mult in [int(v) for v in sys.argv[3].split(",")]:
        fit = torch_fit.Fit(ref, c, t, L, device="cpu", amp=2e-4 * mult, nl_flux=1.0, nl_adv=1.0)
        S = ref["S"]
        if init == "diag":
            pw = np.stack([np.sqrt(np.clip(np.real(np.diag(Sf)), 0, None)) for Sf in S])
            G0 = np.stack([np.diag(v) for v in pw]).astype(np.complex64)
        else:
            g0 = torch_fit.warm_start(S, fit.dtype, "cpu").detach().numpy()
            sc = np.sqrt(np.mean(np.abs(g0) ** 2))
            rng = np.random.default_rng(0)
            G0 = (sc * (rng.standard_normal(g0.shape) + 1j * rng.standard_normal(g0.shape)) / np.sqrt(2)).astype(np.complex64)
        etas = [fit.eta(torch.Generator(device="cpu").manual_seed(20000 + i)) for i in range(2)]
        G = torch.tensor(G0, requires_grad=True)
        t0 = time.time()
        obj = 0.0
        ok = True
        for e in etas:
            o = fit.score(G, e)
            if not torch.isfinite(o):
                ok = False; break
            (o / 2).backward(); obj += o.item() / 2
        if not ok:
            print(f"{init} x{mult} {L:.0f} s: the start already runs a draw dry", flush=True)
            continue
        g = G.grad.detach().numpy()
        gn = np.linalg.norm(g); d = g / gn; Gn = np.linalg.norm(G0)
        out = []
        for h in (0.003, 0.01, 0.03):
            vals = []
            for sgn in (+1, -1):
                with torch.no_grad():
                    Gs = torch.tensor(G0 + sgn * h * Gn * d)
                    vals.append(np.mean([fit.score(Gs, e).item() for e in etas]))
            fd = (vals[0] - vals[1]) / (2 * h * Gn)
            out.append(f"h {h:g}: {vals[1]:+.4f} / {vals[0]:+.4f}, slope {fd:+.3g}")
        print(f"{init} x{mult} {L:.0f} s: obj {obj:+.4f}, predicted slope {gn:.3g}; " + "; ".join(out)
              + f"  [{time.time()-t0:.0f}s]", flush=True)
