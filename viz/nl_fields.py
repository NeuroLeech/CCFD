"""The linear and the nonlinear field side by side at the same moments of the same draw.

Two comparisons: the common starting input run with the nonlinear terms off and on, and each
torch_fit run's fitted input in the medium it was fitted in. Writes stills, a clip of the second
comparison, and how far apart the fields are.

  python viz/nl_fields.py --ref grclip100_nolag --nl g15_nl --lin g15_lin --amp 3e-3 --ld 100 --name 15x
"""
import _path  # noqa: F401  - puts the sibling code folders on sys.path
import argparse, os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.tri import Triangulation

from mesh_cache import load_cortex
from paths import RESULTS, ROOT
from render_regimes import _proj
import bandpass, fc_score, surface_smooth, torch_fit, units
from nl_swap import last_dump


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for k in ("ref", "nl", "lin", "name"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--amp", type=float, default=3e-3)
    ap.add_argument("--ld", type=float, default=None)
    ap.add_argument("--speed", type=int, default=1)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--start-s", type=float, default=300.0, dest="start_s")
    ap.add_argument("--clip-s", type=float, default=15.0, dest="clip_s")
    a = ap.parse_args()
    ref = torch_fit.load_reference(a.ref)
    c = load_cortex("fsaverage5", verbose=False)
    t = fc_score.FCTarget(c, fc_path=ref["fc_path"], centre="double", verbose=False)
    fit = torch_fit.Fit(ref, c, t, 577.0, device="cpu", amp=a.amp, nl_flux=1.0, nl_adv=1.0, Ld=a.ld,
                        speed=a.speed, engine="c")
    start = torch_fit.warm_start(ref["S"], fit.dtype, "cpu").detach()
    F = {}
    for key, tag, on in (("start input, linear", None, 0.0), ("start input, nonlinear", None, 1.0),
                         ("linear fit", a.lin, 0.0), ("nonlinear fit", a.nl, 1.0)):
        G = start
        fit.init_medium(0.0, coef_lim=0.45)
        if tag:
            z = np.load(last_dump(tag)); G = torch.tensor(z["G"], dtype=torch.complex64)
            torch_fit.restore_medium(fit, z)
        fit.sw.nl_flux = fit.sw.nl_adv = on
        with torch.no_grad():
            A = fit.drive(G, fit.eta(torch.Generator().manual_seed(10_000 + a.seed)))
            F[key] = fit.integrate(fit.sw, A, fit.Pt, fit.dt, fit.g, fit.apply_medium(), save=fit.save,
                                   decimate=fit.decimate)[0].numpy()

    def obs(X):
        X = units.smooth_frames(X, fit.kern)
        if ref["band"] is not None:
            X = bandpass.apply(X, ref["frame_s"], *ref["band"])
        return X if fit.Kscore is None else surface_smooth.smooth(X, fit.Kscore)
    out = open(os.path.join(ROOT, f"docs/framing/sessions/logs/2/fields_{a.name}.txt"), "w")
    for x, y in (("start input, linear", "start input, nonlinear"), ("linear fit", "nonlinear fit")):
        for nm, g in (("field", lambda X: X), ("scored observable", obs)):
            p, q = np.asarray(g(F[x])[50:], np.float64), np.asarray(g(F[y])[50:], np.float64)
            p, q = p - p.mean(0), q - q.mean(0)
            s = (f"{x} against {y}, {nm}: correlation {(p * q).sum() / np.sqrt((p ** 2).sum() * (q ** 2).sum()):+.3f}, "
                 f"|difference| / |linear| {np.linalg.norm(q - p) / np.linalg.norm(p):.3f}, "
                 f"nonlinear amplitude / linear {np.linalg.norm(q) / np.linalg.norm(p):.2f}")
            print(s); out.write(s + "\n")

    fs, proj = ref["frame_s"], _proj(c.V, c.F)
    i0 = int(a.start_s / fs)
    tris = [(Triangulation(xy[:, 0], xy[:, 1], c.F[vis[c.F].all(1)])) for xy, vis, _ in proj]
    figs = os.path.join(ROOT, "docs/figures/sessions/2")
    lim = float(np.percentile(np.abs(F["linear fit"][i0:i0 + 100]), 99))
    keys = list(F)
    times = [i0 + int(round(s / fs)) for s in (0, 2, 4, 6)]
    fig, ax = plt.subplots(4, 4, figsize=(11, 8.2))
    for r, k in enumerate(keys):
        for j, i in enumerate(times):
            im = ax[r, j].tripcolor(tris[0], F[k][i], shading="gouraud", cmap="RdBu_r", vmin=-lim, vmax=lim,
                                    rasterized=True)
            ax[r, j].set_aspect("equal"); ax[r, j].axis("off")
            if r == 0:
                ax[r, j].set_title(f"{i * fs:.1f} s", color="#666666", fontsize=9)
        ax[r, 0].text(-0.05, 0.5, k.replace(", ", ",\n"), transform=ax[r, 0].transAxes, rotation=90, ha="center",
                      va="center", fontsize=9, color="#191919")
    cb = fig.colorbar(im, ax=ax, shrink=0.4, pad=0.02); cb.outline.set_visible(False)
    cb.set_label(f"depth h (model units; resting depth {fit.Hf.min():.1f}-{fit.Hf.max():.1f})", color="#666666")
    fig.savefig(os.path.join(figs, f"fields_{a.name}.png"), dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(2, 3, figsize=(10, 6), facecolor="white")
    arts = []
    for r, k in enumerate(("linear fit", "nonlinear fit")):
        for j, tr in enumerate(tris):
            arts.append((ax[r, j].tripcolor(tr, F[k][i0], shading="gouraud", cmap="RdBu_r", vmin=-lim, vmax=lim), k))
            ax[r, j].set_aspect("equal"); ax[r, j].axis("off")
        ax[r, 0].set_title(k, loc="left", fontsize=11)
    lab = fig.text(0.5, 0.02, "", ha="center")
    w = FFMpegWriter(fps=20, bitrate=1500)
    with w.saving(fig, os.path.join(figs, f"fields_{a.name}.mp4"), 90):
        for i in range(i0, i0 + int(a.clip_s / fs)):
            for im, k in arts:
                im.set_array(F[k][i])
            lab.set_text(f"{i * fs:.1f} s of the same draw; field depth h, shared colour scale; 3.2x real time")
            w.grab_frame()


if __name__ == "__main__":
    main()
