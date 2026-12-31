"""Real against simulated FC for one solve: the full set of comparison figures.

  python viz/real_vs_sim.py --tag nobp_sm6_s3_box [--label "uniform medium"] [--out DIR]

Needs results/xspec_<tag>.npz and results/frames_<tag>.npy (best_fit's first draw). Writes
  <tag>_edges.png       real against simulated FC over vertex pairs and parcel pairs
  <tag>_mean_fc.png     mean FC per vertex: scatter and the two maps
  <tag>_gradients.png   five FC gradients: real, simulated, simulated after alignment
  <tag>_gradient_match.png  the gradient match before and after, with the timing-only control
  <tag>_seeds.png       seed maps
  <tag>_distance.png    fit, and FC itself, against connection distance
  <tag>_numbers.json    every number the figures carry

"Uncentred" is the Spearman FC as it is. "Double-centred" has every row and column mean
removed, on both sides, and is what the fit is scored on; it sets mean FC per vertex to zero,
so mean FC and the gradients use the uncentred matrices.

The timing-only control (interplay.control_drive "timing") keeps every input's power and the
size of its coherence with every other input, and randomises their relative phases. It is run
through the same medium for the same length and passes through the same alignment.
"""
import _path  # noqa: F401
import os, json, argparse
import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.tri import Triangulation

from mesh_cache import load_cortex
from paths import ROOT, RESULTS, CACHE
import fc_score
from gradients import gradients as embed
from render_regimes import _proj, VIEWS

INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
REAL, SIM, CTRL = "#666666", "#257de0", "#f47230"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#0f4a96", "#338ced", "#9dc8f7", "#efefef", "#f7b3a8", "#ec4647", "#9a1f22"])
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.facecolor": "white"})
NG = 5


def dc(M):
    return fc_score.double_centre(np.array(M, np.float32))


def model_fc(t, frames):
    Z, _ = t.model_z(np.asarray(frames))
    M = (Z @ Z.T) / Z.shape[1]
    np.clip(M, -1, 1, out=M)
    np.fill_diagonal(M, 1.0)
    return M.astype(np.float32)


def row_mean(M):
    return (M.sum(1, dtype=np.float64) - np.diag(M)) / (len(M) - 1)


def control_job(job):
    """The timing-only control's frames, simulated as best_fit simulates the fitted drive."""
    tag, seed = job
    path = os.path.join(RESULTS, f"frames_{tag}_timing{seed}.npy")
    if os.path.exists(path):
        return path
    import xspec, bo_step, units, timescale, surface_smooth, interplay
    c = load_cortex("fsaverage5", verbose=False)
    z = np.load(os.path.join(RESULTS, f"xspec_{tag}.npz"), allow_pickle=True)
    t = fc_score.FCTarget(c, fc_path=os.path.join(ROOT, str(z["fc_path"])), centre="double", verbose=False)
    p, save, _ = bo_step.unpack(np.array(z["x"], float), c)
    p["map_clip"], p["decimate"] = str(z["map_clip"]), str(z["decimate"])
    run = interplay.control_drive(dict(S=xspec.load_S(z), name=tag), "timing", seed)
    A = xspec.realise(run["S"], z["idx"], int(z["realise_frames"]), ref_frames=int(z["ref_frames"]), seed=1000)
    kern = units.smoothing_kernel(timescale.bold_fwhm_frames(float(z["frame_s"])))
    r = xspec.score_realisation(c, t, p, A, save=save, profiles=z["profiles"], kernel=kern, diagnostics=False,
                                smooth=surface_smooth.smoothing_matrix(c, float(z["smooth_fwhm"])))
    np.save(path, r["frames"])
    return path


def controls(tag, seeds):
    import multiprocessing as mp
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
    with mp.get_context("spawn").Pool(min(3, len(seeds))) as pool:
        out = pool.map(control_job, [(tag, s) for s in seeds])
    os.environ.pop("OMP_NUM_THREADS"); os.environ.pop("OPENBLAS_NUM_THREADS")
    return out


def cached_gradients(name, M):
    f = os.path.join(CACHE, f"rvs_grad_{name}.npy")
    if not os.path.exists(f):
        np.save(f, embed(M, n_comp=NG)[0])
    return np.load(f)


def align(real, sim):
    """Sign-match, then rotate (orthogonal Procrustes) the simulated set onto the real one.
    -> (before, after, r before, r after), columns centred to unit norm."""
    n = lambda G: (G - G.mean(0)) / np.linalg.norm(G - G.mean(0), axis=0)
    R, S = n(real), n(sim)
    r0 = (R * S).sum(0)
    S = S * np.where(r0 < 0, -1, 1)
    Q, _ = orthogonal_procrustes(S, R)
    B = n(S @ Q)
    return S, B, np.abs(r0), (R * B).sum(0)


class Surf:
    def __init__(self, c, cols):
        self.c, self.cols = c, cols
        self.proj = _proj(c.V, c.F, VIEWS[:2])

    def draw(self, axes, vals, cmap, lims, mark=None):
        full = np.zeros(self.c.nV); full[self.cols] = vals
        gap = np.setdiff1d(np.arange(self.c.nV), self.cols)
        if len(gap):                                # the few vertices the target lacks
            d = ((self.c.V[gap][:, None] - self.c.V[self.cols][None]) ** 2).sum(-1)
            full[gap] = np.asarray(vals)[d.argmin(1)]
        for ax, (xy, vis, nm) in zip(axes, self.proj):
            tri = Triangulation(xy[:, 0], xy[:, 1], self.c.F[vis[self.c.F].all(1)])
            im = ax.tripcolor(tri, full, shading="gouraud", cmap=cmap, vmin=lims[0], vmax=lims[1], rasterized=True)
            if mark is not None and vis[mark]:
                ax.plot(*xy[mark], "o", ms=7, mfc="none", mec=INK, mew=1.4)
            ax.set_aspect("equal"); ax.axis("off")
        return im


def density(ax, x, y, title, fig):
    hb = ax.hexbin(x, y, gridsize=80, bins="log", cmap=BLUES, mincnt=1, linewidths=0)
    lim = [min(x.min(), y.min()), max(x.max(), y.max())]
    ax.plot(lim, lim, color=INK2, lw=1, ls="--", label="equal")
    q = np.quantile(x, np.linspace(0, 1, 21))
    b = np.clip(np.searchsorted(q, x, side="right") - 1, 0, 19)
    ax.plot([x[b == k].mean() for k in range(20)], [y[b == k].mean() for k in range(20)], "o-", color=CTRL,
            ms=4, lw=1.6, label="mean of simulated,\n20 equal-count bins")
    r = dict(n=int(len(x)), pearson=float(np.corrcoef(x, y)[0, 1]), spearman=float(spearmanr(x, y).statistic),
             slope=float(np.polyfit(x, y, 1)[0]), sd_real=float(x.std()), sd_sim=float(y.std()))
    ax.set_title(f"{title}\n{len(x):,} pairs; Spearman {r['spearman']:.3f}, Pearson {r['pearson']:.3f}", loc="left", fontsize=9)
    ax.set_xlabel("real FC"); ax.set_ylabel("simulated FC")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.colorbar(hb, ax=ax, shrink=.8, label="pairs per hexagon")
    return r


def geodesic(c, cols):
    """Distances (mm) along mesh edges on the midthickness surface, between FC vertices."""
    f = os.path.join(CACHE, "rvs_geodesic.npy")
    if not os.path.exists(f):
        import surface_smooth
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra
        V = surface_smooth.midthickness()[0][np.asarray(c.old)]
        E = c.edges
        L = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
        G = coo_matrix((L, (E[:, 0], E[:, 1])), shape=(c.nV, c.nV)).tocsr()
        np.save(f, dijkstra(G, directed=False, indices=cols)[:, cols].astype(np.float32))
    return np.load(f, mmap_mode="r")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs/figures/sessions/1"))
    ap.add_argument("--seeds", type=int, nargs="*", default=[1, 8, 24, 150, 65], help="Glasser parcel ids")
    ap.add_argument("--controls", type=int, nargs="*", default=[0, 1, 2], help="timing-only control seeds")
    a = ap.parse_args()
    lab = a.label or a.tag
    os.makedirs(a.out, exist_ok=True)
    save = lambda fig, nm: (fig.savefig(os.path.join(a.out, f"{a.tag}_{nm}.png"), dpi=170, bbox_inches="tight"),
                            plt.close(fig), print(f"  wrote {a.tag}_{nm}.png", flush=True))
    out = dict(tag=a.tag, label=lab, draw="best_fit's first draw (577 s)")

    c = load_cortex("fsaverage5", verbose=False)
    z = np.load(os.path.join(RESULTS, f"xspec_{a.tag}.npz"), allow_pickle=True)
    t = fc_score.FCTarget(c, fc_path=os.path.join(ROOT, str(z["fc_path"])), centre="none", verbose=False)
    ctrl = controls(a.tag, a.controls) if a.controls else []
    surf = Surf(c, t.cols)
    E = np.asarray(t.target_fc(), np.float32).copy(); np.fill_diagonal(E, 1.0)
    M = model_fc(t, np.load(os.path.join(RESULTS, f"frames_{a.tag}.npy")))
    Ec, Mc = dc(E), dc(M)

    # 1. edges
    plab = np.asarray(c.lab)[t.cols]
    ids = np.array([p for p in np.unique(plab) if p > 0])
    W = np.stack([(plab == p) / (plab == p).sum() for p in ids]).astype(np.float32)
    iu = np.triu_indices(len(ids), 1)
    fig, ax = plt.subplots(2, 2, figsize=(10.5, 9.2))
    for r, (nm, X, Y) in enumerate((("double-centred", Ec, Mc), ("uncentred", E, M))):
        out[f"edges_{nm}"] = density(ax[r, 0], X[t.i, t.j].astype(float), Y[t.i, t.j].astype(float),
                                     f"Vertex pairs, {nm}", fig)
        out[f"parcels_{nm}"] = density(ax[r, 1], (W @ X @ W.T)[iu].astype(float), (W @ Y @ W.T)[iu].astype(float),
                                       f"Parcel pairs, {nm}", fig)
    fig.suptitle(f"Real against simulated FC: {lab}", x=.02, ha="left", fontsize=12)
    fig.tight_layout(); save(fig, "edges")

    # 2. mean FC per vertex
    me, mm = row_mean(E), row_mean(M)
    out["mean_fc"] = dict(pearson=float(np.corrcoef(me, mm)[0, 1]), spearman=float(spearmanr(me, mm).statistic),
                          real_mean=float(me.mean()), real_sd=float(me.std()), sim_mean=float(mm.mean()), sim_sd=float(mm.std()))
    fig = plt.figure(figsize=(12, 4.6)); gs = fig.add_gridspec(2, 5, width_ratios=[1.9, .35, 1, 1, .06])
    ax = fig.add_subplot(gs[:, 0])
    ax.scatter(me, mm, s=4, color=SIM, alpha=.25, lw=0)
    ax.set_xlabel("real mean FC per vertex (uncentred)"); ax.set_ylabel("simulated mean FC per vertex (uncentred)")
    ax.set_title(f"{len(me):,} vertices; Spearman {out['mean_fc']['spearman']:.3f}, Pearson {out['mean_fc']['pearson']:.3f}",
                 loc="left", fontsize=9)
    for r, (nm, v) in enumerate((("real", me), ("simulated", mm))):
        axs = [fig.add_subplot(gs[r, 2 + k]) for k in range(2)]
        im = surf.draw(axs, v, BLUES, np.percentile(v, [2, 98]))
        axs[0].set_title(nm, loc="left", fontsize=10)
        fig.colorbar(im, cax=fig.add_subplot(gs[r, 4]), label="mean FC")
    fig.suptitle(f"Mean FC per vertex: {lab} (each map on its own 2nd-98th percentile scale)", x=.08, ha="left", fontsize=12)
    save(fig, "mean_fc")

    # 3. seed maps
    fig, ax = plt.subplots(len(a.seeds), 4, figsize=(10, 2.1 * len(a.seeds)))
    out["seeds"] = {}
    for r, p in enumerate(a.seeds):
        k = np.flatnonzero(plab == p); v = c.V[t.cols[k]]
        s = int(k[((v - v.mean(0)) ** 2).sum(1).argmin()])
        nm = str(c.names[p]).replace("_ROI", "").replace("L_", "")
        rr = float(spearmanr(np.delete(Ec[s], s), np.delete(Mc[s], s)).statistic)
        out["seeds"][nm] = rr
        for j, (w, X) in enumerate((("real", Ec), ("simulated", Mc))):
            v = X[s].copy(); v[s] = np.delete(v, s).max()
            l = np.percentile(np.abs(v), 97)
            surf.draw(ax[r, 2 * j:2 * j + 2], v, DIV, (-l, l), mark=int(t.cols[s]))
            ax[r, 2 * j].set_title(f"seed {nm}, {w} (±{l:.2f})" + (f"; Spearman {rr:.2f}" if j else ""), loc="left", fontsize=9)
    fig.suptitle(f"Seed maps, double-centred FC: {lab} (circle: seed vertex)", x=.1, y=.93, ha="left", fontsize=12)
    save(fig, "seeds")

    # 4. distance
    D = geodesic(c, t.cols)
    d, x, y = np.asarray(D[t.i, t.j]), Ec[t.i, t.j], Mc[t.i, t.j]
    b = np.array([0, 10, 20, 30, 40, 60, 80, 100, 120, 140, 160, 180, 200, 230])
    rows = []
    for lo, hi in zip(b[:-1], b[1:]):
        m = (d >= lo) & (d < hi)
        if m.sum() > 500:
            rows.append(dict(lo=int(lo), hi=int(hi), mid=float(d[m].mean()), n=int(m.sum()),
                             spearman=float(spearmanr(x[m], y[m]).statistic), real=float(x[m].mean()), sim=float(y[m].mean())))
    out["distance"] = rows
    q = lambda k: [w[k] for w in rows]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ax[0].plot(q("mid"), q("spearman"), "o-", color=SIM, lw=2, ms=6)
    ax[0].axhline(out["edges_double-centred"]["spearman"], color=INK2, ls="--", lw=1)
    ax[0].text(rows[-1]["mid"], out["edges_double-centred"]["spearman"], "all pairs together", ha="right", va="bottom", color=INK2, fontsize=8)
    ax[0].set_ylim(0, 1); ax[0].set_ylabel("Spearman, real against simulated,\nwithin distance bin")
    ax[1].axhline(0, color=GRID, lw=1)
    ax[1].plot(q("mid"), q("real"), "o-", color=REAL, lw=2, ms=6, label="real")
    ax[1].plot(q("mid"), q("sim"), "o-", color=SIM, lw=2, ms=6, label="simulated")
    ax[1].legend(frameon=False); ax[1].set_ylabel("mean FC in bin (double-centred)")
    for w in ax:
        w.set_xlabel("distance between vertices (mm, along the cortical surface)"); w.grid(axis="y", color=GRID, lw=.6)
    fig.suptitle(f"Fit against connection distance: {lab}", x=.02, ha="left", fontsize=12)
    fig.tight_layout(); save(fig, "distance")
    del Ec, Mc, D

    # 5. gradients
    ge = cached_gradients("real", E); del E
    stamp = f"{a.tag}_{os.path.getmtime(os.path.join(RESULTS, f'frames_{a.tag}.npy')):.0f}"
    gm = cached_gradients(stamp, M); del M
    B, A, r0, r1 = align(ge, gm)
    cr = []
    for s, f in zip(a.controls, ctrl):
        Mx = model_fc(t, np.load(f))
        _, _, q0, q1 = align(ge, cached_gradients(f"{stamp}_timing{s}", Mx)); del Mx
        cr.append((q0, q1))
    out["gradients"] = dict(before=r0.tolist(), after=r1.tolist(), control_before=[v[0].tolist() for v in cr],
                            control_after=[v[1].tolist() for v in cr])
    R = (ge - ge.mean(0)) / np.linalg.norm(ge - ge.mean(0), axis=0)
    fig, ax = plt.subplots(NG, 6, figsize=(14, 2.05 * NG))
    for g in range(NG):
        for j, (nm, G) in enumerate((("real", R), ("simulated, as computed", B), ("simulated, aligned", A))):
            l = np.percentile(np.abs(G[:, g]), 98)
            surf.draw(ax[g, 2 * j:2 * j + 2], G[:, g], DIV, (-l, l))
            ax[g, 2 * j].set_title(f"G{g + 1} {nm}" + ("" if j == 0 else f", r = {(r0 if j == 1 else r1)[g]:.2f}"), loc="left", fontsize=9)
    fig.suptitle(f"FC gradients (uncentred FC): {lab}", x=.12, y=.93, ha="left", fontsize=12)
    save(fig, "gradients")

    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for k, (w, nm, v) in enumerate(zip(ax, ("before alignment (same order, sign matched)", "after Procrustes alignment"), (r0, r1))):
        x = np.arange(NG)
        w.plot(x - .1, v, "o", ms=9, color=SIM, label="fitted input")
        for s, q in enumerate(cr):
            w.plot(x + .1, q[k], "o", ms=6, color=CTRL, mec="white", mew=.8, label="timing-only control" if s == 0 else None)
        w.set_xticks(x, [f"G{g + 1}" for g in x]); w.set_ylim(0, 1); w.grid(axis="y", color=GRID, lw=.6)
        w.set_title(nm, loc="left", fontsize=9)
    ax[0].set_ylabel("|r| with the real gradient"); ax[1].legend(frameon=False, loc="lower left")
    fig.suptitle(f"Gradient match: {lab}", x=.02, ha="left", fontsize=12)
    fig.tight_layout(); save(fig, "gradient_match")
    json.dump(out, open(os.path.join(a.out, f"{a.tag}_numbers.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "distance"}, indent=1))


if __name__ == "__main__":
    main()
