"""Demonstrations: what structured input can do to waves on the cortical sheet.

Simple, hand-built drives, each making one point. Nothing here is fitted. Every picture is
the steady state of the uniform 3x medium (decay 8.33 s) driven at one frequency by a few
of the 100 ascending input pieces, each with a chosen strength and timing. The fields are
exact sums of each piece's own wave (`waves.transfer_fields`, checked against direct runs in
tests/test_waves.py), so nothing is approximated beyond the medium itself.

  two       two inputs: their relative timing decides where their waves add and where they
            cancel
  near      ten inputs round one patch of S1: their timing alone (at equal strength), or
            their strength alone (all in step), sends the energy through the patch up the
            strip, down it, or outward
  far       the inputs on the lateral surface, all at equal strength: their timing alone
            puts a hot spot on a chosen patch far from any input, or on another one, or
            nowhere
  both      the same lateral inputs aimed at a patch near them, at one far from them, and at
            both at once (the two aims added together): what doing two jobs costs each, and
            what it does to the look of the input
  opposite  the same inputs aimed at two patches close together: both peaking at once, or one
            peaking while the other troughs
  sequence  aiming at one target, at two, at six, at an opposite-sign pair, and then
            the fitted input of the reference solve (the one thing here that is fitted)
  slowfast  every input at equal strength and the same timing: their waves add up at slow
            frequencies and largely cancel at fast ones

Each writes a still to docs/figures/demos/ and, unless --no-anim, a one-cycle animation of
the field itself (no filtering) to results/videos/ (`both` and
`opposite`: to docs/figures/sessions/4/).

  python viz/demo_steering.py two
  python viz/demo_steering.py near --hz 0.25
"""
import _path  # noqa: F401  - puts the sibling code folders on sys.path
import os, argparse
import numpy as np

from paths import RESULTS
import waves, interplay
import render_steering as rs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGDIR = os.path.join(ROOT, "docs", "figures", "demos")
VIDDIR = os.path.join(RESULTS, "videos")
INK, MUTED, BG = rs.INK, rs.MUTED, rs.BG
NET = rs.NET
AMP = ("#f0efec", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e")   # one hue, light->dark
DIVERGING = rs.DIVERGING


class Ctx:
    """The medium, its per-piece waves at the grid frequencies, and the lateral view."""

    def __init__(self, tag):
        from mesh_cache import load_cortex
        from matplotlib.tri import Triangulation
        self.c = c = load_cortex("fsaverage5", verbose=False)
        self.run = run = waves.load_run(c, tag)
        self.S = S = waves.Surface(c)
        hzb = run["idx"] / run["ref_frames"] / run["frame_s"]
        grid = np.unique([int(np.argmin(np.abs(np.log(hzb / f))))
                          for f in np.geomspace(0.005, 0.5, 14)])
        self.hz_all = hzb[grid]
        self.H, self.U, self.depth = waves.transfer_fields(c, run, self.hz_all, velocity=True)
        self.lab = np.asarray(run["labels"])
        self.tags = [str(t) for t in run["tags"]]
        self.K = len(self.tags)
        self.P = np.asarray(run["profiles"], np.float32)
        self.area, self.nrm = np.asarray(c.A), np.asarray(c.m.vertex_normal)
        self.right, self.up, self.eye = rs.view_basis()
        self.R2 = np.c_[self.right, self.up]
        self.xy = np.c_[S.V @ self.right, S.V @ self.up]
        self.vis = (self.nrm @ self.eye) > -0.1
        keep = self.vis[c.F].all(1)
        self.Fk = c.F[keep]
        self.tri = Triangulation(self.xy[:, 0], self.xy[:, 1], c.F[keep])
        self.polys = self.xy[self.Fk]
        self.D, self.cen, _ = interplay.geometry(c, S, run["labels"], self.K)
        self.facing = np.array([float(self.nrm[self.lab == k].mean(0) @ self.eye)
                                for k in range(self.K)])
        self.dterr = S.distance_from(np.flatnonzero(self.lab >= 0))

    def at(self, hz):
        fi = int(np.argmin(np.abs(np.log(self.hz_all / hz))))
        return fi, float(self.hz_all[fi])

    def field(self, fi, z):
        """Depth h, velocity u, energy flux F and input q under the drive z (K,)."""
        h = self.H[fi] @ z
        u = np.einsum("vck,k->vc", self.U[fi], z)
        F = self.depth[:, None] * 0.5 * np.real(np.conj(h)[:, None] * u)
        return dict(z=z, h=h, F=F, q=z @ self.P)

    def patch(self, q, radius=10.0, ax=None):
        ax = np.array([0.0, 0.0, 1.0]) if ax is None else ax
        return rs._patch(self.S, self.c, int(q), radius, ax)


# ------------------------------------------------------------------ drawing
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def surface(ctx, ax, rgb):
    from matplotlib.collections import PolyCollection
    fc = rgb[ctx.Fk].mean(1)
    ax.add_collection(PolyCollection(ctx.polys, facecolors=fc, edgecolors=fc, linewidths=0.2))


def frame_axes(ctx, ax, pieces=(), patches=(), territory=True, window=None):
    if territory:
        ax.tricontour(ctx.tri, (ctx.lab >= 0).astype(float), levels=[0.5], colors=MUTED,
                      linewidths=0.5)
    if len(pieces):
        ax.tricontour(ctx.tri, np.isin(ctx.lab, pieces).astype(float), levels=[0.5],
                      colors=INK, linewidths=1.4)
    for P in patches:
        ax.tricontour(ctx.tri, P["euc"], levels=[10.0], colors=INK, linewidths=1.8)
    if window is None:
        ax.set_xlim(ctx.xy[ctx.vis, 0].min(), ctx.xy[ctx.vis, 0].max())
        ax.set_ylim(ctx.xy[ctx.vis, 1].min(), ctx.xy[ctx.vis, 1].max())
    else:                                        # (centre xy, half-width mm)
        (cx, cy), w = window
        ax.set_xlim(cx - w, cx + w); ax.set_ylim(cy - w, cy + w)
    ax.set_aspect("equal"); ax.axis("off")


def name_patches(ctx, ax, patches, names):
    for P, nm in zip(patches, names):
        p0 = P["centre"] @ ctx.R2
        inside = len(nm) == 1                    # a number fits in the circle
        ax.text(p0[0], p0[1] - (0 if inside else 12), nm, ha="center",
                va="center" if inside else "top", fontsize=10, color=INK, fontweight="bold")


def draw_timing(ctx, ax, md, om, pieces, window=None):
    """Inputs: hue = when each place is driven hardest within the cycle."""
    import cmocean
    T = 2 * np.pi / om
    q = md["q"]
    tin = (-np.angle(q) / om) % T
    a = np.abs(q) / max(np.percentile(np.abs(q)[np.isin(ctx.lab, pieces)], 95), 1e-30)
    surface(ctx, ax, rs.faded(cmocean.cm.phase(tin / T), np.where(np.isin(ctx.lab, pieces), a, 0)))
    frame_axes(ctx, ax, pieces, window=window)


def draw_amp(ctx, ax, md, scale, pieces=(), patches=()):
    """Wave amplitude, one hue light to dark, on a shared scale."""
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("amp", AMP)
    surface(ctx, ax, cm(np.clip(np.abs(md["h"]) / scale, 0, 1)))
    frame_axes(ctx, ax, pieces, patches)


def draw_frac(ctx, ax, fi, md, pieces=(), patches=(), window=None):
    """How much of the inputs' waves survives at each place: |sum of the waves| over the sum
    of their sizes (1 = they all arrive in step and add up, 0 = they cancel completely)."""
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("amp", AMP)
    g = np.abs(md["h"]) / np.maximum(np.abs(ctx.H[fi]) @ np.abs(md["z"]), 1e-30)
    surface(ctx, ax, cm(np.clip(g, 0, 1)))
    frame_axes(ctx, ax, pieces, patches, window=window)
    return g


def draw_peak(ctx, ax, md, om, scale, P, pieces=(), window=None):
    """Wave: hue = when it peaks, faded where it is small; arrows = energy flow near P."""
    import cmocean
    T = 2 * np.pi / om
    th = (-np.angle(md["h"]) / om) % T
    surface(ctx, ax, rs.faded(cmocean.cm.phase(th / T), np.abs(md["h"]) / scale))
    frame_axes(ctx, ax, pieces, [P], window=window)
    near = np.flatnonzero((P["dist"] < 32) & ctx.vis)
    pick, taken = [], np.zeros(len(near), bool)
    for i in np.argsort(P["dist"][near]):
        if not taken[i]:
            pick.append(near[i])
            taken |= np.linalg.norm(ctx.S.V[near] - ctx.S.V[near[i]], axis=1) < 7.0
    pick = np.array(pick)
    d2 = md["F"][pick] @ ctx.R2
    sc = 9.0 / max(np.percentile(np.linalg.norm(d2, axis=1), 95), 1e-30)
    ax.quiver(ctx.xy[pick, 0], ctx.xy[pick, 1], d2[:, 0] * sc, d2[:, 1] * sc, angles="xy",
              scale_units="xy", scale=1, width=0.0045, headwidth=3.5, color=INK, alpha=0.8)
    nf = md["F"][P["pv"]] * ctx.area[P["pv"], None]
    if np.linalg.norm(nf.sum(0)) / max(np.linalg.norm(nf, axis=1).sum(), 1e-30) > 0.25:
        v = nf.sum(0) @ ctx.R2
        p0 = P["centre"] @ ctx.R2
        ax.annotate("", p0 + 22 * v / np.linalg.norm(v), p0,
                    arrowprops=dict(arrowstyle="-|>", lw=3.2, color=NET))


def wheel(fig, rect, T):
    import cmocean
    lax = fig.add_axes(rect, projection="polar")
    th = np.linspace(0, 2 * np.pi, 361)
    lax.scatter(th, np.ones_like(th), c=cmocean.cm.phase(th / (2 * np.pi)), s=30)
    lax.set_theta_zero_location("N"); lax.set_theta_direction(-1)
    lax.set_yticks([]); lax.set_ylim(0, 1.2)
    tk = np.linspace(0, T, 5)[:-1]
    lax.set_xticks(2 * np.pi * tk / T)
    lax.set_xticklabels([f"{v:.1f} s" for v in tk], fontsize=7, color=INK)
    lax.spines["polar"].set_visible(False)
    lax.set_title(f"when, within the\n{T:.1f} s cycle", fontsize=8, color=INK, pad=8)


def animate(ctx, cells, hz, out, title, frames=36, fps=12, ncol=None, names=None):
    """One cycle of the field itself: blue below rest, red above. cells: (title, md, kind,
    scale, pieces, patches) with kind 'input' or 'wave'. names: text written over each patch."""
    plt = _plt()
    from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    div = LinearSegmentedColormap.from_list("d", DIVERGING)
    T, om = 1.0 / hz, 2 * np.pi * hz
    ncol = ncol or min(4, len(cells))
    nrow = int(np.ceil(len(cells) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.9 * nrow + 0.6), facecolor="white",
                            squeeze=False)
    fig.subplots_adjust(hspace=0.45, wspace=0.05, top=1 - 1.5 / (3.9 * nrow + 0.6), bottom=0.05)
    arts = []
    for ax, cell in zip(axs.ravel(), cells):
        ttl, md, kind, sc, pieces, patches = cell[:6]
        window = cell[6] if len(cell) > 6 else None
        vals = md["q"] if kind == "input" else md["h"]
        tp = ax.tripcolor(ctx.tri, np.zeros(ctx.c.nV), cmap=div, norm=TwoSlopeNorm(0, -sc, sc),
                          shading="gouraud", rasterized=True)
        frame_axes(ctx, ax, pieces, patches, window=window)
        if names:
            name_patches(ctx, ax, patches, names)
        ax.set_title(ttl, fontsize=9, color=INK)
        arts.append((tp, vals, kind == "input"))
    for ax in axs.ravel()[len(cells):]:
        ax.axis("off")
    stamp = fig.text(0.5, 0.01, "", ha="center", fontsize=10, color=INK)
    fig.suptitle(title + f" - one {T:.1f} s cycle, blue below rest, red above",
                 fontsize=11, color=INK, y=0.995)

    def frame(n):
        t = n * T / frames
        ph = np.exp(1j * om * t)
        for tp, vals, is_in in arts:
            v = np.real(vals * ph)
            tp.set_array(np.where(ctx.lab >= 0, v, 0.0) if is_in else v)
        stamp.set_text(f"t = {t:4.2f} s")
        return [x[0] for x in arts] + [stamp]

    anim = FuncAnimation(fig, frame, frames=frames, blit=False)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    try:
        anim.save(out + ".mp4", writer=FFMpegWriter(fps=fps), dpi=100)
        print(f"  wrote {os.path.relpath(out, ROOT)}.mp4")
    except Exception as e:
        anim.save(out + ".gif", writer=PillowWriter(fps=fps), dpi=70)
        print(f"  no mp4 ({e}); wrote {os.path.relpath(out, ROOT)}.gif")
    plt.close(fig)


def savefig(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    p = os.path.join(FIGDIR, name + ".png")
    fig.savefig(p, dpi=130, facecolor="white", bbox_inches="tight")
    print(f"  wrote {os.path.relpath(p, ROOT)}")


# ------------------------------------------------------------------ the demonstrations
def piece(ctx, name):
    return ctx.tags.index(name)


def demo_two(ctx, a):
    """Two inputs, hand touch (S1) and sound (auditory), at the same strength: in step, a
    quarter and half a cycle apart. Maps: how much of the two waves adds up at each place
    (1 = in step there, 0 = they cancel there)."""
    plt = _plt()
    fi, hz = ctx.at(a.hz)
    om, T = 2 * np.pi * hz, 1.0 / hz
    A, B = piece(ctx, a.a), piece(ctx, a.b)
    pieces = [A, B]
    hA, hB = ctx.H[fi][:, A], ctx.H[fi][:, B]
    dA, dB = ctx.D[A], ctx.D[B]
    sep = float(dA[ctx.lab == B].min())
    # the patch between them where the two waves are equally big
    between = ctx.vis & (dA > 15) & (dB > 15) & (dA < sep) & (dB < sep)
    bal = np.abs(np.abs(hA) - np.abs(hB)) / (np.abs(hA) + np.abs(hB))
    Pm = ctx.patch(int(np.flatnonzero(between)[np.argmin(bal[between])]))
    e = np.zeros(ctx.K, complex)

    def drive(lag_cycles, ratio=1.0):
        z = e.copy(); z[A] = ratio; z[B] = np.exp(-2j * np.pi * lag_cycles)
        return z
    lags = np.linspace(0, 1, 97)
    frac_mid = []
    for lg in lags:
        md = ctx.field(fi, drive(lg))
        g = np.abs(md["h"]) / np.maximum(np.abs(ctx.H[fi]) @ np.abs(md["z"]), 1e-30)
        frac_mid.append(g[Pm["pv"]].mean())
    rows_t = [(0.0, "in step"), (0.25, "B a quarter cycle later"), (0.5, "B half a cycle later")]
    mds_t = [ctx.field(fi, drive(lg)) for lg, _ in rows_t]
    fig = plt.figure(figsize=(18, 5.6), facecolor="white")
    gs = fig.add_gridspec(1, 3, left=0.01, right=0.74, bottom=0.2, top=0.86, wspace=0.03)
    for j, ((lg, ttl), md) in enumerate(zip(rows_t, mds_t)):
        ax = fig.add_subplot(gs[0, j]); g = draw_frac(ctx, ax, fi, md, pieces, [Pm])
        ax.set_title(f"{ttl}", fontsize=11, color=INK)
        print(f"    timing {ttl:24s}: adds up {g[Pm['pv']].mean():.2f} at the patch")
    ax = fig.add_axes([0.80, 0.24, 0.18, 0.58])
    ax.plot(lags * T, frac_mid, color="#257de0", lw=2)
    ax.set_xlabel("how much later B is driven (s)", fontsize=9)
    ax.set_ylabel("how much adds up at the circled patch", fontsize=9)
    ax.set_ylim(0, 1.05); ax.set_xlim(0, T)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    from matplotlib.colors import LinearSegmentedColormap
    sm = plt.cm.ScalarMappable(cmap=LinearSegmentedColormap.from_list("amp", AMP)); sm.set_clim(0, 1)
    cax = fig.add_axes([0.03, 0.12, 0.22, 0.025])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("maps: how much of the two waves adds up (1 = they add up, 0 = they cancel)",
                 fontsize=9)
    fig.text(0.29, 0.04,
             f"A: {ctx.tags[A]} (touch, hand) and B: {ctx.tags[B]} (sound), outlined, {sep:.0f} mm "
             f"apart along the cortex,\nat the same strength, driven at {hz:.2f} Hz "
             f"({T:.1f} s cycle). Only their timing differs.\nCircle: a patch between them where "
             "the two waves are equally big.", fontsize=9, color=INK, va="bottom")
    fig.suptitle("Two inputs: their timing decides where their waves add and where they cancel",
                 fontsize=13, color=INK)
    savefig(fig, f"demo_two_{hz:.3f}Hz")
    plt.close(fig)
    if not a.no_anim:
        cells = []
        for (lg, ttl), md in zip(rows_t, mds_t):
            sc = np.percentile(np.abs(md["h"])[ctx.vis], 97)
            cells.append((f"wave, {ttl}", md, "wave", sc, pieces, [Pm]))
        animate(ctx, cells, hz, os.path.join(VIDDIR, f"demo_two_{hz:.3f}Hz"),
                "Two inputs, three timings")


def _best_timing(M, sel, sign, K, starts=40, seed=0):
    """Phases of the `sel` inputs, all at strength 1, that make Re(z^H M z) largest (sign +1)
    or smallest (sign -1)."""
    from scipy.optimize import minimize
    rng = np.random.default_rng(seed)
    Ms = M[np.ix_(sel, sel)]

    def f(ph):
        z = np.exp(1j * np.r_[0.0, ph])
        return -sign * float(np.real(z.conj() @ Ms @ z))
    best = None
    for _ in range(starts):
        r = minimize(f, rng.uniform(0, 2 * np.pi, len(sel) - 1), method="L-BFGS-B")
        if best is None or r.fun < best.fun:
            best = r
    z = np.zeros(K, complex)
    z[sel] = np.exp(1j * np.r_[0.0, best.x])
    return z


def demo_near(ctx, a):
    """The input pieces nearest one S1 patch. Timing rows: all at equal strength, the timing
    of those pieces that sends energy up the strip, down it, or out of the patch hardest.
    Strength rows: all driven at the same moment, louder at one end of the strip."""
    plt = _plt()
    fi, hz = ctx.at(a.hz)
    om, T = 2 * np.pi * hz, 1.0 / hz
    P = rs.pick_s1(ctx.c, ctx.S, ctx.run, 10.0, ctx.eye)
    dk = np.array([ctx.D[k, P["vertex"]] for k in range(ctx.K)])
    sel = list(np.argsort(dk)[:a.n])
    M = interplay.steering_matrices(P, ctx.H[fi], ctx.U[fi], ctx.depth, ctx.area, ctx.nrm,
                                    ctx.S.V)
    off = np.array([(ctx.cen[k] - P["centre"]) @ P["e1"] for k in sel])
    rows = [("time", ("along", +1), "TIMING sends energy\nUP the strip"),
            ("time", ("along", -1), "TIMING sends energy\nDOWN the strip"),
            ("time", ("expand", +1), "TIMING makes the\npatch RADIATE"),
            ("size", -1.0, "STRENGTH (all in step):\nlouder at the bottom"),
            ("size", +1.0, "STRENGTH (all in step):\nlouder at the top")]
    mds = []
    for kind, spec, ttl in rows:
        if kind == "time":
            z = _best_timing(M[spec[0]], sel, spec[1], ctx.K)
        else:
            w = np.exp(spec * off / 10.0)
            z = np.zeros(ctx.K, complex); z[sel] = w / np.sqrt((w ** 2).mean())
        md = ctx.field(fi, z)
        rot = np.exp(-1j * np.angle(md["h"][P["vertex"]]))       # t = 0: wave peaks at the patch
        md = ctx.field(fi, z * rot)
        md.update(ttl=ttl, flow={k: float(np.real(md["z"].conj() @ M[k] @ md["z"]))
                                 for k in ("along", "across", "expand")})
        mds.append(md)
        print(f"    {ttl.replace(chr(10), ' '):45s}: along {md['flow']['along']:+.3g}, across "
              f"{md['flow']['across']:+.3g}, outward {md['flow']['expand']:+.3g}")
    scale = max(np.percentile(np.abs(md["h"])[(P["dist"] < 40) & ctx.vis], 95) for md in mds)
    win = (P["centre"] @ ctx.R2, a.zoom)
    fig = plt.figure(figsize=(12.5, 4.0 * len(mds) + 0.8), facecolor="white")
    gs = fig.add_gridspec(len(mds), 3, width_ratios=[1, 1, 0.55], hspace=0.12, wspace=0.03)
    for i, md in enumerate(mds):
        ax = fig.add_subplot(gs[i, 0]); draw_timing(ctx, ax, md, om, sel, window=win)
        frame_axes(ctx, ax, sel, [P], window=win)
        ax.text(-0.02, 0.5, md["ttl"], transform=ax.transAxes, rotation=90, ha="right",
                va="center", fontsize=11, color=INK)
        if i == 0:
            ax.set_title(f"INPUT: when each of the {len(sel)} is driven hardest\n(faded = driven less)",
                         fontsize=10, color=INK)
        ax = fig.add_subplot(gs[i, 1]); draw_peak(ctx, ax, md, om, scale, P, sel, window=win)
        if i == 0:
            ax.set_title("RESULT: when the wave peaks; arrows = where energy flows", fontsize=10,
                         color=INK)
    wheel(fig, [0.71, 0.80, 0.14, 0.12], T)
    nax = fig.add_subplot(gs[1, 2]); nax.axis("off")
    nax.text(0.05, 0.95,
             f"the same {len(sel)} input pieces in every row\n(outlined, all within "
             f"{np.abs(off).max():.0f} mm of the patch)\n\n"
             "TIMING rows: all at the same strength;\nonly WHEN each is driven differs\n"
             "STRENGTH rows: all driven at the same\nmoment; only HOW HARD differs\n\n"
             f"{hz:.2f} Hz ({T:.1f} s cycle)\n\n"
             "black circle: the 10 mm patch\nred arrow: its net energy flow\n"
             "faded: the wave is small there\n"
             f"view: {2 * a.zoom:.0f} mm across, on the S1 strip\n(lateral view, front to the left)",
             va="top", fontsize=9, color=INK, transform=nax.transAxes)
    fig.suptitle("Near: the timing, or the strength, of a few local inputs steers the energy "
                 "through a patch",
                 fontsize=13, color=INK, y=0.995)
    savefig(fig, f"demo_near_{hz:.3f}Hz")
    plt.close(fig)
    if not a.no_anim:
        cells = []
        for md in mds:
            sc_in = np.percentile(np.abs(md["q"])[np.isin(ctx.lab, sel)], 95)
            cells.append((md["ttl"] + "\ninput", md, "input", sc_in, sel, [P], win))
            cells.append((md["ttl"] + "\nwave", md, "wave", scale, sel, [P], win))
        animate(ctx, cells, hz, os.path.join(VIDDIR, f"demo_near_{hz:.3f}Hz"),
                "Near: the same local inputs, five drives")


def _pick_targets(ctx, min_dist):
    """Three patches on the lateral surface, each at least `min_dist` mm from any input and
    facing the view: the most frontal, the most posterior-superior, the most inferior."""
    V = ctx.S.V
    ok = (ctx.dterr >= min_dist) & ((ctx.nrm @ ctx.eye) > 0.6)
    idx = np.flatnonzero(ok)
    pts = [idx[np.argmax(V[idx, 1])], idx[np.argmax(-V[idx, 1] + V[idx, 2])],
           idx[np.argmax(-V[idx, 2])]]
    return [int(v) for v in pts]


def demo_far(ctx, a):
    """The input pieces on the lateral surface, all at strength 1. Timed so every piece's
    wave arrives at target 1 at the same moment (each delayed by its own travel time
    there); the same for target 2; and random timing."""
    plt = _plt()
    fi, hz = ctx.at(a.hz)
    om, T = 2 * np.pi * hz, 1.0 / hz
    sel = list(np.flatnonzero(ctx.facing > 0.5))
    tg = _pick_targets(ctx, a.min_dist)[:2]
    Ps = [ctx.patch(v) for v in tg]
    Hf = ctx.H[fi]
    mds = []
    for v, P in zip(tg, Ps):
        z = np.zeros(ctx.K, complex); z[sel] = np.exp(-1j * np.angle(Hf[v, sel]))
        md = ctx.field(fi, z)
        md["ttl"] = f"timed to arrive together at target {len(mds) + 1}"
        mds.append(md)
    rng = np.random.default_rng(1)
    z = np.zeros(ctx.K, complex); z[sel] = np.exp(2j * np.pi * rng.random(len(sel)))
    md = ctx.field(fi, z); md["ttl"] = "random timing"; mds.append(md)
    scale = np.percentile(np.abs(mds[0]["h"])[ctx.vis], 99.5)
    fig = plt.figure(figsize=(17, 8.4), facecolor="white")
    gs = fig.add_gridspec(2, 3, hspace=0.12, wspace=0.03)
    for j, md in enumerate(mds):
        ax = fig.add_subplot(gs[0, j]); draw_timing(ctx, ax, md, om, sel)
        frame_axes(ctx, ax, [], Ps, territory=False)
        ax.set_title(f"INPUT, {md['ttl']}", fontsize=10, color=INK)
        ax = fig.add_subplot(gs[1, j]); g = draw_frac(ctx, ax, fi, md, [], Ps)
        for k, P in enumerate(Ps):
            p0 = P["centre"] @ ctx.R2
            ax.text(p0[0], p0[1] + 13, f"{k + 1}", ha="center", va="bottom", fontsize=11,
                    color=INK, fontweight="bold")
        ax.set_title("RESULT: how much of the inputs' waves adds up", fontsize=10, color=INK)
        a_t = [np.abs(md["h"][P["pv"]]).mean() / scale for P in Ps]
        f_t = [g[P["pv"]].mean() for P in Ps]
        print(f"    {md['ttl']:40s}: adds up {f_t[0]:.2f} / {f_t[1]:.2f} at targets 1 / 2, median "
              f"{np.median(g[ctx.vis]):.2f} elsewhere; wave size {a_t[0]:.2f} / {a_t[1]:.2f}, "
              f"median {np.median(np.abs(md['h'])[ctx.vis]) / scale:.2f}")
    from matplotlib.colors import LinearSegmentedColormap
    sm = plt.cm.ScalarMappable(cmap=LinearSegmentedColormap.from_list("amp", AMP)); sm.set_clim(0, 1)
    cax = fig.add_axes([0.91, 0.14, 0.012, 0.3])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("1 = every input's wave arrives\nin step; 0 = they cancel", fontsize=8)
    wheel(fig, [0.905, 0.62, 0.08, 0.13], T)
    fig.text(0.5, 0.015,
             f"the same {len(sel)} input pieces on the lateral surface in every column (inputs on the "
             f"medial surface are off), all at the same strength; only their timing differs. "
             f"Targets 1 and 2 are at least {a.min_dist:.0f} mm from any input. {hz:.2f} Hz "
             f"({T:.1f} s cycle).", ha="center", fontsize=9, color=INK)
    fig.suptitle("At a distance: timing alone makes the inputs' waves arrive together on a chosen "
                 "patch far from any input", fontsize=13, color=INK)
    savefig(fig, f"demo_far_{hz:.3f}Hz")
    plt.close(fig)
    if not a.no_anim:
        cells = []
        for md in mds:
            sc_in = np.percentile(np.abs(md["q"])[np.isin(ctx.lab, sel)], 95)
            cells.append((md["ttl"] + "\ninput", md, "input", sc_in, [], Ps))
        for md in mds:
            cells.append((md["ttl"] + "\nwave", md, "wave", scale * 0.6, [], Ps))
        animate(ctx, cells, hz, os.path.join(VIDDIR, f"demo_far_{hz:.3f}Hz"),
                "At a distance: the same inputs, three timings")


def _pick_near(ctx, sel, dist, tol=1.0):
    """The patch centre `dist` mm (+- tol) from the nearest input, behind the lateral inputs
    and facing the view, that is closest to the middle of those inputs."""
    V = ctx.S.V
    mid = V[np.isin(ctx.lab, sel)].mean(0)
    ok = (np.abs(ctx.dterr - dist) <= tol) & ((ctx.nrm @ ctx.eye) > 0.6) & (V[:, 1] < mid[1])
    idx = np.flatnonzero(ok)
    return int(idx[np.argmin(np.linalg.norm(V[idx] - mid, axis=1))])


def _best_sweep(ctx, sel, X, shortest=25.0):
    """How much of each input pattern (columns of X, sel x n) a plain sweep of delays
    explains: every input's delay grows in proportion to its distance from ONE point, which
    may be anywhere on the cortex, at any speed, toward the point or away from it (a straight
    sweep is one whose point is a long way off). -> (share of the drive's power explained when
    the sweep is given the pattern's own strengths, the same when it must drive all inputs
    equally, the point, the wavelength in mm: positive = the far inputs go first)."""
    from scipy.sparse.csgraph import dijkstra
    V = ctx.S.V
    at = [int(np.flatnonzero(ctx.lab == k)[np.argmin(
        np.linalg.norm(V[ctx.lab == k] - ctx.cen[k], axis=1))]) for k in sel]
    d = dijkstra(ctx.S.graph(), indices=at).T                      # (nV, sel)
    pw = (np.abs(X) ** 2).sum(0)
    own, equal = np.zeros(X.shape[1]), np.zeros(X.shape[1])
    where, kap = np.zeros(X.shape[1], int), np.zeros(X.shape[1])
    for k in np.linspace(-2 * np.pi / shortest, 2 * np.pi / shortest, 101):
        m = np.exp(-1j * k * d)
        s_own = np.abs(m @ (np.abs(X) * X)) ** 2 / pw ** 2
        s_eq = np.abs(m @ X) ** 2 / (len(sel) * pw)
        b = s_own.argmax(0); v = s_own[b, np.arange(X.shape[1])]
        up = v > own
        own[up], where[up], kap[up] = v[up], b[up], k
        equal = np.maximum(equal, s_eq.max(0))
    with np.errstate(divide="ignore"):
        return own, equal, where, 2 * np.pi / kap


def demo_both(ctx, a):
    """The input pieces on the lateral surface, aimed at a patch near them, at a patch far from
    them (the `far` demonstration's target 1), and at both at once. Each single aim delays every
    piece by its own travel time to the target, all at strength 1. Both at once is the two
    single drives added together, each piece doing its two jobs at the same time, then turned
    down to the same total power as either."""
    plt = _plt()
    fi, hz = ctx.at(a.hz)
    om, T = 2 * np.pi * hz, 1.0 / hz
    sel = list(np.flatnonzero(ctx.facing > 0.5))
    n = len(sel)
    tg = [_pick_near(ctx, sel, a.near_dist), _pick_targets(ctx, a.min_dist)[0]]
    Ps, names = [ctx.patch(v) for v in tg], ["near", "far"]
    Hf = ctx.H[fi]
    size = np.abs(Hf)
    rest = ctx.vis & ~np.isin(np.arange(ctx.c.nV), np.r_[Ps[0]["pv"], Ps[1]["pv"]])

    def full(zs):
        """Drives (sel, m) at the reference total power -> (K, m)."""
        z = np.zeros((ctx.K, zs.shape[1]), complex)
        z[sel] = zs * np.sqrt(n / (np.abs(zs) ** 2).sum(0))
        return z

    def measure(z):
        """(adds up at near, far; wave size at near, far; adds up: median over the rest of the
        view, median over the whole hemisphere) for each column of z."""
        h = np.abs(Hf @ z)
        g = h / np.maximum(size @ np.abs(z), 1e-30)
        return np.array([g[P["pv"]].mean(0) for P in Ps] + [h[P["pv"]].mean(0) for P in Ps]
                        + [np.median(g[rest], 0), np.median(g, 0)])
    aim = np.stack([np.exp(-1j * np.angle(Hf[v, sel])) for v in tg], 1)
    rng = np.random.default_rng(1)
    zr = full(np.exp(2j * np.pi * rng.random((n, 500))))
    Z = full(np.c_[aim, aim.sum(1)])
    M, R = measure(Z), measure(zr)
    base = np.array([M[2, 0], M[3, 1]])[:, None]                  # each target aimed at alone
    M[2:4] /= base; R[2:4] /= base
    own, equal, where, lam = _best_sweep(ctx, sel, np.c_[Z, zr[:, :100]][sel])
    ttls = ["aimed at the near target", "aimed at the far target", "aimed at both at once"]

    print(f"  {n} inputs, {hz:.4f} Hz, cycle {T:.2f} s")
    for v, P, nm in zip(tg, Ps, names):
        print(f"    {nm:4s} target: vertex {v}, {ctx.c.names[ctx.c.lab[v]]}, nearest input "
              f"{ctx.dterr[v]:.1f} mm; distance to the {n} inputs: median "
              f"{np.median(ctx.D[sel, v]):.0f}, range {ctx.D[sel, v].min():.0f}-"
              f"{ctx.D[sel, v].max():.0f} mm; patch overlaps input: "
              f"{bool((ctx.lab[P['pv']] >= 0).any())}")
    print(f"    the two targets are {Ps[0]['dist'][tg[1]]:.0f} mm apart along the cortex")
    print("  adds up = |sum of the waves| / sum of their sizes, mean over the 10 mm patch")
    print("  wave size = mean over the patch, at equal total drive power, 1 = aimed there alone")
    hd = f"    {'':34s}{'adds up':>15s}{'':>14s}{'wave size':>17s}"
    print(hd + f"\n    {'':34s}{'near':>7s}{'far':>8s}{'rest':>7s}{'hemi':>7s}{'near':>9s}{'far':>8s}")
    rows = list(zip(ttls, M.T)) + [("random timing, mean of 500", R.mean(1)),
                                   ("random timing, 5th percentile", np.percentile(R, 5, axis=1)),
                                   ("random timing, 95th percentile", np.percentile(R, 95, axis=1))]
    for nm, m in rows:
        print(f"    {nm:34s}{m[0]:7.3f}{m[1]:8.3f}{m[4]:7.3f}{m[5]:7.3f}{m[2]:9.3f}{m[3]:8.3f}")
    print(f"    cost of doing both: near adds up {M[0, 2] / M[0, 0] - 1:+.0%}, far "
          f"{M[1, 2] / M[1, 1] - 1:+.0%}; wave size near {M[2, 2] - 1:+.0%}, far {M[3, 2] - 1:+.0%}")
    st = np.abs(Z[sel, 2])
    print(f"    strengths when aimed at both: {st.min():.2f} to {st.max():.2f} (1 = either single "
          f"aim); {int((st < 0.5).sum())} of {n} inputs below 0.5")
    print("  share of the drive's power a plain sweep of delays explains (one point, any speed)")
    print("    own = sweep given the pattern's own strengths; equal = sweep at equal strengths")
    for j, nm in enumerate(ttls):
        v = where[j]
        print(f"    {nm:34s} own {own[j]:.3f}  equal {equal[j]:.3f}  point {ctx.c.names[ctx.c.lab[v]]}"
              f", {Ps[0]['dist'][v]:.0f} mm from near, {Ps[1]['dist'][v]:.0f} from far; "
              f"wavelength {lam[j]:+.0f} mm ({abs(lam[j]) * hz:.0f} mm/s)")
    print(f"    {'random timing, mean of 100':34s} own {own[3:].mean():.3f}  (5-95% "
          f"{np.percentile(own[3:], 5):.3f}-{np.percentile(own[3:], 95):.3f})")
    print("  the one free choice in adding the aims: how much later the far target peaks (cycles)")
    print("  than the near one (the figure uses 0)")
    off = np.arange(12) / 12
    Zo = full(np.stack([aim[:, 0] + aim[:, 1] * np.exp(-2j * np.pi * o) for o in off], 1))
    Mo = measure(Zo); Mo[2:4] /= base
    ow = _best_sweep(ctx, sel, Zo[sel])[0]
    for o, m, w in zip(off, Mo.T, ow):
        print(f"    {o:5.2f}: adds up near {m[0]:.3f} far {m[1]:.3f}; wave size near {m[2]:.3f} "
              f"far {m[3]:.3f}; sweep explains {w:.3f}")

    from matplotlib.colors import LinearSegmentedColormap
    mds = [ctx.field(fi, Z[:, j]) for j in range(3)]
    fig = plt.figure(figsize=(21, 8.4), facecolor="white")
    gs = fig.add_gridspec(2, 3, left=0.01, right=0.72, top=0.87, bottom=0.09, hspace=0.16,
                          wspace=0.03)
    for j, md in enumerate(mds):
        ax = fig.add_subplot(gs[0, j]); draw_timing(ctx, ax, md, om, sel)
        frame_axes(ctx, ax, [], Ps, territory=False)
        name_patches(ctx, ax, Ps, names)
        ax.set_title(f"INPUT, {ttls[j]}\na plain sweep of delays explains {own[j]:.0%} of it",
                     fontsize=11, color=INK)
        ax = fig.add_subplot(gs[1, j]); draw_frac(ctx, ax, fi, md, [], Ps)
        name_patches(ctx, ax, Ps, names)
        ax.set_title("RESULT: how much of the inputs' waves adds up", fontsize=11, color=INK)
    wheel(fig, [0.735, 0.60, 0.075, 0.17], T)
    sm = plt.cm.ScalarMappable(cmap=LinearSegmentedColormap.from_list("amp", AMP))
    sm.set_clim(0, 1)
    cb = fig.colorbar(sm, cax=fig.add_axes([0.745, 0.13, 0.009, 0.3]))
    cb.set_label("1 = every input's wave arrives\nin step; 0 = they cancel", fontsize=9)
    ax = fig.add_axes([0.875, 0.16, 0.115, 0.62])
    ys = np.arange(4)[::-1]
    vals = np.c_[M[:2], R[:2].mean(1)]
    for k, (nm, col, dy) in enumerate((("near target", AMP[5], 0.17), ("far target", AMP[2], -0.17))):
        ax.barh(ys + dy, vals[k], height=0.31, color=col, label=nm)
        for y, v in zip(ys, vals[k]):
            ax.text(v + 0.02, y + dy, f"{v:.0%}", va="center", fontsize=9, color=INK)
    ax.set_yticks(ys, ["aimed at\nnear", "aimed at\nfar", "aimed at\nboth", "random\ntiming"],
                  fontsize=10, color=INK)
    ax.set_xlim(0, 1.18); ax.set_xticks([0, 0.5, 1], ["0", "50%", "100%"], fontsize=9)
    ax.tick_params(length=0)
    ax.set_title("how much of the waves adds up\nat each target", fontsize=11, color=INK, pad=28)
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="lower center", bbox_to_anchor=(0.42, 0.99),
              handlelength=1, columnspacing=1)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.text(0.37, 0.015,
             f"The same {n} input pieces on the lateral surface in every column, at the same total "
             f"power. Colour = when each is driven, faded = driven less. The near target is "
             f"{ctx.dterr[tg[0]]:.0f} mm from the nearest input, the far one {ctx.dterr[tg[1]]:.0f} mm.\n"
             f"Aimed at both = the two single inputs added together. Random timing: mean of 500 "
             f"draws. {hz:.2f} Hz ({T:.1f} s cycle).", ha="center", fontsize=10, color=INK)
    fig.suptitle("Two jobs at once: the same inputs aimed at a near patch, at a far patch, and at "
                 "both", fontsize=14, color=INK)
    savefig(fig, f"demo_both_{hz:.3f}Hz")
    plt.close(fig)
    if not a.no_anim:
        cells = []
        for md, t in zip(mds, ttls):
            sc_in = np.percentile(np.abs(md["q"])[np.isin(ctx.lab, sel)], 95)
            cells.append(("input, " + t, md, "input", sc_in, [], Ps))
        scale = np.percentile(np.abs(mds[1]["h"])[ctx.vis], 99.5) * 0.6
        for md, t in zip(mds, ttls):
            cells.append(("wave, " + t, md, "wave", scale, [], Ps))
        animate(ctx, cells, hz, os.path.join(ROOT, "docs", "figures", "sessions", "4",
                                             f"demo_both_{hz:.3f}Hz"),
                "Two jobs at once: near, far, and both", ncol=3, names=names)


# ---- shared by `opposite` and `sequence`
def _lateral(ctx):
    return list(np.flatnonzero(ctx.facing > 0.5))


def _aim(ctx, fi, sel, v):
    """Each piece at strength 1, delayed by its own travel time to vertex v: (sel,)."""
    return np.exp(-1j * np.angle(ctx.H[fi][v, sel]))


def _full(ctx, sel, z):
    """A drive of the `sel` pieces, turned to the total power of all of them at strength 1."""
    out = np.zeros(ctx.K, complex)
    out[sel] = z * np.sqrt(len(sel) / (np.abs(z) ** 2).sum())
    return out


def _adds_up(ctx, fi, z):
    """Per vertex: |sum of the waves| over the sum of their sizes."""
    return np.abs(ctx.H[fi] @ z) / np.maximum(np.abs(ctx.H[fi]) @ np.abs(z), 1e-30)


def _sweep_of_mix(ctx, sel, C, shortest=25.0):
    """`_best_sweep` for an input that is a mixture of patterns, given as its cross-spectrum C
    over `sel`: the share of its power that the best single sweep explains, the sweep having
    each piece's own mean strength. For a single pattern it equals `_best_sweep`'s first."""
    from scipy.sparse.csgraph import dijkstra
    V = ctx.S.V
    at = [int(np.flatnonzero(ctx.lab == k)[np.argmin(
        np.linalg.norm(V[ctx.lab == k] - ctx.cen[k], axis=1))]) for k in sel]
    d = dijkstra(ctx.S.graph(), indices=at).T
    ev, U = np.linalg.eigh(C)
    ok = ev > 1e-12 * ev[-1]
    L = U[:, ok] * np.sqrt(ev[ok])
    sz = np.sqrt(np.real(np.diag(C)))
    return max(float((np.abs((np.exp(-1j * k * d) * sz) @ L) ** 2).sum(1).max())
               for k in np.linspace(-2 * np.pi / shortest, 2 * np.pi / shortest, 101)
               ) / float((sz ** 2).sum()) ** 2


def _pick_pair(ctx, a):
    """The near target, and the spot equally far from the inputs that is closest to 27.5 mm
    from it along the cortex."""
    from scipy.sparse.csgraph import dijkstra
    v1 = _pick_near(ctx, _lateral(ctx), a.near_dist)
    d = dijkstra(ctx.S.graph(), indices=[v1])[0]
    ok = (np.abs(ctx.dterr - a.near_dist) <= 1.0) & ((ctx.nrm @ ctx.eye) > 0.6)
    return [v1, int(np.argmin(np.where(ok, np.abs(d - 27.5), np.inf)))]


def _pair_drive(ctx, fi, sel, pair, opposite):
    """The two single aims added, the second turned over for opposite sign. If that leaves the
    two patches' waves outside 0.45-0.55 of a cycle apart, the smallest input that gives equal
    and opposite waves at the two patch centres. -> (drive, how it was made, the two drives
    and lags tried)."""
    sg = -1.0 if opposite else 1.0
    z = _full(ctx, sel, _aim(ctx, fi, sel, pair[0]) + sg * _aim(ctx, fi, sel, pair[1]))
    if not opposite or 0.45 <= _lag(ctx, fi, z, pair) <= 0.55:
        return z, "the two aims added"
    print(f"    adding the aims leaves the patches {_lag(ctx, fi, z, pair):.3f} of a cycle apart: "
          "using the smallest input that gives equal and opposite waves")
    return (_full(ctx, sel, np.linalg.pinv(ctx.H[fi][np.ix_(pair, sel)]) @ np.array([1, -1])),
            "the smallest input giving equal and opposite waves")


def _lag(ctx, fi, z, pair):
    """How much later the wave peaks at patch 2 than at patch 1, in cycles (0-1), from the
    area-weighted mean wave over each patch."""
    m = []
    for v in pair:
        pv = ctx.patch(v)["pv"]
        m.append((ctx.H[fi][pv] @ z * ctx.area[pv]).sum())
    return float((np.angle(m[0]) - np.angle(m[1])) / (2 * np.pi) % 1.0)


def _add_up_key(fig, rect):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    sm = plt.cm.ScalarMappable(cmap=LinearSegmentedColormap.from_list("amp", AMP))
    sm.set_clim(0, 1)
    cb = fig.colorbar(sm, cax=fig.add_axes(rect))
    cb.set_label("1 = every input's wave arrives\nin step; 0 = they cancel", fontsize=9)


def demo_opposite(ctx, a):
    """The lateral inputs aimed at two patches close together: each alone, both peaking at the
    same moment, and one peaking while the other troughs, all at the same total power."""
    plt = _plt()
    fi, hz = ctx.at(a.hz)
    om, T = 2 * np.pi * hz, 1.0 / hz
    sel, n = _lateral(ctx), len(_lateral(ctx))
    pair = _pick_pair(ctx, a)
    Ps, names = [ctx.patch(v) for v in pair], ["1", "2"]
    print(f"  {n} inputs, {hz:.4f} Hz, cycle {T:.2f} s")
    for v, P, nm in zip(pair, Ps, names):
        print(f"    patch {nm}: vertex {v}, {ctx.c.names[ctx.c.lab[v]]}, nearest input "
              f"{ctx.dterr[v]:.1f} mm; overlaps input: {bool((ctx.lab[P['pv']] >= 0).any())}")
    print(f"    {Ps[0]['dist'][pair[1]]:.1f} mm apart along the cortex; overlap each other: "
          f"{bool(np.isin(Ps[0]['pv'], Ps[1]['pv']).any())}")
    ttls = ["aimed at patch 1", "aimed at patch 2", "both, SAME sign", "both, OPPOSITE sign"]
    zs = [_full(ctx, sel, _aim(ctx, fi, sel, v)) for v in pair]
    zs += [_pair_drive(ctx, fi, sel, pair, False)[0]]
    z, how = _pair_drive(ctx, fi, sel, pair, True)
    zs.append(z)
    rng = np.random.default_rng(1)
    zr = [_full(ctx, sel, np.exp(2j * np.pi * rng.random(n))) for _ in range(500)]
    rest = ctx.vis & ~np.isin(np.arange(ctx.c.nV), np.r_[Ps[0]["pv"], Ps[1]["pv"]])

    def measure(z):
        g, h = _adds_up(ctx, fi, z), np.abs(ctx.H[fi] @ z)
        return np.array([g[P["pv"]].mean() for P in Ps] + [np.median(g[rest])]
                        + [h[P["pv"]].mean() for P in Ps] + [np.median(h[rest])])
    M = np.array([measure(z) for z in zs]).T
    R = np.array([measure(z) for z in zr]).T
    b = np.array([M[3, 0], M[4, 1], M[5, :2].mean()])[:, None]
    M[3:] /= b; R[3:] /= b
    own, equal, _, lam = _best_sweep(ctx, sel, np.array(zs).T[sel])
    print(f"  opposite sign made by: {how}")
    print("  wave size at equal total power; 1 = that patch aimed at alone (rest: 1 = mean of the "
          "two single aims)")
    print(f"    {'':31s}{'adds up 1':>10s}{'2':>7s}{'rest':>7s}{'size 1':>9s}{'2':>7s}{'rest':>7s}"
          f"{'2 peaks after 1':>18s}{'sweep own':>11s}{'equal':>7s}")
    for t, z, m, o, e in zip(ttls, zs, M.T, own, equal):
        lg = _lag(ctx, fi, z, pair)
        print(f"    {t:31s}{m[0]:10.3f}{m[1]:7.3f}{m[2]:7.3f}{m[3]:9.3f}{m[4]:7.3f}{m[5]:7.3f}"
              f"{lg:8.3f} cyc{lg * T:5.2f} s{o:10.3f}{e:8.3f}")
    for t, m in (("random timing, mean of 500", R.mean(1)), ("  5th pct", np.percentile(R, 5, 1)),
                 ("  95th pct", np.percentile(R, 95, 1))):
        print(f"    {t:31s}{m[0]:10.3f}{m[1]:7.3f}{m[2]:7.3f}{m[3]:9.3f}{m[4]:7.3f}{m[5]:7.3f}")
    for t, z in zip(ttls[2:], zs[2:]):
        st = np.abs(z[sel])
        print(f"    strengths, {t}: {st.min():.2f} to {st.max():.2f}; {int((st < 0.5).sum())} of "
              f"{n} below 0.5")

    z = _full(ctx, sel, _aim(ctx, fi, sel, pair[0]) - _aim(ctx, fi, sel, pair[1]))
    m, o, lg = measure(z) / np.r_[1, 1, 1, b[:, 0]], _best_sweep(ctx, sel, z[sel][:, None]), \
        _lag(ctx, fi, z, pair)
    print(f"    not drawn: opposite sign by simply adding the aims: adds up {m[0]:.3f} {m[1]:.3f}, "
          f"rest {m[2]:.3f}; size {m[3]:.3f} {m[4]:.3f}; 2 peaks {lg:.3f} cyc ({lg * T:.2f} s) "
          f"after 1; sweep own {o[0][0]:.3f} equal {o[1][0]:.3f}")

    mds = [ctx.field(fi, z) for z in zs]
    fig = plt.figure(figsize=(26, 8.4), facecolor="white")
    gs = fig.add_gridspec(2, 4, left=0.01, right=0.77, top=0.87, bottom=0.09, hspace=0.16,
                          wspace=0.03)
    for j, md in enumerate(mds):
        ax = fig.add_subplot(gs[0, j]); draw_timing(ctx, ax, md, om, sel)
        frame_axes(ctx, ax, [], Ps, territory=False); name_patches(ctx, ax, Ps, names)
        ax.set_title(f"INPUT, {ttls[j]}\na plain sweep of delays explains {own[j]:.0%} of it",
                     fontsize=11, color=INK)
        ax = fig.add_subplot(gs[1, j]); draw_frac(ctx, ax, fi, md, [], Ps)
        name_patches(ctx, ax, Ps, names)
        ax.set_title("RESULT: how much of the inputs' waves adds up", fontsize=11, color=INK)
    wheel(fig, [0.785, 0.60, 0.06, 0.17], T)
    _add_up_key(fig, [0.79, 0.13, 0.007, 0.3])
    ys = np.arange(5)[::-1]
    for row, (y0, ttl) in enumerate(((0.55, "how much of the waves adds up"),
                                     (0.12, "size of the wave, same total power\n(100% = that patch "
                                            "aimed at alone)"))):
        ax = fig.add_axes([0.90, y0, 0.09, 0.27])
        vals = np.c_[M, R.mean(1)][3 * row:3 * row + 2]
        for k, (nm, col, dy) in enumerate((("patch 1", AMP[5], 0.18), ("patch 2", AMP[2], -0.18))):
            ax.barh(ys + dy, vals[k], height=0.33, color=col, label=nm)
            for y, v in zip(ys, vals[k]):
                ax.text(v + 0.02, y + dy, f"{v:.0%}", va="center", fontsize=8.5, color=INK)
        ax.set_yticks(ys, ["patch 1", "patch 2", "same sign", "opposite", "random"], fontsize=9.5,
                      color=INK)
        ax.set_xlim(0, 1.2); ax.set_xticks([0, 0.5, 1], ["0", "50%", "100%"], fontsize=9)
        ax.tick_params(length=0)
        ax.set_title(ttl, fontsize=10, color=INK, pad=24 if row == 0 else 8)
        if row == 0:
            ax.legend(frameon=False, fontsize=9, ncol=2, loc="lower center",
                      bbox_to_anchor=(0.45, 0.97), handlelength=1, columnspacing=1)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    lg = _lag(ctx, fi, zs[3], pair)
    fig.text(0.39, 0.015,
             f"The same {n} input pieces in every column, at the same total power. Colour = when each "
             f"is driven, faded = driven less. The two patches are {Ps[0]['dist'][pair[1]]:.0f} mm "
             f"apart, each about 15 mm from the nearest input.\nSame sign: both patches peak at the "
             f"same moment. Opposite sign: patch 2 peaks {lg:.2f} of a cycle after patch 1. Random "
             f"timing: mean of 500 draws. {hz:.2f} Hz ({T:.1f} s cycle).", ha="center", fontsize=10,
             color=INK)
    fig.suptitle("Two patches close together: the same inputs make them peak at the same moment, or "
                 "one peak while the other troughs", fontsize=14, color=INK)
    savefig(fig, f"demo_opposite_{hz:.3f}Hz")
    plt.close(fig)
    if not a.no_anim:
        cells = []
        for md, t in zip(mds, ttls):
            sc_in = np.percentile(np.abs(md["q"])[np.isin(ctx.lab, sel)], 95)
            cells.append(("input, " + t, md, "input", sc_in, [], Ps))
        sc = np.percentile(np.abs(mds[0]["h"])[ctx.vis], 97)       # one scale for all four
        for md, t in zip(mds, ttls):
            cells.append((f"wave, {t}", md, "wave", sc, [], Ps))
        animate(ctx, cells, hz, os.path.join(ROOT, "docs", "figures", "sessions", "4",
                                             f"demo_opposite_{hz:.3f}Hz"),
                "Two patches close together, same and opposite sign", ncol=4, names=names)


def _candidates(ctx):
    return np.flatnonzero((ctx.dterr >= 14.0) & ((ctx.nrm @ ctx.eye) > 0.6))


def _spread_targets(ctx, first, m):
    """`first`, then each time the candidate furthest along the cortex from all so far."""
    T, cand = [int(v) for v in first], _candidates(ctx)
    d = ctx.S.distance_from(T)
    while len(T) < m:
        T.append(int(cand[np.argmax(d[cand])]))
        d = np.minimum(d, ctx.S.distance_from([T[-1]]))
    return T


def _random_targets(ctx, m, rng, apart=20.0):
    while True:
        left, T = _candidates(ctx), []
        while len(T) < m and len(left):
            T.append(int(rng.choice(left)))
            left = left[ctx.S.distance_from([T[-1]])[left] >= apart]
        if len(T) == m:
            return T


def demo_sequence(ctx, a, sets=50, many=6):
    """One target; two, near and far; six at once; the opposite-sign pair; and the strongest
    pattern of the fitted input at the same frequency, on the same pieces."""
    plt = _plt()
    fi, hz = ctx.at(a.hz)
    om, T = 2 * np.pi * hz, 1.0 / hz
    sel, n = _lateral(ctx), len(_lateral(ctx))
    near, far = _pick_near(ctx, sel, a.near_dist), _pick_targets(ctx, a.min_dist)[0]
    pair = _pick_pair(ctx, a)
    six = _spread_targets(ctx, [near, far], many)

    def at_once(vs):
        return _full(ctx, sel, sum(_aim(ctx, fi, sel, v) for v in vs))
    steps = [("one target", [far], at_once([far])), ("two targets, near and far", [near, far],
              at_once([near, far])),
             ({6: "six"}.get(many, str(many)) + " targets at once", six, at_once(six)),
             ("two close targets, opposite sign", pair, _pair_drive(ctx, fi, sel, pair, True)[0])]
    # the fitted input: its cross-spectrum at this frequency, and its strongest pattern
    b = int(np.argmin(np.abs(ctx.run["idx"] / ctx.run["ref_frames"] / ctx.run["frame_s"] - hz)))
    C = 0.5 * (ctx.run["S"][b] + ctx.run["S"][b].conj().T)
    ev, U = np.linalg.eigh(C)
    lead, CL = U[:, -1], C[np.ix_(sel, sel)]
    evL = np.linalg.eigvalsh(CL)
    on = float((np.abs(lead[sel]) ** 2).sum())
    zf = _full(ctx, sel, lead[sel])
    zf = zf * np.exp(-1j * np.angle((ctx.H[fi] @ zf)[np.argmax(np.abs(ctx.H[fi] @ zf) * ctx.vis)]))
    steps.append(("the fitted input, strongest pattern", [], zf))
    X = np.array([z[sel] for _, _, z in steps]).T
    rng = np.random.default_rng(2)
    rsets = [_random_targets(ctx, many, rng) for _ in range(sets)]
    Xr = np.array([at_once(vs)[sel] for vs in rsets]).T
    Xn = np.exp(2j * np.pi * rng.random((n, 100)))
    own, equal, _, lam = _best_sweep(ctx, sel, np.c_[X, Xr, Xn, Xn * np.abs(X[:, -1:])])
    k = len(steps)
    o_set, e_set, o_rand = own[k:k + sets], equal[k:k + sets], own[k + sets:k + sets + 100]
    o_str = own[k + sets + 100:]
    mixL, mixA = _sweep_of_mix(ctx, sel, CL), _sweep_of_mix(ctx, list(range(ctx.K)), C)
    leadA = _best_sweep(ctx, list(range(ctx.K)), lead[:, None])[0][0]
    chk = _sweep_of_mix(ctx, sel, np.outer(X[:, -1], X[:, -1].conj()))
    assert abs(chk - own[k - 1]) < 1e-6, "the mixture score must equal the pattern score"
    print(f"  {n} inputs, {hz:.4f} Hz, cycle {T:.2f} s")
    print(f"    {'':38s}{'sweep own':>10s}{'equal':>8s}{'  strength range':>17s}   adds up at each target"
          "; median over the rest of the view")
    for j, (t, vs, z) in enumerate(steps):
        g = _adds_up(ctx, fi, z)
        at = [ctx.patch(v)["pv"] for v in vs]
        rest = ctx.vis & ~np.isin(np.arange(ctx.c.nV), np.concatenate(at) if at else [])
        st = np.abs(z[sel])
        print(f"    {t:38s}{own[j]:10.3f}{equal[j]:8.3f}{st.min():9.2f} -{st.max():5.2f}   "
              + " ".join(f"{g[p].mean():.2f}" for p in at) + f"; {np.median(g[rest]):.2f}")
    print("    the targets:")
    for v in six:
        print(f"      vertex {v}, {ctx.c.names[ctx.c.lab[v]]}, nearest input {ctx.dterr[v]:.0f} mm")
    q = lambda x: (f"median {np.median(x):.3f}, 5-95% {np.percentile(x, 5):.3f}-"
                   f"{np.percentile(x, 95):.3f}, full range {x.min():.3f}-{x.max():.3f}")
    print(f"    {sets} random sets of {many} targets, own:   {q(o_set)}")
    print(f"    {sets} random sets of {many} targets, equal: {q(e_set)}")
    print(f"    random timing, 100 draws, own: {q(o_rand)}")
    print(f"    the same with the fitted pattern's own strengths: {q(o_str)}")
    print(f"  the fitted input at solved bin {b} ({hz:.4f} Hz)")
    print(f"    strongest pattern carries {ev[-1] / ev.sum():.3f} of its power over all {ctx.K} pieces; "
          f"next four {', '.join(f'{v / ev.sum():.3f}' for v in ev[-2:-6:-1])}")
    print(f"    the {n} lateral pieces hold {on:.3f} of that pattern's power, and "
          f"{np.trace(CL).real / ev.sum():.3f} of the whole fitted input's")
    print(f"    sweep explains: strongest pattern on the {n} pieces {own[k - 1]:.3f}, on all {ctx.K} "
          f"{leadA:.3f}; whole fitted input on the {n} pieces {mixL:.3f}, on all {ctx.K} {mixA:.3f}")
    print(f"    the most any single pattern could explain of the whole: {evL[-1] / evL.sum():.3f} on "
          f"the {n} pieces, {ev[-1] / ev.sum():.3f} on all {ctx.K}")

    fig = plt.figure(figsize=(31, 9.2), facecolor="white")
    gs = fig.add_gridspec(2, 5, left=0.005, right=0.925, top=0.88, bottom=0.18, hspace=0.12,
                          wspace=0.03)
    for j, (t, vs, z) in enumerate(steps):
        md, Ps = ctx.field(fi, z), [ctx.patch(v) for v in vs]
        nm = {1: [""], 2: ["near", "far"] if vs != pair else ["1", "2"]}.get(len(vs), [""] * len(vs))
        ax = fig.add_subplot(gs[0, j]); draw_timing(ctx, ax, md, om, sel)
        frame_axes(ctx, ax, [], Ps, territory=False); name_patches(ctx, ax, Ps, nm)
        ax.set_title(f"{j + 1}. {t}\nINPUT", fontsize=13, color=INK)
        ax = fig.add_subplot(gs[1, j]); draw_frac(ctx, ax, fi, md, [], Ps)
        name_patches(ctx, ax, Ps, nm)
        ax.set_title("RESULT: how much of the inputs' waves adds up", fontsize=11, color=INK)
        ax.text(0.5, -0.04, f"a plain sweep of delays explains {own[j]:.0%}", transform=ax.transAxes,
                ha="center", va="top", fontsize=13, color=INK, fontweight="bold")
        more = {2: f"{sets} random sets of {many} targets: {o_set.min():.0%} to {o_set.max():.0%}",
                4: f"of this pattern; {mixL:.0%} of the whole fitted input on these pieces\n"
                   f"the pattern carries {ev[-1] / ev.sum():.0%} of the fitted input's power; "
                   f"{ctx.K - n} pieces are not drawn"}.get(j)
        if more:
            ax.text(0.5, -0.12, more, transform=ax.transAxes, ha="center", va="top", fontsize=12,
                    color=INK)
    wheel(fig, [0.935, 0.62, 0.05, 0.17], T)
    _add_up_key(fig, [0.94, 0.19, 0.006, 0.28])
    fig.text(0.465, 0.005,
             f"The same {n} input pieces on the lateral surface in every column, at the same total "
             f"power, {hz:.2f} Hz ({T:.1f} s cycle). Colour = when each is driven, faded = driven less. "
             f"Steps 1 to 4 are built by hand; step 5 is fitted to data.\nFor comparison, a plain sweep "
             f"explains {np.median(o_rand):.0%} of a random timing at equal strengths, and "
             f"{np.median(o_str):.0%} of a random timing with step 5's uneven strengths (medians of "
             f"100).", ha="center", fontsize=11, color=INK)
    fig.suptitle("Aim at one place, aim at several, make waves work against each other, then the "
                 "fitted input",
                 fontsize=16, color=INK)
    savefig(fig, f"demo_sequence_{hz:.3f}Hz")
    plt.close(fig)


def demo_slowfast(ctx, a):
    """Every input piece at strength 1 and the same timing (all in step), at a slow and a
    fast frequency. Map: the wave's size over the sum of every piece's own wave size there
    (1 = they all add up, 0 = they cancel completely)."""
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("amp", AMP)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), facecolor="white")
    z = np.ones(ctx.K, complex)
    for ax, hz_want in zip(axs, (a.slow, a.fast)):
        fi, hz = ctx.at(hz_want)
        h = ctx.H[fi] @ z
        g = np.abs(h) / np.maximum(np.abs(ctx.H[fi]).sum(1), 1e-30)
        surface(ctx, ax, cm(np.clip(g, 0, 1)))
        frame_axes(ctx, ax)
        cyc = hz * 8.3333
        ax.set_title(f"{hz:.3f} Hz ({cyc:.2f} cycles per decay time): median {np.median(g[ctx.vis]):.2f}",
                     fontsize=10, color=INK)
        print(f"    {hz:.4f} Hz: added-up fraction, median {np.median(g[ctx.vis]):.2f}, "
              f"5-95% {np.percentile(g[ctx.vis], 5):.2f}-{np.percentile(g[ctx.vis], 95):.2f}")
    sm = plt.cm.ScalarMappable(cmap=cm); sm.set_clim(0, 1)
    cb = fig.colorbar(sm, ax=axs, fraction=0.025, pad=0.02)
    cb.set_label("how much of the inputs' waves survives\n(1 = all add up, 0 = all cancel)",
                 fontsize=9)
    fig.suptitle("The same timing (every input in step): slow waves add up, fast waves cancel",
                 fontsize=13, color=INK)
    savefig(fig, f"demo_slowfast")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("demo", choices=("two", "near", "far", "both", "opposite", "sequence",
                                     "slowfast"))
    ap.add_argument("--tag", default="nobp_sm6_s3_box")
    ap.add_argument("--hz", type=float, default=0.25)
    ap.add_argument("--a", default="3b_hand_0", help="two: input A")
    ap.add_argument("--b", default="G_A1", help="two: input B")
    ap.add_argument("--n", type=int, default=10, help="near: how many local inputs")
    ap.add_argument("--zoom", type=float, default=45.0, help="near: half-width of the view, mm")
    ap.add_argument("--min-dist", type=float, default=40.0, dest="min_dist",
                    help="far, both: far targets at least this far (mm) from any input")
    ap.add_argument("--near-dist", type=float, default=15.0, dest="near_dist",
                    help="both, opposite, sequence: the near target's distance (mm) from the nearest input")
    ap.add_argument("--slow", type=float, default=0.02)
    ap.add_argument("--fast", type=float, default=0.25)
    ap.add_argument("--no-anim", action="store_true", dest="no_anim")
    a = ap.parse_args()
    ctx = Ctx(a.tag)
    dict(two=demo_two, near=demo_near, far=demo_far, both=demo_both, opposite=demo_opposite,
         sequence=demo_sequence, slowfast=demo_slowfast)[a.demo](ctx, a)


if __name__ == "__main__":
    main()
